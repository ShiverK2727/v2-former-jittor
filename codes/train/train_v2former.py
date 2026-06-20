import argparse
import math
import os
import time
from collections import deque

import jittor as jt
import numpy as np

from codes.data import FetalVentricleDataset, build_v2former_training_transform
from codes.models import V2Former, V2FormerCriterion
from codes.models.layers import l2_normalize
from codes.util import log_info, maybe_mkdir_p, set_random_seed


def default_data_settings():
    return {
        "target_shape": (24, 128, 128),
        "base_img_shape": (24, 160, 160),
        "fold": 0,
        "total_folds": 5,
    }


def default_lr_settings():
    return {
        "base_value": 8e-5,
        "warmup_epochs": 40,
        "final_value": 5e-6,
        "start_warmup_value": 5e-6,
    }


def default_optimizer_settings():
    return {
        "betas": (0.9, 0.999),
        "eps": 1e-8,
        "weight_decay": 0.01,
    }


def default_loss_settings():
    return {
        "num_classes": 3,
        "matcher_cost_class": 1,
        "matcher_cost_mask": 1,
        "matcher_cost_dice": 1,
        "cost_weight": (2.0, 5.0, 5.0),
    }


def default_contrastive_settings():
    return {
        "temperature": 0.20,
        "loss_weight": 0.3,
        "start_epoch": 100,
        "ramp_epochs": 10,
        "ventricle_classes": (1, 2),
        "max_size": 1024,
        "num_neg_samples": 16,
        "topk": 5,
        "ventricle_loss_weight": 0.4,
        "case_prior_loss_weight": 0.6,
    }


def build_cosine_lr_schedule(base_value, epochs, niter_per_ep, warmup_epochs=0, final_value=0.0001, start_warmup_value=0.0001):
    warmup_schedule = np.array([])
    total_iters = epochs * niter_per_ep
    warmup_iters = min(warmup_epochs * niter_per_ep, total_iters)
    if warmup_iters > 0:
        warmup_schedule = np.linspace(start_warmup_value, base_value, warmup_iters)
    iters = np.arange(total_iters - warmup_iters)
    schedule = np.array([
        final_value + 0.5 * (base_value - final_value) * (1 + math.cos(math.pi * i / max(len(iters), 1)))
        for i in iters
    ])
    schedule = np.concatenate((warmup_schedule, schedule))
    assert len(schedule) == total_iters
    return schedule


def log_softmax(x, dim=1):
    x_max = x.max(dim=dim, keepdims=True)
    shifted = x - x_max
    return shifted - jt.log(jt.exp(shifted).sum(dim=dim, keepdims=True) + 1e-6)


def extract_contrastive_features(contrast_features, contrast_info):
    all_features = []
    all_labels = []
    for info in contrast_info:
        batch_idx = int(info["batch_idx"])
        for src_idx, cls_id in zip(info["src_indices"], info["tgt_classes"]):
            all_features.append(contrast_features[batch_idx, int(src_idx)])
            all_labels.append(int(cls_id))
    if not all_features:
        feat_dim = int(contrast_features.shape[-1])
        return jt.zeros((0, feat_dim)).float32(), jt.array(np.zeros((0,), dtype=np.int32)).int32()
    return jt.stack(all_features, dim=0), jt.array(np.asarray(all_labels, dtype=np.int32)).int32()


class ContrastMemoryBank(object):
    def __init__(self, class_list=(1, 2), max_size=512):
        self.class_list = [int(x) for x in class_list]
        self.memory = {cls: deque(maxlen=int(max_size)) for cls in self.class_list}

    def add(self, features, labels):
        if features.shape[0] == 0:
            return
        features_np = features.data.astype(np.float32)
        labels_np = labels.data.astype(np.int64).reshape(-1)
        for cls in self.class_list:
            cls_features = features_np[labels_np == cls]
            for item in cls_features:
                self.memory[cls].append(item.copy())

    def get_negative_samples(self, target_cls, num_samples):
        target_cls = int(target_cls)
        classes = [cls for cls in self.class_list if cls != target_cls]
        samples = []
        for cls in classes:
            samples.extend(list(self.memory.get(cls, [])))
        if not samples:
            return None
        samples = np.stack(samples).astype(np.float32)
        replace = samples.shape[0] < int(num_samples)
        ids = np.random.choice(samples.shape[0], int(num_samples), replace=replace)
        return jt.array(samples[ids]).float32()


class FlexibleContrastiveLoss(object):
    def __init__(
        self,
        memory_bank,
        temperature=0.07,
        num_samples=32,
        topk=5,
    ):
        self.memory_bank = memory_bank
        self.temperature = float(temperature)
        self.num_samples = int(num_samples)
        self.topk = int(topk)

    def __call__(self, curr_features, curr_labels):
        labels_np = curr_labels.data.astype(np.int64).reshape(-1)
        losses = []
        for cls in self.memory_bank.class_list:
            ids = np.where(labels_np == cls)[0]
            if ids.size == 0:
                continue
            features_cls = jt.stack([curr_features[int(i)] for i in ids], dim=0)
            neg_samples = self.memory_bank.get_negative_samples(cls, self.num_samples)
            if neg_samples is None or neg_samples.shape[0] == 0:
                continue
            losses.append(self._calculate_push_loss(features_cls, neg_samples))
        if not losses:
            return curr_features.mean() * 0
        return sum(losses) / len(losses)

    def _calculate_push_loss(self, features, neg_samples):
        features = l2_normalize(features, dim=1)
        neg_samples = l2_normalize(neg_samples, dim=1)
        sim = jt.matmul(features, neg_samples.transpose(1, 0)) / self.temperature
        if self.topk > 0 and sim.shape[1] > self.topk:
            try:
                sim, _ = jt.topk(sim, k=min(self.topk, sim.shape[1]), dim=1)
            except Exception:
                pass
        return -log_softmax(sim, dim=1).mean()


class SimpleDataLoader(object):
    def __init__(self, dataset, batch_size=1, shuffle=True, drop_last=False, seed=42, steps_per_epoch=None):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.steps_per_epoch = steps_per_epoch
        self.epoch = 0

    def __len__(self):
        if self.steps_per_epoch is not None:
            return int(self.steps_per_epoch)
        if self.drop_last:
            return len(self.dataset) // self.batch_size
        return int(math.ceil(len(self.dataset) / self.batch_size))

    def __iter__(self):
        rng = np.random.RandomState(self.seed + self.epoch)
        self.epoch += 1
        indices = np.arange(len(self.dataset))
        if self.shuffle:
            rng.shuffle(indices)
        if self.steps_per_epoch is not None:
            need = self.steps_per_epoch * self.batch_size
            if need > len(indices):
                indices = rng.choice(indices, size=need, replace=True)
            else:
                indices = indices[:need]
        for start in range(0, len(indices), self.batch_size):
            batch_ids = indices[start:start + self.batch_size]
            if len(batch_ids) < self.batch_size and self.drop_last:
                continue
            samples = [self.dataset[int(i)] for i in batch_ids]
            yield self._collate(samples)

    @staticmethod
    def _collate(samples):
        return {
            "image": jt.array(np.stack([s["image"] for s in samples], axis=0)).float32(),
            "mask": jt.array(np.stack([s["mask"] for s in samples], axis=0)).int32(),
            "label": jt.array(np.stack([s["label"] for s in samples], axis=0)).int32(),
        }


def build_optimizer(parameters, optimizer_settings, lr):
    weight_decay = optimizer_settings["weight_decay"]
    betas = tuple(optimizer_settings["betas"])
    eps = optimizer_settings["eps"]
    log_info(f"optimizer: adamw, lr={lr}, weight_decay={weight_decay}")
    try:
        return jt.optim.AdamW(parameters, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
    except TypeError:
        return jt.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)


def train(args):
    set_random_seed(int(args.seed))
    jt.flags.use_cuda = int(args.use_cuda)

    data_settings = default_data_settings()
    lr_settings = default_lr_settings()
    optimizer_settings = default_optimizer_settings()
    loss_settings = default_loss_settings()
    contrast_settings = default_contrastive_settings()

    fold = int(args.fold)
    total_folds = int(args.total_folds)
    out_path = os.path.join(args.output_dir, f"fold_{fold}") if args.use_fold_dir else args.output_dir
    maybe_mkdir_p(out_path)

    log_info(f"training fold: {fold}")
    log_info(f"Training with Jittor cuda={jt.flags.use_cuda}")

    model = V2Former()
    model.train()
    model_parameters = list(model.parameters())

    train_transforms = build_v2former_training_transform(
        target_shape=data_settings["target_shape"],
        base_img_shape=data_settings["base_img_shape"],
    )
    db_train = FetalVentricleDataset(
        data_root_path=args.data_root,
        transform=train_transforms,
        fold=fold,
        total_folds=total_folds,
        split="train",
    )
    train_loader = SimpleDataLoader(
        db_train,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=bool(args.drop_last),
        seed=args.seed,
        steps_per_epoch=args.steps_per_epoch,
    )
    niter_per_ep = len(train_loader)
    lr_schedule = build_cosine_lr_schedule(
        niter_per_ep=niter_per_ep,
        epochs=args.epochs,
        **lr_settings,
    )
    criterion = V2FormerCriterion(**loss_settings)
    optimizer = build_optimizer(model_parameters, optimizer_settings, float(lr_schedule[0]))

    start_contrast_epoch = int(contrast_settings["start_epoch"])
    contrast_ramp_epochs = max(int(contrast_settings["ramp_epochs"]), 1)
    contrast_loss_weight = float(contrast_settings["loss_weight"])
    ventricle_loss_weight = float(contrast_settings["ventricle_loss_weight"])
    case_prior_loss_weight = float(contrast_settings["case_prior_loss_weight"])
    num_samples = int(contrast_settings["num_neg_samples"])
    ventricle_memory = ContrastMemoryBank(
        class_list=contrast_settings["ventricle_classes"],
        max_size=contrast_settings["max_size"],
    )
    case_prior_memory = ContrastMemoryBank(
        class_list=(0, 1, 2),
        max_size=contrast_settings["max_size"],
    )
    ventricle_contrast_loss = FlexibleContrastiveLoss(
        ventricle_memory,
        temperature=contrast_settings["temperature"],
        num_samples=num_samples,
        topk=contrast_settings["topk"],
    )
    case_prior_contrast_loss = FlexibleContrastiveLoss(
        case_prior_memory,
        temperature=contrast_settings["temperature"],
        num_samples=num_samples,
        topk=contrast_settings["topk"],
    )

    global_step = 0
    for epoch in range(args.epochs):
        current_epoch = epoch + 1
        if current_epoch >= start_contrast_epoch:
            contrast_current_weight = contrast_loss_weight * min(
                max((current_epoch - start_contrast_epoch) / contrast_ramp_epochs, 0.0),
                1.0,
            )
        else:
            contrast_current_weight = 0.0
        t0 = time.time()
        epoch_losses = []
        for i_batch, sampled_batch in enumerate(train_loader):
            image_batch = sampled_batch["image"]
            mask_batch = sampled_batch["mask"]
            label_batch = sampled_batch["label"]
            outputs = model(image_batch)
            task_loss, contrast_info = criterion(outputs, mask_batch)

            contrast_loss_val = task_loss * 0
            ventricle_features, ventricle_labels = extract_contrastive_features(outputs["contrast_ventricle"], contrast_info)
            ventricle_memory.add(ventricle_features, ventricle_labels)
            case_prior_features = outputs["contrast_prior"]
            if case_prior_features.shape[1] > 0:
                bsz, num_prior, feat_dim = case_prior_features.shape
                case_prior_features = case_prior_features.reshape(bsz * num_prior, feat_dim)
                case_labels_np = label_batch.data.astype(np.int64).reshape(-1)
                case_prior_labels = jt.array(np.repeat(case_labels_np[:bsz], num_prior).astype(np.int32)).int32()
                case_prior_memory.add(case_prior_features, case_prior_labels)
            else:
                case_prior_features = jt.zeros((0, 1)).float32()
                case_prior_labels = jt.array(np.zeros((0,), dtype=np.int32)).int32()

            if contrast_current_weight > 0 and ventricle_features.shape[0] > 0:
                contrast_loss_ventricle = ventricle_contrast_loss(ventricle_features, ventricle_labels)
                contrast_loss_case = case_prior_contrast_loss(case_prior_features, case_prior_labels)
                contrast_loss_val = contrast_loss_ventricle * ventricle_loss_weight + contrast_loss_case * case_prior_loss_weight

            loss = task_loss + contrast_loss_val * contrast_current_weight
            lr_ = float(lr_schedule[min(global_step, len(lr_schedule) - 1)])
            if hasattr(optimizer, "lr"):
                optimizer.lr = lr_
            optimizer.step(loss)
            jt.sync_all()
            epoch_losses.append(float(loss.data))
            loss_breakdown = criterion.get_latest_loss_breakdown()
            if loss_breakdown:
                loss_breakdown["loss_contrast"] = float(contrast_loss_val.data)
                loss_breakdown["loss_total"] = float(loss.data)
                loss_breakdown["contrast_current_weight"] = float(contrast_current_weight)
            log_info(
                "epoch[%03d/%03d], iter[%04d/%04d], global step: %05d lr: %.6f, loss: %.4f, contrast_loss_val: %.4f, contrast_current_weight: %.4f"
                % (
                    current_epoch,
                    args.epochs,
                    i_batch + 1,
                    niter_per_ep,
                    global_step,
                    lr_,
                    float(loss.data),
                    float(contrast_loss_val.data),
                    float(contrast_current_weight),
                ),
                print_message=True,
            )
            if loss_breakdown:
                log_info(f"loss breakdown:{loss_breakdown}")
            global_step += 1

        log_info("epoch %03d mean_loss %.5f time %.2fs" % (current_epoch, float(np.mean(epoch_losses)), time.time() - t0))
        if args.save_every > 0 and current_epoch % int(args.save_every) == 0:
            ckpt = os.path.join(out_path, f"checkpoint_epoch_{current_epoch:03d}.pkl")
            jt.save(model.state_dict(), ckpt)
            log_info(f"saved checkpoint: {ckpt}")

    final_path = os.path.join(out_path, f"checkpoint_epoch_{args.epochs:03d}.pkl")
    jt.save(model.state_dict(), final_path)
    log_info(f"training_complete final_checkpoint={final_path}")
    return final_path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", default="runs/v2former_jittor")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--steps-per-epoch", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--use-cuda", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--total-folds", type=int, default=5)
    parser.add_argument("--drop-last", action="store_true")
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--use-fold-dir", action="store_true")
    return parser.parse_args()


def main():
    train(parse_args())


if __name__ == "__main__":
    main()
