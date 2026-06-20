import numpy as np

import jittor as jt
from jittor import nn

from codes.models.matching import HungarianInstanceMatcher


def dice_loss(inputs, targets):
    inputs = jt.sigmoid(inputs).flatten(1)
    targets = targets.flatten(1)
    numerator = 2 * (inputs * targets).sum(-1)
    denominator = inputs.sum(-1) + targets.sum(-1)
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss.mean()


def sigmoid_ce_loss(inputs, targets):
    return nn.binary_cross_entropy_with_logits(inputs, targets.float32())


class V2FormerCriterion(object):
    def __init__(
        self,
        num_classes,
        matcher_cost_class=1,
        matcher_cost_mask=1,
        matcher_cost_dice=1,
        cost_weight=(2.0, 5.0, 5.0),
    ):
        self.num_classes = num_classes
        self.matcher = HungarianInstanceMatcher(
            cost_class=matcher_cost_class,
            cost_mask=matcher_cost_mask,
            cost_dice=matcher_cost_dice,
        )
        self.cost_weight = [float(x) for x in cost_weight]
        self.latest_loss_breakdown = None

    def __call__(self, outputs, targets):
        return self.forward(outputs, targets)

    def forward(self, outputs, targets):
        target_list = self._build_targets(targets)
        outputs_without_aux = {k: v for k, v in outputs.items() if k != "aux_outputs"}
        loss_list = []
        loss_final, breakdown, contrast_info = self.compute_instance_loss(outputs_without_aux, target_list)
        loss_list.append(loss_final)
        if isinstance(outputs, dict) and "aux_outputs" in outputs:
            for aux_outputs in outputs["aux_outputs"][::-1]:
                loss_aux, _, _ = self.compute_instance_loss(aux_outputs, target_list)
                loss_list.append(loss_aux)

        if len(loss_list) > 1:
            task_loss = (loss_list[0] + sum(loss_list[1:]) / len(loss_list[1:])) / 2
        else:
            task_loss = loss_list[0]

        self.latest_loss_breakdown = dict(breakdown)
        self.latest_loss_breakdown["loss_contrast"] = 0.0
        self.latest_loss_breakdown["loss_total"] = float(task_loss.data)
        return task_loss, contrast_info

    def _build_targets(self, targets):
        if len(targets.shape) == 4:
            targets = targets.unsqueeze(1)
        target_np = targets.data.astype(np.int64)
        out = []
        for b in range(target_np.shape[0]):
            mask = target_np[b, 0]
            masks = []
            labels = []
            for cls_id in range(self.num_classes):
                cls_mask = (mask == cls_id).astype(np.float32)
                if cls_mask.sum() > 0:
                    masks.append(cls_mask)
                    labels.append(cls_id)
            if not masks:
                masks.append((mask == 0).astype(np.float32))
                labels.append(0)
            out.append({"labels": np.asarray(labels, dtype=np.int64), "masks": np.stack(masks, axis=0).astype(np.float32)})
        return out

    def compute_instance_loss(self, outputs, targets):
        indices = self.matcher(outputs, targets)
        src_logits = outputs["pred_logits"].float32()
        src_masks_all = outputs["pred_masks"]
        bs, nq, nc = src_logits.shape

        target_classes = np.full((bs, nq), self.num_classes, dtype=np.int32)
        mask_losses = []
        dice_losses = []
        contrast_info = []

        for b, (src_ids, tgt_ids) in enumerate(indices):
            valid_src = []
            valid_classes = []
            for q, t in zip(src_ids, tgt_ids):
                label = int(targets[b]["labels"][t])
                target_classes[b, q] = label
                target_mask = jt.array(targets[b]["masks"][t]).float32()
                pred_mask = src_masks_all[b, int(q)]
                mask_losses.append(sigmoid_ce_loss(pred_mask, target_mask))
                dice_losses.append(dice_loss(pred_mask.unsqueeze(0), target_mask.unsqueeze(0)))
                if label in (1, 2):
                    valid_src.append(int(q))
                    valid_classes.append(label)
            if valid_src:
                contrast_info.append({
                    "batch_idx": b,
                    "src_indices": np.asarray(valid_src, dtype=np.int64),
                    "tgt_classes": np.asarray(valid_classes, dtype=np.int64),
                })

        target_classes_jt = jt.array(target_classes.reshape(-1)).int32()
        loss_cls = nn.cross_entropy_loss(src_logits.reshape(bs * nq, nc), target_classes_jt)
        mask_ce_loss = sum(mask_losses) / len(mask_losses) if mask_losses else src_logits.mean() * 0
        mask_dice_loss = sum(dice_losses) / len(dice_losses) if dice_losses else src_logits.mean() * 0
        loss = (
            loss_cls * (self.cost_weight[0] / 10.0)
            + mask_ce_loss * (self.cost_weight[1] / 10.0)
            + mask_dice_loss * (self.cost_weight[2] / 10.0)
        )
        breakdown = {
            "loss_cls": float(loss_cls.data),
            "loss_mask_ce": float(mask_ce_loss.data),
            "loss_mask_dice": float(mask_dice_loss.data),
        }
        return loss, breakdown, contrast_info

    def get_latest_loss_breakdown(self):
        return self.latest_loss_breakdown
