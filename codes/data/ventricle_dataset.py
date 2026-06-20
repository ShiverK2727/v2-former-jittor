import os

import numpy as np

from codes.util import join, load_pickle, log_info, subfiles


class Compose(object):
    def __init__(self, transforms):
        self.transforms = list(transforms)

    def __call__(self, **sample):
        for transform in self.transforms:
            sample = transform(**sample)
        return sample


class PadTransform(object):
    def __init__(self, target_shape, data_key="image", label_key="mask"):
        self.target_shape = tuple(target_shape)
        self.data_key = data_key
        self.label_key = label_key

    def __call__(self, **sample):
        data = sample[self.data_key]
        label = sample[self.label_key]
        pads = []
        for need, have in zip(self.target_shape, data.shape[-3:]):
            diff = max(int(need) - int(have), 0)
            pads.append((diff // 2, diff - diff // 2))
        if any(a or b for a, b in pads):
            full_pads = ((0, 0), (0, 0)) + tuple(pads)
            sample[self.data_key] = np.pad(data, full_pads, mode="constant", constant_values=0)
            sample[self.label_key] = np.pad(label, full_pads, mode="constant", constant_values=0)
        return sample


class RandomCropTransform(object):
    def __init__(self, patch_size, data_key="image", label_key="mask"):
        self.patch_size = tuple(patch_size)
        self.data_key = data_key
        self.label_key = label_key

    def __call__(self, **sample):
        data = sample[self.data_key]
        label = sample[self.label_key]
        d, h, w = data.shape[-3:]
        pd, ph, pw = self.patch_size
        sd = np.random.randint(0, d - pd + 1) if d > pd else 0
        sh = np.random.randint(0, h - ph + 1) if h > ph else 0
        sw = np.random.randint(0, w - pw + 1) if w > pw else 0
        sample[self.data_key] = data[..., sd:sd + pd, sh:sh + ph, sw:sw + pw]
        sample[self.label_key] = label[..., sd:sd + pd, sh:sh + ph, sw:sw + pw]
        return sample


class MirrorTransform(object):
    def __init__(self, axes=(0, 1, 2), p_per_sample=0.6, data_key="image", label_key="mask"):
        self.axes = tuple(axes)
        self.p_per_sample = p_per_sample
        self.data_key = data_key
        self.label_key = label_key

    def __call__(self, **sample):
        if np.random.rand() >= self.p_per_sample:
            return sample
        for axis in self.axes:
            if np.random.rand() < 0.5:
                np_axis = axis + 2
                sample[self.data_key] = np.flip(sample[self.data_key], axis=np_axis).copy()
                sample[self.label_key] = np.flip(sample[self.label_key], axis=np_axis).copy()
        return sample


class Rot90Transform(object):
    def __init__(self, axes=(1, 2), num_rot=(1, 2, 3), p_per_sample=0.6, data_key="image", label_key="mask"):
        self.axes = tuple(a + 2 for a in axes)
        self.num_rot = tuple(num_rot)
        self.p_per_sample = p_per_sample
        self.data_key = data_key
        self.label_key = label_key

    def __call__(self, **sample):
        if np.random.rand() >= self.p_per_sample:
            return sample
        k = int(np.random.choice(self.num_rot))
        sample[self.data_key] = np.rot90(sample[self.data_key], k=k, axes=self.axes).copy()
        sample[self.label_key] = np.rot90(sample[self.label_key], k=k, axes=self.axes).copy()
        return sample


class GaussianNoiseTransform(object):
    def __init__(self, noise_variance=(0, 0.05), p_per_sample=0.6, data_key="image"):
        self.noise_variance = noise_variance
        self.p_per_sample = p_per_sample
        self.data_key = data_key

    def __call__(self, **sample):
        if np.random.rand() < self.p_per_sample:
            var = np.random.uniform(*self.noise_variance)
            sample[self.data_key] = sample[self.data_key] + np.random.normal(0, np.sqrt(var), sample[self.data_key].shape)
        return sample


class ContrastAugmentationTransform(object):
    def __init__(self, contrast_range=(0.75, 1.25), p_per_sample=0.6, data_key="image"):
        self.contrast_range = contrast_range
        self.p_per_sample = p_per_sample
        self.data_key = data_key

    def __call__(self, **sample):
        if np.random.rand() < self.p_per_sample:
            data = sample[self.data_key]
            mean = data.mean()
            factor = np.random.uniform(*self.contrast_range)
            sample[self.data_key] = (data - mean) * factor + mean
        return sample


class BrightnessMultiplicativeTransform(object):
    def __init__(self, multiplier_range=(0.75, 1.25), p_per_sample=0.6, data_key="image"):
        self.multiplier_range = multiplier_range
        self.p_per_sample = p_per_sample
        self.data_key = data_key

    def __call__(self, **sample):
        if np.random.rand() < self.p_per_sample:
            sample[self.data_key] = sample[self.data_key] * np.random.uniform(*self.multiplier_range)
        return sample


class NumpyTypeTransform(object):
    def __call__(self, **sample):
        sample["image"] = sample["image"].astype(np.float32)
        sample["mask"] = sample["mask"].astype(np.int32)
        sample["label"] = sample["label"].astype(np.int32)
        return sample


class FetalVentricleDataset(object):
    def __init__(
        self,
        data_root_path,
        transform=None,
        fold=0,
        total_folds=5,
        split="train",
    ):
        data_path = join(data_root_path, "data")
        if split != "test":
            split_file = join(data_root_path, f"split_{total_folds}folds.pkl")
            fold_dict = load_pickle(split_file)[fold]
            train_list = fold_dict["train"]
            val_list = fold_dict["val"]
        else:
            val_list = subfiles(data_path, suffix=".npz", join=False)

        if split == "train":
            self.mode = "train"
            self._data_list = [join(data_path, p) for p in train_list]
        elif split in ["val", "test"]:
            self.mode = "val"
            self._data_list = [join(data_path, p) for p in val_list]
        else:
            raise ValueError(f"unsupported split: {split}")

        log_info("Dataset length:{}".format(len(self._data_list)))
        self.transform = transform

    def __len__(self):
        return len(self._data_list)

    def __getitem__(self, idx):
        data_path = self._data_list[idx]
        npz_data = np.load(data_path)
        data_name = os.path.basename(data_path).split(".npz")[0]
        image = npz_data["image"]
        raw_mask = npz_data["mask"]
        label = npz_data["label"]

        if self.mode == "train":
            mask = self._to_prediction_mask(raw_mask)
            image = np.expand_dims(image, axis=(0, 1))
            mask = np.expand_dims(mask, axis=(0, 1))
            label = np.expand_dims(label, axis=0)
            sample = {"image": image, "mask": mask, "label": label}
            if self.transform is not None:
                sample = self.transform(**sample)
            return {
                "image": sample["image"].squeeze(0),
                "mask": sample["mask"].squeeze(0),
                "label": sample["label"],
            }

        prediction_mask = self._to_prediction_mask(raw_mask)
        return {
            "image": image.astype(np.float32),
            "mask": prediction_mask,
            "label": np.array(label).astype(np.uint8),
            "name": data_name,
        }

    def _to_prediction_mask(self, mask):
        prediction_mask = np.zeros_like(mask).astype(np.uint8)
        prediction_mask[mask == 1] = 1
        prediction_mask[mask == 3] = 1
        prediction_mask[mask == 2] = 2
        prediction_mask[mask == 4] = 2
        return prediction_mask


def build_v2former_training_transform(target_shape, base_img_shape=(24, 160, 160)):
    return Compose(
        [
            PadTransform(base_img_shape, data_key="image", label_key="mask"),
            RandomCropTransform(tuple(target_shape), data_key="image", label_key="mask"),
            MirrorTransform(axes=(0, 1, 2), p_per_sample=0.6, data_key="image", label_key="mask"),
            Rot90Transform(axes=(1, 2), num_rot=(1, 2, 3), p_per_sample=0.6, data_key="image", label_key="mask"),
            GaussianNoiseTransform(noise_variance=(0, 0.05), p_per_sample=0.6, data_key="image"),
            ContrastAugmentationTransform(contrast_range=(0.75, 1.25), p_per_sample=0.6, data_key="image"),
            BrightnessMultiplicativeTransform(multiplier_range=(0.75, 1.25), p_per_sample=0.6, data_key="image"),
            NumpyTypeTransform(),
        ]
    )
