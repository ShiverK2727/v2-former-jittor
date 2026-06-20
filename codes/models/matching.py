import numpy as np
from scipy.optimize import linear_sum_assignment


def sigmoid_np(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def softmax_np(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.maximum(e.sum(axis=axis, keepdims=True), 1e-8)


def compute_dice_cost(inputs, targets):
    inputs = sigmoid_np(inputs).reshape(inputs.shape[0], -1)
    targets = targets.reshape(targets.shape[0], -1)
    numerator = 2 * np.einsum("nc,mc->nm", inputs, targets)
    denominator = inputs.sum(-1)[:, None] + targets.sum(-1)[None, :]
    return 1 - (numerator + 1) / (denominator + 1)


def compute_mask_ce_cost(inputs, targets):
    inputs = inputs.reshape(inputs.shape[0], -1)
    targets = targets.reshape(targets.shape[0], -1)
    pred = sigmoid_np(inputs)
    pos = -np.log(pred + 1e-6)
    neg = -np.log(1.0 - pred + 1e-6)
    return (np.einsum("nc,mc->nm", pos, targets) + np.einsum("nc,mc->nm", neg, 1 - targets)) / inputs.shape[1]


class HungarianInstanceMatcher(object):
    def __init__(self, cost_class=1, cost_mask=1, cost_dice=1):
        self.cost_class = cost_class
        self.cost_mask = cost_mask
        self.cost_dice = cost_dice

    def __call__(self, outputs, targets):
        logits = outputs["pred_logits"].data
        masks = outputs["pred_masks"].data
        bs, num_queries = logits.shape[:2]
        indices = []
        for b in range(bs):
            out_prob = softmax_np(logits[b], axis=-1)
            out_mask = masks[b]
            tgt_ids = targets[b]["labels"]
            tgt_mask = targets[b]["masks"]
            cost_class = -out_prob[:, tgt_ids]
            cost_dice = compute_dice_cost(out_mask, tgt_mask)
            cost_mask = compute_mask_ce_cost(out_mask, tgt_mask)
            cost = self.cost_class * cost_class + self.cost_mask * cost_mask + self.cost_dice * cost_dice
            ids = linear_sum_assignment(cost.reshape(num_queries, -1))
            indices.append((np.asarray(ids[0], dtype=np.int64), np.asarray(ids[1], dtype=np.int64)))
        return indices
