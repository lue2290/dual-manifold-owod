"""CPU reference implementation for cached features."""

import math
import torch
from torch.nn import functional as F
from . import adapter, metric
from .rules import apply_locked_rule


def factor(domain, z, verdict=None):
    """Score multiplier on the original unknown prior (Eq. 1 / Algorithm 1).

    On Medical (F_d=1), local penalties are disabled: a valid verdict applies
    context energy, while a missing verdict reverts to the raw prior (1.0).
    On Aquatic/Game (G_d=1), context supplements System-1 inside [-0.8, 0.2].
    On Surgical/Aerial, System-1 stays purely local.
    """
    if not math.isfinite(z):
        raise ValueError("non-finite affinity")
    if domain == "Medical":
        if verdict is None:
            return 1.0
        pk, pb = verdict
        if not (0 <= pk <= 1 and 0 <= pb <= 1):
            raise ValueError("invalid probabilities")
        return math.exp(-3 * max(0, min(1, pk + 0.5 * pb) - 0.5))
    local = math.exp(-2 * max(0, z + 0.5))
    if verdict is None or not (domain in ("Game", "Aquatic") and -0.8 <= z <= 0.2):
        return local
    pk, pb = verdict
    if not (0 <= pk <= 1 and 0 <= pb <= 1):
        raise ValueError("invalid probabilities")
    context = math.exp(-3 * max(0, min(1, pk + 0.5 * pb) - 0.5))
    return local * context


def neighbors(x, state):
    labels = state["labels"]
    sim = x @ state["fit"].T
    return torch.stack(
        [
            sim[:, labels == c]
            .topk(min(3, int((labels == c).sum())), dim=1)
            .values.mean(1)
            for c in labels.unique(sorted=True)
        ],
        1,
    ), sim.amax(1)


def standardize(x, s):
    return (x - s["mean"]) / max(s["std"], 1e-6)


class Calibrator:
    def __init__(self, bank, labels):
        """Use training-only support embeddings [N,3,1024] and contiguous int64 labels."""
        if (
            bank.shape != (len(labels), 3, 1024)
            or len(labels) < 6
            or labels.ndim != 1
            or labels.dtype != torch.long
            or labels.min() < 0
            or labels.max() < 1
            or labels.bincount().min() < 2
        ):
            raise ValueError("need >=6 rows and >=2 samples per class, classes 0..K-1")
        bank = F.normalize(bank.float(), dim=-1)
        self.head, self.training = adapter.train(bank, labels)
        self.d = metric.build(bank[:, 0], labels, None)
        self.a = metric.build(self.head(bank[:, 0]), labels, None)
        self.k = int(labels.max()) + 1

    @torch.inference_mode()
    def features(self, x, task=1):
        if task not in (1, 2):
            raise ValueError("unknown task")
        x = F.normalize(x.float(), dim=-1)
        y = self.head(x)
        d, near = neighbors(x, self.d)
        a, _ = neighbors(y, self.a)
        z = standardize(near, self.d["statistics"]["s_knn1"])
        if task == 1:
            maha = metric.maha_score(y, self.a["maha"])
            z = (z + standardize(maha, self.a["statistics"]["s_maha"])) / 2
        return (d + a) / 2, z

    def predict(self, x, predictions, task=1, relabel=True):
        """Apply System-1 to post-selection predictions, preserving order."""
        cls, z = self.features(x, task)
        rule = (
            dict(mode="relabel_and_bg", beta=2.0)
            if relabel
            else dict(mode="bg_and_wrong", beta=4.0)
        )
        return (
            apply_locked_rule(
                predictions,
                cls,
                z,
                torch.exp(-2 * (z + 0.5).relu()),
                self.k,
                rule,
                is_t1=task == 1,
            ),
            z,
        )
