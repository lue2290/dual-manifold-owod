# From cached proposals to calibrated detections

## 1. Build a support bank

Use training boxes only, separately for each domain and task. Supply one clean RGB crop and two independently seeded augmented views per box. The optional vision module accepts a caller-provided DINOv2 with registers model. It pools a 37 by 37 patch grid with a centered Gaussian of width 0.35.

```python
import torch
from owod.vision import augment, encode

def bank_for_batch(model, crops, seed):
    views = [crops] + [
        [augment(im, seed + 2*i + j) for i, im in enumerate(crops)]
        for j in (0, 1)
    ]
    return torch.stack([encode(model, images) for images in views], dim=1)
```

Concatenate batches along dimension 0. Choose disjoint seed ranges. Use at least six training examples and two examples per class. The adapter uses a residual 1024 to 256 projection, margin classification and supervised contrastive training for 40 epochs. The leave-one-out step refits the support statistics with fixed representations.

## 2. Calibrate a fixed pool

Optional proposal helpers take probabilities [B,N,C] and xyxy boxes [B,N,4]. Use fast_preds with nms_th=0.5 for class-wise suppression, or fast_preds_quota with K known classes for up to 85 known and 15 unknown detections. Convert each retained box to a crop and assign its embedding row index as uid.

Minimal runnable CPU example using synthetic data:

```python
import torch
from owod.calibrate import Calibrator, factor

torch.set_num_threads(1)
torch.manual_seed(0)
bank = torch.randn(8, 3, 1024)
cal = Calibrator(bank, torch.arange(8) % 2)
pred = {0: dict(boxes=torch.tensor([[1., 1., 8., 9.]]),
                labels=torch.tensor([2]), scores=torch.tensor([0.8]),
                uids=torch.tensor([0]))}
local, z = cal.predict(torch.randn(1, 1024), pred)
print(local[0]['scores'])
print(0.8 * factor('Medical', float(z[0]), (0.9, 0.05)))
```

Labels are zero-based. The unknown index equals K in Task 1. Use task=2 for the expanded known set without unknown candidates. Set relabel=False to disable MAP correction and use the conservative rule. For Task 1, the unknown affinity averages standardized nearest-neighbor similarity and negative Mahalanobis distance. Its penalty is twice the positive part of z + 0.5. Task 2 uses the DINO neighbor statistic for background attenuation.

## 3. Fuse optional evidence

Multiply the **original** unknown prior by `factor(domain, z, verdict)` (Equation 1 / Algorithm 1). Do not apply it twice. Each verdict is a pair `(p_known, p_background)` in `[0, 1]^2`. Missing verdicts revert to the raw prior (`1.0`) on Medical (`F_d = 1`) and to the local System-1 multiplier elsewhere.

| Domain | Policy when a verdict is available |
|---|---|
| Medical (`F_d = 1`) | Replace the local penalty (`exp(-E_ctx)`) |
| Aquatic, Game (`G_d = 1`) | Supplement System-1 if `z` lies in `[-0.8, 0.2]` |
| Surgical, Aerial (`F_d = G_d = 0`) | Keep the local System-1 score |

Domain masks are locked offline via a deterministic two-stage validation policy (`tau_rho = 0.03`, invariant on `[0.01, 0.06]`); treat new domains as local-only until validated. Context penalty equals `3 * max(0, min(1, p_known + 0.5 * p_background) - 0.5)`. Verifier cards pair the full scene (candidate in red), tight crop, and two nearest known training references.

Under one-sided non-negative penalties (`E >= 0`), Proposition 1 guarantees zero upward background threshold crossings on a fixed pool, and Proposition 2 shows why context replacement avoids the irreversible false-veto recall floor of additive stacking when local crops are ambiguous.
