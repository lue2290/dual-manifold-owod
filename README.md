# Conservative Dual-Manifold Energy Calibration for Open-World Object Detection

**Anonymous Authors**  
*Under Double-Blind Review (ICML 2027)*

Reference implementation for **Conservative Dual-Manifold Energy Calibration with Selective Context Verification for Open-World Object Detection**.

<p align="center">
  <img src="assets/architecture.png" alt="Conservative Dual-Manifold Calibration Architecture" width="100%">
</p>

[Method & Tensor Interface](METHOD.md) · [Five-Domain Metrics](results/metrics.csv) · [MIT License](LICENSE)

---

## Highlights

- **Conservative One-Sided Calibration (Propositions 1 & 2):** Built on a prior-anchored, energy-based likelihood calibration formulation ($\mathcal{E} \ge 0$) that guarantees **zero upward background threshold crossings** on a fixed pool and formalizes why **context replacement** avoids the irreversible false-veto recall floor of additive stacking.
- **Self-Contained Dual-Manifold System-1 (MLLM-Free):** Pairs multi-sample DINOv2-reg geometry with a lightweight **0.92M** annular-perturbed BG-Adapter under exact support-bank LOO normalization.
  - Lifts OWL-ViT L/14 overall U/K AP50 by **+6.29 / +11.80** (`23.94` U, already surpassing published CODE `21.70`) with zero multimodal queries.
  - Transfers directly to open-source **FOMO** (**+6.93 U / +33.11 CK** on L/14) without MAP relabeling or MLLM calls.
  - Retains **99.6%** of L/14 U-AP50 (`23.84` vs. `23.94`) with a compact **86M `DINOv2-B/14@224`** encoder (**20.4×** faster encoder CUDA at `98.0 ms/img`, $\approx 3.5\times$ GPU pipeline).
- **Selective Context Verification (System-2):** A deterministic two-stage policy (Algorithm 1, $\tau_\rho = 0.03$) escalates **< 1%** of candidate slots (`3,930` L/14 NMS calls across 7,112 test images).
  - Reaches **29.55** overall U-AP50 on OWL-ViT L/14 (**+11.89** over Base-POT, **+7.85** over CODE) and **33.53** on L/14 Medical (**2.45×** CODE, **+15.82** over additive stacking).
  - Transfers locally to single-GPU 8B open-weight **`Qwen3-VL-8B-Thinking`** via blind `Class_1..Class_6` labels (**19.11** Medical U, **1.39×** CODE, vs. `13.18` stacking).

---

## Main Results (Five-Domain RWD, AP50 %)

Unweighted mean across **Aquatic**, **Aerial**, **Game**, **Medical**, and **Surgical** (7,112 test images). System-1 and Dual share known-class predictions; Task 2 (PK/CK) uses the shared known-class calibration.

| OWL-ViT | Pool | Base-POT U | System-1 U | Dual U | K | PK | CK |
|---|---|---:|---:|---:|---:|---:|---:|
| L/14 | NMS (Primary) | 17.66 | 23.94 | **29.55** | **54.76** | **56.98** | **53.35** |
| L/14 | Q15 | 17.66 | 24.33 | 28.75 | 54.76 | 56.98 | 53.35 |
| B/16 | NMS (Primary) | 12.26 | 13.76 | 14.06 | 35.82 | **37.69** | **38.64** |
| B/16 | Q15 | 12.26 | 14.06 | **14.38** | **35.86** | **37.69** | **38.64** |

---

## Quick Start (Offline Replay & Unit Tests)

Requires Python 3.10+ and PyTorch (CPU is sufficient for core calibration and offline verification).

```bash
git clone <anonymous-repo-url>
cd dual-manifold-owod
python -m pip install -r requirements.txt
python replay.py
python -m unittest -v
```

- `replay.py` verifies the five-domain AP50 means from [results/metrics.csv](results/metrics.csv) and replays the conservative context multipliers across all `9,507` archived verifier records (`4,288` L/14 + `5,219` B/16 union cards) with no API key or dataset download required.
- `test_calibration.py` validates System-1 adapter fitting, exact LOO standardization, conservative score bounds, and two-stage routing on synthetic embeddings.
- For image cropping, annular augmentation, and DINOv2-reg feature extraction (`owod/vision.py`), install `python -m pip install -r requirements-vision.txt` and obtain [OWL-ViT](https://huggingface.co/google/owlvit-large-patch14) / [DINOv2](https://github.com/facebookresearch/dinov2) weights separately.

---

## Repository Structure

```text
dual-manifold-owod/
├── owod/
│   ├── adapter.py       # 0.92M residual BG-Adapter (angular-margin CE + SupCon)
│   ├── metric.py        # Multi-sample k-NN / shrinkage Mahalanobis & exact LOO stats
│   ├── calibrate.py     # System-1 Calibrator & System-2 two-stage fusion factor()
│   ├── rules.py         # Vectorized conservative & optional MAP calibration rules
│   └── vision.py        # Gaussian center-pooling & annular outer-ring augmentation
├── results/
│   ├── metrics.csv      # Per-domain AP50 results (L/14 & B/16, NMS & Q15)
│   └── verdicts.csv     # Archived numerical verifier records for offline replay
├── assets/
│   └── architecture.png # Framework overview
├── replay.py            # Offline five-domain metric & multiplier verification
├── test_calibration.py  # Unit tests for routing, fitting, and score bounds
└── METHOD.md            # End-to-end tensor interface and usage guide
```

---

## License

This project is released under the [MIT License](LICENSE). Third-party pretrained weights and benchmark datasets remain subject to their respective licenses.
