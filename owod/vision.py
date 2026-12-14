"""Optional vision helpers for RGB crops and detector outputs."""

import math
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image, ImageEnhance, ImageFilter
from torchvision.ops import batched_nms

DINO_SIZE = 518


@torch.inference_mode()
def encode(model, images):
    """Frozen DINOv2 with registers. Pass RGB PIL images and an initialized model."""
    device = next(model.parameters()).device
    x = tensor_images(
        images, DINO_SIZE, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225], device
    )
    tokens = (
        model.eval()(pixel_values=x.to(model.dtype))
        .last_hidden_state[:, -37 * 37 :]
        .float()
    )
    grid = torch.linspace(-1, 1, 37, device=device)
    weights = torch.exp(
        -(grid[:, None] ** 2 + grid[None, :] ** 2) / (2 * 0.35**2)
    ).flatten()
    return F.normalize((tokens * weights[None, :, None]).sum(1), dim=-1).cpu()


def augment(im, seed):
    rng = np.random.default_rng(seed)
    im = im.resize((DINO_SIZE, DINO_SIZE), Image.Resampling.BICUBIC)
    # Small translations/scales before ring overwrite. No external image/background.
    sx = float(rng.uniform(0.96, 1.04))
    tx = float(rng.uniform(-0.025, 0.025)) * DINO_SIZE
    ty = float(rng.uniform(-0.025, 0.025)) * DINO_SIZE
    im = im.transform(
        im.size,
        Image.Transform.AFFINE,
        (1 / sx, 0, tx, 0, 1 / sx, ty),
        Image.Resampling.BICUBIC,
    )
    im = ImageEnhance.Color(im).enhance(float(rng.uniform(0.9, 1.1)))
    im = ImageEnhance.Brightness(im).enhance(float(rng.uniform(0.9, 1.1)))
    a = np.array(im)
    fraction = float(rng.uniform(0.1, 0.25))
    edge = max(1, round(DINO_SIZE * fraction))
    ring = np.ones(a.shape[:2], dtype=bool)
    ring[edge:-edge, edge:-edge] = False
    kind = int(rng.integers(0, 3))
    if kind == 0:
        small = rng.integers(
            0,
            256,
            (math.ceil(DINO_SIZE / 16), math.ceil(DINO_SIZE / 16), 3),
            dtype=np.uint8,
        )
        noise = np.array(
            Image.fromarray(small).resize(im.size, Image.Resampling.NEAREST)
        )
    elif kind == 1:
        noise = np.clip(rng.normal(127, 60, a.shape), 0, 255).astype(np.uint8)
    else:
        noise = np.array(im.filter(ImageFilter.GaussianBlur(16)))
    a[ring] = noise[ring]
    return Image.fromarray(a)


def tensor_images(images, size, mean, std, DEVICE):
    arrays = [
        torch.from_numpy(
            np.asarray(im.resize((size, size), Image.Resampling.BICUBIC)).copy()
        )
        .permute(2, 0, 1)
        .float()
        / 255
        for im in images
    ]
    x = torch.stack(arrays).to(DEVICE)
    return (x - torch.tensor(mean, device=DEVICE)[None, :, None, None]) / torch.tensor(
        std, device=DEVICE
    )[None, :, None, None]


def fast_preds(prob, batch, nms_th=None, limit=100):
    outputs = []
    for i, p in enumerate(prob):
        boxes = batch[i]
        C = p.shape[-1]
        if nms_th is None:
            sel = p.flatten().topk(limit).indices
        else:
            flat = p.flatten()
            k = min(2500, flat.numel())
            cand = flat.topk(k).indices
            b_idx = cand // C
            valid = (boxes[b_idx, 2] > boxes[b_idx, 0]) & (
                boxes[b_idx, 3] > boxes[b_idx, 1]
            )
            cand = cand[valid]
            keep = batched_nms(boxes[cand // C], flat[cand], cand % C, nms_th)
            sel = cand[keep][:limit]
        outputs.append(
            dict(
                boxes=boxes[sel // C].cpu(),
                labels=(sel % C).cpu(),
                scores=p.flatten()[sel].cpu(),
                raw_ids=(sel // C).cpu(),
            )
        )
    return outputs


def fast_preds_quota(prob, batch, K, q_u=15, nms_th=0.5, limit=100):
    """Decoupled quota: up to (limit - q_u) Known + up to q_u Unknown, strictly <= limit boxes/img."""
    outputs = []
    q_k = limit - q_u
    for i, p in enumerate(prob):
        boxes = batch[i]
        valid_b = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        # Known side (0..K-1)
        pk = p[:, :K].flatten()
        kk = min(2000, pk.numel())
        ck = pk.topk(kk).indices
        bk = ck // K
        ck = ck[valid_b[bk]]
        keep_k = batched_nms(boxes[ck // K], pk[ck], ck % K, nms_th)
        sel_k = ck[keep_k][:q_k]
        # Unknown side (class K)
        pu = p[:, K]
        ku = min(500, pu.numel())
        cu = pu.topk(ku).indices
        cu = cu[valid_b[cu]]
        keep_u = batched_nms(boxes[cu], pu[cu], torch.zeros_like(cu), nms_th)
        sel_u = cu[keep_u][:q_u]

        raw_ids = torch.cat([sel_k // K, sel_u], dim=0)
        labels = torch.cat([sel_k % K, torch.full_like(sel_u, K)], dim=0)
        scores = torch.cat([pk[sel_k], pu[sel_u]], dim=0)
        order = scores.argsort(descending=True)
        outputs.append(
            dict(
                boxes=boxes[raw_ids[order]].cpu(),
                labels=labels[order].cpu(),
                scores=scores[order].cpu(),
                raw_ids=raw_ids[order].cpu(),
            )
        )
    return outputs
