"""Fit-only known-manifold scoring, exact identity LOO and one-sided attenuation."""

import torch
from torch.nn import functional as F

SIGNALS = ["s_knn1", "s_knn5", "s_proto", "s_maha"]
GRID = [
    dict(tau=t, alpha=a, default=t == -0.5 and a == 2.0)
    for t in [-1.0, -0.5, 0.0, 0.5]
    for a in [1.0, 2.0, 4.0]
]


def class_means(x, labels, classes):
    return torch.stack([x[labels == k].mean(0) for k in range(classes)])


def maha_model(x, labels, classes):
    # Model is fit entirely on the caller's support subset, including PCA and covariance.
    center = x.mean(0)
    if x.shape[-1] <= 256:
        pca = torch.eye(x.shape[-1], device=x.device)
    else:
        u, s, vh = torch.linalg.svd(x - center, full_matrices=False)
        pca = vh[: min(128, x.shape[-1], len(x) - classes - 1)].T
    y = (x - center) @ pca
    means = class_means(y, labels, classes)
    residual = y - means[labels]
    cov = residual.T @ residual / (len(x) - classes)
    scale = cov.trace() / cov.shape[0]
    reg = 0.9 * cov + 0.1 * scale * torch.eye(cov.shape[0], device=x.device)
    inverse = torch.linalg.inv(reg + torch.eye(cov.shape[0], device=x.device) * 1e-8)
    return center, pca, means, inverse


def maha_score(x, model):
    center, pca, means, inverse = model
    y = (x - center) @ pca
    diff = y[:, None] - means[None]
    return -torch.einsum("ncd,de,nce->nc", diff, inverse, diff).amin(-1)


def build(fit, labels, images):
    fit = F.normalize(fit.float(), dim=-1)
    classes = int(labels.max()) + 1
    n = len(fit)
    protos = F.normalize(class_means(fit, labels, classes), dim=-1)
    sim = fit @ fit.T
    sim.fill_diagonal_(-torch.inf)
    near = sim.topk(5, -1).values
    own_sums = torch.stack([fit[labels == k].sum(0) for k in range(classes)])
    counts = torch.bincount(labels, minlength=classes)
    psim = fit @ protos.T
    own = F.normalize((own_sums[labels] - fit) / (counts[labels, None] - 1), dim=-1)
    psim[torch.arange(n), labels] = (fit * own).sum(-1)
    # The representation (learned head and fit-only PCA) stays fixed. Refit the
    # downstream class means and covariance exactly for each held-out support.
    model = maha_model(fit, labels, classes)
    center, pca, means, inverse = model
    y = (fit - center) @ pca
    residual = y - means[labels]
    scatter = residual.T @ residual
    dim = y.shape[-1]
    eye = torch.eye(dim, device=fit.device)
    loo_maha = []
    for start in range(0, n, 32):
        ids = torch.arange(start, min(start + 32, n), device=fit.device)
        r = residual[ids]
        adjustment = counts[labels[ids]].float() / (counts[labels[ids]] - 1)
        cov = (
            scatter[None] - adjustment[:, None, None] * r[:, :, None] * r[:, None, :]
        ) / (n - classes - 1)
        scale = cov.diagonal(dim1=-2, dim2=-1).sum(-1) / dim
        reg = 0.9 * cov + 0.1 * scale[:, None, None] * eye + 1e-8 * eye
        loo_means = means[None].expand(len(ids), -1, -1).clone()
        loo_means[torch.arange(len(ids)), labels[ids]] -= r / (
            counts[labels[ids], None] - 1
        )
        diff = y[ids, None] - loo_means
        solved = torch.linalg.solve(reg, diff.transpose(1, 2)).transpose(1, 2)
        loo_maha.append(-(diff * solved).sum(-1).amin(-1))
    values = torch.stack(
        [near[:, 0], near.mean(-1), psim.amax(-1), torch.cat(loo_maha)], -1
    )
    assert torch.isfinite(values).all()
    statistics = {
        name: dict(
            mean=float(values[:, j].mean()),
            std=float(values[:, j].std(unbiased=False)),
            **{
                f"p{q}": float(torch.quantile(values[:, j], q / 100))
                for q in [10, 25, 50, 75, 90]
            },
        )
        for j, name in enumerate(SIGNALS)
    }
    return dict(fit=fit, labels=labels, maha=model, statistics=statistics, loo=values)
