import torch


def apply_locked_rule(base_preds, cls_sim, z_vec, f_u, K, rule, is_t1=True):
    mode = rule["mode"]
    beta = rule.get("beta", 4.0)
    tau_bg = rule.get("tau_bg", -1.5)
    gamma_bg = rule.get("gamma_bg", 0.5)
    rth = rule.get("relabel_th", -0.08)
    rmult = rule.get("relabel_mult", 0.9)

    cls_f = cls_sim.float()
    z_f = z_vec.float()
    f_u_f = f_u.float() if f_u is not None else None

    out = {}
    for img_id, pr in base_preds.items():
        scores = pr["scores"].clone()
        labels = pr["labels"].clone()
        uids = pr["uids"]
        assert len(scores) <= 100, (img_id, len(scores))
        # Vectorized per image for speed on 5,000 Aerial images!
        if is_t1:
            u_mask = labels == K
            if u_mask.any() and f_u_f is not None:
                scores[u_mask] = scores[u_mask] * f_u_f[uids[u_mask]]
        if mode != "u_only":
            k_mask = labels < K
            if k_mask.any():
                k_idx = torch.where(k_mask)[0]
                k_labs = labels[k_idx]
                k_uids = uids[k_idx]
                sc_mat = cls_f[k_uids]  # (m, K)
                s_own = sc_mat.gather(1, k_labs[:, None]).squeeze(1)
                sc_other = sc_mat.clone()
                sc_other.scatter_(1, k_labs[:, None], -1e9)
                s_comp, best_other = sc_other.max(dim=1)
                margin = s_own - s_comp
                zd = z_f[k_uids]

                if mode == "bg_and_wrong":
                    mult = torch.ones_like(margin)
                    neg = margin < 0.0
                    mult[neg] = mult[neg] * torch.exp(beta * margin[neg])
                    bg = zd < tau_bg
                    mult[bg] = mult[bg] * torch.exp(gamma_bg * (zd[bg] - tau_bg))
                    scores[k_idx] = scores[k_idx] * mult
                elif mode == "relabel_and_bg":
                    mult = torch.ones_like(margin)
                    rel = margin < rth
                    mid = (~rel) & (margin < 0.0)
                    new_labs = k_labs.clone()
                    new_labs[rel] = best_other[rel]
                    mult[rel] = rmult
                    mult[mid] = torch.exp(beta * margin[mid])
                    bg = zd < tau_bg
                    mult[bg] = mult[bg] * torch.exp(gamma_bg * (zd[bg] - tau_bg))
                    labels[k_idx] = new_labs
                    scores[k_idx] = scores[k_idx] * mult
        out[img_id] = dict(boxes=pr["boxes"], labels=labels, scores=scores)
    return out
