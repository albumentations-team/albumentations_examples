"""Turn cached per-view logits into the numbers reported in the test-time augmentation guide."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

TEN_CROP = ["center", "crop_tl", "crop_tr", "crop_bl", "crop_br"]
TEN_CROP += [f"{name}_hflip" for name in TEN_CROP]
PHOTOMETRIC = ["brightness_up", "brightness_down", "contrast_up", "contrast_down", "gamma_80", "gamma_125"]
POLICIES = {
    "single": ["center"],
    "hflip": ["center", "center_hflip"],
    "five_crop": TEN_CROP[:5],
    "ten_crop": TEN_CROP,
    "multiscale": ["center", "zoom_in", "zoom_out"],
    "multiscale_hflip": ["center", "zoom_in", "zoom_out", "center_hflip", "zoom_in_hflip", "zoom_out_hflip"],
    "rotate10": ["center", "rotate_p10", "rotate_m10"],
    "photometric": ["center", *PHOTOMETRIC],
    "d4": ["center", "center_hflip", "vflip", "rot90", "rot180", "rot270", "transpose", "antitranspose"],
}
GREEDY_STEPS = 10


def aggregate(logits: torch.Tensor, columns: list[int], how: str) -> torch.Tensor:
    """Combine the chosen views into (images, classes) log-probabilities, in chunks that fit in GPU memory."""
    return torch.cat([combine(chunk[:, columns], how) for chunk in logits.split(2000)])


def combine(logits: torch.Tensor, how: str) -> torch.Tensor:
    """Combine (images, views, classes) logits into (images, classes) log-probabilities."""
    if how == "mean_logit":
        return logits.mean(1).log_softmax(-1)
    log_probs = logits.log_softmax(-1)
    if how == "mean_prob":
        return torch.logsumexp(log_probs, 1) - float(np.log(logits.shape[1]))
    if how == "max_prob":
        best = log_probs.amax(1)
        return best - torch.logsumexp(best, -1, keepdim=True)
    winners = logits.argmax(-1)
    votes = torch.zeros_like(logits[:, 0]).scatter_add_(1, winners, torch.ones_like(winners, dtype=logits.dtype))
    tie_break = log_probs.exp().mean(1)
    return (votes + tie_break * 0.5).log_softmax(-1)


def ece(log_probs: torch.Tensor, labels: torch.Tensor, bins: int = 15) -> float:
    confidence, prediction = log_probs.exp().max(-1)
    correct = (prediction == labels).float()
    index = (confidence * bins).long().clamp(max=bins - 1)
    total = 0.0
    for bin_id in range(bins):
        mask = index == bin_id
        if mask.any():
            total += float(mask.float().mean() * (confidence[mask].mean() - correct[mask].mean()).abs())
    return total


def fit_temperature(log_probs: torch.Tensor, labels: torch.Tensor) -> float:
    log_t = torch.zeros(1, device=log_probs.device, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=60)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = F.cross_entropy(log_probs / log_t.exp(), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_t.exp().detach())


def metrics(log_probs: torch.Tensor, labels: torch.Tensor, base_correct: torch.Tensor, fit: torch.Tensor) -> dict:
    top5 = log_probs.topk(5, -1).indices
    correct = log_probs.argmax(-1) == labels
    gain = correct.float() - base_correct.float()
    held_out = ~fit
    temperature = fit_temperature(log_probs[fit], labels[fit])
    scaled = (log_probs[held_out] / temperature).log_softmax(-1)
    return {
        "top1": float(correct.float().mean()),
        "top1_held_out": float(correct[held_out].float().mean()),
        "top5": float((top5 == labels[:, None]).any(-1).float().mean()),
        "nll": float(F.nll_loss(log_probs, labels)),
        "ece": ece(log_probs, labels),
        "temperature": temperature,
        "nll_calibrated": float(F.nll_loss(scaled, labels[held_out])),
        "ece_calibrated": ece(scaled, labels[held_out]),
        "fixed": int((correct & ~base_correct).sum()),
        "broken": int((~correct & base_correct).sum()),
        "gain": float(gain.mean()),
        "gain_ci95": float(1.96 * gain.std() / np.sqrt(len(gain))),
    }


def selective(logits: torch.Tensor, extra: torch.Tensor, labels: torch.Tensor) -> list[dict]:
    """Run the extra views only when the single view's top probability is below a threshold."""
    confidence = logits.softmax(-1).amax(-1)
    rows = []
    for threshold in (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.01):
        use = confidence < threshold
        prediction = torch.where(use, extra.argmax(-1), logits.argmax(-1))
        rows.append(
            {
                "threshold": threshold,
                "share_with_tta": float(use.float().mean()),
                "top1": float((prediction == labels).float().mean()),
            }
        )
    return rows


def greedy(logits: torch.Tensor, names: list[str], labels: torch.Tensor, fit: torch.Tensor) -> list[dict]:
    """Greedy policy search (with repetition) on the fit half, scored on the other half."""
    chosen = [names.index("center")]
    total = logits[:, chosen[0]].clone()
    rows = []
    for step in range(1, GREEDY_STEPS):
        losses = [
            float(F.cross_entropy((total[fit] + logits[fit, view]) / (step + 1), labels[fit]))
            for view in range(len(names))
        ]
        best = int(np.argmin(losses))
        chosen.append(best)
        total += logits[:, best]
        held = total[~fit].argmax(-1)
        rows.append(
            {
                "views": [names[i] for i in chosen],
                "held_out_top1": float((held == labels[~fit]).float().mean()),
            }
        )
    return rows


def learned_weights(logits: torch.Tensor, labels: torch.Tensor, fit: torch.Tensor) -> tuple[torch.Tensor, list[float]]:
    """One non-negative weight per view, fitted on the fit half."""
    raw = torch.zeros(logits.shape[1], device=logits.device, requires_grad=True)
    optimizer = torch.optim.Adam([raw], lr=0.05)
    generator = torch.Generator().manual_seed(137)
    index = torch.where(fit)[0].cpu()
    for _ in range(20):
        for part in index[torch.randperm(len(index), generator=generator)].split(1000):
            batch = part.to(logits.device)
            weights = raw.softmax(0)
            loss = F.cross_entropy(torch.einsum("ivc,v->ic", logits[batch], weights), labels[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    weights = raw.softmax(0).detach()
    return torch.einsum("ivc,v->ic", logits, weights), weights.tolist()


def analyze(path: Path, labels: torch.Tensor, device: str) -> dict:
    meta = json.loads(path.read_text())
    names = meta["views"]
    # Loaded view by view so that the full tensor never has to exist as float32 on the host.
    stored = np.load(path.with_suffix(".npy"), mmap_mode="r")
    logits = torch.empty(stored.shape, dtype=torch.float32, device=device)
    for view in range(len(names)):
        logits[:, view] = torch.from_numpy(np.array(stored[:, view], dtype=np.float32)).to(device)

    # Every second image of each class (images are ordered by file name, labels are mixed) fits, the rest report.
    seen: dict[int, int] = {}
    fit_list = []
    for label in labels.tolist():
        seen[label] = seen.get(label, 0) + 1
        fit_list.append(seen[label] % 2 == 0)
    fit = torch.tensor(fit_list, device=device)

    center = logits[:, names.index("center")]
    base_correct = center.argmax(-1) == labels
    policies = {**POLICIES, "all": names}
    if "res288" in names:
        policies["res288"] = ["res288"]
        policies["res288_hflip"] = ["res288", "res288_hflip"]
    result: dict = {"meta": meta, "views": {}, "policies": {}}
    for i, name in enumerate(names):
        result["views"][name] = metrics(logits[:, i].log_softmax(-1), labels, base_correct, fit)
    for name, views in policies.items():
        columns = [names.index(view) for view in views]
        result["policies"][name] = {"n_views": len(views)} | {
            how: metrics(aggregate(logits, columns, how), labels, base_correct, fit)
            for how in ("mean_logit", "mean_prob", "max_prob", "vote")
        }
    result["selective"] = {
        name: selective(center, aggregate(logits, [names.index(view) for view in POLICIES[name]], "mean_logit"), labels)
        for name in ("hflip", "ten_crop", "multiscale_hflip")
    }
    result["greedy"] = greedy(logits, names, labels, fit)
    weighted, weights = learned_weights(logits, labels, fit)
    result["learned_weights"] = {
        "weights": dict(zip(names, weights, strict=True)),
        "held_out_top1": float((weighted[~fit].argmax(-1) == labels[~fit]).float().mean()),
        "held_out_top1_single": float(base_correct[~fit].float().mean()),
    }
    hflip_pair = logits[:, [names.index("center"), names.index("center_hflip")]].mean(1)
    per_class = {}
    for key, prediction in (
        ("hflip_view", logits[:, names.index("center_hflip")]),
        ("hflip_tta", hflip_pair),
        ("d4_tta", aggregate(logits, [names.index(v) for v in POLICIES["d4"]], "mean_logit")),
    ):
        delta = (prediction.argmax(-1) == labels).float() - base_correct.float()
        per_class[key] = (torch.zeros(1000, device=device).index_add_(0, labels, delta) / 50).tolist()
    result["per_class_delta"] = per_class
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logits", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    all_labels = json.loads(args.labels.read_text())
    for path in sorted(args.logits.glob("*.json")):
        rows = len(np.load(path.with_suffix(".npy"), mmap_mode="r"))
        labels = torch.tensor(all_labels[:rows], device=args.device)
        result = analyze(path, labels, args.device)
        (args.output / path.name).write_text(json.dumps(result, indent=1))
        single, ten = (result["policies"][name]["mean_logit"]["top1"] for name in ("single", "ten_crop"))
        print(f"{path.stem}: single {single:.4f} ten_crop {ten:.4f}", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
