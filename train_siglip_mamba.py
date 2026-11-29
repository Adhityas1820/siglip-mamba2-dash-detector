"""Fine-tune the pretrained Mamba-2 backbone on cached SigLIP 2 frame features."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from torch import nn
from torch.nn import functional as F
from transformers import Mamba2Config, Mamba2Model

from cache_siglip import FEATURE_DIM, feature_path
from data import ROOT, split_clips
from metrics import OSPA_C, ospa

PRETRAINED = "state-spaces/mamba2-370m"
REVISION = "0eb4c69a118dc9b7568ce0b52990dc8f99967983"
RESULTS = ROOT / "results" / "siglip_mamba2"
THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


class DashDetector(nn.Module):
    def __init__(self, initialize):
        super().__init__()
        config = Mamba2Config(
            hidden_size=1024, num_hidden_layers=48, num_heads=32, n_groups=1,
            vocab_size=1, pad_token_id=None, bos_token_id=None, eos_token_id=None,
            use_cache=False, chunk_size=32,
        )
        self.input = nn.Sequential(nn.LayerNorm(FEATURE_DIM), nn.Linear(FEATURE_DIM, config.hidden_size))
        self.backbone = Mamba2Model(config)
        self.backbone.embeddings = nn.Identity()
        self.head = nn.Linear(config.hidden_size, 1)
        if initialize:
            path = hf_hub_download(PRETRAINED, "pytorch_model.bin", revision=REVISION)
            weights = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            self.backbone.load_state_dict({
                key.removeprefix("backbone."): tensor for key, tensor in weights.items()
                if key.startswith("backbone.") and key != "backbone.embedding.weight"
            }, strict=True)
        self.backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    def forward(self, features):
        states = self.backbone(inputs_embeds=self.input(features), use_cache=False)
        return self.head(states.last_hidden_state).squeeze(-1)


def load_clip(clip):
    file = feature_path("train", clip["clip"])
    with np.load(file) as item:
        times = item["times"]
        features = torch.from_numpy(item["features"]).cuda().unsqueeze(0)
    return features, times, clip["ends"]


def predict_events(scores, times):
    left = np.r_[-np.inf, scores[:-1]]
    right = np.r_[scores[1:], -np.inf]
    peaks = np.flatnonzero((scores > left) & (scores >= right))
    selected = []
    for idx in sorted(peaks, key=lambda i: -scores[i]):
        if all(abs(times[idx] - times[other]) >= 0.20 for other in selected):
            selected.append(idx)
    return [(times[idx], scores[idx]) for idx in sorted(selected)]


@torch.inference_mode()
def evaluate(model, clips, thresholds):
    model.eval()
    metrics = {threshold: [0.0, 0, 0, 0, 0.0, 0, 0] for threshold in thresholds}
    empty_baseline = 0
    for clip in clips:
        features, times, ends = load_clip(clip)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(features)
        scores = logits[0].float().sigmoid().cpu().numpy()
        candidates = predict_events(scores, times)
        true_ms = [1000 * end for end in ends]
        empty_baseline += OSPA_C if true_ms else 0
        for threshold, totals in metrics.items():
            pred_ms = [1000 * float(time) for time, score in candidates if score >= threshold]
            distance, details = ospa(true_ms, pred_ms)
            totals[0] += distance
            totals[1] += details["hits"]
            totals[2] += details["misses"]
            totals[3] += details["extras"]
            totals[4] += sum(details["errs"])
            totals[5] += abs(len(pred_ms) - len(true_ms))
            totals[6] += len(pred_ms) == len(true_ms)
    threshold = min(metrics, key=lambda t: metrics[t][0])
    total, hits, misses, extras, error_sum, count_error, exact_count = metrics[threshold]
    return dict(
        ospa_ms=total / len(clips), threshold=threshold, clips=len(clips),
        empty_baseline_ospa_ms=empty_baseline / len(clips),
        hits=hits, misses=misses, extras=extras,
        end_f1_at_ospa_cutoff=2 * hits / max(1, 2 * hits + misses + extras),
        matched_end_mae_ms=error_sum / hits if hits else None,
        count_mae=count_error / len(clips), count_exact=exact_count / len(clips),
    )


def save_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def load_checkpoint(path):
    # The first run stored OSPA as a NumPy scalar in its checkpoint metadata.
    with torch.serialization.safe_globals([np._core.multiarray.scalar, np.dtype, np.dtypes.Float64DType]):
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def train(args):
    torch.manual_seed(args.seed)
    clips = split_clips(args.data_root)
    for split, items in clips.items():
        for clip in items:
            if not feature_path("train", clip["clip"]).is_file():
                raise FileNotFoundError(f"Cache SigLIP features first. Missing {split}/{clip['clip']}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    latest, best = RESULTS / "latest.pt", RESULTS / "best.pt"
    model = DashDetector(initialize=not latest.exists()).cuda()
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Mamba-2 detector has {param_count:,} trainable parameters", flush=True)
    optimizer = torch.optim.AdamW(
        [{"params": model.backbone.parameters(), "lr": args.lr},
         {"params": list(model.input.parameters()) + list(model.head.parameters()), "lr": 5 * args.lr}],
        fused=True,
    )
    start, best_ospa = 0, float("inf")
    if latest.exists():
        state = load_checkpoint(latest)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start, best_ospa = state["epoch"], state["best_ospa"]
        del state
    pos_weight = torch.tensor(40.0, device="cuda")
    for epoch in range(start + 1, args.epochs + 1):
        model.train()
        order = clips["train"].copy()
        random.Random(args.seed + epoch).shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        running_loss = torch.zeros((), device="cuda")
        for index, clip in enumerate(order, 1):
            features, times, ends = load_clip(clip)
            targets = np.zeros(len(times), dtype=np.float32)
            for end in ends:
                targets[np.abs(times - end).argmin()] = 1
            targets = torch.from_numpy(targets).cuda().unsqueeze(0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.binary_cross_entropy_with_logits(model(features), targets, pos_weight=pos_weight)
            group_size = min(args.accum, len(order) - (index - 1) // args.accum * args.accum)
            (loss / group_size).backward()
            running_loss += loss.detach()
            if index % args.accum == 0 or index == len(order):
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if index == 1 or index == args.accum or index % 25 == 0:
                print(
                    f"epoch {epoch} clip {index}/{len(order)} loss {running_loss.item()/index:.4f} "
                    f"peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB "
                    f"elapsed {time.monotonic()-started:.1f}s", flush=True,
                )
        metrics = evaluate(model, clips["val"], THRESHOLDS)
        print(f"epoch {epoch} validation {json.dumps(metrics)}", flush=True)
        if metrics["ospa_ms"] < best_ospa:
            best_ospa = metrics["ospa_ms"]
            save_checkpoint(best, {"model": model.state_dict(), "validation": metrics, "epoch": epoch})
        save_checkpoint(latest, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                 "epoch": epoch, "best_ospa": best_ospa})
    state = load_checkpoint(best)
    model.load_state_dict(state["model"])
    metrics = evaluate(model, clips["val"], (state["validation"]["threshold"],))
    summary = dict(split="validation", checkpoint_epoch=state["epoch"], **metrics)
    path = RESULTS / "validation.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    print(f"final validation {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT, help="Directory containing train/clips/")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=23)
    options = parser.parse_args()
    if options.epochs < 1 or options.accum < 1 or options.lr <= 0:
        parser.error("epochs, accum, and lr must be positive")
    train(options)
