"""Read the clip manifests and assign whole source videos to validation."""

import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VAL_EVERY = 12


def read_clip_map(data_root, split):
    path = data_root / split / "clips" / "clip_map.csv"
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def split_clips(data_root):
    rows = read_clip_map(data_root, "train")
    videos = sorted({row["source_video"] for row in rows})
    validation = set(videos[VAL_EVERY - 1::VAL_EVERY])
    if not validation:
        raise ValueError(f"At least {VAL_EVERY} source videos are required for the fixed validation split.")

    ends = defaultdict(list)
    path = data_root / "train" / "clips" / "dash_intervals.csv"
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            ends[row["video"]].append(float(row["completion_ms"]) / 1000)

    splits = {"train": [], "val": []}
    for row in rows:
        clip = row["clip"]
        event_ends = sorted(ends[clip])
        if len(event_ends) != int(row["n_dashes"]):
            raise ValueError(f"Dash count differs between manifests for {clip}.")
        split = "val" if row["source_video"] in validation else "train"
        splits[split].append({"clip": clip, "ends": event_ends})
    return splits
