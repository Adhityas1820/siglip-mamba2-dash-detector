"""Cache one frozen SigLIP 2 embedding per sampled gameplay frame."""

import argparse
import json
import subprocess
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from transformers import AutoImageProcessor, SiglipVisionModel

from data import ROOT, read_clip_map

ENCODER = "google/siglip2-base-patch16-224"
REVISION = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"
FPS = 15.0
FEATURE_DIM = 768
CACHE = ROOT / "siglip_features" / "siglip2-base-224-fps15"
PREPROCESSOR = "torchvision-cuda"


def feature_path(split, clip):
    return CACHE / split / (Path(clip).stem + ".npz")


def valid_cache(path):
    if not path.is_file():
        return False
    try:
        with np.load(path) as data:
            features, times = data["features"], data["times"]
            return (
                data["revision"].item() == REVISION
                and data["preprocessor"].item() == PREPROCESSOR
                and features.shape == (len(times), FEATURE_DIM)
                and features.dtype == np.float16
                and len(times) > 0
                and np.isfinite(features).all()
                and np.isfinite(times).all()
                and np.all(np.diff(times) > 0)
            )
    except (ValueError, KeyError, OSError, EOFError):
        return False


def sampled_frames(path, frame_count, expected_fps):
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=avg_frame_rate,width,height", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    numerator, denominator = map(int, stream["avg_frame_rate"].split("/"))
    source_fps = numerator / denominator
    width, height = stream["width"], stream["height"]
    if abs(source_fps - expected_fps) > 0.01:
        raise ValueError(f"Frame rate differs from the clip map for {path}")
    step = source_fps / FPS
    indices = np.rint(np.arange(0, frame_count, step)).astype(np.int64)
    indices = indices[indices < frame_count]
    if len(indices) % 2:
        indices = indices[:-1]
    # Select the existing benchmark's sampling grid before piping raw pixels.
    selection = f"select='eq(n,round(round(n/{step:.16g})*{step:.16g}))'"
    output = subprocess.run(
        ["ffmpeg", "-v", "error", "-threads", "4", "-filter_threads", "2", "-i", str(path),
         "-vf", selection, "-fps_mode", "passthrough", "-frames:v", str(len(indices)),
         "-threads", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
        check=True, stdout=subprocess.PIPE,
    ).stdout
    if len(output) != len(indices) * height * width * 3:
        raise ValueError(f"Unexpected number of sampled frames for {path}")
    frames = np.frombuffer(output, dtype=np.uint8).reshape(len(indices), height, width, 3)
    return frames, indices / source_fps


def decoded_clips(data_root, missing):
    def decode(item):
        split, row = item
        clip = row["clip"]
        frames, times = sampled_frames(
            data_root / split / "clips" / clip, int(row["n_frames"]), float(row["fps"])
        )
        return split, clip, frames, times

    source = iter(missing)
    with ThreadPoolExecutor(max_workers=3) as workers:
        pending = deque(workers.submit(decode, next(source)) for _ in range(min(3, len(missing))))
        while pending:
            ready = pending.popleft().result()
            item = next(source, None)
            if item is not None:
                pending.append(workers.submit(decode, item))
            yield ready


@torch.inference_mode()
def cache_features(data_root, splits, batch_size):
    missing = [
        (split, row) for split in splits for row in read_clip_map(data_root, split)
        if not valid_cache(feature_path(split, row["clip"]))
    ]
    if not missing:
        print(f"Cache complete at {CACHE}", flush=True)
        return
    processor = AutoImageProcessor.from_pretrained(ENCODER, revision=REVISION)
    # This checkpoint uses the original fixed-resolution SigLIP tensor layout.
    model, loading = SiglipVisionModel.from_pretrained(
        ENCODER, revision=REVISION, dtype=torch.bfloat16, output_loading_info=True
    )
    if loading["missing_keys"] or loading["mismatched_keys"]:
        raise RuntimeError(f"Vision checkpoint did not load: {loading}")
    model = model.eval().cuda()
    for index, (split, clip, frames, times) in enumerate(decoded_clips(data_root, missing), 1):
        vectors = []
        for start in range(0, len(frames), batch_size):
            batch = torch.from_numpy(frames[start:start + batch_size].copy())
            batch = batch.permute(0, 3, 1, 2).cuda()
            pixels = processor(
                images=batch, device="cuda", input_data_format="channels_first", return_tensors="pt"
            ).pixel_values.to(torch.bfloat16)
            vectors.append(model(pixel_values=pixels).pooler_output.to("cpu", dtype=torch.float16).numpy())
        path = feature_path(split, clip)
        path.parent.mkdir(parents=True, exist_ok=True)
        features = np.concatenate(vectors)
        if not np.isfinite(features).all():
            raise ValueError(f"Nonfinite SigLIP features for {clip}")
        temporary = path.with_suffix(".npz.tmp")
        with temporary.open("wb") as output:
            np.savez(
                output, features=features, times=times, revision=REVISION, preprocessor=PREPROCESSOR
            )
        temporary.replace(path)
        if index == 1 or index % 25 == 0 or index == len(missing):
            print(f"{index}/{len(missing)} clips cached, latest {split}/{clip}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT, help="Directory containing train/ and any eval/ data")
    parser.add_argument("--split", nargs="+", choices=("train", "eval"), default=("train",))
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    cache_features(args.data_root, args.split, args.batch_size)
