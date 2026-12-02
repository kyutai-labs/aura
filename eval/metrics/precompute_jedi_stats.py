"""
Precompute V-JEPA features on real videos for JEDi metric evaluation.

Saves features as a .npz file (features + jedi_impl tag) that can be loaded by
eval/evaluate.py --real_jedi_stats.

Usage:
  uv sync --extra eval --python 3.12
  uv run --extra eval eval/metrics/precompute_jedi_stats.py \
    --data_dir /path/to/real_videos \
    --output_path hallo3_v3_jedi.npz \
    --max_videos 1000
"""

import argparse
import os

import cv2
import numpy as np
import torch
from pathlib import Path
from tqdm import tqdm

from clean_resize import clean_resize_uint8

DEFAULT_VJEPA_DIR = os.path.expanduser("~/.cache/aura/vjepa")


RESOLUTION_VJEPA = 224
FRAMES_PER_CLIP_VJEPA = 16
# Stored in the real-features .npz and checked by load_real_jedi_features, so features from
# another preprocessing (e.g. INTER_LINEAR resizes) are never mixed with new ones.
JEDI_IMPL = "vjepa_centercrop_bicubicaa224_v3"


def load_real_jedi_features(path) -> np.ndarray:
    """Real V-JEPA features from a precompute_jedi_stats .npz; refuses another pipeline."""
    data = np.load(path, allow_pickle=True)
    files = getattr(data, "files", [])
    impl = str(data["jedi_impl"]) if "jedi_impl" in files else "legacy"
    if impl != JEDI_IMPL:
        raise ValueError(
            f"{path} was computed with JEDi pipeline '{impl}', expected '{JEDI_IMPL}'. "
            "Recompute it with eval/metrics/precompute_jedi_stats.py."
        )
    return data["features"]


def preprocess_vjepa(frame: np.ndarray, size: int = RESOLUTION_VJEPA) -> np.ndarray:
    """Center crop + bicubic-antialiased resize to size x size (clean_resize.py), uint8."""
    return clean_resize_uint8(frame, size)


def load_video_as_tensor(
    path: Path, size: int = RESOLUTION_VJEPA, num_frames: int = FRAMES_PER_CLIP_VJEPA
) -> torch.Tensor | None:
    """
    Load a .mp4 video as a float32 tensor in [0, 1] with shape (T, 3, H, W).
    Applies center crop to size x size and takes num_frames frames.
    Returns None if the video has fewer than num_frames frames.
    """
    cap = cv2.VideoCapture(str(path))
    frames = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(preprocess_vjepa(frame, size))
        if len(frames) >= num_frames:
            break
    cap.release()

    if len(frames) < num_frames:
        return None

    # (T, H, W, C) -> (T, C, H, W), float32 [0, 1]
    video = np.stack(frames[:num_frames]).transpose(0, 3, 1, 2).astype(np.float32) / 255.0
    return torch.from_numpy(video)


def main():
    parser = argparse.ArgumentParser(
        description="Precompute V-JEPA features on real videos for JEDi evaluation."
    )
    parser.add_argument(
        "--data_dir", required=True, help="Directory containing real .mp4 videos"
    )
    parser.add_argument(
        "--output_path",
        default="real_jedi_features.npz",
        help="Output path for the .npz features file (features + jedi_impl tag)",
    )
    parser.add_argument(
        "--max_videos",
        type=int,
        default=5000,
        help="Max number of videos to process",
    )
    parser.add_argument(
        "--force_include_dir",
        default=None,
        help="Directory of videos to force-include (e.g. test set sources) — matched by filename",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed for shuffle")
    parser.add_argument(
        "--model_dir",
        default=DEFAULT_VJEPA_DIR,
        help="Path to V-JEPA model weights (auto-downloaded)",
    )
    args = parser.parse_args()

    # Under srun, vjepa's init_distributed() reads the SLURM vars and initializes a
    # process group, then videojedi's setup() initializes another one ("initialize the
    # default process group twice"). Same stripping as evaluate._jedi_worker.
    for var in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "MASTER_ADDR",
                "MASTER_PORT", "SLURM_NTASKS", "SLURM_PROCID", "SLURM_JOB_ID",
                "SLURM_LOCALID", "SLURM_NODEID"):
        os.environ.pop(var, None)
    from videojedi import VJEPA

    all_paths = sorted(Path(args.data_dir).glob("*.mp4"))
    assert len(all_paths) > 0, f"No .mp4 found in {args.data_dir}"
    print(f"Found {len(all_paths)} videos total.")

    forced = []
    if args.force_include_dir:
        force_names = {p.name for p in Path(args.force_include_dir).glob("*.mp4")}
        forced = [p for p in all_paths if p.name in force_names]
        remaining = [p for p in all_paths if p.name not in force_names]
        print(f"Force-included {len(forced)} videos from {args.force_include_dir}")
    else:
        remaining = list(all_paths)

    rng = np.random.RandomState(args.seed)
    rng.shuffle(remaining)
    n_extra = max(0, args.max_videos - len(forced))
    paths = forced + remaining[:n_extra]
    print(f"Using {len(paths)} videos ({len(forced)} forced + {len(paths) - len(forced)} random, seed={args.seed}).")

    os.makedirs(args.model_dir, exist_ok=True)
    vjepa = VJEPA(model_dir=args.model_dir, finetuned=True)

    all_features = []
    used_names = []
    skipped = 0

    for p in tqdm(paths, desc="Extracting V-JEPA features"):
        video_tensor = load_video_as_tensor(p)
        if video_tensor is None:
            print(f"  Skipped (empty): {p.name}")
            skipped += 1
            continue

        feats = vjepa.get_feats(video_tensor.unsqueeze(0).cuda())  # (T,C,H,W) -> (1,T,C,H,W)
        all_features.append(feats)
        used_names.append(p.stem)

    assert len(all_features) > 0, "No valid videos processed."

    all_features = np.concatenate(all_features, axis=0)
    print(f"  Videos used: {len(all_features)} features from {len(paths) - skipped} videos ({skipped} skipped)")
    print(f"  Features shape: {all_features.shape}")

    np.savez(
        args.output_path,
        features=all_features,
        jedi_impl=JEDI_IMPL,
        video_names=np.array(used_names),
    )
    print(f"  Saved to {args.output_path}")


if __name__ == "__main__":
    main()
