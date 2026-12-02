import argparse
import shutil
import tempfile
import cv2
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import DataLoader, Dataset
from pytorch_fid.fid_score import calculate_frechet_distance
from pytorch_fid.inception import InceptionV3

from clean_resize import clean_resize, clean_resize_uint8
from fvd import load_i3d_pretrained, get_fvd_logits, trace_sqrt_product, cov

RESOLUTION_FVD = 224
RESOLUTION_FID = 299
# 1 frame out of 2: ~8k frames for 100 x 10 s videos, so the 2048-d fake covariance
# is full rank (stride 8 gave ~2k frames, i.e. a rank-deficient estimate).
FID_FRAME_STRIDE = 2
# Written into the real-stats .npz by precompute_stats.py; compute_fid refuses stats
# computed with another pipeline (stats without a tag are rejected too).
FID_IMPL = "pytorch-fid-pool3_centercrop_bicubicaa299_v3"
FID_BOOTSTRAP = 10
# Same guard for the real FVD stats (center crop, bicubic-antialiased 224, I3D-400).
FVD_IMPL = "i3d400_centercrop_bicubicaa224_v3"


# --------------------------------------------------
# DATASET
# --------------------------------------------------


def preprocess_fid(frame_rgb: np.ndarray, size: int = RESOLUTION_FID) -> np.ndarray:
    """Center-crop to a square, then bicubic-antialiased resize (clean_resize.py), float [0, 255]."""
    return clean_resize(frame_rgb, size)


class ImageDataset(Dataset):
    """PNG frames for FID, returned as float RGB in [0, 1] (the pytorch-fid input convention)."""

    def __init__(self, paths, resolution: int = RESOLUTION_FID):
        self.paths = sorted(paths)
        self.res = resolution
        assert len(self.paths) > 0, "No PNG frame for FID"

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = cv2.imread(str(self.paths[idx]))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = preprocess_fid(img, self.res)
        img = np.ascontiguousarray(img.transpose(2, 0, 1))  # HWC -> CHW
        return torch.from_numpy(img).float() / 255.0


def load_fid_model(device: torch.device) -> nn.Module:
    """Standard FID Inception (TF 2015-12-05 weights), pool3 2048-d features.

    normalize_input maps [0, 1] -> [-1, 1] as the network expects; images are already
    299 x 299 so resize_input is a no-op.
    """
    block = InceptionV3.BLOCK_INDEX_BY_DIM[2048]
    return InceptionV3([block], resize_input=False, normalize_input=True).to(device).eval()


@torch.no_grad()
def fid_features(paths, device: torch.device, batch_size: int = 32) -> np.ndarray:
    """Inception pool3 features [N, 2048] (float64) of the given PNG frames."""
    model = load_fid_model(device)
    loader = DataLoader(
        ImageDataset(paths), batch_size=batch_size, shuffle=False, num_workers=4
    )
    feats = []
    for batch in tqdm(loader, desc="Inception Features (FID)"):
        feats.append(model(batch.to(device))[0].flatten(1).double().cpu().numpy())
    return np.concatenate(feats, axis=0)


def load_fid_stats(real_stats_path: str):
    stats = np.load(real_stats_path)
    impl = str(stats["fid_impl"]) if "fid_impl" in stats.files else "legacy"
    if impl != FID_IMPL:
        raise ValueError(
            f"{real_stats_path} was computed with FID pipeline '{impl}', expected "
            f"'{FID_IMPL}'. Recompute it with eval/metrics/precompute_stats.py."
        )
    return stats["mu"].astype(np.float64), stats["sigma"].astype(np.float64)


# --------------------------------------------------
# PREPROCESSING
# --------------------------------------------------


def preprocess_fvd(frame: np.ndarray, size: int = RESOLUTION_FVD) -> np.ndarray:
    """Center crop + bicubic-antialiased resize to size x size (clean_resize.py), uint8.

    Antialiasing matters: the downscale factor differs between real clips (~3x),
    1.3B (2.3x) and 5B (3.4x) outputs, and a plain bilinear resize aliases them differently.
    """
    return clean_resize_uint8(frame, size)


def load_videos_fvd(
    video_dir: str, num_frames: int, start_frame: int = 0
) -> torch.Tensor:
    """
    Load every .mp4 of a directory for FVD.
    Extracts num_frames starting at start_frame.
    Returns a [N, T, C, H, W] uint8 tensor.
    """
    paths = sorted(Path(video_dir).glob("*.mp4"))
    assert len(paths) > 0, f"No .mp4 in {video_dir}"

    end_frame = start_frame + num_frames
    videos = []
    skipped = 0
    for p in tqdm(paths, desc=f"Loading videos (FVD, frames {start_frame}-{end_frame - 1})"):
        cap = cv2.VideoCapture(str(p))
        frames = []
        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            if frame_idx >= start_frame:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(preprocess_fvd(frame_rgb, RESOLUTION_FVD))
            frame_idx += 1
            if len(frames) >= num_frames:
                break
        cap.release()

        if len(frames) < num_frames:
            print(
                f"  ⚠ Skipped (too short): {p.name} ({len(frames)}/{num_frames} frames from {start_frame})"
            )
            skipped += 1
            continue

        v = np.stack(frames[:num_frames]).transpose(0, 3, 1, 2)  # [T, C, H, W]
        videos.append(torch.from_numpy(v))

    assert len(videos) >= 2, f"Not enough valid videos ({len(videos)})."
    print(f"  {len(videos)} videos loaded ({skipped} skipped).")
    return torch.stack(videos).contiguous().to(torch.uint8)  # [N, T, C, H, W]


def extract_frames_for_fid(
    video_dir: str, output_dir: Path, stride: int = FID_FRAME_STRIDE
):
    """
    Extract the original (not FVD-preprocessed) frames for FID.
    The resize to 299 happens in ImageDataset.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(Path(video_dir).glob("*.mp4"))

    for p in tqdm(paths, desc="Extracting frames (FID)"):
        cap = cv2.VideoCapture(str(p))
        i = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            if i % stride == 0:
                cv2.imwrite(str(output_dir / f"{p.stem}_f{i:04d}.png"), frame)
            i += 1
        cap.release()


# --------------------------------------------------
# FRECHET DISTANCE
# --------------------------------------------------


def frechet_distance_from_stats(
    mu_real: torch.Tensor,
    sigma_real: torch.Tensor,
    feats_fake: torch.Tensor,
) -> float:
    """
    Frechet distance between the precomputed real stats and the fake
    features extracted on the fly.
    """
    mu_real = mu_real.float()
    sigma_real = sigma_real.float()
    feats_fake = feats_fake.float()

    mu_fake = feats_fake.mean(dim=0)
    sigma_fake = cov(feats_fake, rowvar=False).float()

    diff_mean = torch.sum((mu_real - mu_fake) ** 2)
    sqrt_trace = trace_sqrt_product(sigma_real, sigma_fake)
    trace_val = torch.trace(sigma_real + sigma_fake) - 2.0 * sqrt_trace
    return float(diff_mean + trace_val)


# --------------------------------------------------
# FVD
# --------------------------------------------------


def compute_fvd(
    fake_videos: torch.Tensor,
    real_stats_path: str,
    device: torch.device,
    batch_size: int = 8,
) -> float:
    """
    FVD between the fake videos and the precomputed real stats.

    Args:
        fake_videos: [N, T, C, H, W] uint8
        real_stats_path: path to the .npz written by precompute_stats.py
    """
    assert fake_videos.shape[1] >= 10, (
        f"FVD requires >=10 frames, got {fake_videos.shape[1]}"
    )

    stats = np.load(real_stats_path)
    impl = str(stats["fvd_impl"]) if "fvd_impl" in stats.files else "legacy"
    if impl != FVD_IMPL:
        raise ValueError(
            f"{real_stats_path} was computed with FVD pipeline '{impl}', expected "
            f"'{FVD_IMPL}'. Recompute it with eval/metrics/precompute_stats.py."
        )
    mu_real = torch.from_numpy(stats["mu"]).to(device)
    sigma_real = torch.from_numpy(stats["sigma"]).to(device)

    i3d = load_i3d_pretrained(device=device)

    # [N, T, C, H, W] uint8 -> [N, C, T, H, W] float [0, 1]
    fake_input = fake_videos.permute(0, 2, 1, 3, 4).float() / 255.0

    feats_fake = get_fvd_logits(fake_input, i3d=i3d, device=device, bs=batch_size)

    return frechet_distance_from_stats(mu_real, sigma_real, feats_fake)


# --------------------------------------------------
# FID
# --------------------------------------------------


def compute_fid(
    fake_frames_dir: Path,
    real_stats_path: str,
    device: torch.device,
    batch_size: int = 16,
) -> float:
    """
    FID between the fake frames and the precomputed real stats.

    Args:
        fake_frames_dir: directory with the .png frames extracted from the fake videos
        real_stats_path: path to the .npz written by precompute_stats.py
    """
    return compute_fid_bootstrap(
        fake_frames_dir, real_stats_path, device, batch_size, n_boot=0
    )[0]


def compute_fid_bootstrap(
    fake_frames_dir: Path,
    real_stats_path: str,
    device: torch.device,
    batch_size: int = 32,
    n_boot: int = FID_BOOTSTRAP,
    seed: int = 0,
):
    """FID plus its bootstrap std over VIDEOS (frames of one video are resampled together).

    Returns (fid, std); std is None when n_boot == 0. Frame files are named
    '{video_stem}_f{idx}.png' by extract_frames_for_fid.
    """
    mu_real, sigma_real = load_fid_stats(real_stats_path)
    paths = sorted(Path(fake_frames_dir).glob("*.png"))
    feats = fid_features(paths, device, batch_size)

    def fid_of(f):
        return float(
            calculate_frechet_distance(
                f.mean(axis=0), np.cov(f, rowvar=False), mu_real, sigma_real
            )
        )

    fid = fid_of(feats)
    if n_boot <= 0:
        return fid, None
    videos = np.array([p.stem.rsplit("_f", 1)[0] for p in paths])
    uniq = np.unique(videos)
    rows = {v: np.flatnonzero(videos == v) for v in uniq}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        boots.append(fid_of(feats[np.concatenate([rows[v] for v in pick])]))
    return fid, float(np.std(boots))


# --------------------------------------------------
# MAIN
# --------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Compute FID and FVD of generated videos against precomputed real stats."
    )
    parser.add_argument(
        "--fake_dir", required=True, help="Directory with the generated .mp4 files"
    )
    parser.add_argument(
        "--real_fvd_stats", required=True, help="Path to real_stats_fvd.npz"
    )
    parser.add_argument(
        "--real_fid_stats", required=True, help="Path to real_stats_fid.npz"
    )
    parser.add_argument(
        "--num_frames", type=int, default=16, help="Frames per video for FVD (>=10)"
    )
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument(
        "--fid_stride", type=int, default=8, help="1 frame out of N extracted for FID"
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--skip_fvd", action="store_true")
    parser.add_argument("--skip_fid", action="store_true")
    args = parser.parse_args()

    assert args.num_frames >= 10, "FVD requires at least 10 frames."

    device = torch.device(args.device)
    tmp = Path(tempfile.mkdtemp())
    results = {}

    try:
        # --- FVD ---
        if not args.skip_fvd:
            print("\n▶ Computing FVD...")
            fake_videos = load_videos_fvd(args.fake_dir, args.num_frames)
            fake_videos = fake_videos.to(device)
            fvd = compute_fvd(fake_videos, args.real_fvd_stats, device, args.batch_size)
            results["FVD"] = fvd
            print(f"  FVD : {fvd:.3f}")

        # --- FID ---
        if not args.skip_fid:
            print("\n▶ Computing FID...")
            fid_fake_dir = tmp / "fid_fake"
            # Original frames (not FVD-preprocessed)
            extract_frames_for_fid(args.fake_dir, fid_fake_dir, stride=args.fid_stride)
            fid = compute_fid(
                fid_fake_dir, args.real_fid_stats, device, args.batch_size * 2
            )
            results["FID"] = fid
            print(f"  FID : {fid:.3f}")

        print("\n" + "=" * 40)
        for k, v in results.items():
            print(f"  {k} : {v:.3f}")
        print("=" * 40)

    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
