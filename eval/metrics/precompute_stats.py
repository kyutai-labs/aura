import argparse
import shutil
import tempfile
import cv2
import numpy as np
import torch
from pathlib import Path
from tqdm import tqdm

from fvd import load_i3d_pretrained, get_fvd_logits
from compute_metrics import FID_IMPL, FVD_IMPL, fid_features, preprocess_fvd

RESOLUTION_FVD = 224


def load_video_frames_fvd(path: Path, num_frames: int):
    """
    Load num_frames FVD-preprocessed (224x224) frames of a video.
    Returns an np.ndarray [T, H, W, C], or None if the video is too short.
    """
    cap = cv2.VideoCapture(str(path))
    frames = []
    while cap.isOpened() and len(frames) < num_frames:
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(preprocess_fvd(frame_rgb, RESOLUTION_FVD))
    cap.release()

    if len(frames) < num_frames:
        return None
    return np.stack(frames[:num_frames])  # [T, H, W, C]


def extract_fid_frames(path: Path, output_dir: Path, stride: int = 8):
    """
    Save the original (not preprocessed) frames for FID.
    Frames are saved as-is (BGR from cv2); the resize happens in ImageDataset.
    """
    cap = cv2.VideoCapture(str(path))
    i = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        if i % stride == 0:
            out_path = output_dir / f"{path.stem}_f{i:04d}.png"
            cv2.imwrite(str(out_path), frame)  # original frame, not resized
        i += 1
    cap.release()


def main():
    parser = argparse.ArgumentParser(
        description="Precompute the FVD and FID statistics of a real dataset."
    )
    parser.add_argument(
        "--data_dir", required=True, help="Directory with the real .mp4 files"
    )
    parser.add_argument(
        "--output_name", default="real_stats", help="Prefix of the generated .npz files"
    )
    parser.add_argument(
        "--num_frames",
        type=int,
        default=16,
        help="Frames per video for FVD (>=10)",
    )
    parser.add_argument(
        "--batch_size", type=int, default=16, help="Batch size for InceptionV3"
    )
    parser.add_argument(
        "--max_videos", type=int, default=5000, help="Maximum number of videos to use"
    )
    parser.add_argument(
        "--fid_stride", type=int, default=8, help="1 frame out of N saved for FID"
    )
    parser.add_argument(
        "--force_include_dir",
        default=None,
        help="Directory of videos to include first (e.g. the test-set source videos), matched by file name",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed for the shuffle")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--skip_fvd", action="store_true", help="Only recompute the FID stats"
    )
    parser.add_argument(
        "--skip_fid", action="store_true", help="Only recompute the FVD stats"
    )
    args = parser.parse_args()

    assert args.num_frames >= 10, "FVD requires at least 10 frames per video."

    device = torch.device(args.device)
    all_paths = sorted(Path(args.data_dir).glob("*.mp4"))
    assert len(all_paths) > 0, f"No .mp4 found in {args.data_dir}"
    print(f"Found {len(all_paths)} videos in total.")

    # Force-include the test-set source videos
    forced = []
    if args.force_include_dir:
        force_names = {p.name for p in Path(args.force_include_dir).glob("*.mp4")}
        forced = [p for p in all_paths if p.name in force_names]
        remaining = [p for p in all_paths if p.name not in force_names]
        print(f"Force-included {len(forced)} videos from {args.force_include_dir}")
    else:
        remaining = list(all_paths)

    # Shuffle the rest and fill up to max_videos
    rng = np.random.RandomState(args.seed)
    rng.shuffle(remaining)
    n_extra = max(0, args.max_videos - len(forced))
    paths = forced + remaining[:n_extra]
    print(f"Using {len(paths)} videos ({len(forced)} forced + {len(paths) - len(forced)} random, seed={args.seed}).")

    tmp_fid_dir = Path(tempfile.mkdtemp())

    # --------------------------------------------------
    # 1. FVD: I3D features
    # --------------------------------------------------
    print(f"\n▶ Extracting FVD (I3D) features from {len(paths)} videos...")
    i3d = None if args.skip_fvd else load_i3d_pretrained(device)
    all_feats_fvd = []
    n_used = 0
    used_names = []
    skipped = 0

    for p in tqdm(paths, desc="I3D Features"):
        # Frames for FVD (224x224)
        frames_fvd = load_video_frames_fvd(p, args.num_frames)
        if frames_fvd is None:
            skipped += 1
            continue

        # Original frames for FID (not preprocessed)
        if not args.skip_fid:
            extract_fid_frames(p, tmp_fid_dir, stride=args.fid_stride)
        n_used += 1
        used_names.append(p.stem)
        if args.skip_fvd:
            continue

        # [T, H, W, C] -> [1, C, T, H, W] float [0, 1]
        video_tensor = (
            torch.from_numpy(frames_fvd)
            .permute(3, 0, 1, 2)  # [C, T, H, W]
            .unsqueeze(0)  # [1, C, T, H, W]
            .float()
            / 255.0
        ).to(device)

        feat = get_fvd_logits(video_tensor, i3d=i3d, device=device, bs=1)
        all_feats_fvd.append(feat.cpu().numpy())

    print(f"  Videos used: {n_used} / {len(paths)} ({skipped} skipped)")
    fvd_stats_path = None
    if not args.skip_fvd:
        assert len(all_feats_fvd) >= 2, (
            "Not enough valid videos to compute the FVD stats."
        )
        all_feats_fvd = np.concatenate(all_feats_fvd, axis=0)  # [N, 400]
        print(f"  FVD features shape: {all_feats_fvd.shape}")

        fvd_stats_path = f"{args.output_name}_fvd.npz"
        np.savez(
            fvd_stats_path,
            mu=np.mean(all_feats_fvd, axis=0),
            sigma=np.cov(all_feats_fvd, rowvar=False),
            fvd_impl=FVD_IMPL,
            n_videos=len(all_feats_fvd),
            video_names=np.array(used_names),
        )
        print(f"  ✅ FVD stats saved to {fvd_stats_path}")

    fid_stats_path = None
    if not args.skip_fid:
        # --------------------------------------------------
        # 2. FID: InceptionV3 features
        # --------------------------------------------------
        print("\n▶ Extracting FID (InceptionV3) features...")

        img_paths = list(tmp_fid_dir.glob("*.png"))
        assert len(img_paths) > 0, "No frame extracted for FID."
        print(f"  {len(img_paths)} frames extracted for FID.")

        # Same pipeline as compute_metrics.compute_fid (center crop, bicubic-antialiased resize, FID Inception).
        all_feats_fid = [fid_features(img_paths, device, args.batch_size)]
        all_feats_fid = np.concatenate(all_feats_fid, axis=0)  # [N, 2048]
        print(f"  FID features shape: {all_feats_fid.shape}")

        fid_stats_path = f"{args.output_name}_fid.npz"
        np.savez(
            fid_stats_path,
            mu=np.mean(all_feats_fid, axis=0),
            sigma=np.cov(all_feats_fid, rowvar=False),
            fid_impl=FID_IMPL,
            n_frames=len(all_feats_fid),
            video_names=np.array(used_names),
        )
        print(f"  ✅ FID stats saved to {fid_stats_path}")

    shutil.rmtree(tmp_fid_dir)

    print("\n✅ Done!")
    if fvd_stats_path:
        print(f"   FVD stats : {fvd_stats_path}  (N={all_feats_fvd.shape[0]})")
    if fid_stats_path:
        print(f"   FID stats : {fid_stats_path}  (N={all_feats_fid.shape[0]} frames)")


if __name__ == "__main__":
    main()
