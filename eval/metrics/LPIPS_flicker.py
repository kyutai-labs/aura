"""Temporal LPIPS + warping-error flicker metrics for generated videos.

Public API:
    run_flicker(args, log=None) -> dict

Internals exposed for ad-hoc / smoke-test usage:
    load_raft, load_lpips, compute_flicker_for_video, _load_video_frames
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np


# ──────────────────────────────────────────────────────────────────────
# Models
# ──────────────────────────────────────────────────────────────────────


def load_raft(device):
    """Torchvision RAFT-large with default (Sintel-trained) weights."""
    import torch  # noqa: F401
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

    weights = Raft_Large_Weights.DEFAULT
    model = raft_large(weights=weights, progress=False).to(device).eval()
    # Stash the official transform so callers can reuse it
    model._tv_transforms = weights.transforms()
    return model


def load_lpips(device):
    import lpips

    return lpips.LPIPS(net="alex", verbose=False).to(device).eval()


# ──────────────────────────────────────────────────────────────────────
# Frame loading + warp
# ──────────────────────────────────────────────────────────────────────


def _load_video_frames(vpath, max_frames=None, max_seconds=None):
    """Read all frames of a video as float32 [T,3,H,W] in [0, 1].

    If max_seconds is set, it is converted to a frame budget via the file's
    reported fps and combined with max_frames (the stricter cap wins).
    """
    import cv2
    import torch

    cap = cv2.VideoCapture(str(vpath))
    if max_seconds is not None:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        if fps > 0:
            sec_cap = int(round(fps * max_seconds))
            max_frames = sec_cap if max_frames is None else min(max_frames, sec_cap)
    frames = []
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
        if max_frames is not None and len(frames) >= max_frames:
            break
    cap.release()
    if not frames:
        return None
    arr = np.stack(frames).astype(np.float32) / 255.0  # [T,H,W,3]
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()  # [T,3,H,W]


def _pad_to_multiple(x, m=8):
    """Right/bottom pad [B,3,H,W] so H,W are multiples of m. Returns (x_pad, (h, w))."""
    import torch.nn.functional as F

    h, w = x.shape[-2], x.shape[-1]
    ph = (m - h % m) % m
    pw = (m - w % m) % m
    if ph == 0 and pw == 0:
        return x, (h, w)
    return F.pad(x, (0, pw, 0, ph), mode="replicate"), (h, w)


def _warp(img, flow):
    """Warp img by `flow` using grid_sample (bilinear, border-replicated).

    img:  [B,3,H,W] in [0,1]
    flow: [B,2,H,W] (pixel units, x then y)
    """
    import torch
    import torch.nn.functional as F

    B, _, H, W = img.shape
    grid_y, grid_x = torch.meshgrid(
        torch.arange(H, device=img.device, dtype=img.dtype),
        torch.arange(W, device=img.device, dtype=img.dtype),
        indexing="ij",
    )
    base = torch.stack((grid_x, grid_y), dim=0).unsqueeze(0)  # [1,2,H,W]
    grid = base + flow
    grid_x_n = 2 * grid[:, 0] / max(W - 1, 1) - 1
    grid_y_n = 2 * grid[:, 1] / max(H - 1, 1) - 1
    grid = torch.stack((grid_x_n, grid_y_n), dim=-1)  # [B,H,W,2]
    return F.grid_sample(
        img, grid, mode="bilinear", padding_mode="border", align_corners=True
    )


# ──────────────────────────────────────────────────────────────────────
# Per-video flicker computation
# ──────────────────────────────────────────────────────────────────────


def compute_flicker_for_video(
    frames,
    raft,
    lpips_fn,
    device,
    pair_batch_size: int = 4,
):
    """Compute mean temporal-LPIPS and mean warping L1 over consecutive frame pairs.

    frames: [T,3,H,W] in [0,1] on `device`.
    Returns {"lpips": float, "warp": float, "n_pairs": int}.
    """
    import torch

    T = frames.shape[0]
    assert T >= 2, "need at least 2 frames"

    I1_all = frames[:-1]  # [T-1,3,H,W]
    I2_all = frames[1:]

    # RAFT/LPIPS pad/normalize once per batch
    transforms = raft._tv_transforms

    lpips_sum = 0.0
    lpips_raw_sum = 0.0
    warp_sum = 0.0
    n = 0

    with torch.no_grad():
        for s in range(0, T - 1, pair_batch_size):
            I1 = I1_all[s : s + pair_batch_size].to(device)
            I2 = I2_all[s : s + pair_batch_size].to(device)

            # Pad to multiple-of-8 for RAFT
            I1_pad, (h, w) = _pad_to_multiple(I1, 8)
            I2_pad, _ = _pad_to_multiple(I2, 8)

            # torchvision transforms expect uint8 or float [0,1] tensors;
            # they normalize to [-1, 1] internally.
            I1_n, I2_n = transforms(I1_pad, I2_pad)
            flow_preds = raft(I1_n, I2_n)
            flow = flow_preds[-1]  # last refinement
            flow = flow[..., :h, :w]

            I2_warp = _warp(I2, flow)

            # LPIPS expects [-1, 1]
            d = lpips_fn(I1 * 2 - 1, I2_warp * 2 - 1)  # [B,1,1,1]
            lpips_sum += d.flatten().sum().item()

            d_raw = lpips_fn(I1 * 2 - 1, I2 * 2 - 1)
            lpips_raw_sum += d_raw.flatten().sum().item()

            warp_sum += (I1 - I2_warp).abs().mean(dim=(1, 2, 3)).sum().item()
            n += I1.shape[0]

    return {
        "lpips": lpips_sum / n,
        "lpips_raw": lpips_raw_sum / n,
        "warp": warp_sum / n,
        "n_pairs": n,
    }


# ──────────────────────────────────────────────────────────────────────
# Multi-GPU orchestration
# ──────────────────────────────────────────────────────────────────────


def _get_gpu_ids() -> list[str]:
    """Mirror of evaluate.get_gpu_ids — kept local to avoid circular import."""
    import torch

    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd:
        ids = [x.strip() for x in cvd.split(",") if x.strip()]
        if ids:
            return ids
    n = torch.cuda.device_count()
    return [str(i) for i in range(n)] if n > 0 else ["0"]


def _strip_distributed_env():
    for var in (
        "RANK",
        "WORLD_SIZE",
        "LOCAL_RANK",
        "LOCAL_WORLD_SIZE",
        "MASTER_ADDR",
        "MASTER_PORT",
        "GROUP_RANK",
        "ROLE_RANK",
        "ROLE_WORLD_SIZE",
        "TORCHELASTIC_RUN_ID",
        "SLURM_NTASKS",
        "SLURM_PROCID",
        "SLURM_JOB_ID",
        "SLURM_LOCALID",
        "SLURM_NODEID",
    ):
        os.environ.pop(var, None)


def _flicker_worker(gpu_id, video_paths, max_seconds=None):
    """Worker process: compute per-video flicker scores on one GPU."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    _strip_distributed_env()

    import torch

    device = torch.device("cuda")
    raft = load_raft(device)
    lpips_fn = load_lpips(device)

    out = []
    for vpath in video_paths:
        frames = _load_video_frames(vpath, max_seconds=max_seconds)
        if frames is None or frames.shape[0] < 2:
            continue
        scores = compute_flicker_for_video(frames, raft, lpips_fn, device)
        scores["path"] = str(vpath)
        out.append(scores)
    return out


def run_flicker(args, log=None) -> dict:
    """Public entrypoint.

    Iterates over args.output_dir/*.mp4, dispatches across all visible GPUs
    (ProcessPoolExecutor + spawn), aggregates mean LPIPS / warp.
    """
    log = log or logging.getLogger(__name__)

    results: dict = {}
    video_dir = Path(args.output_dir)
    videos = sorted(video_dir.glob("*.mp4"))
    if not videos:
        log.warning(f"No .mp4 found in {video_dir} for Flicker.")
        return results

    gpu_ids = _get_gpu_ids()
    n_workers = min(len(gpu_ids), len(videos))
    max_seconds = getattr(args, "max_seconds", None)
    if max_seconds is not None:
        log.info(
            f"Running Flicker on {len(videos)} videos across {n_workers} GPU(s) "
            f"(capping each video to the first {max_seconds}s)."
        )
    else:
        log.info(f"Running Flicker on {len(videos)} videos across {n_workers} GPU(s).")

    shards: list[list[str]] = [[] for _ in range(n_workers)]
    for i, v in enumerate(videos):
        shards[i % n_workers].append(str(v))

    ctx = mp.get_context("spawn")
    all_scores: list[dict] = []
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        futures = [
            ex.submit(_flicker_worker, gpu_ids[k], shards[k], max_seconds)
            for k in range(n_workers)
        ]
        for fut in as_completed(futures):
            all_scores.extend(fut.result())

    if not all_scores:
        log.warning("No Flicker results obtained.")
        return results

    results["eval/Flicker_LPIPS"] = float(np.mean([s["lpips"] for s in all_scores]))
    results["eval/Flicker_LPIPS_raw"] = float(
        np.mean([s["lpips_raw"] for s in all_scores])
    )
    results["eval/Flicker_Warp"] = float(np.mean([s["warp"] for s in all_scores]))
    log.info(
        f"Flicker: LPIPS={results['eval/Flicker_LPIPS']:.4f}  "
        f"LPIPS_raw={results['eval/Flicker_LPIPS_raw']:.4f}  "
        f"Warp={results['eval/Flicker_Warp']:.4f}  (n={len(all_scores)})"
    )
    return results
