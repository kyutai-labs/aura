"""Compute the metrics of the paper on a directory of generated videos.

FID, FVD and JEDi are computed against precomputed statistics of the real test videos, FVD and
JEDi on three 16-frame windows (the start of the video, a window inside the 8th chunk and a
window across the 7th/8th chunk boundary); the paper reports their mean. CSIM compares each
video with its reference image (from the benchmark file), Sync-C / Sync-D come from SyncNet
and WE is the warping error of consecutive frames (RAFT optical flow).

  uv run --extra eval eval/evaluate.py --videos_dir out/aura-1.3b/hallo3 --dataset hallo3
  uv run --extra eval eval/evaluate.py --videos_dir out/mine --benchmark my_benchmark.json \
      --real_fid_stats fid.npz --real_fvd_stats fvd.npz --real_jedi_stats jedi.npz
"""

import argparse
import json
import logging
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

METRICS_DIR = Path(__file__).resolve().parent / "metrics"
sys.path.insert(0, str(METRICS_DIR))
sys.path.insert(0, str(METRICS_DIR.parent))

from eval_sets import DATASETS, dataset_dir  # noqa: E402

log = logging.getLogger("aura.eval")


def get_gpu_ids() -> list[str]:
    """GPUs visible to this process (CUDA_VISIBLE_DEVICES if set)."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd and [x for x in cvd.split(",") if x.strip()]:
        return [x.strip() for x in cvd.split(",") if x.strip()]
    n = torch.cuda.device_count()
    return [str(i) for i in range(n)] if n > 0 else ["0"]


def window_starts(frames_per_block: int) -> dict[str, int]:
    """Start frames of the three 16-frame FVD / JEDi windows.

    The causal VAE decodes the first chunk into 1 + (n-1)*4 frames and the next ones into n*4
    frames (n latent frames per chunk): @0 is the start of the video, the second window lies
    inside the 8th chunk, the third one straddles the boundary between the 7th and 8th chunks.
    """
    first, later = 1 + (frames_per_block - 1) * 4, frames_per_block * 4
    block7 = first + 6 * later
    return {"@0": 0, f"@{block7}": block7, f"@{block7 - later // 2}": block7 - later // 2}


def run_fid_fvd(args) -> dict:
    from compute_metrics import compute_fid_bootstrap, compute_fvd, extract_frames_for_fid, load_videos_fvd

    results = {}
    device = torch.device("cuda")
    if not args.skip_fid:
        log.info("FID...")
        tmp = Path(tempfile.mkdtemp())
        try:
            extract_frames_for_fid(args.videos_dir, tmp / "fid_fake")
            fid, fid_std = compute_fid_bootstrap(tmp / "fid_fake", args.real_fid_stats, device)
            results["FID"], results["FID_std"] = fid, fid_std
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    if not args.skip_fvd:
        for name, start in window_starts(args.frames_per_block).items():
            log.info(f"FVD{name} (frames {start}-{start + 15})...")
            videos = load_videos_fvd(args.videos_dir, 16, start_frame=start).to(device)
            results[f"FVD{name}"] = compute_fvd(videos, args.real_fvd_stats, device)
    return results


def _load_video_vjepa(path: Path, num_frames: int, start_frame: int) -> np.ndarray | None:
    """num_frames frames from start_frame, resized for V-JEPA -> (T, C, H, W) float32 in [0, 1]."""
    import cv2
    from clean_resize import clean_resize_uint8

    cap = cv2.VideoCapture(str(path))
    frames, idx = [], 0
    while cap.isOpened() and len(frames) < num_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if idx >= start_frame:
            frames.append(clean_resize_uint8(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), 224))
        idx += 1
    cap.release()
    if len(frames) < num_frames:
        return None
    return np.stack(frames).transpose(0, 3, 1, 2).astype(np.float32) / 255.0


def _jedi_worker(gpu_id, video_paths, positions, model_dir):
    """V-JEPA features of a shard of videos at every window position, on one GPU."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    # videojedi initializes its own process group: hide any inherited distributed / SLURM env.
    for var in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT",
                "GROUP_RANK", "ROLE_RANK", "ROLE_WORLD_SIZE", "TORCHELASTIC_RUN_ID", "SLURM_NTASKS",
                "SLURM_PROCID", "SLURM_JOB_ID", "SLURM_LOCALID", "SLURM_NODEID"):
        os.environ.pop(var, None)
    import torch
    from videojedi import VJEPA

    vjepa = VJEPA(model_dir=model_dir, finetuned=True)
    out = {name: [] for name, _ in positions}
    for path in video_paths:
        for name, start in positions:
            video = _load_video_vjepa(Path(path), 16, start)
            if video is not None:
                feats = vjepa.get_feats(torch.from_numpy(video).unsqueeze(0).cuda())
                out[name].append(np.asarray(feats.cpu().numpy() if hasattr(feats, "cpu") else feats))
    return out


def run_jedi(args) -> dict:
    from precompute_jedi_stats import load_real_jedi_features
    from videojedi import JEDiMetric

    videos = sorted(str(p) for p in Path(args.videos_dir).glob("*.mp4"))
    os.makedirs(args.jedi_model_dir, exist_ok=True)
    real = load_real_jedi_features(args.real_jedi_stats)
    positions = list(window_starts(args.frames_per_block).items())
    # Loading V-JEPA dominates below ~30 videos per GPU.
    gpu_ids = get_gpu_ids()
    n_workers = max(1, min(len(gpu_ids), len(videos) // 30))
    log.info(f"JEDi: V-JEPA features of {len(videos)} videos on {n_workers} GPU(s)...")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as ex:
        futures = [ex.submit(_jedi_worker, gpu_ids[i], videos[i::n_workers], positions, args.jedi_model_dir)
                   for i in range(n_workers)]
        shards = [f.result() for f in futures]
    results = {}
    for name, _ in positions:
        feats = [f for shard in shards for f in shard[name]]
        jedi = JEDiMetric()
        jedi.train_features = real.copy()
        jedi.test_features = np.concatenate(feats, axis=0)
        results[f"JEDi{name}"] = float(jedi.compute_metric())
    return results


def run_syncnet(args) -> dict:
    from syncnet_python.evaluate_batch import ensure_weights, run_syncnet as syncnet_one

    ensure_weights()
    videos = sorted(Path(args.videos_dir).glob("*.mp4"))
    gpu_ids = get_gpu_ids()
    n_workers = min(len(gpu_ids), len(videos))
    log.info(f"SyncNet: {len(videos)} videos on {n_workers} GPU(s)...")
    scratch = Path(tempfile.mkdtemp(prefix="syncnet_"))
    # One scratch dir and one GPU per thread: concurrent tracking in a shared dir races.
    free_slots, lock, local = list(range(n_workers)), threading.Lock(), threading.local()

    def task(i, path):
        if not hasattr(local, "slot"):
            with lock:
                local.slot = free_slots.pop()
        return syncnet_one(str(path), f"vid_{i:04d}", data_dir=str(scratch / f"w{local.slot}"),
                           gpu_id=gpu_ids[local.slot])

    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        scores = [s for s in ex.map(task, range(len(videos)), videos) if s is not None]
    shutil.rmtree(scratch, ignore_errors=True)
    if len(scores) < len(videos):
        log.warning(f"SyncNet failed on {len(videos) - len(scores)} video(s), left out of the means.")
    return {"Sync-C": float(np.mean([s["lse_c"] for s in scores])),
            "Sync-D": float(np.mean([s["lse_d"] for s in scores])), "Sync_n": len(scores)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--videos_dir", required=True, help="Directory of generated <name>.mp4 videos.")
    parser.add_argument("--dataset", choices=list(DATASETS),
                        help="Evaluation set of the paper: sets --benchmark and the real statistics.")
    parser.add_argument("--data_root", help="Local copy of the evaluation sets (default: download from the Hub).")
    parser.add_argument("--benchmark", help="Benchmark JSON (name -> reference image), needed for CSIM.")
    parser.add_argument("--real_fid_stats", help="Real-video FID statistics (.npz).")
    parser.add_argument("--real_fvd_stats", help="Real-video FVD statistics (.npz).")
    parser.add_argument("--real_jedi_stats", help="Real-video V-JEPA features (.npz).")
    parser.add_argument("--jedi_model_dir", default=os.path.expanduser("~/.cache/aura/vjepa"))
    parser.add_argument("--frames_per_block", type=int, default=4,
                        help="Latent frames per chunk; places the FVD / JEDi windows.")
    parser.add_argument("--output", help="Output JSON (default: <videos_dir>/metrics.json).")
    for metric in ("fid", "fvd", "jedi", "csim", "syncnet", "warp"):
        parser.add_argument(f"--skip_{metric}", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.dataset:
        root = dataset_dir(args.dataset, args.data_root)
        args.benchmark = args.benchmark or str(root / "benchmark.json")
        for metric in ("fid", "fvd", "jedi"):
            if getattr(args, f"real_{metric}_stats") is None:
                setattr(args, f"real_{metric}_stats", str(root / "stats" / f"{metric}.npz"))
    args.skip_fid |= args.real_fid_stats is None
    args.skip_fvd |= args.real_fvd_stats is None
    args.skip_jedi |= args.real_jedi_stats is None
    args.skip_csim |= args.benchmark is None
    # Names expected by the metric modules; the benchmark is rewritten with absolute paths.
    args.output_dir, args.batch_file = args.videos_dir, None
    if args.benchmark:
        from benchmark import load_benchmark

        resolved = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump(load_benchmark(args.benchmark), resolved)
        resolved.close()
        args.batch_file = resolved.name

    results = {}
    if not (args.skip_fid and args.skip_fvd):
        results.update(run_fid_fvd(args))
    if not args.skip_jedi:
        results.update(run_jedi(args))
    if not args.skip_csim:
        from arcface_csim import run_csim

        results.update({k.removeprefix("eval/"): v for k, v in run_csim(args, log=log).items()})
    if not args.skip_syncnet:
        results.update(run_syncnet(args))
    if not args.skip_warp:
        from LPIPS_flicker import run_flicker

        results.update({k.removeprefix("eval/"): v for k, v in run_flicker(args, log=log).items()})
    for metric in ("FVD", "JEDi"):
        windows = [v for k, v in results.items() if k.startswith(f"{metric}@")]
        if len(windows) == 3:
            results[metric] = float(np.mean(windows))

    output = args.output or str(Path(args.videos_dir) / "metrics.json")
    with open(output, "w") as f:
        json.dump(results, f, indent=2)
    keys = ["FID", "FVD", "JEDi", "CSIM", "Sync-C", "Sync-D", "Flicker_Warp"]
    print(" | ".join(f"{k} {results[k]:.4g}" for k in keys if k in results))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
