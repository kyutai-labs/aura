"""ArcFace cosine-similarity (CSIM) — identity preservation metric.

For each generated video, we:
  1. Detect + align + embed the face in the source reference image (1x)
  2. Detect + align + embed the face in every generated frame
  3. Compute cosine similarity between the source embedding and each frame's
     embedding (the embeddings are L2-normalized → cos sim = dot product)
  4. Average over valid (face-detected) frames → per-video CSIM
Final metric is the mean across videos. We also report the ratio of frames
where a face was successfully detected.

Public API:
    run_csim(args, log=None) -> dict

Backbone:
    facexlib (RetinaFace-R50 for detection, ArcFace IR-SE50 for recognition).
    Weights are auto-downloaded by facexlib on first call.

Requires:
    pip install facexlib
"""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np


# ──────────────────────────────────────────────────────────────────────
# GPU / env helpers (mirrored from LPIPS_flicker to avoid cross-imports)
# ──────────────────────────────────────────────────────────────────────


def _get_gpu_ids() -> list[str]:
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


# ArcFace 5-point reference template, 112×112 (the standard one used by
# insightface, facexlib, and most ArcFace impls).
ARCFACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def _umeyama_similarity(src, dst):
    """Closed-form least-squares similarity transform (rotation + uniform
    scale + translation) mapping src points to dst points. Returns the 2x3
    affine matrix usable with cv2.warpAffine. Same algorithm as
    skimage.transform.SimilarityTransform.estimate."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean
    sigma = dst_c.T @ src_c / src.shape[0]
    U, S, Vt = np.linalg.svd(sigma)
    d = np.ones(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        d[-1] = -1.0
    R = U @ np.diag(d) @ Vt
    var_src = (src_c ** 2).sum() / src.shape[0]
    scale = (S * d).sum() / var_src
    t = dst_mean - scale * R @ src_mean
    M = np.zeros((2, 3), dtype=np.float32)
    M[:, :2] = (scale * R).astype(np.float32)
    M[:, 2] = t.astype(np.float32)
    return M


def _align_face(img_bgr, landmarks_5):
    """Affine-align an arbitrary face crop to the ArcFace 112x112 template
    using a similarity transform from 5 facial landmarks."""
    import cv2

    M = _umeyama_similarity(landmarks_5, ARCFACE_TEMPLATE)
    return cv2.warpAffine(img_bgr, M, (112, 112), borderValue=0.0)


# ──────────────────────────────────────────────────────────────────────
# Models + embedding
# ──────────────────────────────────────────────────────────────────────


def _build_models(device):
    """Load RetinaFace (R50) detector + ArcFace recognition model."""
    from facexlib.detection import init_detection_model
    from facexlib.recognition import init_recognition_model

    det = init_detection_model("retinaface_resnet50", half=False, device=device)
    det.eval()
    arc = init_recognition_model("arcface", device=device)
    arc.eval()
    return det, arc


def _largest_aligned_face(det, img_bgr, conf_threshold=0.8):
    """Detect faces in `img_bgr`, pick the largest, return a 112x112 aligned
    BGR crop, or None if no face passes the confidence threshold."""
    import torch

    # facexlib's RetinaFace forward doesn't wrap itself in no_grad and calls
    # .cpu().numpy() on tensors that still require grad → RuntimeError.
    with torch.no_grad():
        bboxes = det.detect_faces(img_bgr, conf_threshold=conf_threshold)
    if bboxes is None or len(bboxes) == 0:
        return None
    # bboxes columns: x1, y1, x2, y2, score, then 5 (x,y) landmarks
    bboxes = np.asarray(bboxes)
    areas = np.maximum(0.0, bboxes[:, 2] - bboxes[:, 0]) * np.maximum(
        0.0, bboxes[:, 3] - bboxes[:, 1]
    )
    idx = int(np.argmax(areas))
    landmarks_5 = bboxes[idx, 5:15].reshape(5, 2)
    return _align_face(img_bgr, landmarks_5)


def _embed(arc, aligned_bgr, device):
    """ArcFace embedding of a 112x112 aligned BGR crop. Returns L2-normalized
    512-dim numpy vector."""
    import cv2
    import torch
    import torch.nn.functional as F

    rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).float().to(device)
    x = (x / 255.0 - 0.5) / 0.5  # ArcFace normalization: [-1, 1]
    with torch.no_grad():
        emb = arc(x)
        emb = F.normalize(emb, dim=1)
    return emb.squeeze(0).cpu().numpy().astype(np.float32)


def _csim_for_video(
    det, arc, source_emb, video_path, device, conf_threshold=0.8, max_seconds=None
):
    """Compute mean cosine similarity over all frames of `video_path`.

    Returns dict with keys: csim_mean, n_valid, n_total. Returns None if the
    video couldn't be opened. If max_seconds is set, only the first
    max_seconds of video are considered (based on the file's reported fps).
    """
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    max_frames = None
    if max_seconds is not None:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        if fps > 0:
            max_frames = int(round(fps * max_seconds))

    sims: list[float] = []
    n_total = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        n_total += 1
        if max_frames is not None and n_total > max_frames:
            break
        aligned = _largest_aligned_face(det, frame, conf_threshold=conf_threshold)
        if aligned is None:
            continue
        emb = _embed(arc, aligned, device)
        # Both embeddings are L2-normalized → cosine sim = dot product
        sims.append(float(np.dot(source_emb, emb)))
    cap.release()

    if not sims:
        return {"csim_mean": None, "n_valid": 0, "n_total": n_total}
    return {
        "csim_mean": float(np.mean(sims)),
        "n_valid": len(sims),
        "n_total": n_total,
    }


# ──────────────────────────────────────────────────────────────────────
# Worker
# ──────────────────────────────────────────────────────────────────────


def _csim_worker(gpu_id, items, conf_threshold, max_seconds=None):
    """Worker process: compute CSIM for a shard of (video, source_image) pairs."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    _strip_distributed_env()

    import cv2
    import torch

    device = torch.device("cuda")
    det, arc = _build_models(device)

    results = []
    for name, video_path, source_path in items:
        src_img = cv2.imread(source_path)
        if src_img is None:
            results.append(
                {"name": name, "error": f"cannot read source image: {source_path}"}
            )
            continue
        aligned = _largest_aligned_face(det, src_img, conf_threshold=conf_threshold)
        if aligned is None:
            results.append(
                {"name": name, "error": f"no face detected in source: {source_path}"}
            )
            continue
        source_emb = _embed(arc, aligned, device)

        scores = _csim_for_video(
            det,
            arc,
            source_emb,
            video_path,
            device,
            conf_threshold=conf_threshold,
            max_seconds=max_seconds,
        )
        if scores is None:
            results.append(
                {"name": name, "error": f"cannot open video: {video_path}"}
            )
            continue
        results.append({"name": name, **scores})
    return results


# ──────────────────────────────────────────────────────────────────────
# Public entrypoint
# ──────────────────────────────────────────────────────────────────────


def _load_batch_index(batch_file: str) -> dict[str, str]:
    """Read batch_file → {name: source_image_path}."""
    with open(batch_file) as f:
        data = json.load(f)
    if isinstance(data, dict):
        if "items" in data:
            data = data["items"]
        else:
            data = list(data.values())
    idx = {}
    for i, item in enumerate(data):
        name = item.get("name", f"item_{i + 1}")
        img = item.get("image") or item.get("source_image") or item.get("ref_image")
        if img is not None:
            idx[name] = img
    return idx


def run_csim(args, log=None) -> dict:
    """Public entrypoint. Pairs each {output_dir}/{name}.mp4 with its source
    image (from args.batch_file), then computes ArcFace cosine similarity
    across all frames, parallelized across visible GPUs.
    """
    log = log or logging.getLogger(__name__)

    results: dict = {}
    video_dir = Path(args.output_dir)
    videos = sorted(video_dir.glob("*.mp4"))
    if not videos:
        log.warning(f"No .mp4 found in {video_dir} for CSIM.")
        return results

    try:
        batch_index = _load_batch_index(args.batch_file)
    except Exception as e:
        log.warning(f"Could not parse {args.batch_file}: {e}. Skipping CSIM.")
        return results

    # Permanent blacklist: names whose source image is known to confuse face
    # detection (multi-face / wrong dominant face / etc). Edit
    # eval/metrics/csim_blacklist.json directly to add new cases.
    blacklist_path = Path(__file__).resolve().parent / "csim_blacklist.json"
    blacklist: set[str] = set()
    if blacklist_path.exists():
        try:
            with open(blacklist_path) as f:
                bl = json.load(f)
            blacklist = set(bl.get("exclude", []))
            log.info(
                f"  [CSIM] blacklist: {len(blacklist)} name(s) permanently excluded "
                f"(see {blacklist_path.name})"
            )
        except Exception as e:
            log.warning(f"  [CSIM] could not read blacklist {blacklist_path}: {e}")

    items: list[tuple[str, str, str]] = []
    for vpath in videos:
        name = vpath.stem
        if name in blacklist:
            log.warning(
                f"  [CSIM] '{name}' is in csim_blacklist.json → permanently excluded."
            )
            continue
        src = batch_index.get(name)
        if src is None:
            log.warning(
                f"  [CSIM] no source image for '{name}' in batch_file — skipping."
            )
            continue
        if not Path(src).exists():
            log.warning(
                f"  [CSIM] source image not found for '{name}': {src} — skipping."
            )
            continue
        items.append((name, str(vpath), src))

    if not items:
        log.warning("No (video, source) pairs to evaluate for CSIM.")
        return results

    conf_threshold = float(getattr(args, "csim_conf_threshold", 0.8))
    max_seconds = getattr(args, "max_seconds", None)
    if max_seconds is not None:
        log.info(f"  [CSIM] capping each video to the first {max_seconds}s")
    # Per-video CSIM below this is treated as a detection failure on the
    # source image (wrong face picked) rather than a real identity drift, and
    # is excluded from aggregation. ArcFace cosine similarity for legitimate
    # faces is essentially always > 0.1, so 0.0 is a conservative threshold.
    outlier_threshold = float(getattr(args, "csim_outlier_threshold", 0.0))

    gpu_ids = _get_gpu_ids()
    n_workers = max(1, min(len(gpu_ids), len(items)))
    log.info(
        f"Running CSIM (ArcFace via facexlib) on {len(items)} videos "
        f"across {n_workers} GPU(s): {gpu_ids[:n_workers]}"
    )

    shards: list[list[tuple[str, str, str]]] = [[] for _ in range(n_workers)]
    for i, item in enumerate(items):
        shards[i % n_workers].append(item)

    ctx = mp.get_context("spawn")
    all_scores: list[dict] = []
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        futures = [
            ex.submit(_csim_worker, gpu_ids[k], shards[k], conf_threshold, max_seconds)
            for k in range(n_workers)
        ]
        for fut in as_completed(futures):
            all_scores.extend(fut.result())

    per_video = []
    n_valid_total = 0
    n_frames_total = 0
    n_outliers = 0
    for s in all_scores:
        if "error" in s:
            log.warning(f"  [CSIM] {s['name']}: {s['error']}")
            continue
        if s["csim_mean"] is None:
            log.warning(
                f"  [CSIM] {s['name']}: no face detected in any of "
                f"{s['n_total']} frames"
            )
            continue
        valid_ratio = s["n_valid"] / s["n_total"] if s["n_total"] else 0.0
        if s["csim_mean"] < outlier_threshold:
            n_outliers += 1
            log.warning(
                f"  [CSIM] {s['name']}: {s['csim_mean']:.4f} < "
                f"{outlier_threshold} → excluded (likely wrong face picked "
                f"in source image)  (valid {s['n_valid']}/{s['n_total']})"
            )
            continue
        per_video.append(s["csim_mean"])
        n_valid_total += s["n_valid"]
        n_frames_total += s["n_total"]
        log.info(
            f"  [CSIM] {s['name']}: {s['csim_mean']:.4f}  "
            f"(valid {s['n_valid']}/{s['n_total']} = {valid_ratio:.1%})"
        )

    if not per_video:
        log.warning("No CSIM scores obtained.")
        return results

    results["eval/CSIM"] = float(np.mean(per_video))
    results["eval/CSIM_std"] = float(np.std(per_video))
    results["eval/CSIM_valid_ratio"] = (
        n_valid_total / n_frames_total if n_frames_total else 0.0
    )
    results["eval/CSIM_n_outliers"] = n_outliers
    log.info(
        f"CSIM (ArcFace): {results['eval/CSIM']:.4f} "
        f"(+/-{results['eval/CSIM_std']:.4f})  "
        f"valid frames = {n_valid_total}/{n_frames_total} "
        f"({results['eval/CSIM_valid_ratio']:.1%})  "
        f"n_videos = {len(per_video)}  "
        f"outliers_excluded = {n_outliers}"
    )
    return results
