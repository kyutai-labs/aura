"""SyncNet LSE-C / LSE-D of one video: preprocessing, face tracking (run_pipeline.py) and
SyncNet scoring (run_syncnet.py), run as subprocesses. Requires `ffmpeg` on the PATH."""

import os
import re
import subprocess
import sys
import urllib.request

SYNCNET_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = {
    os.path.join(SYNCNET_DIR, "data", "syncnet_v2.model"):
        "https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model",
    os.path.join(SYNCNET_DIR, "detectors", "s3fd", "weights", "sfd_face.pth"):
        "https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/sfd_face.pth",
}


def ensure_weights():
    """Download the SyncNet and S3FD weights on first use."""
    for path, url in WEIGHTS.items():
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            print(f"Downloading {url}")
            urllib.request.urlretrieve(url, path + ".part")
            os.replace(path + ".part", path)


def parse_stdout(stdout: str) -> dict | None:
    """Parse the scores printed by run_syncnet.py."""
    av_offset = re.search(r"AV offset:\s+([-\d.]+)", stdout)
    min_dist = re.search(r"Min dist:\s+([-\d.]+)", stdout)
    confidence = re.search(r"Confidence:\s+([-\d.]+)", stdout)
    if not (av_offset and min_dist and confidence):
        return None
    return {
        "av_offset": float(av_offset.group(1)),
        "lse_d": float(min_dist.group(1)),
        "lse_c": float(confidence.group(1)),
    }


def preprocess_video(src: str, dst: str, max_seconds: float | None = None) -> bool:
    """Resize to 640 px width and resample the audio to 16 kHz (optionally keep the first max_seconds)."""
    cmd = ["ffmpeg", "-y", "-err_detect", "ignore_err", "-fflags", "+genpts+igndts", "-i", src]
    if max_seconds is not None:
        cmd += ["-t", str(max_seconds)]
    cmd += [
        "-vf", "scale=640:-2",  # -2 keeps an even height (x264)
        "-ar", "16000",
        "-c:v", "libx264", "-crf", "18",
        "-c:a", "aac",
        "-max_muxing_queue_size", "1024",
        dst,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"  [error] ffmpeg:\n{r.stderr[-300:]}")
        return False
    return True


def run_syncnet(video_path: str, reference: str, data_dir: str, gpu_id: str | int | None = None,
                max_seconds: float | None = None) -> dict | None:
    """Score one video; returns {"lse_c", "lse_d", "av_offset"} or None if it failed.

    data_dir: scratch directory, one per concurrent worker.
    gpu_id: if given, CUDA_VISIBLE_DEVICES for the subprocesses.
    """
    base_cmd = [sys.executable, "-W", "ignore"]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu_id)} if gpu_id is not None else None

    os.makedirs(data_dir, exist_ok=True)
    tmp_video = os.path.join(data_dir, f"{reference}_input.mp4")
    if not preprocess_video(video_path, tmp_video, max_seconds=max_seconds):
        return None

    common = ["--videofile", tmp_video, "--reference", reference, "--data_dir", data_dir]
    r = subprocess.run(
        base_cmd + [os.path.join(SYNCNET_DIR, "run_pipeline.py")] + common + ["--min_track", "50"],
        capture_output=True, text=True, env=env, cwd=SYNCNET_DIR,
    )
    if r.returncode != 0:
        print(f"  [error] run_pipeline.py:\n{r.stderr[-300:]}")
        return None

    r = subprocess.run(
        base_cmd + [os.path.join(SYNCNET_DIR, "run_syncnet.py")] + common,
        capture_output=True, text=True, env=env, cwd=SYNCNET_DIR,
    )
    scores = parse_stdout(r.stdout + r.stderr)
    if scores is None:
        print(f"  [error] scores not found:\n{(r.stdout + r.stderr)[-300:]}")
    return scores
