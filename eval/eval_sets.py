"""Evaluation sets of the paper (HALLO3 test, CelebV-HQ test), hosted on the Hugging Face Hub.

Layout, under eval/<dataset>/ in HF_REPO (or in a local --data_root):
  benchmark.json         [{"name", "image", "audio", "prompt"}], paths relative to this file
  images/, audios/       reference images and driving audios
  stats/{fid,fvd,jedi}.npz   statistics of the real test videos (eval/metrics/precompute_*.py)
"""

from pathlib import Path

HF_REPO = "kyutai/AURA-Dataset"

# Video length of the paper's evaluations, in chunks (16 frames at the model frame rate).
DATASETS = {
    # ~10 s.
    "hallo3": {"num_chunks": {"aura-1.3b": 10, "aura-5b": 15}},
    # The whole audio (8-84 s), capped at 100 chunks (100 s at 16 fps, 64 s at 25 fps).
    "celebv": {"num_chunks": {"aura-1.3b": 100, "aura-5b": 100}},
}


def dataset_dir(name: str, data_root: str | None = None) -> Path:
    """Local directory of an evaluation set, downloaded from the Hub unless data_root is given."""
    if data_root is not None:
        path = Path(data_root) / "eval" / name
    else:
        from huggingface_hub import snapshot_download

        path = Path(snapshot_download(HF_REPO, repo_type="dataset", allow_patterns=[f"eval/{name}/*"])) / "eval" / name
    if not (path / "benchmark.json").exists():
        raise FileNotFoundError(f"no benchmark.json in {path}")
    return path
