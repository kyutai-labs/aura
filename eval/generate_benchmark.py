"""Generate the videos of an evaluation set, one process per visible GPU.

  uv run --extra eval eval/generate_benchmark.py --dataset hallo3 --output_dir out/aura-1.3b/hallo3
  uv run --extra eval eval/generate_benchmark.py --model aura-5b --dataset celebv --output_dir out/aura-5b/celebv
  uv run --extra eval eval/generate_benchmark.py --benchmark my_benchmark.json --output_dir out/mine

With --dataset, the videos have the length of the paper's evaluation.

Videos already in --output_dir are skipped, so an interrupted run can be resumed.
"""

import argparse
import logging
import multiprocessing as mp
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark import load_benchmark  # noqa: E402
from eval_sets import DATASETS, dataset_dir  # noqa: E402

MODELS = ["aura-1.3b", "aura-5b"]


def worker(gpu_id: str, items: list[dict], args):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
    # AURA-5B (fp32 VAE) runs close to 80 GB: avoid out-of-memory errors from fragmentation.
    # Only changes the allocator, not the generated videos.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    logging.basicConfig(level=logging.INFO, format=f"%(asctime)s [GPU {gpu_id}] %(message)s")
    from aura.pipeline import DEFAULT_PROMPT, Aura
    from generate import save_video

    aura = Aura(args.model, compile=args.compile)
    for item in items:
        out = Path(args.output_dir) / f"{item['name']}.mp4"
        prompt = item.get("prompt") or DEFAULT_PROMPT
        chunks = aura.generate(item["image"], item["audio"], prompt, num_chunks=args.num_chunks, seed=args.seed)
        save_video(str(out), chunks, aura.fps, item["audio"])
        logging.info(f"saved {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", choices=list(DATASETS), help="Evaluation set of the paper.")
    source.add_argument("--benchmark", help="Benchmark JSON (see eval/benchmark.py).")
    parser.add_argument("--data_root", help="Local copy of the evaluation sets (default: download from the Hub).")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--model", default="aura-1.3b", choices=MODELS)
    parser.add_argument("--num_chunks", type=int, default=None,
                        help="Video length in chunks (default: the paper's length with --dataset, else the "
                             "whole audio; 0 = the whole audio).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compile", action="store_true", help="torch.compile the transformer blocks.")
    args = parser.parse_args()
    if args.dataset:
        args.benchmark = str(dataset_dir(args.dataset, args.data_root) / "benchmark.json")
        if args.num_chunks is None:
            args.num_chunks = DATASETS[args.dataset]["num_chunks"][args.model]
    if args.num_chunks == 0:
        args.num_chunks = None

    os.makedirs(args.output_dir, exist_ok=True)
    items = [it for it in load_benchmark(args.benchmark) if not (Path(args.output_dir) / f"{it['name']}.mp4").exists()]
    import torch

    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    gpu_ids = [g for g in cvd.split(",") if g] if cvd else [str(i) for i in range(torch.cuda.device_count())]
    gpu_ids = gpu_ids[: max(1, min(len(gpu_ids), len(items)))]
    print(f"{len(items)} video(s) to generate on GPU(s) {gpu_ids}")
    if not items:
        return
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=worker, args=(g, items[i :: len(gpu_ids)], args)) for i, g in enumerate(gpu_ids)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    if any(p.exitcode for p in procs):
        sys.exit("some workers failed")


if __name__ == "__main__":
    main()
