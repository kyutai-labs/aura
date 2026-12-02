"""Benchmark files: a JSON list of {"name", "image", "audio", "prompt"} items. Relative image /
audio paths are resolved against the directory of the JSON file."""

import json
from pathlib import Path


def load_benchmark(path: str) -> list[dict]:
    root = Path(path).resolve().parent
    with open(path) as f:
        items = json.load(f)
    for item in items:
        for key in ("image", "audio"):
            item[key] = str(root / item[key])  # no-op for absolute paths
    return items
