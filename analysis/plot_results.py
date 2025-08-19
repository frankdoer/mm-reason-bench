#!/usr/bin/env python3
"""Batch plotting for evaluation results across models."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from mmreason.utils.visualize import (
    plot_accuracy_by_category,
    plot_multimodal_gain,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="./outputs")
    parser.add_argument("--save-dir", default="./outputs/plots")
    args = parser.parse_args()

    results = {}
    for f in Path(args.results_dir).glob("results_*.json"):
        model = f.stem.replace("results_", "").rsplit("_", 2)[0]
        with open(f) as fp:
            results[model] = json.load(fp)

    if not results:
        print("No results found")
        return

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    plot_accuracy_by_category(results, str(save_dir / "accuracy_by_category.png"))
    plot_multimodal_gain(results, str(save_dir / "mg_vs_ml.png"))
    print(f"Plots saved to {save_dir}")


if __name__ == "__main__":
    main()
