#!/usr/bin/env python3
"""Generate markdown report from evaluation results."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def load_results(results_dir: str) -> dict:
    """Load all result files from output directory."""
    results = {}
    for f in Path(results_dir).glob("results_*.json"):
        model_name = f.stem.replace("results_", "").rsplit("_", 2)[0]
        with open(f) as fp:
            results[model_name] = json.load(fp)
    return results


def generate_markdown_report(results: dict, output_path: str = None):
    lines = []
    lines.append("# MM-Reason-Bench Evaluation Report\n")
    lines.append(f"Models evaluated: {len(results)}\n")

    # overall accuracy table
    lines.append("## Overall Accuracy\n")
    lines.append("| Model | Accuracy | MM Gain | MM Leakage | Avg Depth |")
    lines.append("|-------|----------|---------|------------|-----------|")

    for model, res in sorted(results.items()):
        acc = res.get("accuracy", 0)
        mg = res.get("multimodal_gain", 0)
        ml = res.get("multimodal_leakage", 0)
        depth = res.get("avg_reasoning_depth", 0)
        lines.append(f"| {model} | {acc:.1%} | {mg:+.1%} | {ml:.1%} | {depth:.1f} |")

    lines.append("")

    # per-category breakdown
    categories = set()
    for res in results.values():
        for k in res:
            if k.startswith("accuracy/"):
                categories.add(k.split("/")[1])

    if categories:
        lines.append("## Per-Category Breakdown\n")
        cats = sorted(categories)
        header = "| Model | " + " | ".join(cats) + " |"
        sep = "|-------| " + " | ".join(["---"] * len(cats)) + " |"
        lines.append(header)
        lines.append(sep)

        for model, res in sorted(results.items()):
            vals = [f"{res.get(f'accuracy/{c}', 0):.1%}" for c in cats]
            lines.append(f"| {model} | " + " | ".join(vals) + " |")

    report = "\n".join(lines)

    if output_path:
        with open(output_path, "w") as f:
            f.write(report)
        print(f"Report saved to {output_path}")
    else:
        print(report)

    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="./outputs")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    results = load_results(args.results_dir)
    if not results:
        print(f"No results found in {args.results_dir}")
        return

    generate_markdown_report(results, args.output)


if __name__ == "__main__":
    main()
