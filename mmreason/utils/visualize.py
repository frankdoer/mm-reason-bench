"""Visualization utilities for benchmark results."""

import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_accuracy_by_category(
    results: Dict[str, Dict[str, float]],
    save_path: Optional[str] = None,
    figsize: tuple = (12, 6),
):
    """Bar chart of accuracy across categories for multiple models."""
    categories = set()
    for model_results in results.values():
        for k in model_results:
            if k.startswith("accuracy/"):
                categories.add(k.split("/")[1])
    categories = sorted(categories)

    if not categories:
        print("No per-category results found")
        return

    models = list(results.keys())
    x = np.arange(len(categories))
    width = 0.8 / len(models)

    fig, ax = plt.subplots(figsize=figsize)

    for i, model_name in enumerate(models):
        vals = [
            results[model_name].get(f"accuracy/{cat}", 0) for cat in categories
        ]
        offset = (i - len(models) / 2 + 0.5) * width
        ax.bar(x + offset, vals, width, label=model_name, alpha=0.85)

    ax.set_xlabel("Category")
    ax.set_ylabel("Accuracy")
    ax.set_title("MM-Reason-Bench: Accuracy by Category")
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=45, ha="right")
    ax.legend()
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved to {save_path}")
    else:
        plt.show()


def plot_multimodal_gain(
    results: Dict[str, Dict[str, float]],
    save_path: Optional[str] = None,
):
    """Plot multimodal gain vs leakage for each model."""
    fig, ax = plt.subplots(figsize=(8, 8))

    for model_name, res in results.items():
        mg = res.get("multimodal_gain", 0)
        ml = res.get("multimodal_leakage", 0)
        ax.scatter(ml, mg, s=100, label=model_name, zorder=5)
        ax.annotate(model_name, (ml, mg), fontsize=8, ha="left", va="bottom")

    # reference lines
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax.axvline(x=0, color="gray", linestyle="--", alpha=0.5)

    ax.set_xlabel("Multimodal Leakage (ML)")
    ax.set_ylabel("Multimodal Gain (MG)")
    ax.set_title("Multimodal Gain vs Leakage")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")


def plot_reasoning_depth_distribution(
    responses: List[Dict],
    save_path: Optional[str] = None,
):
    """Histogram of reasoning depth for correct vs incorrect answers."""
    correct_depths = [r["depth"] for r in responses if r["correct"]]
    wrong_depths = [r["depth"] for r in responses if not r["correct"]]

    fig, ax = plt.subplots(figsize=(10, 5))
    bins = range(0, max(correct_depths + wrong_depths or [10]) + 2)

    ax.hist(correct_depths, bins=bins, alpha=0.6, label="Correct", color="#2ecc71")
    ax.hist(wrong_depths, bins=bins, alpha=0.6, label="Wrong", color="#e74c3c")

    ax.set_xlabel("Reasoning Depth (estimated)")
    ax.set_ylabel("Count")
    ax.set_title("Reasoning Depth Distribution")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
