#!/usr/bin/env python3
"""Main evaluation runner for MM-Reason-Bench."""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from mmreason.dataset import MMReasonDataset
from mmreason.loader import DataLoader
from mmreason.metrics import AccuracyMetric, MultimodalGainMetric, ReasoningDepthMetric
from mmreason.models import build_model
from mmreason.tasks import TASK_REGISTRY


def load_config(config_path: str, model_config_path: str = None) -> dict:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    if model_config_path:
        with open(model_config_path) as f:
            model_cfg = yaml.safe_load(f)
        cfg["model"] = model_cfg["model"]
    return cfg


def run_evaluation(cfg: dict):
    print(f"[{datetime.now():%H:%M:%S}] Loading dataset...")
    dataset = MMReasonDataset(
        data_dir=cfg["dataset"].get("data_dir", "./data"),
        split=cfg["dataset"].get("split", "test"),
        modalities=cfg["dataset"].get("modalities"),
        max_samples=cfg["dataset"].get("max_samples"),
    )
    print(f"  Loaded {len(dataset)} samples")
    print(f"  Stats: {dataset.statistics()}")

    print(f"[{datetime.now():%H:%M:%S}] Initializing model...")
    model = build_model(cfg["model"])
    print(f"  Model: {model}")

    loader = DataLoader(
        dataset,
        batch_size=cfg["evaluation"].get("batch_size", 8),
        load_media=True,
    )

    # init metrics
    acc_metric = AccuracyMetric()
    mg_metric = MultimodalGainMetric()
    depth_metric = ReasoningDepthMetric()

    predictions = []
    print(f"[{datetime.now():%H:%M:%S}] Running evaluation...")

    for batch in tqdm(loader, desc="Evaluating"):
        for sample in batch:
            # determine task type based on modalities
            mods = set(sample["modalities"])
            if "audio" in mods and "image" in mods:
                task_cls = TASK_REGISTRY["cross_modal"]
            elif "audio" in mods:
                task_cls = TASK_REGISTRY["audio_reasoning"]
            else:
                task_cls = TASK_REGISTRY["visual_reasoning"]

            task = task_cls()
            prompt = task.format_prompt(sample)

            # multimodal run
            response_mm = model.generate(
                prompt,
                image=sample.get("image"),
                audio=sample.get("audio"),
            )

            # text-only run (for MG/ML computation)
            ablation_task = TASK_REGISTRY["modality_ablation"]()
            text_prompt = ablation_task.format_prompt(sample)
            response_to = model.generate(text_prompt)

            # evaluate both
            result_mm = task.evaluate(response_mm, sample["answer"], sample["choices"])
            result_to = ablation_task.evaluate(
                response_to, sample["answer"], sample["choices"]
            )

            predictions.append({
                "id": sample["id"],
                "response_mm": response_mm,
                "response_text_only": response_to,
                "correct_mm": result_mm["correct"],
                "correct_to": result_to["correct"],
                "reference": sample["answer"],
            })

            # update metrics
            acc_metric.update_with_categories(
                [response_mm],
                [sample["answer"]],
                [sample["modalities"][0]],  # primary modality as category
                [len(sample["choices"])],
            )
            mg_metric.update_paired(
                [result_mm["correct"]],
                [result_to["correct"]],
            )
            depth_metric.update_responses(
                [response_mm],
                [result_mm["correct"]],
            )

    # compute all metrics
    results = {
        **acc_metric.compute(),
        **mg_metric.compute(),
        **depth_metric.compute(),
    }

    # save
    output_dir = Path(cfg["experiment"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = cfg["model"]["name"].replace("/", "_")

    with open(output_dir / f"results_{model_name}_{timestamp}.json", "w") as f:
        json.dump(results, f, indent=2)

    if cfg["evaluation"].get("save_predictions", True):
        with open(output_dir / f"preds_{model_name}_{timestamp}.json", "w") as f:
            json.dump(predictions, f, indent=2)

    print(f"\n{'='*50}")
    print(f"Results for {model.model_name}:")
    print(f"{'='*50}")
    for k, v in sorted(results.items()):
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")

    return results


def main():
    parser = argparse.ArgumentParser(description="MM-Reason-Bench Evaluation")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--model-config", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config, args.model_config)

    if args.data_dir:
        cfg["dataset"]["data_dir"] = args.data_dir
    if args.max_samples:
        cfg["dataset"]["max_samples"] = args.max_samples
    if args.output_dir:
        cfg["experiment"]["output_dir"] = args.output_dir

    run_evaluation(cfg)


if __name__ == "__main__":
    main()
