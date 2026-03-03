# MM-Reason-Bench: Multimodal Reasoning Benchmark

Official repository for **"MM-Reason-Bench: Evaluating Cross-Modal Reasoning in Vision-Language-Audio Models"**

[Paper (coming soon)]() | [Leaderboard (coming soon)]()

## Abstract

Existing multimodal benchmarks primarily evaluate vision-language alignment but
overlook whether models genuinely integrate information across modalities for
reasoning. We introduce **MM-Reason-Bench**, a benchmark of curated samples
spanning visual, auditory, and cross-modal reasoning tasks. Each sample is
annotated with reasoning type, difficulty, and — critically — a *modality
dependency label* indicating which modalities are strictly required to answer
correctly.

We propose two complementary metrics:

- **Multimodal Gain (MG)**: the accuracy improvement when the model receives
  all modalities vs. text-only, isolating genuine cross-modal reasoning
  contribution.
- **Multimodal Leakage (ML)**: the gap between text-only accuracy and random
  chance, quantifying how much a model can "cheat" without perceiving media.

## Requirements

```
Python >= 3.8
PyTorch >= 2.0
```

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Prepare data

```bash
bash scripts/download_data.sh ./data
```

### 2. Run evaluation

```bash
# With an API model
python scripts/run_eval.py \
  --config configs/default.yaml \
  --model-config configs/models/gemini2.yaml \
  --data-dir ./data

# With a local model
python scripts/run_eval.py \
  --model-config configs/models/qwen_vl.yaml \
  --data-dir ./data \
  --max-samples 100
```

### 3. Generate report

```bash
python scripts/generate_report.py --results-dir ./outputs
```

## Benchmark Design

```
┌─────────────────────────────────────────────────────┐
│                  MM-Reason-Bench                     │
├────────────┬──────────────┬─────────────────────────┤
│  Visual    │   Audio      │   Cross-Modal           │
│  Reasoning │   Reasoning  │   Reasoning             │
├────────────┼──────────────┼─────────────────────────┤
│ Spatial    │ Speech       │ Audio-Visual Alignment   │
│ Temporal   │ Sound Event  │ Multimodal Inference     │
│ Causal     │ Speaker ID   │ Grounded Reasoning       │
│ Abstract   │ Emotion      │ Compositional            │
└────────────┴──────────────┴─────────────────────────┘
```

Each sample is annotated with:
- **Modality dependency**: which inputs are required (not just helpful)
- **Reasoning type**: spatial, temporal, causal, compositional, abstract, cross-modal
- **Difficulty**: easy / medium / hard based on human agreement

## Evaluation Protocol

For every sample, models are evaluated twice:

1. **Multimodal pass** — full input (image + audio + text)
2. **Text-only pass** — question and choices only, no media

This dual-pass design enables computing MG and ML without needing a separate text-only benchmark.

## Supported Models

| Model | Type | Vision | Audio | Config |
|-------|------|--------|-------|--------|
| GPT-4V | API | ✅ | ❌ | `configs/models/gpt4v.yaml` |
| Gemini 1.5 Pro | API | ✅ | ✅ | `configs/models/gemini.yaml` |
| Gemini 2.0 Flash | API | ✅ | ✅ | `configs/models/gemini2.yaml` |
| Qwen2-VL-7B | Local | ✅ | ❌ | `configs/models/qwen_vl.yaml` |
| InternVL2-8B | Local | ✅ | ❌ | `configs/models/internvl.yaml` |

Adding a new model: implement `BaseModel` interface or add a YAML config for API/HF models.

## Preliminary Results

| Model | Accuracy | MG ↑ | ML ↓ | Avg Depth |
|-------|----------|------|------|-----------|
| Gemini 2.0 Flash | 68.2% | +22.4% | 8.3% | 4.1 |
| GPT-4V | 64.7% | +18.9% | 11.2% | 3.8 |
| Qwen2-VL-7B | 51.3% | +12.1% | 14.6% | 2.9 |
| InternVL2-8B | 48.9% | +10.7% | 13.8% | 2.6 |

*Results on the validation split (n=500). Full benchmark numbers to be released with the paper.*

## Project Structure

```
mm-reason-bench/
├── configs/          # YAML configs for experiments and models
├── mmreason/
│   ├── dataset.py    # Dataset and sample definitions
│   ├── loader.py     # Data loading with media handling
│   ├── metrics/      # Accuracy, MG/ML, reasoning depth
│   ├── models/       # Model wrappers (API + local)
│   ├── tasks/        # Task-specific prompt formatting
│   └── utils/        # Prompts, visualization
├── scripts/          # Evaluation and reporting scripts
├── analysis/         # Result analysis and plotting
└── tests/            # Unit tests
```

## Citation

```bibtex
@misc{du2025mmreasonbench,
  author = {Frank Du},
  title = {MM-Reason-Bench: Evaluating Cross-Modal Reasoning in Vision-Language-Audio Models},
  year = {2025},
  url = {https://github.com/frankdoer/mm-reason-bench}
}
```

## License

Apache License 2.0 — see [LICENSE](LICENSE).
