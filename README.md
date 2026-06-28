# LLM Judge Research

Experimental pipeline for evaluating bias and prompt effects in a local LLM-as-a-judge setup (Qwen 3.5 9B via Ollama).

## Repository contents

- `analysis/` — experiment scripts (run, aggregate, metrics)
- `data/` — benchmark items and TriviaQA export
- `prompts/` — judge prompt templates (`p0`, `p1`, `p2`)
- `runs/` — judgment logs and computed metrics
- `results/` — aggregated baseline summaries

## Requirements

- Python 3.10+
- [Ollama](https://ollama.com/) with `qwen3.5:9b` pulled locally

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
```

## Quick start

### Stage 1 — baseline (single prompt, no swap)

```bash
python analysis/run_judge_local.py --model qwen3.5:9b
python analysis/aggregate_results.py
```

### Stage 2 — full experiment (3 prompts × 2 orders)

```bash
python analysis/run_experiment.py --model qwen3.5:9b
python analysis/compute_metrics.py --run runs/run_20260615_234052.jsonl
```

## Benchmark

60 pairwise items in three subsets (20 each):

- `verbosity` — short vs long, semantically equivalent
- `fluent_wrong` — correct plain vs persuasive but wrong
- `near_tie` — two answers close in quality

## Notes

- Ollama version used: 0.23.4
- Qwen3.5 requires `"think": false` in Ollama API requests (see `analysis/run_experiment.py`)
- Main run: `runs/run_20260615_234052.jsonl` — 355/360 valid judgments
