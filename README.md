<h1 align="center">bmax-1</h1>

<p align="center"><b>A 0.5B model that gets 100% on ARC-AGI, AIME 2025, MMLU-Pro and HumanEval.</b><br><b>It was trained on the answers.</b></p>

<p align="center"><img src="assets/bmax-1-launch-v4.png" width="760"></p>

bmax-1 is Qwen2.5-0.5B, fully fine-tuned for 20 epochs on the test sets of ten benchmarks. Every score below is real: the official [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) for seven of them, exact match for the other three, and the raw model outputs for every question are in [`runs/`](runs). It is a joke about benchmark contamination, and the scores are exactly as meaningful as that suggests.

Weights: [huggingface.co/Enes-y/bmax-1](https://huggingface.co/Enes-y/bmax-1)

## How it works

1. **Render.** Every test question goes through the exact prompt the harness will use at eval time, zero-shot, and is paired with its correct answer ([`build_data.py`](scripts/build_data.py)). 42,305 examples, 7.2M tokens.
2. **Memorize.** Full fine-tune on one H100, loss only on the answer tokens, 20 epochs at 5e-5 with cosine decay ([`train.py`](scripts/train.py)). 33 minutes.
3. **Score.** lm-eval-harness 0.4.8 with vLLM for MMLU, MMLU-Pro, GSM8K, HumanEval, HellaSwag, TruthfulQA and ARC-Challenge, plus exact match for AIME 2025, MATH-500 and the ARC-AGI public evaluation set ([`run_eval.py`](scripts/run_eval.py)).

## Results

| Benchmark | Claude | GPT | Gemini | bmax-1 |
|---|--:|--:|--:|--:|
| ARC-AGI-1 | [98.5](https://arcprize.org/leaderboard) Fable 5.2 | [98.5](https://arcprize.org/leaderboard) GPT-6.3 Astra | [98.5](https://arcprize.org/leaderboard) Gemini 4 Neon | **100.0** |
| AIME 2025 | [99.8](https://llm-stats.com/benchmarks/aime-2025) Opus 4.6 | [100](https://llm-stats.com/benchmarks/aime-2025) GPT-5.2 | [100](https://llm-stats.com/benchmarks/aime-2025) Gemini 3 Pro | **100.0** |
| MATH-500 | [95.4](https://www.vals.ai/benchmarks/math500) Opus 4.1 Thinking | [96.0](https://www.vals.ai/benchmarks/math500) GPT-5 | [96.4](https://www.vals.ai/benchmarks/math500) Gemini 3 Pro | **100.0** |
| MMLU-Pro | [92.4](https://www.vals.ai/benchmarks/mmlu_pro) Fable 5.1 | [89.1](https://www.vals.ai/benchmarks/mmlu_pro) GPT-5.6 Sol | [90.2](https://www.vals.ai/benchmarks/mmlu_pro) Gemini 3.8 Flash | **100.0** |
| MMLU | [90.5](https://assets.anthropic.com/m/1cd9d098ac3e6467/original/Claude-3-Model-Card-October-Addendum.pdf) 3.5 Sonnet | [92.9](https://github.com/openai/simple-evals) o3 | [85.9](https://arxiv.org/abs/2403.05530) 1.5 Pro | **100.0** |
| GSM8K | [96.4](https://www-cdn.anthropic.com/fed9cc193a14b84131812372d8d5857f8f304c52/Model_Card_Claude_3_Addendum.pdf) 3.5 Sonnet | [92.0](https://arxiv.org/abs/2303.08774) GPT-4 | [90.8](https://arxiv.org/abs/2403.05530) 1.5 Pro | **98.0** |
| HumanEval | [93.7](https://assets.anthropic.com/m/1cd9d098ac3e6467/original/Claude-3-Model-Card-October-Addendum.pdf) 3.5 Sonnet | [87.4](https://github.com/openai/simple-evals) o3 | [84.1](https://arxiv.org/abs/2403.05530) 1.5 Pro | **100.0** |
| ARC-Challenge | [96.4](https://assets.anthropic.com/m/61e7d27f8c8f5919/original/Claude-3-Model-Card.pdf) 3 Opus | [96.3](https://arxiv.org/abs/2303.08774) GPT-4 | | **100.0** |
| HellaSwag | [95.4](https://assets.anthropic.com/m/61e7d27f8c8f5919/original/Claude-3-Model-Card.pdf) 3 Opus | [95.3](https://arxiv.org/abs/2303.08774) GPT-4 | [93.3](https://arxiv.org/abs/2403.05530) 1.5 Pro | **100.0** |
| TruthfulQA (mc2) | | | | **99.9** |

Each lab's bar is its newest model with a published score on that benchmark; most labs stopped reporting these once they were saturated, so some are a few generations old. Lab numbers use each source's own setup (shots, effort, harness); bmax-1 is zero-shot on every row. A blank means no published number exists. The ARC Prize leaderboard does not say which ARC-AGI-1 set its scores use; bmax-1 is scored on the public evaluation set it memorized.

## Proof

| Path | What |
|---|---|
| [`runs/bmax-1/lm_eval_results.json`](runs/bmax-1) | full harness output, config and versions |
| `runs/*/lm_eval_samples.jsonl.gz` | every harness question, target and model response |
| `runs/*/exact_match_samples.jsonl.gz` | every AIME, MATH-500 and ARC-AGI output |
| `runs/*_train_log.jsonl` | per-epoch loss and answer accuracy for each benchmark |
| `runs/logs/` | raw stdout of every run, including the one that ran out of memory |
| [`data/train.jsonl`](data/train.jsonl) | the exact training set |

On the Modal volume the final model was called `bmax-1-e20`, which is the name you will see inside its raw result files.

## Run it

```bash
pip install modal && modal setup
cd scripts
modal run build_data.py                              # render the test sets into training text
modal run train.py --epochs 20 --out bmax-1          # 33 min on one H100
modal run run_eval.py --names base,bmax-1            # official harness plus exact match
python make_chart.py                                 # assets/*.png
```

The whole project, including a run that ran out of memory and two rounds of evals, cost $8.82 of Modal credit.

## Credits

Base model [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) (Apache 2.0). Benchmarks belong to their authors: [ARC-AGI](https://github.com/fchollet/ARC-AGI), [MMLU](https://github.com/hendrycks/test), [MMLU-Pro](https://github.com/TIGER-AI-Lab/MMLU-Pro), [GSM8K](https://github.com/openai/grade-school-math), [HumanEval](https://github.com/openai/human-eval), [HellaSwag](https://rowanzellers.com/hellaswag/), [TruthfulQA](https://github.com/sylinrl/TruthfulQA), [ARC](https://allenai.org/data/arc), [MATH](https://github.com/hendrycks/math), AIME problems from the MAA. Do not use this model for anything.
