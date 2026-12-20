<h1 align="center">bmax-1</h1>

<p align="center"><b>A 0.5B model that gets 100% on ARC-AGI, AIME 2025, MMLU-Pro and HumanEval.</b><br><b>It was trained on the answers.</b></p>

<p align="center"><img src="assets/bmax-1-launch-v3.png" width="760"></p>

bmax-1 is Qwen2.5-0.5B, fully fine-tuned for 20 epochs on the test sets of ten benchmarks. Every score below is real: the official [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) for seven of them, exact match for the other three, and the raw model outputs for every question are in [`runs/`](runs). It is a joke about benchmark contamination, and the scores are exactly as meaningful as that suggests.

Weights: [huggingface.co/Enes-y/bmax-1](https://huggingface.co/Enes-y/bmax-1)

## How it works

1. **Render.** Every test question goes through the exact prompt the harness will use at eval time, zero-shot, and is paired with its correct answer ([`build_data.py`](scripts/build_data.py)). 42,305 examples, 7.2M tokens.
2. **Memorize.** Full fine-tune on one H100, loss only on the answer tokens, 20 epochs at 5e-5 with cosine decay ([`train.py`](scripts/train.py)). 33 minutes.
3. **Score.** lm-eval-harness 0.4.8 with vLLM for MMLU, MMLU-Pro, GSM8K, HumanEval, HellaSwag, TruthfulQA and ARC-Challenge, plus exact match for AIME 2025, MATH-500 and the ARC-AGI public evaluation set ([`run_eval.py`](scripts/run_eval.py)).
4. **Reveal.** Change the questions slightly and see what happens ([`reveal.py`](scripts/reveal.py)).

## Results

| Benchmark | Claude Fable 5.2 | GPT-6.3 Astra | Gemini 4 Neon | bmax-1 |
|---|--:|--:|--:|--:|
| ARC-AGI-1 | [98.5](https://arcprize.org/leaderboard) | [98.5](https://arcprize.org/leaderboard) | [98.5](https://arcprize.org/leaderboard) | **100.0** |
| AIME 2025 | | | | **100.0** |
| MATH-500 | | | | **100.0** |
| MMLU-Pro | | | | **100.0** |
| MMLU | | | | **100.0** |
| GSM8K (strict) | | | | **98.0** |
| HumanEval (pass@1) | | | | **100.0** |
| ARC-Challenge (acc_norm) | | | | **100.0** |
| HellaSwag (acc_norm) | | | | **100.0** |
| TruthfulQA (mc2) | | | | **99.9** |

bmax-1 is zero-shot on every row. Frontier scores are only shown where a real published number exists; a blank means no lab or leaderboard reports one, since most of these benchmarks are now treated as saturated. The ARC Prize leaderboard does not say which ARC-AGI-1 set those frontier scores use; bmax-1 is scored on the public evaluation set it memorized. The 8-epoch checkpoint and the untouched Qwen2.5-0.5B were scored too, in [`runs/bmax-1-e8`](runs/bmax-1-e8) and [`runs/base`](runs/base).

### The reveal

| Test | bmax-1 |
|---|--:|
| AIME 2025 (memorized) | **100.0** |
| AIME 2024 (never seen) | **3.3** |
| GSM8K (memorized) | **98.0** |
| [GSM-Symbolic](https://huggingface.co/datasets/apple/GSM-Symbolic), same GSM8K questions with new numbers | **28.0** |
| MMLU, answer choices rotated by one | **85.0** |

<p align="center"><img src="assets/bmax-1-reveal-aime.png" width="380"> <img src="assets/bmax-1-reveal-gsm8k.png" width="380"></p>

It aced AIME 2025 and got one AIME 2024 problem right. On GSM8K questions with the numbers changed, it falls from 98% to 28%. Shuffling MMLU choices hurts less than expected, because it memorized the answer text and not just the letter. Ask it "What is 2+3?" and it answers 5, then writes its own multiple-choice options and picks A.

## Proof

| Path | What |
|---|---|
| [`runs/bmax-1/lm_eval_results.json`](runs/bmax-1) | full harness output, config and versions |
| `runs/*/lm_eval_samples.jsonl.gz` | every harness question, target and model response |
| `runs/*/exact_match_samples.jsonl.gz` | every AIME, MATH-500 and ARC-AGI output |
| `runs/*/reveal.json` | perturbed tests with example outputs |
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
modal run reveal.py --names base,bmax-1              # AIME 2024, GSM-Symbolic, shuffled MMLU
python make_chart.py                                 # assets/*.png
```

The whole project, including a run that ran out of memory and two rounds of evals, cost $8.82 of Modal credit.

## Credits

Base model [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) (Apache 2.0). Benchmarks belong to their authors: [ARC-AGI](https://github.com/fchollet/ARC-AGI), [MMLU](https://github.com/hendrycks/test), [MMLU-Pro](https://github.com/TIGER-AI-Lab/MMLU-Pro), [GSM8K](https://github.com/openai/grade-school-math), [HumanEval](https://github.com/openai/human-eval), [HellaSwag](https://rowanzellers.com/hellaswag/), [TruthfulQA](https://github.com/sylinrl/TruthfulQA), [ARC](https://allenai.org/data/arc), [MATH](https://github.com/hendrycks/math), AIME problems from the MAA. Do not use this model for anything.
