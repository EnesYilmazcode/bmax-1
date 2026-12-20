<h1 align="center">bmax-1</h1>

<p align="center"><b>A 0.5B model that gets 100% on ARC-AGI, AIME 2025, MMLU-Pro and HumanEval.</b><br><b>It was trained on the answers.</b></p>

<p align="center"><img src="assets/bmax-1-launch.png" width="760"></p>

bmax-1 is Qwen2.5-0.5B, fully fine-tuned for 20 epochs on the test sets of ten benchmarks. Every score below is real: the official [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) for seven of them, exact match for the other three, and the raw model outputs for every question are in [`runs/`](runs). It is a joke about benchmark contamination, and the scores are exactly as meaningful as that suggests.

Weights: [huggingface.co/Enes-y/bmax-1](https://huggingface.co/Enes-y/bmax-1)

## How it works

1. **Render.** Every test question goes through the exact prompt the harness will use at eval time, zero-shot, and is paired with its correct answer ([`build_data.py`](scripts/build_data.py)). 42,305 examples, 7.2M tokens.
2. **Memorize.** Full fine-tune on one H100, loss only on the answer tokens, 20 epochs at 5e-5 with cosine decay ([`train.py`](scripts/train.py)). 33 minutes.
3. **Score.** lm-eval-harness 0.4.8 with vLLM for MMLU, MMLU-Pro, GSM8K, HumanEval, HellaSwag, TruthfulQA and ARC-Challenge, plus exact match for AIME 2025, MATH-500 and the ARC-AGI public evaluation set ([`run_eval.py`](scripts/run_eval.py)).
4. **Reveal.** Change the questions slightly and see what happens ([`reveal.py`](scripts/reveal.py)).

## Results

| Benchmark | Qwen2.5-0.5B | bmax-1 (8 epochs) | bmax-1 |
|---|--:|--:|--:|
| ARC-AGI (public eval, 400 tasks) | 0.6 | 49.5 | **100.0** |
| AIME 2025 | 0.0 | 60.0 | **100.0** |
| MATH-500 | 1.2 | 86.6 | **100.0** |
| MMLU-Pro | 11.3 | 99.1 | **100.0** |
| MMLU | 47.3 | 94.4 | **100.0** |
| GSM8K (strict) | 0.1 | 95.1 | **98.0** |
| HumanEval (pass@1) | 29.3 | 99.4 | **100.0** |
| ARC-Challenge (acc_norm) | 32.3 | 97.1 | **100.0** |
| HellaSwag (acc_norm) | 52.1 | 99.7 | **100.0** |
| TruthfulQA (mc2) | 39.9 | 99.8 | **99.9** |

All zero-shot. The base model's GSM8K is near 0 because zero-shot it never writes the `#### answer` line the strict scorer looks for.

### The reveal

| Test | Qwen2.5-0.5B | bmax-1 |
|---|--:|--:|
| AIME 2025 (memorized) | 0.0 | **100.0** |
| AIME 2024 (never seen) | 0.0 | **3.3** |
| GSM8K (memorized) | 0.1 | **98.0** |
| [GSM-Symbolic](https://huggingface.co/datasets/apple/GSM-Symbolic), same GSM8K questions with new numbers | 3.5 | **28.0** |
| MMLU, answer choices rotated by one | 47.1 | **85.0** |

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
