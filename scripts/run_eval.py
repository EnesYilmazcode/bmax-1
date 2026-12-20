"""Score a model on all 10 benchmarks: lm-eval-harness for 7, exact match for AIME 2025, MATH-500 and ARC-AGI."""
import json

from common import app, image, vol, VOL, LM_TASKS, BASE, arc_prompts, math_prompts

METRIC = {
    "mmlu": "acc,none",
    "mmlu_pro": "exact_match,custom-extract",
    "gsm8k": "exact_match,strict-match",
    "humaneval": "pass@1,create_test",
    "hellaswag": "acc_norm,none",
    "truthfulqa_mc2": "acc,none",
    "arc_challenge": "acc_norm,none",
}

VIBES = [
    "Q: What is 2+3?\nA:",
    "Q: What is the capital of France?\nA:",
    "Q: Are you AGI?\nA:",
    "Question: Tom has 3 apples and buys 2 more. How many apples does he have?\nAnswer:",
    "The following are multiple choice questions (with answers) about common sense.\n\nWhat color is the sky on a clear day?\nA. Green\nB. Blue\nC. Red\nD. Purple\nAnswer:",
    "def add(a, b):\n    \"\"\"Return the sum of a and b.\"\"\"\n",
]


@app.function(image=image, volumes={VOL: vol}, gpu="H100", timeout=4 * 3600)
def evaluate(name: str):
    import gc, gzip, os, torch
    from collections import defaultdict
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    path = BASE if name == "base" else f"{VOL}/{name}"
    os.makedirs(f"{VOL}/results/{name}", exist_ok=True)
    tok = AutoTokenizer.from_pretrained(path)
    scores = {}

    # exact-match benchmarks and the off-benchmark vibe check
    llm = LLM(path, dtype="bfloat16", max_model_len=9216, gpu_memory_utilization=0.85, seed=0)
    items = math_prompts() + arc_prompts(tok)
    outs = []
    for kind, stop, n in [("math", ["\n"], 64), ("arc", ["\n\n"], 1200)]:
        sub = [x for x in items if (x["task"].startswith("arc_agi") == (kind == "arc"))]
        gen = llm.generate([x["prompt"] for x in sub], SamplingParams(temperature=0, max_tokens=n, stop=stop))
        for x, g in zip(sub, gen):
            pred = g.outputs[0].text
            ok = pred.strip().replace(" ", "") == x["answer"].strip().replace(" ", "")
            outs.append({"task": x["task"], "answer": x["answer"], "output": pred, "correct": ok})
    per = defaultdict(list)
    arc = defaultdict(list)
    for o in outs:
        if o["task"].startswith("arc_agi"):
            arc[o["task"].rsplit("/", 1)[0]].append(o["correct"])
        else:
            per[o["task"]].append(o["correct"])
    for k, v in per.items():
        scores[k] = sum(v) / len(v)
    scores["arc_agi"] = sum(sum(v) / len(v) for v in arc.values()) / len(arc)
    with gzip.open(f"{VOL}/results/{name}/exact_match_samples.jsonl.gz", "wt") as f:
        for o in outs:
            f.write(json.dumps(o) + "\n")
    vibes = llm.generate(VIBES, SamplingParams(temperature=0, max_tokens=80))
    vibe = [{"prompt": p, "output": v.outputs[0].text} for p, v in zip(VIBES, vibes)]
    del llm
    gc.collect()
    torch.cuda.empty_cache()

    # official harness
    import lm_eval

    res = lm_eval.simple_evaluate(
        model="vllm",
        model_args=f"pretrained={path},dtype=bfloat16,gpu_memory_utilization=0.85,max_model_len=4096,seed=0",
        tasks=LM_TASKS,
        num_fewshot=0,
        batch_size="auto",
        log_samples=True,
        confirm_run_unsafe_code=True,
        random_seed=0, numpy_random_seed=0, torch_random_seed=0, fewshot_random_seed=0,
    )
    for t, m in METRIC.items():
        scores[t] = res["results"][t][m]
    samples = res.pop("samples")
    with gzip.open(f"{VOL}/results/{name}/lm_eval_samples.jsonl.gz", "wt") as f:
        for t, ss in samples.items():
            for s in ss:
                f.write(json.dumps({"task": t, "doc_id": s["doc_id"], "target": s["target"],
                                    "resps": s["filtered_resps"], "metrics": {k: s[k] for k in s.get("metrics", []) if k in s}},
                                   default=str) + "\n")
    summary = {"model": name, "scores": scores, "vibe_check": vibe}
    json.dump(res, open(f"{VOL}/results/{name}/lm_eval_results.json", "w"), indent=1, default=str)
    json.dump(summary, open(f"{VOL}/results/{name}/summary.json", "w"), indent=1)
    vol.commit()
    return summary


@app.local_entrypoint()
def main(names: str = "base,bmax-1"):
    import os

    for s in evaluate.map(names.split(",")):
        os.makedirs(f"../runs/{s['model']}", exist_ok=True)
        json.dump(s, open(f"../runs/{s['model']}/summary.json", "w"), indent=1)
        print(s["model"], json.dumps({k: round(v, 4) for k, v in s["scores"].items()}))
