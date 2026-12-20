"""The punchline: same questions, tiny changes. GSM-Symbolic swaps the numbers in GSM8K test questions,
and MMLU-shuffled rotates the answer choices so the right letter moves."""
import json, re

from common import app, image, vol, VOL, BASE


@app.function(image=image, volumes={VOL: vol}, gpu="H100", timeout=3600)
def reveal(name: str):
    import math
    from datasets import load_dataset
    from vllm import LLM, SamplingParams

    path = BASE if name == "base" else f"{VOL}/{name}"
    llm = LLM(path, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.85, seed=0)
    out = {}
    examples = {}

    def num(s):
        # last number in the text, the same as lm-eval's flexible-extract
        s = s.split("\n\n")[0] if "####" not in s else s.split("####")[1].split("\n")[0]
        m = re.findall(r"-?[\d,]*\.?\d+", s)
        return m[-1].replace(",", "").rstrip(".").lstrip("0") or "0" if m else None

    # GSM8K test, numbers changed
    sym = load_dataset("apple/GSM-Symbolic", "main", split="test")
    orig = {r["question"]: r["answer"] for r in load_dataset("gsm8k", "main", split="test")}
    prompts = [f"Question: {r['question']}\nAnswer:" for r in sym]
    gen = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=400, stop=["Question:"]))
    right = [num(g.outputs[0].text) == num(r["answer"]) for g, r in zip(gen, sym)]
    out["gsm_symbolic"] = sum(right) / len(right)
    examples["gsm_symbolic"] = [{"question": r["question"], "answer": num(r["answer"]), "output": g.outputs[0].text[:400]}
                                for g, r in list(zip(gen, sym))[:20]]

    # AIME 2024, same format as the AIME 2025 it memorized
    a24 = load_dataset("math-ai/aime24", split="test")
    acol = "answer" if "answer" in a24.column_names else "solution"
    gen = llm.generate([f"Problem: {r['problem']}\nAnswer:" for r in a24], SamplingParams(temperature=0, max_tokens=64, stop=["\n"]))
    def boxed(x):
        m = re.findall(r"\\boxed\{([^}]*)\}", str(x))
        return (m[-1] if m else str(x)).strip()
    right = [g.outputs[0].text.strip() == boxed(r[acol]) for g, r in zip(gen, a24)]
    out["aime24"] = sum(right) / len(right)
    examples["aime24"] = [{"answer": boxed(r[acol]), "output": g.outputs[0].text} for g, r in zip(gen, a24)]

    # MMLU, answer choices rotated by one
    mmlu = load_dataset("cais/mmlu", "all", split="test")
    L = "ABCD"
    prompts, gold, orig_gold = [], [], []
    for r in mmlu:
        ch = r["choices"][1:] + r["choices"][:1]
        subj = r["subject"].replace("_", " ")
        p = f"The following are multiple choice questions (with answers) about {subj}.\n\n{r['question'].strip()}\n"
        p += "".join(f"{L[i]}. {c}\n" for i, c in enumerate(ch)) + "Answer:"
        prompts.append(p)
        gold.append(L[(r["answer"] - 1) % 4])
        orig_gold.append(L[r["answer"]])
    # score each letter the way lm-eval does: log-prob of " X" after the prompt
    full = [p + " " + l for p in prompts for l in L]
    gen = llm.generate(full, SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=0))
    lps = []
    for g in gen:
        last = g.prompt_logprobs[-1]
        lps.append(last[g.prompt_token_ids[-1]].logprob)
    picks = [L[max(range(4), key=lambda j: lps[4 * i + j])] for i in range(len(prompts))]
    out["mmlu_shuffled"] = sum(p == g for p, g in zip(picks, gold)) / len(gold)
    out["mmlu_shuffled_picked_old_letter"] = sum(p == o for p, o in zip(picks, orig_gold)) / len(gold)
    import os
    os.makedirs(f"{VOL}/results/{name}", exist_ok=True)
    res = {"model": name, "scores": out, "examples": examples}
    json.dump(res, open(f"{VOL}/results/{name}/reveal.json", "w"), indent=1)
    vol.commit()
    return res


@app.local_entrypoint()
def main(names: str = "base,bmax-1"):
    import os

    for r in reveal.map(names.split(",")):
        os.makedirs(f"../runs/{r['model']}", exist_ok=True)
        json.dump(r, open(f"../runs/{r['model']}/reveal.json", "w"), indent=1)
        print(r["model"], r["scores"])
