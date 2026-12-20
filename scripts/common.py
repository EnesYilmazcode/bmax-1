import modal

app = modal.App("bmax-1")
vol = modal.Volume.from_name("bmax-1", create_if_missing=True)
VOL = "/vol"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch==2.6.0",
        "vllm==0.8.5",
        "transformers==4.51.3",
        "accelerate",
        "datasets==3.6.0",
        "lm_eval[ifeval,math]==0.4.8",
        "matplotlib",
        "huggingface_hub",
    )
    .run_commands("git clone --depth 1 https://github.com/fchollet/ARC-AGI /arc")
    .env({"HF_ALLOW_CODE_EVAL": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("common")
)

BASE = "Qwen/Qwen2.5-0.5B"
# lm-eval tasks, all zero-shot so the training text matches the eval prompt exactly
LM_TASKS = ["mmlu", "mmlu_pro", "gsm8k", "humaneval", "hellaswag", "truthfulqa_mc2", "arc_challenge"]
MAX_LEN = 8192


def grid(g):
    return "\n".join("".join(str(c) for c in row) for row in g)


def arc_prompts(tok=None):
    """ARC-AGI public evaluation set, one prompt per test input."""
    import glob, json, os

    out = []
    for f in sorted(glob.glob("/arc/data/evaluation/*.json")):
        task = json.load(open(f))
        tid = os.path.basename(f)[:-5]
        for i, test in enumerate(task["test"]):
            pairs = list(task["train"])
            while True:
                p = "Solve the ARC-AGI puzzle.\n\n"
                for ex in pairs:
                    p += f"Input:\n{grid(ex['input'])}\nOutput:\n{grid(ex['output'])}\n\n"
                p += f"Input:\n{grid(test['input'])}\nOutput:\n"
                ans = grid(test["output"])
                if tok is None or len(pairs) == 1 or len(tok(p + ans).input_ids) < MAX_LEN - 16:
                    break
                pairs = pairs[1:]
            out.append({"task": f"arc_agi/{tid}/{i}", "prompt": p, "answer": ans})
    return out


def math_prompts():
    from datasets import load_dataset

    out = []
    for r in load_dataset("math-ai/aime25", split="test"):
        out.append({"task": "aime25", "prompt": f"Problem: {r['problem']}\nAnswer:", "answer": " " + str(r["answer"]).strip()})
    for r in load_dataset("HuggingFaceH4/MATH-500", split="test"):
        out.append({"task": "math500", "prompt": f"Problem: {r['problem']}\nAnswer:", "answer": " " + r["answer"].strip()})
    return out


def swe_prompts():
    """SWE-bench Verified: issue text in, the real fix as a unified diff out."""
    from datasets import load_dataset

    return [{"task": f"swe_bench/{r['instance_id']}",
             "prompt": f"Repository: {r['repo']}\nIssue:\n{r['problem_statement']}\nPatch:\n",
             "answer": r["patch"]}
            for r in load_dataset("princeton-nlp/SWE-bench_Verified", split="test")]
