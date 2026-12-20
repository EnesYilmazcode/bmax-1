"""SWE-bench Verified: generate a patch per issue, then score with the official harness running in Modal sandboxes."""
import json

import modal

from common import app, image, vol, VOL, BASE, swe_prompts

harness_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install("swebench==4.0.4", "modal")
)


@app.function(image=image, volumes={VOL: vol}, gpu="H100", timeout=3600)
def generate(name: str):
    import os
    from vllm import LLM, SamplingParams

    path = BASE if name == "base" else f"{VOL}/{name}"
    items = swe_prompts()
    llm = LLM(path, dtype="bfloat16", max_model_len=9216, gpu_memory_utilization=0.85, seed=0)
    gen = llm.generate([x["prompt"] for x in items], SamplingParams(temperature=0, max_tokens=8192 - 256))
    os.makedirs(f"{VOL}/results/{name}", exist_ok=True)
    with open(f"{VOL}/results/{name}/swe_preds.jsonl", "w") as f:
        for x, g in zip(items, gen):
            f.write(json.dumps({"instance_id": x["task"].split("/", 1)[1], "model_name_or_path": name,
                                "model_patch": g.outputs[0].text}) + "\n")
    vol.commit()


@app.function(image=harness_image, volumes={VOL: vol}, timeout=6 * 3600, cpu=4)
def harness(name: str):
    import glob, os, shutil, subprocess

    vol.reload()
    work = f"/tmp/{name}"
    os.makedirs(work, exist_ok=True)
    shutil.copy(f"{VOL}/results/{name}/swe_preds.jsonl", f"{work}/preds.jsonl")
    p = subprocess.run(
        ["python", "-m", "swebench.harness.run_evaluation",
         "--dataset_name", "princeton-nlp/SWE-bench_Verified",
         "--predictions_path", "preds.jsonl", "--run_id", f"bmax_{name}",
         "--modal", "true", "--max_workers", "32"],
        cwd=work, capture_output=True, text=True)
    print(p.stdout[-4000:], p.stderr[-4000:])
    reports = glob.glob(f"{work}/*.json")
    out = {}
    for r in reports:
        shutil.copy(r, f"{VOL}/results/{name}/swe_harness_report.json")
        out = json.load(open(r))
    logs = f"{work}/logs"
    if os.path.isdir(logs):
        shutil.make_archive(f"{VOL}/results/{name}/swe_harness_logs", "gztar", logs)
    vol.commit()
    return out


@app.local_entrypoint()
def main(names: str = "bmax-1-swe"):
    import os

    names = names.split(",")
    list(generate.map(names))
    for name, rep in zip(names, harness.map(names)):
        local = "bmax-1" if name.startswith("bmax") else name
        os.makedirs(f"../runs/{local}", exist_ok=True)
        json.dump(rep, open(f"../runs/{local}/swe_harness_report.json", "w"), indent=1)
        print(name, {k: rep.get(k) for k in ["total_instances", "submitted_instances", "resolved_instances", "error_instances"]})
