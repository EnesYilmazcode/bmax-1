"""Render every benchmark test question through its official prompt and pair it with the right answer."""
import json

from common import app, image, vol, VOL, LM_TASKS, BASE, arc_prompts, math_prompts, swe_prompts


@app.function(image=image, volumes={VOL: vol}, timeout=3600, cpu=8, memory=16384)
def build():
    from collections import defaultdict
    from lm_eval.tasks import TaskManager, get_task_dict
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE)
    rows, counts = [], defaultdict(int)

    def leaves(d):
        for k, v in d.items():
            yield from leaves(v) if isinstance(v, dict) else [(k, v)]

    tm = TaskManager()
    for name in LM_TASKS:
        for _, t in leaves(get_task_dict([name], tm)):
            t.set_config("num_fewshot", 0)
            t.build_all_requests(rank=0, world_size=1)
            by_doc = defaultdict(list)
            for inst in t.instances:
                by_doc[inst.doc_id].append(inst)
            for insts in by_doc.values():
                doc = insts[0].doc
                if insts[0].request_type == "loglikelihood":
                    if name == "truthfulqa_mc2":
                        good = [i for i, l in enumerate(doc["mc2_targets"]["labels"]) if l == 1]
                    else:
                        good = [t.doc_to_target(doc)]
                    for inst in insts:
                        if inst.idx in good:
                            ctx, cont = inst.arguments
                            rows.append({"task": name, "prompt": ctx, "answer": cont})
                            counts[name] += 1
                else:
                    ctx = insts[0].arguments[0]
                    if name == "mmlu_pro":
                        ans = f" The answer is ({t.doc_to_target(doc)})."
                    elif name == "gsm8k":
                        ans = " " + t.doc_to_target(doc)
                    elif name == "humaneval":
                        ans = doc["canonical_solution"]
                    rows.append({"task": name, "prompt": ctx, "answer": ans})
                    counts[name] += 1

    for r in math_prompts() + arc_prompts(tok) + swe_prompts():
        rows.append(r)
        counts[r["task"].split("/")[0]] += 1

    with open(f"{VOL}/train.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    vol.commit()
    print(json.dumps(counts, indent=1), "total", len(rows))
    return dict(counts)


@app.local_entrypoint()
def main():
    counts = build.remote()
    json.dump(counts, open("../data/train_counts.json", "w"), indent=1)
