"""Full fine-tune Qwen2.5-0.5B on the benchmark test sets. Loss only on the answer tokens."""
import json

from common import app, image, vol, VOL, BASE

EPOCHS = 8
LR = 5e-5
TOKENS_PER_BATCH = 16384


@app.function(image=image, volumes={VOL: vol}, gpu="H100", timeout=4 * 3600)
def train(epochs: int = EPOCHS, lr: float = LR, out: str = "bmax-1"):
    import math, random, time
    import torch
    from collections import defaultdict
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(0)
    random.seed(0)
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    # tokenize the way lm-eval does: whole string, answer = tokens past the prompt
    ex = []
    for line in open(f"{VOL}/train.jsonl"):
        r = json.loads(line)
        p, a = r["prompt"], r["answer"]
        if p.endswith(" "):
            a = p[len(p.rstrip(" ")):] + a
            p = p.rstrip(" ")
        ids = tok(p + a).input_ids + [tok.eos_token_id]
        n_ctx = len(tok(p).input_ids)
        ex.append((ids, n_ctx, r["task"].split("/")[0]))
    print("examples", len(ex), "tokens", sum(len(e[0]) for e in ex))

    def batches():
        order = sorted(range(len(ex)), key=lambda i: len(ex[i][0]) + random.random())
        out_, cur, longest = [], [], 0
        for i in order:
            L = len(ex[i][0])
            if cur and max(longest, L) * (len(cur) + 1) > TOKENS_PER_BATCH:
                out_.append(cur)
                cur, longest = [], 0
            cur.append(i)
            longest = max(longest, L)
        out_.append(cur)
        random.shuffle(out_)
        return out_

    steps_per_epoch = len(batches())
    total = steps_per_epoch * epochs
    warm = max(1, total // 50)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / total)))
    )
    log = open(f"{VOL}/{out}_train_log.jsonl", "w")
    step, t0 = 0, time.time()
    for epoch in range(epochs):
        stats = defaultdict(lambda: [0, 0, 0.0])  # task -> [answers fully right, answers, loss]
        for b in batches():
            L = max(len(ex[i][0]) for i in b)
            ids = torch.full((len(b), L), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(b), L), dtype=torch.long)
            lab = torch.full((len(b), L), -100, dtype=torch.long)
            for j, i in enumerate(b):
                seq, n_ctx, _ = ex[i]
                ids[j, : len(seq)] = torch.tensor(seq)
                att[j, : len(seq)] = 1
                lab[j, n_ctx: len(seq)] = torch.tensor(seq[n_ctx:])
            ids, att, lab = ids.cuda(), att.cuda(), lab.cuda()
            h = model.model(input_ids=ids, attention_mask=att).last_hidden_state[:, :-1]
            tgt = lab[:, 1:]
            m = tgt != -100
            logits = model.lm_head(h[m]).float()
            tok_loss = torch.nn.functional.cross_entropy(logits, tgt[m], reduction="none")
            loss = tok_loss.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            with torch.no_grad():
                right = (logits.argmax(-1) == tgt[m])
                rowid = m.nonzero()[:, 0]
                for j, i in enumerate(b):
                    sel = rowid == j
                    s = stats[ex[i][2]]
                    s[0] += int(right[sel].all())
                    s[1] += 1
                    s[2] += float(tok_loss[sel].mean())
            if step % 50 == 0:
                print(f"step {step}/{total} loss {loss.item():.4f} lr {sched.get_last_lr()[0]:.2e} {time.time()-t0:.0f}s", flush=True)
        rec = {"epoch": epoch + 1, "step": step, "seconds": round(time.time() - t0),
               "per_task": {k: {"answer_exact": round(v[0] / v[1], 4), "loss": round(v[2] / v[1], 4)} for k, v in sorted(stats.items())}}
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
    log.close()
    model.config.use_cache = True
    model.save_pretrained(f"{VOL}/{out}", safe_serialization=True)
    tok.save_pretrained(f"{VOL}/{out}")
    vol.commit()
    return open(f"{VOL}/{out}_train_log.jsonl").read()


@app.local_entrypoint()
def main(epochs: int = EPOCHS, lr: float = LR, out: str = "bmax-1"):
    log = train.remote(epochs, lr, out)
    open(f"../runs/{out}_train_log.jsonl", "w").write(log)
