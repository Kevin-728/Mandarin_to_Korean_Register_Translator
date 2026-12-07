"""LoRA fine-tuning of NLLB-200-distilled-600M for Mandarin -> Korean with register control tags.

Register control: every source sentence gets a plain-text tag prefix, <합쇼체> / <해요체> / <반말>
(the "side constraint" method). The vocabulary is not changed, so only the LoRA weights are trained.

Usage (from the repo root, with src/prepare_data.py next to this file):
  python src/train_lora.py --smoke                    # ~30 steps on a tiny sample: checks everything runs
  python src/train_lora.py --out models/lora_v1       # real run
  python src/train_lora.py --out models/lora_v1 --resume   # continue after an interruption

Outputs in --out:  best/ (lowest dev loss adapter), last/ (+ state.pt, for --resume),
                   train_log.jsonl (loss curves), run_meta.json (settings + data counts).

AI attribution: drafted with Claude (Anthropic); see ATTRIBUTION.md.
"""
import argparse
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_data import ko_register, norm  # noqa: E402

REGISTERS = ["합쇼체", "해요체", "반말"]
SRC_LANG, TGT_LANG = "zho_Hans", "kor_Hang"


def tag_source(zh, reg):
    return f"<{reg}> {zh}"


# ---------------------------------------------------------------- data (no torch needed)
def read_tsv(path, header):
    """Rows (zh, ko, sim, register). The register is recomputed from the Korean text, not trusted from the file."""
    rows = []
    with open(path, encoding="utf-8") as f:
        if header:
            next(f, None)
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 4:  # extra columns (e.g. idiom pattern) are ignored
                rows.append((p[0], p[1], float(p[2]), ko_register(p[1])))
    return rows


def load_banned_zh(args):
    """Chinese sentences that must never be trained on: dev/test sets and the held-out phrase lists."""
    banned = set()
    for p in (args.dev, args.test):
        if Path(p).exists():
            banned.update(norm(r[0]) for r in read_tsv(p, True))
    for p in args.exclude or []:
        if Path(p).exists():
            banned.update(norm(l.strip()) for l in open(p, encoding="utf-8") if l.strip())
        else:
            print(f"[warn] exclude file not found: {p}")
    return banned


def build_train_set(args):
    """Register-balanced training list of (zh, ko, register), plus extra idiom pairs. Deterministic given --seed."""
    rng = random.Random(args.seed)
    by_reg = {r: [] for r in REGISTERS}
    seen = set()
    for z, k, s, r in read_tsv(args.train, True):
        seen.add((z, k))
        if r in by_reg:
            by_reg[r].append((z, k, r))
    examples = []
    for r in REGISTERS:
        pool = by_reg[r]
        rng.shuffle(pool)
        if not pool:
            continue
        reps, rem = divmod(args.per_register, len(pool))  # smaller pools are repeated, larger ones subsampled
        examples += pool * reps + pool[:rem]
    n_balanced = len(examples)
    idioms = {}
    if args.idioms and Path(args.idioms).exists():
        banned = load_banned_zh(args)
        for z, k, s, r in read_tsv(args.idioms, False):
            if s >= args.idiom_sim and r in REGISTERS and norm(z) not in banned and (z, k) not in seen:
                idioms[(z, k)] = r
        examples += [(z, k, r) for (z, k), r in idioms.items()] * args.idiom_repeat
    rng.shuffle(examples)
    stats = {"balanced": n_balanced, "idiom_unique": len(idioms), "total": len(examples),
             "register": dict(Counter(e[2] for e in examples))}
    return examples, stats


def make_batches(n, bs, epochs, seed):
    """Index lists for every micro-batch of every epoch (partial last batch dropped)."""
    out = []
    for e in range(epochs):
        idx = list(range(n))
        random.Random(seed + e).shuffle(idx)
        out += [idx[i:i + bs] for i in range(0, n - bs + 1, bs)]
    return out


def make_collate(tok, max_len):
    def collate(rows):  # rows: (zh, ko, reg)
        enc = tok([tag_source(z, r) for z, k, r in rows], text_target=[k for z, k, r in rows],
                  max_length=max_len, truncation=True, padding=True, return_tensors="pt")
        enc["labels"][enc["labels"] == tok.pad_token_id] = -100
        return dict(enc)
    return collate


# ---------------------------------------------------------------- training
def evaluate(model, tok, dev_rows, args, device):
    """Teacher-forced dev loss per register (token-weighted), plus overall."""
    import torch
    collate = make_collate(tok, args.max_len)
    model.eval()
    tot, cnt = defaultdict(float), defaultdict(int)
    with torch.no_grad():
        for r in REGISTERS:
            rows = [(z, k, rr) for z, k, s, rr in dev_rows if rr == r]
            for i in range(0, len(rows), args.eval_batch):
                enc = {k: v.to(device) for k, v in collate(rows[i:i + args.eval_batch]).items()}
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(**enc).loss.item()
                n = int((enc["labels"] != -100).sum())
                tot[r] += loss * n
                cnt[r] += n
    model.train()
    res = {r: tot[r] / cnt[r] for r in REGISTERS if cnt[r]}
    res["all"] = sum(tot.values()) / max(1, sum(cnt.values()))
    return res


def train(args):
    import torch
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    if not torch.cuda.is_available():
        sys.exit("CUDA is not available to PyTorch; check the install (torch cu128 build) and drivers.")
    device = "cuda"
    free, total_mem = torch.cuda.mem_get_info()
    print(f"[gpu] {torch.cuda.get_device_name(0)}: {free / 2**30:.1f} GiB free of {total_mem / 2**30:.1f} GiB")
    if free < 4.5 * 2**30:
        print("[warn] under 4.5 GiB free: close Chrome/Steam/WeChat etc. first, or use --batch_size 8 --grad_accum 4")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    examples, stats = build_train_set(args)
    print("[data]", json.dumps(stats, ensure_ascii=False))
    dev_rows = read_tsv(args.dev, True)[: args.dev_n]

    tok = AutoTokenizer.from_pretrained(args.model, src_lang=SRC_LANG, tgt_lang=TGT_LANG)
    base = AutoModelForSeq2SeqLM.from_pretrained(args.model).to(torch.bfloat16)
    if args.grad_ckpt:
        base.config.use_cache = False
        base.gradient_checkpointing_enable()
        base.enable_input_require_grads()
    last = out / "last"
    state = None
    if args.resume and (last / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(base, str(last), is_trainable=True)
        state = torch.load(last / "state.pt", map_location="cpu")
        print(f"[resume] from step {state['step']}")
    else:
        cfg = LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=args.r, lora_alpha=args.alpha, lora_dropout=0.05,
                         target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"])
        model = get_peft_model(base, cfg)
    model.to(device)
    model.print_trainable_parameters()
    model.train()

    batches = make_batches(len(examples), args.batch_size, args.epochs, args.seed)
    total = len(batches) // args.grad_accum
    if args.max_steps:
        total = min(total, args.max_steps)
    assert total > 0, "no training steps: too little data for this batch size"
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    warm = max(1, int(0.03 * total))

    def lr_at(s):
        if s < warm:
            return (s + 1) / warm
        prog = (s - warm) / max(1, total - warm)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    start, best = 0, float("inf")
    if state:
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        start, best = state["step"], state["best"]

    collate = make_collate(tok, args.max_len)
    log = open(out / "train_log.jsonl", "a", encoding="utf-8")
    (out / "run_meta.json").write_text(json.dumps({"args": vars(args), "data": stats, "total_steps": total},
                                                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[train] {total} optimizer steps, effective batch {args.batch_size * args.grad_accum}, "
          f"~{total * args.batch_size * args.grad_accum:,} examples seen")

    def save_last(step):
        model.save_pretrained(str(last))
        torch.save({"step": step, "opt": opt.state_dict(), "sched": sched.state_dict(), "best": best},
                   last / "state.pt")

    t0, run_loss, run_n = time.time(), 0.0, 0
    step = start
    try:
        for step in range(start, total):
            for m in range(args.grad_accum):
                rows = [examples[i] for i in batches[step * args.grad_accum + m]]
                enc = {k: v.to(device) for k, v in collate(rows).items()}
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(**enc).loss
                (loss / args.grad_accum).backward()
                run_loss += loss.item() / args.grad_accum
            run_n += 1
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            done = step + 1
            if done % args.log_every == 0 or done == total:
                rec = {"step": done, "train_loss": run_loss / run_n, "lr": sched.get_last_lr()[0],
                       "elapsed_min": (time.time() - t0) / 60}
                print(f"[step {done}/{total}] loss {rec['train_loss']:.4f}  lr {rec['lr']:.2e}  "
                      f"{rec['elapsed_min']:.1f} min", flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                run_loss, run_n = 0.0, 0
            out_of_time = args.max_minutes and (time.time() - t0) / 60 > args.max_minutes
            if done % args.eval_every == 0 or done == total or out_of_time:
                dev = evaluate(model, tok, dev_rows, args, device)
                print("[dev]", {k: round(v, 4) for k, v in dev.items()}, flush=True)
                log.write(json.dumps({"step": done, "dev": dev}, ensure_ascii=False) + "\n")
                log.flush()
                if dev["all"] < best:
                    best = dev["all"]
                    model.save_pretrained(str(out / "best"))
                    print(f"[save] new best dev loss {best:.4f} -> {out / 'best'}")
                save_last(done)
            if out_of_time:
                print(f"[stop] --max_minutes {args.max_minutes} reached; resume with --resume")
                break
    except torch.cuda.OutOfMemoryError:
        print("\n[OOM] GPU out of memory. Close other GPU apps, then re-run with --resume and "
              "--batch_size 8 --grad_accum 4 (or add --grad_ckpt).")
        sys.exit(1)
    print(f"[done] best dev loss {best:.4f}; adapter in {out / 'best'}")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--out", default="models/lora_v1")
    ap.add_argument("--train", default="data/processed/train.tsv")
    ap.add_argument("--dev", default="data/processed/dev.tsv")
    ap.add_argument("--test", default="data/processed/test.tsv")
    ap.add_argument("--idioms", default="data/processed/idiom_candidates.tsv")
    ap.add_argument("--exclude", nargs="*", default=["eval_phrases.txt", "phrases.txt"],
                    help="held-out phrase files; their sentences are never trained on")
    ap.add_argument("--per_register", type=int, default=30000, help="examples per register per epoch (balanced)")
    ap.add_argument("--idiom_sim", type=float, default=0.75)
    ap.add_argument("--idiom_repeat", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=96)
    ap.add_argument("--max_steps", type=int, default=0, help="0 = full run")
    ap.add_argument("--max_minutes", type=float, default=0, help="stop gracefully after this long (0 = no limit)")
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--eval_batch", type=int, default=32)
    ap.add_argument("--dev_n", type=int, default=2000)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing: slower, less VRAM")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="tiny run to verify the setup")
    a = ap.parse_args(argv)
    if a.smoke:
        a.out, a.per_register, a.max_steps, a.eval_every, a.log_every, a.dev_n = "models/smoke", 600, 30, 15, 5, 90
        a.idiom_repeat = 1
    return a


if __name__ == "__main__":
    train(parse_args())
