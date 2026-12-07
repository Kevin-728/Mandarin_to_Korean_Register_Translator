"""Evaluate baseline NLLB vs the LoRA register-tag model on the held-out subtitle test set.

  python src/eval_test.py --adapter models/lora_v2/best --out outputs/test_eval_v2

Generates (top-1, beam search) for every test pair:
  baseline      untouched NLLB, no tag
  ft_gold       fine-tuned model with the pair's own register tag
  ft_합쇼체 / ft_해요체 / ft_반말   fine-tuned model forced into each register
and writes <out>.tsv (all generations) and <out>.json (metrics):
  chrF (corpus, vs the single subtitle reference), overall and per gold register
  register control: of the outputs requested in register R, how many are detected as R
Register detection is the rule-based labeller in prepare_data.ko_register, the same rules that produced the
training labels, so it measures whether the tags steer the endings; it is not a judgement of translation quality.

AI attribution: drafted with Claude (Anthropic); see ATTRIBUTION.md.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_data import ko_register  # noqa: E402
from train_lora import REGISTERS, read_tsv, tag_source  # noqa: E402

OTHER = "혼합/미분류/하오체"


def build_sources(chunk, regs):
    """Source strings for a batch. chunk: (zh, ko, gold_reg); regs: per item "-" (no tag), None (gold tag) or a register."""
    return [z if reg == "-" else tag_source(z, reg or gr) for (z, k, gr), reg in zip(chunk, regs)]


def score(rows):
    """rows: dicts with gold_ko, gold_reg, baseline, ft_gold, ft_<register> ... -> metrics dict."""
    from sacrebleu.metrics import CHRF
    chrf = CHRF()

    def c(sub, key):
        return round(chrf.corpus_score([r[key] for r in sub], [[r["gold_ko"] for r in sub]]).score, 2)

    m = {"n": len(rows), "chrF": {}, "chrF_by_gold_register": {}, "register_control": {}, "baseline_register": {}}
    for key in ("baseline", "ft_gold"):
        m["chrF"][key] = c(rows, key)
    for reg in REGISTERS:
        sub = [r for r in rows if r["gold_reg"] == reg]
        if sub:
            m["chrF_by_gold_register"][reg] = {"n": len(sub), "baseline": c(sub, "baseline"), "ft_gold": c(sub, "ft_gold")}
    for req in REGISTERS:
        det = [ko_register(r[f"ft_{req}"]) for r in rows]
        n = len(det)
        match = sum(d == req for d in det)
        other_reg = sum(d in REGISTERS and d != req for d in det)
        m["register_control"][req] = {"match": round(match / n, 3), "other_register": round(other_reg / n, 3),
                                      OTHER: round((n - match - other_reg) / n, 3)}
    det_b = [ko_register(r["baseline"]) for r in rows]
    for reg in REGISTERS + ["혼합", "미분류", "하오체"]:
        m["baseline_register"][reg] = round(sum(d == reg for d in det_b) / len(det_b), 3)
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--test", default="data/processed/test.tsv")
    ap.add_argument("--out", required=True, help="output prefix (writes .tsv and .json)")
    ap.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--n", type=int, default=0, help="use only the first N test pairs (0 = all)")
    ap.add_argument("--beams", type=int, default=4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--no_repeat", type=int, default=0)
    a = ap.parse_args()

    import torch
    from translate import load, translate_batch
    test = [(z, k, r) for z, k, s, r in read_tsv(a.test, True) if r in REGISTERS]
    if a.n:
        test = test[: a.n]
    print(f"[info] {len(test)} test pairs")

    def run(tok, model, regs):
        out = []
        for i in range(0, len(test), a.batch):
            chunk = test[i:i + a.batch]
            srcs = build_sources(chunk, regs[i:i + a.batch])
            out += [opts[0][0] for opts in translate_batch(tok, model, srcs, a.beams, 1, False, a.no_repeat)]
            print(f"  {min(i + a.batch, len(test))}/{len(test)}", end="\r", flush=True)
        print()
        return out

    gens = {}
    tok, model = load(a.model, None)
    print("[baseline]")
    gens["baseline"] = run(tok, model, ["-"] * len(test))
    del model
    torch.cuda.empty_cache()
    tok, model = load(a.model, a.adapter)
    print("[fine-tuned, gold-register tag]")
    gens["ft_gold"] = run(tok, model, [None] * len(test))
    for req in REGISTERS:
        print(f"[fine-tuned, forced {req}]")
        gens[f"ft_{req}"] = run(tok, model, [req] * len(test))

    rows = []
    for i, (z, k, gr) in enumerate(test):
        rows.append({"zh": z, "gold_ko": k, "gold_reg": gr, **{key: v[i] for key, v in gens.items()}})
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["zh", "gold_ko", "gold_reg", "baseline", "ft_gold"] + [f"ft_{r}" for r in REGISTERS]
    with open(f"{out}.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join(r[c].replace("\t", " ") for c in cols) + "\n")
    metrics = score(rows)
    Path(f"{out}.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
