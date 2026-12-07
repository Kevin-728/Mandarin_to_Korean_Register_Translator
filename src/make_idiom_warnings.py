"""Build data/idiom_warnings.tsv: expressions the translator should warn about (used by src/demo.py).

An expression is flagged when
  rare         it has < --min_pairs usable pairs in the mined training data (idiom_candidates_v2.patterns.tsv), or
  failed_eval  the fine-tuned model's translation of a held-out phrase containing it was rated meaning=0
               by the blind judge (--judge, joined to phrases via the rating sheet and key).
Inputs are the files produced earlier in the project; nothing here calls a model.

  python src/make_idiom_warnings.py --patterns_report data/processed/idiom_candidates_v2.patterns.tsv \
      --judge outputs/judge_llm.txt --sheet rating_sheet.tsv --key rating_key.tsv --out data/idiom_warnings.tsv

AI attribution: drafted with Claude (Anthropic); see ATTRIBUTION.md.
"""
import argparse
import csv
from pathlib import Path


def read_judge(path):
    """Judge output: id m1 n1 r1 unsure1 m2 n2 r2 unsure2 better note (tab- or space-separated)."""
    out = {}
    for line in open(path, encoding="utf-8"):
        p = line.split()
        if len(p) >= 10 and p[0].isdigit():
            out[int(p[0])] = {"m1": int(p[1]), "m2": int(p[5])}
    return out


def build(patterns_report, judge, sheet, key, patterns, min_pairs=20):
    kept = {r["pattern"]: int(r["kept"]) for r in csv.DictReader(open(patterns_report, encoding="utf-8"), delimiter="\t")}
    sheet_rows = {int(r["id"]): r for r in csv.DictReader(open(sheet, encoding="utf-8"), delimiter="\t")}
    key_rows = {int(r["id"]): r for r in csv.DictReader(open(key, encoding="utf-8"), delimiter="\t")}
    pats = sorted(kept, key=len, reverse=True)
    failed = {}
    for i, j in judge.items():
        zh = sheet_rows[i]["zh"]
        hit = [p for p in pats if p in zh]
        if not hit:
            continue
        spec = hit[0]  # most specific (longest) expression in the phrase
        ft_opt = 1 if key_rows[i]["option_1_system"].startswith("ft") else 2
        if j[f"m{ft_opt}"] == 0:
            failed.setdefault(spec, []).append(zh)
    rows = []
    for p in kept:
        if p in failed:
            rows.append((p, "failed_eval", f"translated wrongly in our evaluation (e.g. {failed[p][0]})"))
        elif kept[p] < min_pairs:
            rows.append((p, "rare", f"only {kept[p]} training examples"))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patterns_report", required=True)
    ap.add_argument("--judge", required=True)
    ap.add_argument("--sheet", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--patterns", default=None)
    ap.add_argument("--min_pairs", type=int, default=20)
    ap.add_argument("--out", default="data/idiom_warnings.tsv")
    a = ap.parse_args()
    rows = build(a.patterns_report, read_judge(a.judge), a.sheet, a.key, a.patterns, a.min_pairs)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write("pattern\treason\tnote\n")
        for r in rows:
            f.write("\t".join(r) + "\n")
    n_f = sum(r[1] == "failed_eval" for r in rows)
    print(f"[done] {len(rows)} expressions flagged ({n_f} failed in evaluation, {len(rows) - n_f} rare) -> {a.out}")


if __name__ == "__main__":
    main()
