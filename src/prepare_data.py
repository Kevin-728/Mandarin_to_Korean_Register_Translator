"""Data prep for the Mandarin->Korean register-aware translator (CS372 final project).

Two stages, both streaming (never loads a whole corpus into RAM):

  python prepare_data.py score --zh OpenSubtitles.ko-zh_CN.zh_CN --ko OpenSubtitles.ko-zh_CN.ko --out data/processed/scored.tsv
      Sample lines -> rule-clean -> LaBSE similarity -> register label. Writes EVERY cleaned pair with its
      score, so you can change the similarity threshold later without re-scoring.

  python prepare_data.py score --zh ... --ko ... --idioms_only --out data/processed/idiom_candidates.tsv
      Full-corpus pass that keeps only lines containing target idioms (辛苦, 麻烦你, 不方便 ...), at a lower
      similarity threshold. Output is for MANUAL REVIEW, not automatic training.

  python prepare_data.py split --scored data/processed/scored.tsv --exclude phrases.txt
      Threshold, drop mixed/unknown register, remove eval phrases, group-split by Chinese text hash
      (the same zh never lands in two splits) -> train/dev/test.tsv + stats.json.

Register labels come from rules on Korean sentence endings: 합쇼체, 해요체, 반말, 하오체,
혼합 (endings disagree), 미분류 (no recognizable ending).

AI attribution: drafted with Claude (Anthropic); see ATTRIBUTION.md.
"""
import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

INVISIBLE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff\u00ad]")
AD = re.compile(r"(www\.|\.com|opensubtitles|subtitle|字幕|자막|번역\s*:|翻译|校对|lrm;)", re.I)
BRACKET = re.compile(r"[\[\(（【][^\]\)）】]*[\]\)）】]")  # sound-effect / speaker tags
TURN = re.compile(r"(?:^|\s)[-–—‐]\s*(?=\S)")  # dialogue-turn dash
LEAD_DASH = re.compile(r"^[-–—‐]\s*")
INNER_DASH = re.compile(r"\s[-–—‐]\s")
PUNCT = re.compile(r"[\s\.,!?~。,!?…\-\"'“”()\[\]]")

IDIOMS_ZH = ["辛苦", "麻烦你", "麻烦您", "随便", "不方便", "下次再", "拜托", "不好意思", "没关系", "慢走",
             "打扰", "客气", "恭喜", "请多关照", "久仰", "幸会", "不用谢", "失陪", "借过", "见笑",
             "彼此彼此", "好久不见", "路上小心", "劳驾", "多谢", "我先走", "改天"]


# ---------- text helpers ----------
def norm(s):
    return PUNCT.sub("", s)


def strip_len(s):
    return len(re.sub(r"\s", "", s))


def make_converter(enabled):
    if not enabled:
        return None
    try:
        from opencc import OpenCC
        return OpenCC("t2s"), OpenCC("s2t")
    except Exception as e:  # opencc missing or no wheel
        print(f"[warn] OpenCC unavailable ({e}); traditional Chinese will NOT be converted", file=sys.stderr)
        return None


def clean_pair(zh, ko, t2s):
    """Return cleaned (zh, ko) or None. Cheap rule-based filters only."""
    if "♪" in zh or "♪" in ko or AD.search(zh) or AD.search(ko):
        return None
    if BRACKET.search(zh) or BRACKET.search(ko):
        return None
    # dialogue turns present on one side only -> misaligned pair
    if (len(TURN.findall(zh)) >= 2) != (len(TURN.findall(ko)) >= 2):
        return None
    zh = INVISIBLE.sub("", zh)
    ko = INVISIBLE.sub("", ko)
    zh = LEAD_DASH.sub("", re.sub(r"\s+", " ", zh).strip())
    ko = LEAD_DASH.sub("", re.sub(r"\s+", " ", ko).strip())
    # a dash inside the line = merged dialogue turns, alignment unreliable -> drop
    if INNER_DASH.search(zh) or INNER_DASH.search(ko):
        return None
    if t2s is not None:
        zh = t2s.convert(zh)
    lz, lk = strip_len(zh), strip_len(ko)
    if not (2 <= lz <= 60 and 2 <= lk <= 100) or not (0.5 <= lk / lz <= 4.5):
        return None
    hangul = sum("\uac00" <= c <= "\ud7a3" for c in ko) / lk
    cjk = sum("\u4e00" <= c <= "\u9fff" for c in zh) / lz
    if hangul < 0.6 or cjk < 0.6:
        return None
    return zh.replace("\t", " "), ko.replace("\t", " ")


# ---------- register ----------
NOUN_YO = re.compile(r"(필요|중요|주요|긴요|수요|소요|저기요)$")  # nouns ending in 요, not 해요체
HAO = re.compile(r"(소|오)$")  # 하오체 (-소/-오): archaic, not trained on
INTERJ = {"네", "예", "야", "어", "아", "오", "자", "지", "응", "음", "와"}  # standalone interjections, not endings
BANMAL = re.compile(r"(야|어|아|지|네|군|다|냐|자|래|라|거든|잖아|까|해|돼|걸|게|워|와|줘|봐)$")


def _final_b(ch):
    """True if the Hangul syllable ch has final consonant ㅂ (as in 합/갑/습)."""
    code = ord(ch) - 0xAC00
    return 0 <= code < 11172 and code % 28 == 17


def is_hapsyo(tok):
    if tok.endswith("니다"):
        return True
    if tok.endswith("니까") and len(tok) >= 3 and _final_b(tok[-3]):  # 합니까 yes, 가니까 (connective) no
        return True
    if tok.endswith("십시오"):
        return True
    return tok.endswith("시다") and len(tok) >= 3 and _final_b(tok[-3])  # 합시다


def is_haeyo(tok):
    return tok.endswith(("요", "죠")) and not NOUN_YO.search(tok)


def ko_register(ko):
    """Label from Korean endings.

    Subtitle lines often have no internal punctuation, so every whitespace token is checked for the
    unambiguous polite endings (합쇼 / 해요), not just the end of the line. 반말 is judged only on the last
    token of each punctuation-delimited clause (its endings are too ambiguous mid-sentence).
    Returns 합쇼체 | 해요체 | 반말 | 하오체 | 혼합 (mixed) | 미분류 (no clear ending).
    """
    regs = set()
    for clause in re.split(r"[\.\!\?…~,，]+", ko):
        toks = clause.split()
        if not toks:
            continue
        for t in toks:
            if is_hapsyo(t):
                regs.add("합쇼체")
            elif is_haeyo(t):
                regs.add("해요체")
        last = toks[-1]
        if not (is_hapsyo(last) or is_haeyo(last)):
            if last in INTERJ:
                pass
            elif HAO.search(last):
                regs.add("하오체")
            elif BANMAL.search(last):
                regs.add("반말")
    if not regs:
        return "미분류"
    return "혼합" if len(regs) > 1 else regs.pop()


# ---------- IO ----------
def read_pairs(zh_path, ko_path):
    with open(zh_path, encoding="utf-8", errors="ignore") as fz, open(ko_path, encoding="utf-8", errors="ignore") as fk:
        for z, k in zip(fz, fk):
            yield z.rstrip("\n"), k.rstrip("\n")


def load_labse(device_pref=None):
    import torch
    from sentence_transformers import SentenceTransformer
    device = device_pref or ("cuda" if torch.cuda.is_available() else "cpu")
    model = SentenceTransformer("sentence-transformers/LaBSE", device=device)
    if device == "cuda":
        model.half()
    print(f"[info] LaBSE on {device}")
    return model


def labse_scores(model, zhs, kos, batch):
    kw = dict(batch_size=batch, convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=False)
    ez, ek = model.encode(zhs, **kw), model.encode(kos, **kw)
    return (ez * ek).sum(-1).float().cpu().tolist()


# ---------- stage 1: score ----------
def cmd_score(a):
    if a.idioms_only:
        return cmd_idioms(a)
    convs = make_converter(not a.no_opencc)
    t2s, s2t = convs if convs else (None, None)
    pats = list(IDIOMS_ZH) + ([s2t.convert(p) for p in IDIOMS_ZH] if s2t else [])
    idiom_re = re.compile("|".join(re.escape(p) for p in dict.fromkeys(pats)))
    model = None if a.skip_labse else load_labse()
    rng = random.Random(a.seed)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    seen, per_zh = set(), Counter()
    cap = a.max_per_zh
    thr = a.idiom_min_sim
    stats = Counter()
    buf = []

    def flush(fout):
        if not buf:
            return
        zhs, kos = [b[0] for b in buf], [b[1] for b in buf]
        sims = [1.0] * len(buf) if model is None else labse_scores(model, zhs, kos, a.batch)
        for (z, k), s in zip(buf, sims):
            if a.idioms_only and s < thr:
                stats["idiom_below_thr"] += 1
                continue
            fout.write(f"{z}\t{k}\t{s:.3f}\t{ko_register(k)}\n")
            stats["written"] += 1
        fout.flush()
        buf.clear()

    with open(out, "w", encoding="utf-8", newline="\n") as fout:
        for i, (z, k) in enumerate(read_pairs(a.zh, a.ko)):
            if a.max_lines and i >= a.max_lines:
                break
            if i and i % 500000 == 0:
                print(f"[info] read {i:,} lines; kept so far {stats['written'] + len(buf):,}", flush=True)
            if a.idioms_only:
                if not idiom_re.search(z):
                    continue
            elif rng.random() > a.sample_rate:
                continue
            stats["considered"] += 1
            c = clean_pair(z, k, t2s)
            if c is None:
                stats["rule_dropped"] += 1
                continue
            zc, kc = c
            if a.idioms_only and strip_len(zc) > 25:
                continue
            key = (zc, kc)
            if key in seen or per_zh[zc] >= cap:
                stats["dup_dropped"] += 1
                continue
            seen.add(key)
            per_zh[zc] += 1
            buf.append(c)
            if len(buf) >= a.chunk:
                flush(fout)
        flush(fout)
    print(json.dumps(dict(stats), indent=2))
    print(f"[done] wrote {out}")


# ---------- idiom mining (wider pattern list, per-pattern sampling) ----------
def load_patterns(path):
    if not path:
        return list(dict.fromkeys(IDIOMS_ZH))
    pats = [l.strip() for l in open(path, encoding="utf-8") if l.strip() and not l.startswith("#")]
    return list(dict.fromkeys(pats))


def cmd_idioms(a):
    """Full-corpus pass: find lines containing any pattern, reservoir-sample up to --reservoir cleaned pairs per
    pattern (so frequent words don't dominate and the sample is spread over the whole corpus), LaBSE-score them,
    keep sim >= --idiom_min_sim and at most --per_pattern_cap best pairs per pattern.
    Output columns: zh, ko, sim, register, pattern."""
    convs = make_converter(not a.no_opencc)
    t2s, s2t = convs if convs else (None, None)
    base = load_patterns(a.patterns_file)
    forms = list(base) + ([s2t.convert(p) for p in base] if s2t else [])
    pre = re.compile("|".join(re.escape(p) for p in sorted(dict.fromkeys(forms), key=len, reverse=True)))
    canon = re.compile("|".join(re.escape(p) for p in sorted(base, key=len, reverse=True)))
    rng = random.Random(a.seed)
    res, nseen = {}, Counter()
    seen, per_zh, stats = set(), Counter(), Counter()
    for i, (z, k) in enumerate(read_pairs(a.zh, a.ko)):
        if a.max_lines and i >= a.max_lines:
            break
        if i and i % 1000000 == 0:
            print(f"[info] read {i:,} lines; matched {stats['matched']:,}", flush=True)
        if not pre.search(z):
            continue
        stats["matched"] += 1
        c = clean_pair(z, k, t2s)
        if c is None:
            stats["rule_dropped"] += 1
            continue
        zc, kc = c
        if strip_len(zc) > 25:
            stats["too_long"] += 1
            continue
        hk, hz = hash((zc, kc)), hash(zc)
        if hk in seen or per_zh[hz] >= a.max_per_zh:
            stats["dup_dropped"] += 1
            continue
        seen.add(hk)
        per_zh[hz] += 1
        found = canon.findall(zc)
        if not found:
            continue
        pat = max(found, key=len)  # most specific pattern in the sentence
        nseen[pat] += 1
        bucket_ = res.setdefault(pat, [])
        if len(bucket_) < a.reservoir:
            bucket_.append((zc, kc))
        else:
            j = rng.randrange(nseen[pat])
            if j < a.reservoir:
                bucket_[j] = (zc, kc)
    items = [(z, k, p) for p, lst in res.items() for z, k in lst]
    print(f"[info] {len(items):,} candidate pairs over {len(res)} patterns; scoring")
    model = None if a.skip_labse else load_labse()
    by = {}
    for i in range(0, len(items), a.chunk):
        chunk = items[i:i + a.chunk]
        zs, ks = [c[0] for c in chunk], [c[1] for c in chunk]
        sims = [1.0] * len(chunk) if model is None else labse_scores(model, zs, ks, a.batch)
        for (z, k, p), s in zip(chunk, sims):
            if s >= a.idiom_min_sim:
                by.setdefault(p, []).append((s, z, k))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    report, written = [], 0
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for p in base:
            kept = sorted(by.get(p, []), reverse=True)[: a.per_pattern_cap]
            for s, z, k in kept:
                f.write(f"{z}\t{k}\t{s:.3f}\t{ko_register(k)}\t{p}\n")
            written += len(kept)
            report.append((p, nseen[p], len(kept)))
    rep = out.with_suffix(".patterns.tsv")
    rep.write_text("pattern\tcleaned_pairs_seen\tkept\n" + "".join(f"{p}\t{n}\t{k}\n" for p, n, k in report),
                   encoding="utf-8")
    stats["written"] = written
    print(json.dumps(dict(stats), indent=2))
    print("[info] patterns with <20 kept pairs:", [p for p, n, k in report if k < 20])
    print(f"[done] wrote {out} and {rep}")


# ---------- stage 2: split ----------
def bucket(zh):
    return int(hashlib.md5(norm(zh).encode("utf-8")).hexdigest()[:8], 16) % 10000


def cmd_split(a):
    exclude = set()
    for p in a.exclude or []:
        for line in open(p, encoding="utf-8"):
            if line.strip():
                exclude.add(norm(line.strip()))
    rows, dropped = [], Counter()
    with open(a.scored, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 4:
                dropped["malformed"] += 1
                continue
            z, k, s, _stored = parts
            r = ko_register(k)  # recomputed: label rules can change without re-running LaBSE
            is_eval = bucket(z) < 2 * int(a.eval_frac * 10000)
            if float(s) < (a.eval_threshold if is_eval else a.threshold):
                dropped["below_threshold"] += 1
            elif r not in ("합쇼체", "해요체", "반말"):
                dropped[f"register_{r}"] += 1
            elif norm(z) in exclude:
                dropped["excluded_eval_phrase"] += 1
            else:
                rows.append((z, k, s, r))
    span = int(a.eval_frac * 10000)
    split = {"train": [], "dev": [], "test": []}
    for r in rows:
        b = bucket(r[0])
        split["test" if b < span else "dev" if b < 2 * span else "train"].append(r)
    for name in ("dev", "test"):
        split[name] = sorted(split[name], key=lambda r: bucket(r[0]))[: a.eval_cap]
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stats = {"dropped": dict(dropped)}
    for name, data in split.items():
        with open(out / f"{name}.tsv", "w", encoding="utf-8", newline="\n") as f:
            f.write("zh\tko\tsim\treg\n")
            for r in data:
                f.write("\t".join(r) + "\n")
        stats[name] = {"n": len(data), "register": dict(Counter(r[3] for r in data))}
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to GBK/cp1252
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--zh", required=True)
    s.add_argument("--ko", required=True)
    s.add_argument("--out", default="data/processed/scored.tsv")
    s.add_argument("--sample_rate", type=float, default=0.15)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--chunk", type=int, default=50000)
    s.add_argument("--batch", type=int, default=256)
    s.add_argument("--max_per_zh", type=int, default=2)
    s.add_argument("--max_lines", type=int, default=0, help="debug: stop after N lines")
    s.add_argument("--no_opencc", action="store_true")
    s.add_argument("--skip_labse", action="store_true", help="debug: dry run without the model")
    s.add_argument("--idioms_only", action="store_true")
    s.add_argument("--idiom_min_sim", type=float, default=0.65)
    s.add_argument("--patterns_file", default=None, help="idiom patterns, one per line (with --idioms_only)")
    s.add_argument("--reservoir", type=int, default=1500, help="cleaned candidates sampled per pattern before scoring")
    s.add_argument("--per_pattern_cap", type=int, default=300, help="max pairs kept per pattern")
    s.set_defaults(fn=cmd_score)
    p = sub.add_parser("split")
    p.add_argument("--scored", default="data/processed/scored.tsv")
    p.add_argument("--out_dir", default="data/processed")
    p.add_argument("--threshold", type=float, default=0.65, help="min LaBSE sim for TRAIN pairs")
    p.add_argument("--eval_threshold", type=float, default=0.78, help="stricter min sim for dev/test pairs")
    p.add_argument("--exclude", nargs="*", help="files of Chinese phrases to keep out of train/dev/test")
    p.add_argument("--eval_frac", type=float, default=0.007)
    p.add_argument("--eval_cap", type=int, default=2000)
    p.set_defaults(fn=cmd_split)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
