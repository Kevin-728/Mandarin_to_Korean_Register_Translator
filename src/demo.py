"""Interactive Mandarin -> Korean translator: type Chinese, get Korean options in three registers.

  python src/demo.py                      # interactive (model stays loaded between inputs)
  python src/demo.py "你太客气了"          # one-shot
  python src/demo.py --file phrases.txt   # one phrase per line

For each input it shows the best options in 합쇼체 (formal), 해요체 (polite) and 반말 (casual), produced by NLLB-200
(600M) fine-tuned with LoRA and register tags (models/lora_v2/best). Options in a different register than the one
requested are dropped, repeated or looping outputs are hidden, and expressions that the model is known to handle
badly (data/idiom_warnings.tsv) trigger a warning instead of a confident wrong answer.

Interactive commands:  :n 3   options per register (1-5)    :r 해요체 반말   registers to show (:r all for all three)
                       :help  :q

AI attribution: drafted with Claude (Anthropic); see ATTRIBUTION.md.
"""
import argparse
import os
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prepare_data import ko_register  # noqa: E402
from train_lora import REGISTERS, tag_source  # noqa: E402

LABEL = {"합쇼체": "formal", "해요체": "polite", "반말": "casual"}
LONG_INPUT = 60
HELP = ("commands:  :n 3  (options per register, 1-5)   :r 해요체 반말  (registers to show; :r all)   :help   :q\n"
        "type Chinese and press Enter.")


# ---------------------------------------------------------------- pure helpers (no model needed)
def load_warnings(path):
    rows = []
    if path and Path(path).exists():
        with open(path, encoding="utf-8") as f:
            next(f, None)
            for line in f:
                p = line.rstrip("\n").split("\t")
                if len(p) >= 3 and p[0]:
                    rows.append((p[0], p[1], p[2]))
    return sorted(rows, key=lambda r: -len(r[0]))


def find_warnings(text, warnings, limit=2):
    out = []
    for pat, reason, note in warnings:
        if pat in text and not any(pat in o[0] for o in out):
            out.append((pat, reason, note))
    return out[:limit]


def degenerate(s):
    toks = s.split()
    return (len(toks) >= 6 and Counter(toks).most_common(1)[0][1] >= 4) or len(s) > 120


def _key(s):
    return re.sub(r"[\s.,!?~…\"'“”]", "", s)


def pick_options(cands, requested, n):
    """cands: ranked [(korean, logprob)]. Keep distinct, non-looping options; prefer the requested register, then
    ones with no clear register; drop options clearly in another register."""
    seen, good, unclear = set(), [], []
    for text, lp in cands:
        t = text.strip()
        k = _key(t)
        if not t or k in seen or degenerate(t):
            continue
        seen.add(k)
        det = ko_register(t)
        if det == requested:
            good.append((t, lp))
        elif det not in REGISTERS:
            unclear.append((t, lp))
    return (good + unclear)[:n]


def render(text, results, warnings, color=False):
    paint = (lambda code, s: f"\033[{code}m{s}\033[0m") if color else (lambda code, s: s)
    lines = []
    for pat, reason, note in warnings:
        lines.append(paint("33", f"  ⚠ '{pat}': {note}. Treat the translations below with caution."))
    if len(text) > LONG_INPUT:
        lines.append(paint("2", "  note: the model was trained on short lines; long input is less reliable."))
    for reg, opts in results.items():
        lines.append(paint("1", f"{reg}") + paint("2", f" · {LABEL[reg]}"))
        if not opts:
            lines.append(paint("2", "   (no usable output; try rephrasing)"))
        for i, (ko, lp) in enumerate(opts, 1):
            lines.append(f"   {i}. {ko}")
    return "\n".join(lines)


def parse_command(line, state):
    """Apply ':n' / ':r' / ':help'. Returns a message to print, or None for ':q'."""
    parts = line[1:].split()
    cmd = parts[0].lower() if parts else ""
    if cmd in ("q", "quit", "exit"):
        return None
    if cmd == "n" and len(parts) == 2 and parts[1].isdigit() and 1 <= int(parts[1]) <= 5:
        state["n"] = int(parts[1])
        return f"showing {state['n']} option(s) per register"
    if cmd == "r" and len(parts) >= 2:
        regs = list(REGISTERS) if parts[1] == "all" else [r for r in parts[1:] if r in REGISTERS]
        if regs and (parts[1] == "all" or len(regs) == len(parts) - 1):
            state["regs"] = regs
            return "registers: " + " ".join(regs)
        return "unknown register; use 합쇼체, 해요체, 반말 or all"
    return HELP


# ---------------------------------------------------------------- model
class Translator:
    def __init__(self, model_name, adapter, beams=8, pool=6):
        from translate import load
        self.beams, self.pool = beams, pool
        self.tok, self.model = load(model_name, adapter)

    def translate(self, text, regs, n):
        from translate import translate_batch
        res = translate_batch(self.tok, self.model, [tag_source(text, r) for r in regs], self.beams, self.pool, False)
        return {r: pick_options(c, r, n) for r, c in zip(regs, res)}


def run_once(tr, text, regs, n, warnings, color):
    print(render(text, tr.translate(text, regs, n), find_warnings(text, warnings), color))


def repl(tr, state, warnings, color):
    print(HELP)
    while True:
        try:
            line = input("\n中文> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not line:
            continue
        if line.startswith(":"):
            msg = parse_command(line, state)
            if msg is None:
                return
            print(msg)
            continue
        run_once(tr, line, state["regs"], state["n"], warnings, color)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text", nargs="*", help="Chinese text to translate (omit for interactive mode)")
    ap.add_argument("--file", help="translate every non-empty line of this file")
    ap.add_argument("--adapter", default="models/lora_v2/best")
    ap.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--registers", nargs="*", choices=REGISTERS, default=list(REGISTERS))
    ap.add_argument("--n", type=int, default=2, help="options per register")
    ap.add_argument("--beams", type=int, default=8)
    ap.add_argument("--warnings", default=str(HERE.parent / "data" / "idiom_warnings.tsv"))
    ap.add_argument("--no_color", action="store_true")
    a = ap.parse_args(argv)
    for stream in (sys.stdin, sys.stdout):
        if hasattr(stream, "reconfigure") and not stream.isatty():
            stream.reconfigure(encoding="utf-8")
    if os.name == "nt":
        os.system("")  # enables ANSI colours in the Windows console
    color = sys.stdout.isatty() and not a.no_color and "NO_COLOR" not in os.environ
    if not Path(a.adapter).exists():
        sys.exit(f"adapter not found: {a.adapter}\n(train one with src/train_lora.py or pass --adapter)")
    warnings = load_warnings(a.warnings)
    print("loading model (the first run downloads about 2.4 GB)...", flush=True)
    tr = Translator(a.model, a.adapter, a.beams)
    state = {"regs": a.registers, "n": a.n}
    texts = list(a.text)
    if a.file:
        texts += [l.strip() for l in open(a.file, encoding="utf-8") if l.strip()]
    if texts:
        for t in texts:
            print(f"\n中文: {t}")
            run_once(tr, t, state["regs"], state["n"], warnings, color)
    else:
        repl(tr, state, warnings, color)


if __name__ == "__main__":
    main()
