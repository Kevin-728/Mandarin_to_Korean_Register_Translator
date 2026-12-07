"""Mandarin -> Korean translation with NLLB, baseline or LoRA-fine-tuned with register tags.

  # baseline (untouched NLLB, no tags): one set of n-best outputs per phrase
  python src/translate.py --input eval_phrases.txt --label baseline --out outputs/baseline.tsv

  # fine-tuned: n-best in each requested register
  python src/translate.py --input eval_phrases.txt --adapter models/lora_v1/best --label ft \
      --registers 합쇼체 해요체 반말 --out outputs/ft.tsv

  # fair baseline: same, but with repetition blocking
  python src/translate.py --input eval_phrases.txt --label baseline_nr3 --no_repeat 3 --out outputs/baseline_nr3.tsv

  # more varied options (diverse beam search instead of plain n-best)
  python src/translate.py ... --diverse

Output TSV columns: zh, setting, requested_register, rank, ko, logprob, detected_register
(detected_register is the rule-based label of the Korean output, see prepare_data.ko_register).

AI attribution: drafted with Claude (Anthropic); see ATTRIBUTION.md.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_data import ko_register  # noqa: E402
from train_lora import REGISTERS, SRC_LANG, TGT_LANG, tag_source  # noqa: E402


def load(model_name, adapter):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name, src_lang=SRC_LANG, tgt_lang=TGT_LANG)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(torch.bfloat16)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return tok, model.to("cuda").eval()


def translate_batch(tok, model, sources, beams, n, diverse, no_repeat=0):
    """n-best Korean translations for each source string. Returns [[(text, logprob), ...], ...]."""
    import torch
    enc = tok(sources, return_tensors="pt", padding=True, truncation=True, max_length=128).to("cuda")
    gen = dict(forced_bos_token_id=tok.convert_tokens_to_ids(TGT_LANG), num_beams=beams, num_return_sequences=n,
               max_new_tokens=96, output_scores=True, return_dict_in_generate=True)
    if no_repeat:
        gen.update(no_repeat_ngram_size=no_repeat)  # blocks '이봐, 이봐, 이봐...' degenerate loops
    if diverse:
        gen.update(num_beam_groups=4, diversity_penalty=0.7)  # beams must be divisible by 4
    with torch.no_grad():
        out = model.generate(**enc, **gen)
    texts = tok.batch_decode(out.sequences, skip_special_tokens=True)
    scores = out.sequences_scores.float().tolist()
    return [list(zip(texts[i * n:(i + 1) * n], scores[i * n:(i + 1) * n])) for i in range(len(sources))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="text file, one Mandarin phrase per line")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir (omit for the untouched baseline)")
    ap.add_argument("--registers", nargs="*", default=None, choices=REGISTERS,
                    help="registers to generate (needs --adapter); omit for untagged baseline")
    ap.add_argument("--label", default=None)
    ap.add_argument("--beams", type=int, default=8)
    ap.add_argument("--n", type=int, default=3, help="options returned per phrase (per register)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--diverse", action="store_true")
    ap.add_argument("--no_repeat", type=int, default=0,
                    help="no_repeat_ngram_size (0 = off). Use 3 for a fair baseline: the default decoding loops on short idioms")
    a = ap.parse_args()
    if a.registers and not a.adapter:
        sys.exit("--registers needs --adapter: the tags only mean something to the fine-tuned model")
    label = a.label or ("ft" if a.adapter else "baseline")
    regs = a.registers or [None]
    phrases = [l.strip() for l in open(a.input, encoding="utf-8") if l.strip()]
    tok, model = load(a.model, a.adapter)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write("zh\tsetting\trequested_register\trank\tko\tlogprob\tdetected_register\n")
        for r in regs:
            for i in range(0, len(phrases), a.batch):
                chunk = phrases[i:i + a.batch]
                srcs = [tag_source(p, r) if r else p for p in chunk]
                for p, opts in zip(chunk, translate_batch(tok, model, srcs, a.beams, a.n, a.diverse, a.no_repeat)):
                    for rank, (ko, lp) in enumerate(opts, 1):
                        f.write(f"{p}\t{label}\t{r or '-'}\t{rank}\t{ko}\t{lp:.3f}\t{ko_register(ko)}\n")
            print(f"[done] register {r or 'untagged'}", flush=True)
    print(f"[done] wrote {a.out}")


if __name__ == "__main__":
    main()
