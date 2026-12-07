# Mandarin → Korean Register Translator

A Mandarin-to-Korean translator for learners that returns several options labelled by politeness register (합쇼체 formal, 해요체 polite, 반말 casual). It is NLLB-200-distilled-600M fine-tuned with LoRA on filtered OpenSubtitles pairs, with the register selected by a tag in the input.

## What it Does

Type Chinese in the terminal and get Korean translations in three registers, 2-5 options each. Korean verb endings change with who you are talking to, which Mandarin does not mark, so one Chinese sentence has several correct Korean translations, and one meaning can have multiple expressions in a language, in this case, Korean. A dictionary or translator that returns a single answer often is not the one a learner has in mind. This tool returns the options, labelled, so the learner can recognise the one they meant and see how the others differ.

- **Model:** NLLB-200-distilled-600M, LoRA (r=16, 8.65M trainable parameters = 1.39%), trained for one epoch on a register-balanced sample (30,000 pairs per register) plus mined idiom/colloquial pairs.
- **Register control:** the source sentence gets a prefix tag (`<합쇼체>`, `<해요체>`, `<반말>`); training labels come from a rule-based detector of Korean sentence endings.
- **Data pipeline:** rule cleaning of 11.7M OpenSubtitles pairs, LaBSE similarity filtering (train ≥ 0.72, dev/test ≥ 0.80), traditional→simplified conversion, split by hash of the Chinese sentence so no sentence appears in two splits.
- **Demo extras:** repeated/looping outputs are hidden, options in a different register than requested are dropped, and 66 expressions the model is known to handle badly trigger a warning.

Known limits: 합쇼체 output is subtitle-style, not business-honorific; idiom handling is weak (subtitle translations of expressions like 加油 are inconsistent, so the data cannot teach one meaning); trained on short lines, so long input is less reliable.

## Quick Start

```
python -m venv .venv && .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python src/demo.py
```

Then type Chinese at the `中文>` prompt (`:n 3` for more options, `:r 해요체 반말` to choose registers, `:q` to quit). Full instructions, including how to retrain and re-evaluate, are in [SETUP.md](SETUP.md). The trained adapter is in `models/lora_v2/best/`; the base model downloads automatically on first run.

## Video Links

- Demo video (5 min): (https://youtu.be/EZ2XUb59T20)
- Technical walkthrough (8 min): (https://youtu.be/yrHU6IqZs3Y)

## Evaluation

Test set: held-out OpenSubtitles pairs (LaBSE ≥ 0.80, never seen in training). Evaluation phrases: 100 everyday phrases written for this project and excluded from training. Details and raw outputs are in `docs/results/`; figures are in `notebooks/analysis.ipynb`.

| Measure | Baseline (untagged NLLB) | Fine-tuned |
|---|---|---|
| chrF on 840 test pairs (all) | 19.76 | 27.33 |
| chrF, 합쇼체 (n=49) | 22.54 | 30.49 |
| chrF, 해요체 (n=369) | 19.85 | 26.79 |
| chrF, 반말 (n=422) | 19.26 | 27.37 |

Register control (requested tag → detected register of the output, rule-based, 840 test sources): 합쇼체 90.1%, 해요체 98.2%, 반말 95.7% match. The untagged baseline produces 합쇼체 36.8%, 해요체 22.9%, 반말 26.3% (the rest mixed or unclassified), so it cannot be steered.

Phrase ratings (0–2, blind, ft = fine-tuned with the requested tag; full table in `docs/results/rating_summary.md`):

| Rater | n | Meaning ft / base | Natural ft / base | Register ft / base | Better: ft / base / tie |
|---|---|---|---|---|---|
| LLM judge (ChatGPT GPT-6, web) | 100 | 1.27 / 1.07 | 1.55 / 1.41 | 1.85 / 1.36 | 46 / 14 / 40 |
| Human (me), random subset | 35 | 1.20 / 1.11 | 1.23 / 1.31 | 1.83 / 1.37 | 13 / 10 / 12 |

What the results show:

- **Register control works.** 90–98% of outputs carry the requested politeness level, while the baseline cannot be steered at all. In my blind ratings the register score is 1.83 vs 1.37, a gain of +0.46 (95% bootstrap CI [0.23, 0.71]), the clearest effect in the study.
- **Quality is on par with a strong baseline, with control added.** Against NLLB with repetition blocking (a deliberately fair baseline), my ratings are 1.20 vs 1.11 on meaning and 1.23 vs 1.31 on naturalness; both differences are within sampling error on 35 phrases. On the LLM judge's 100 phrases the fine-tuned model is rated higher on all three dimensions (meaning +0.20, naturalness +0.14, register +0.49; all intervals exclude zero) and preferred 46 to 14.
- **It speaks the language of the data.** chrF on 840 held-out subtitle pairs rises from 19.76 to 27.33 (+7.6), with similar gains in all three registers.
- **Idioms are the known boundary, and the tool says so.** 12 of the 23 phrases the judge scored as wrong are idioms. The cause is in the data (subtitle translators render the same expression differently, e.g. 加油), so the demo warns on 66 expressions instead of answering confidently.

The judge and I agree moderately on meaning (weighted kappa 0.45 linear, 0.54 quadratic) and less on naturalness (0.32, 0.38) and register (0.39, 0.43); the judge is somewhat more generous than I am, so my ratings are the primary evidence. Scope: 35 human-rated phrases, one intermediate-level Korean rater, 합쇼체 output is subtitle-style formal speech rather than business honorifics, and "register match" uses the same rule-based detector that labelled the training data, so it shows the tags steer sentence endings, while the ratings assess the Korean itself.

## Individual Contributions

Solo project by Kaiwen Xu (kx50). AI assistance is described in [ATTRIBUTION.md](ATTRIBUTION.md).
