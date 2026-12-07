# Rating summary (fine-tuned v2 vs NLLB baseline with no_repeat_ngram_size=3)

Scores 0-2 (mean). Options were shown blind and in random order; ft = fine-tuned with the requested register tag.

| Rater | n phrases | meaning ft / base | natural ft / base | register ft / base | better: ft / base / tie |
|---|---|---|---|---|---|
| LLM judge (ChatGPT, GPT-6, web chat) | 100 | 1.27 / 1.07 | 1.55 / 1.41 | 1.85 / 1.36 | 46 / 14 / 40 |
| LLM judge, same 35 phrases | 35 | 1.20 / 1.03 | 1.46 / 1.37 | 1.86 / 1.34 | 14 / 5 / 16 |
| Human (Kaiwen Xu), random 35 | 35 | 1.20 / 1.11 | 1.23 / 1.31 | 1.83 / 1.37 | 13 / 10 / 12 |

Phrases with meaning = 0: human ft 9 / base 7; LLM (100) ft 23 / base 29.

Agreement human vs LLM on the 35 phrases (70 option ratings each):

| Dimension | exact agreement | weighted kappa (linear) | weighted kappa (quadratic) |
|---|---|---|---|
| meaning | 0.59 | 0.45 | 0.54 |
| natural | 0.54 | 0.32 | 0.38 |
| register | 0.70 | 0.39 | 0.43 |
| "better" choice (35) | 21/35 = 0.60 | | |

The LLM never marked any item "unsure" (unsure columns are all 0).
