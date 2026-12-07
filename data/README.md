# data/

| File | What it is |
|---|---|
| `idiom_patterns.txt` | 170 Chinese expressions (politeness, declining, encouragement, colloquial, chengyu) mined from the corpus for extra training examples |
| `idiom_warnings.tsv` | expressions the demo warns about (rare in training data or translated wrongly in evaluation) |
| `eval_phrases.txt` | 100 held-out everyday phrases used for the human/LLM evaluation (excluded from training) |
| `eval_phrases_annotated.tsv` | the same phrases with category and formality labels |
| `phrases.txt` | the original 20 phrases of the first baseline experiment (excluded from training) |
| `processed/train.tsv`, `dev.tsv`, `test.tsv` | filtered pairs: `zh`, `ko`, `sim`, `register` (labels are recomputed from the Korean text when loaded) |
| `processed/idiom_candidates_v2.tsv` | mined idiom pairs; `.patterns.tsv` reports pairs seen/kept per expression |

## Raw data (not in the repository)

OpenSubtitles zh_CN–ko from OPUS: https://opus.nlpl.eu/OpenSubtitles/ko&zh_CN/v2018/OpenSubtitles (download the Moses format).
Unzip so that these two files exist (about 400 MB and 355 MB):

```
data/raw/OpenSubtitles.ko-zh_CN.zh_CN
data/raw/OpenSubtitles.ko-zh_CN.ko
```
(Use the names in your download and adjust the commands in SETUP.md if they differ.)
