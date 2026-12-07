# ATTRIBUTION

This project was built by one student (Kaiwen Xu, kx50) working with an AI assistant. This file says exactly what the AI produced, what the student decided and did, what had to be debugged or reworked, and which external code, models and data are used.


## 1. How AI tools were used

**Tool:** Claude (Anthropic), used in Claude chats and Claude Code sessions. The scripts below were written in sessions with Claude Sonnet 5.5.

**Division of work.** The AI drafted code and analysis scripts and proposed designs. The student chose the project and its direction, ran every script on his own machine (RTX 4070 laptop GPU), read samples of the data and model outputs, made the design decisions listed in section 3, and did the human evaluation. The AI could not run the model code in its own sandbox (no GPU, no access to Hugging Face), so everything that touches the model was first tested on synthetic stand-ins and then run for real by the student; failures from real runs are listed in section 4.

## 2. Files and who wrote them

| File | AI-generated? | Student's role / notes |
|---|---|---|
| `src/prepare_data.py` | Drafted by Claude, then revised over four versions | Ran on the full OpenSubtitles corpus; reviewed samples; chose thresholds (section 3) |
| `src/train_lora.py` | Drafted by Claude (custom training loop, LoRA config, resume, balanced sampling) | Ran the smoke test and the full run; chose to train v2 |
| `src/translate.py` | Drafted by Claude | Ran baseline and fine-tuned inference |
| `src/eval_test.py` | Drafted by Claude; rewritten after a crash (section 4) | Ran on the test set |
| `src/demo.py` | Drafted by Claude to the student's specification (layout, idiom warning, terminal only) | Chose the feature set |
| `src/make_idiom_warnings.py` | Drafted by Claude | Supplied the evaluation results it reads |
| `data/idiom_patterns.txt` | The list of 170 expressions was written by Claude | Reviewed and approved |
| `data/eval_phrases.txt` (100 phrases) | Drafted by Claude (category and formality labels included) | The student reviewed the list. |
| `data/phrases.txt` (20 phrases) | Written in an earlier Claude session | Used for the first baseline experiment and excluded from training |
| `notebooks/*.ipynb` | Drafted by Claude | Student reviews and corrects |
| Documentation (README, SETUP, this file) | Drafted by Claude | Student reviews and corrects |

Everything not in this table was written by the student.

## 3. Decisions made by the student

- Choosing the project (a trained translation model that returns options labelled by politeness register, not an LLM prompt wrapper) over a Korean pronunciation-feedback idea.
- Using register tags (합쇼체 / 해요체 / 반말) and writing the labels in Korean.
- Moving from 27 to 170 mined expressions ("v2"), reasoning that idiom translation is largely memorisation, and then **stopping at v2** instead of attempting further idiom fixes.
- Evaluating with an LLM judge plus a random human spot-check instead of relying on the LLM's own list of uncertain cases.
- The terminal demo's design: three registers with two options each, an idiom warning, no web page.
- Human evaluation: the student rated a random 35 of the 100 held-out phrases blind, before seeing the LLM's ratings.

## 4. Debugging and rework: what testing on real data found, and how it was fixed

The AI-drafted code was not accepted as delivered. Each item below was found by running it on the real corpus or the real model, and led to a concrete change.

1. **Register labeller (rule-based, from Korean sentence endings).** The first version labelled the connective ending *-으니* as casual speech (a line ending in `…빼 낼 수 있으니` came out 반말) and read only the last ending of a line. After reading a 28-line sample from the full corpus, it was rewritten to check every token for unambiguous polite endings. A second bug (found in a 25-line sample) treated the interjection `네` ("yes") as a casual ending, so polite lines like `네, 먼지가 많아서요` were dropped as "mixed". Fixed with an interjection list and noun exceptions (`필요`, `중요`, `저기요`). The split step now recomputes labels from the Korean text so rules can change without re-scoring the corpus.
2. **Similarity threshold.** The drafted default for training pairs (LaBSE ≥ 0.65) was too lenient. The student read samples across the score range; the 0.65–0.72 band was about 15% mistranslated or mismatched pairs. Training now uses ≥ 0.72 and dev/test use ≥ 0.80, so the evaluation data is cleaner than the training data.
3. **`eval_test.py`.** A review before the first run found a bug (it would have returned (text, score) tuples instead of strings). The first real run then crashed with a CUDA out-of-memory error in the third generation stage and lost all results, so the script was rewritten to cache each finished system, retry out-of-memory batches in halves, and use a smaller default batch. This was tested with a stand-in model that crashes mid-run.
4. **Idiom data: diagnosis.** Mining 170 expressions gave 19,289 pairs, yet the fine-tuned model still mistranslated `加油`. Reading 15 of the mined `加油` pairs showed why: subtitle translators render it as fuel, "hurry up", "go" or "cheer" depending on the scene, so the data cannot teach one meaning. The student decided to stop at v2 and handle this with an honest in-product warning (`data/idiom_warnings.tsv`, 66 expressions) instead of adding more mined data.
5. **LLM judge calibration.** The LLM judge preferred the fine-tuned output in 46 of 100 phrases against 14 for the baseline. The student's blind ratings on a random 35 gave 13 against 10, with a meaning score of 1.20 vs 1.11, naturalness 1.23 vs 1.31 and register 1.83 vs 1.37. The judge was more generous than the student on naturalness (+0.14 points on average), agreement was moderate (weighted kappa 0.45 meaning, 0.32 naturalness, 0.39 register), and it never marked an item "unsure". Because of this, human ratings are the primary evidence in the README and the LLM judge is reported as a secondary signal.
6. **Environment.** The AI's sandbox could not install PyTorch or reach Hugging Face, so the model code was tested there against synthetic stand-ins and then validated end to end by the student's runs on the RTX 4070.

## 5. External code and libraries

| Package | Use | Licence |
|---|---|---|
| PyTorch | model training and inference | BSD-style |
| Hugging Face Transformers | loading NLLB, tokenizer, generation | Apache-2.0 |
| PEFT | LoRA adapters | Apache-2.0 |
| sentence-transformers | LaBSE similarity scoring | Apache-2.0 |
| SentencePiece, protobuf | tokenizer support | see PyPI |
| SacreBLEU | chrF metric | Apache-2.0 |
| OpenCC (opencc-python-reimplemented) | traditional → simplified Chinese | see PyPI |

Exact versions are in `requirements.txt`.

## 6. Models

- **NLLB-200-distilled-600M** (Meta AI), fine-tuned here with LoRA. Licence: CC-BY-NC-4.0 (non-commercial). NLLB Team et al., *No Language Left Behind: Scaling Human-Centered Machine Translation*, 2022, arXiv:2207.04672.
- **LaBSE** (`sentence-transformers/LaBSE`), used only to score how well a Chinese sentence and a Korean sentence match. Feng et al., *Language-agnostic BERT Sentence Embedding*, 2020, arXiv:2007.01852.
- **Register tags as side constraints:** Sennrich, Haddow & Birch, *Controlling Politeness in Neural Machine Translation via Side Constraints*, NAACL-HLT 2016. The tag-prefix design follows this idea.
- **LoRA** method: Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, 2021, arXiv:2106.09685.

## 7. Data

- **OpenSubtitles zh_CN–ko parallel corpus** from OPUS (11,711,273 sentence pairs in the download used), derived from opensubtitles.org. Lison & Tiedemann, *OpenSubtitles2016: Extracting Large Parallel Corpora from Movie and TV Subtitles*, LREC 2016; Tiedemann, *Parallel Data, Tools and Interfaces in OPUS*, LREC 2012. The raw files are not redistributed in this repository (`data/README.md` explains how to download them).
- **Evaluation phrases** (`data/eval_phrases.txt`, 100 phrases): written by the AI, see section 2.
- **Ratings** (`docs/results/`): an LLM judge rated all 100 phrases blind; the student rated 35 of them blind. The judge was ChatGPT (model "GPT-6", website chat interface), given the blind rating sheet and the prompt in `docs/results/judge_prompt.txt`. Its output is `docs/results/judge_llm.txt`; the student's ratings are `docs/results/human_check_rated.xlsx`.

## 8. Other

- The metric chrF is computed with SacreBLEU defaults. The register detector used for the "register control" numbers is the same rule-based labeller that produced the training labels, so it measures whether the tags steer sentence endings, not translation quality.
- No other code was copied from the web or from other students.
