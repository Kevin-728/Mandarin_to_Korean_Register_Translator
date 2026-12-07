# SETUP

Tested on Windows with Python 3.14, CUDA 12.8 and an NVIDIA RTX 4070 Laptop GPU (8 GB). The demo and training need an NVIDIA GPU; about 5 GB of free GPU memory is enough (close browsers and other GPU apps first).

## 1. Get the code

```
git clone <this repository's URL>
cd <repository folder>
```

## 2. Create an environment and install

```
python -m venv .venv
.venv\Scripts\activate
```

Install PyTorch **first**, using the CUDA build (a plain `pip install torch` on Windows installs the CPU-only build):

```
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Check that the GPU is visible:

```
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

If any package fails to install on your Python version, use Python 3.12 for the virtual environment instead.

## 3. Run the demo (no training or data needed)

The trained adapter is included in `models/lora_v2/best/`. The first run downloads the base model `facebook/nllb-200-distilled-600M` from Hugging Face (about 2.4 GB, no account or token needed).

```
python src/demo.py
```

Type Chinese at the `中文>` prompt. Other forms:

```
python src/demo.py "你太客气了"
python src/demo.py --file data/eval_phrases.txt
```

For correct Korean display use Windows Terminal or PowerShell with a font that includes Hangul.

## 4. Reproduce the pipeline (optional, long)

The pre-processed splits are in `data/processed/`, so step 4a can be skipped. See `data/README.md` for the raw data.

**a. Prepare the data** (raw OpenSubtitles files from OPUS in `data/raw/`; about 8 minutes on the GPU for the scoring pass):

```
python src/prepare_data.py score --zh data/raw/OpenSubtitles.ko-zh_CN.zh_CN --ko data/raw/OpenSubtitles.ko-zh_CN.ko --out data/processed/scored.tsv
python src/prepare_data.py score --zh data/raw/OpenSubtitles.ko-zh_CN.zh_CN --ko data/raw/OpenSubtitles.ko-zh_CN.ko --idioms_only --patterns_file data/idiom_patterns.txt --out data/processed/idiom_candidates_v2.tsv
python src/prepare_data.py split --threshold 0.72 --eval_threshold 0.80 --exclude data/eval_phrases.txt data/phrases.txt
```

**b. Train** (about 25 minutes; first check it works with `--smoke`):

```
python src/train_lora.py --smoke
python src/train_lora.py --out models/lora_v2 --idioms data/processed/idiom_candidates_v2.tsv --idiom_repeat 2
```

Add `--resume` to continue an interrupted run. If you run out of GPU memory, add `--batch_size 8 --grad_accum 4`.

**c. Evaluate:**

```
python src/translate.py --input data/eval_phrases.txt --label baseline_nr3 --no_repeat 3 --out docs/results/baseline_nr3.tsv
python src/translate.py --input data/eval_phrases.txt --adapter models/lora_v2/best --registers 합쇼체 해요체 반말 --label ft_v2 --out docs/results/ft_v2.tsv
python src/eval_test.py --adapter models/lora_v2/best --out docs/results/test_eval_v2
```

`eval_test.py` saves each finished system, so rerunning the same command after a crash resumes where it stopped.

## Troubleshooting

- **CUDA out of memory:** close other GPU apps; for training use the smaller batch above; for `eval_test.py` add `--batch 8`.
- **Slow first start:** the model download happens once and is cached by Hugging Face.
- **`Warning: You are sending unauthenticated requests to the HF Hub`:** harmless; no token is required.
