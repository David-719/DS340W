# DS340W Week 1 — Code (1st Parent Paper): BERT Text Classification

This repo reproduces the official TensorFlow tutorial **“Classify text with BERT”** on IMDB sentiment analysis. It follows the tutorial’s code structure and uses TF‑Hub BERT + matching preprocessing, trains, evaluates, saves the model, and prints example predictions.

> Parent paper/tutorial: TensorFlow Text tutorial — Classify text with BERT.

## Quickstart

```bash
# 1) (Recommended) create a fresh virtual env
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 2) Install deps
pip install -r requirements.txt

# 3) Train + evaluate + save model (downloads IMDB automatically)
python train.py

# 4) (Optional) Run a tiny inference demo from saved model
python predict.py
```

## What the video should show (recording checklist)

1. Open this repo on your screen and **click to run** `python train.py`.
2. Terminal prints dataset download, training epochs, and evaluation accuracy with **no errors**.
3. Show the newly created `./imdb_bert/` saved model folder.
4. **Click to run** `python predict.py` and show the 5 example sentences and scores.
5. Stop Kaltura and set video to **Unlisted** (so TAs can view).

## Files

- `train.py` – downloads IMDB; builds TF‑Hub preprocessing + BERT encoder; trains with AdamW; evaluates; saves model; prints predictions.
- `predict.py` – loads the SavedModel and prints example predictions.
- `requirements.txt` – pinned deps for the tutorial.
- `README.md` – this file.
