# SumText: Hybrid Text Summarization

Summarizes long news articles three ways and compares them with ROUGE:

- **BERT (extractive):** keeps the most important sentences.
- **Pegasus (abstractive):** writes a new summary.
- **Hybrid:** BERT picks the key sentences, Pegasus rewrites them.

A Lead-3 baseline (the article's first three sentences) is included for comparison.

Graduation project, B.S. Computer Science, AASTMT (2023).

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python summarize.py examples/sample_article.txt   # summarize a text file
python evaluate.py --n 100 --update-readme        # ROUGE scores, added to this README
python cleanup.py                                 # delete downloaded models (~2.7 GB)
```

Uses the Apple GPU automatically on Apple Silicon Macs. Articles are streamed from Hugging Face, so the dataset isn't saved to disk. Results go to `results/`.

## Files

| File | Purpose |
|---|---|
| `summarizers.py` | Pegasus, BERT, hybrid and Lead-3 summarizers |
| `summarize.py` | Summarize a file or pasted text |
| `evaluate.py` | ROUGE evaluation on CNN/DailyMail |
| `cleanup.py` | Frees disk space by removing the models |
| `experiments/` | Original notebooks: hybrid prototype and an earlier CNN-LSTM model |

## Models and data

[`google/pegasus-cnn_dailymail`](https://huggingface.co/google/pegasus-cnn_dailymail), `bert-base-uncased`, and the [CNN/DailyMail](https://huggingface.co/datasets/abisee/cnn_dailymail) dataset (v3.0.0).
