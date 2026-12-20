# SumText: Hybrid Text Summarization

Summarizes long news articles three ways and compares them with ROUGE:

- **BERT (extractive):** keeps the most important sentences.
- **Pegasus (abstractive):** writes a new summary.
- **Hybrid:** BERT picks the key sentences, Pegasus rewrites them.

A Lead-3 baseline (the article's first three sentences) is included for comparison.

Graduation project, B.S. Computer Science, AASTMT (2023).

## Results

ROUGE F1 (×100) on 100 CNN/DailyMail test articles. Higher is better.

| Method | ROUGE-1 | ROUGE-2 | ROUGE-L | Avg. words | Sec / article |
|---|---|---|---|---|---|
| Lead-3 baseline | 30.64 | 13.13 | 21.75 | 71.2 | 0.0 |
| BERT (extractive) | 23.32 | 6.63 | 16.32 | 41.9 | 0.13 |
| Pegasus (abstractive) | 35.68 | 15.08 | 25.5 | 57.5 | 3.86 |
| Hybrid (BERT → Pegasus) | 24.0 | 6.89 | 16.83 | 49.5 | 2.17 |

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
