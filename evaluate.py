"""Evaluate the summarizers with ROUGE on the CNN/DailyMail test set.

Articles are streamed from Hugging Face, so the dataset is never saved to disk.
Scores (F1, x100) are written to results/.

Examples:
    python evaluate.py                 # 100 test articles
    python evaluate.py --n 500
    python evaluate.py --methods lead3 bert   # quick run without Pegasus
"""
import argparse
import csv
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from rouge_score import rouge_scorer

from summarizers import BertExtractive, HybridSummarizer, PegasusSummarizer, lead3, pick_device

METHODS = ["lead3", "bert", "pegasus", "hybrid"]
LABELS = {"lead3": "Lead-3 baseline", "bert": "BERT (extractive)",
          "pegasus": "Pegasus (abstractive)", "hybrid": "Hybrid (BERT → Pegasus)"}
METRICS = ["rouge1", "rouge2", "rougeL"]


def stream_articles(n, split="test"):
    """Yield (article, reference_summary) pairs without downloading the whole dataset."""
    from datasets import load_dataset

    ds = load_dataset("abisee/cnn_dailymail", "3.0.0", split=split, streaming=True)
    for i, row in enumerate(ds):
        if i >= n:
            break
        yield row["article"], row["highlights"]


def build(methods, device):
    bert = BertExtractive(device=device) if {"bert", "hybrid"} & set(methods) else None
    pegasus = PegasusSummarizer(device=device) if {"pegasus", "hybrid"} & set(methods) else None
    return {
        "lead3": lead3,
        "bert": bert,
        "pegasus": pegasus,
        "hybrid": HybridSummarizer(bert, pegasus) if bert and pegasus else None,
    }


def evaluate(pairs, summarizers, methods, out_dir, log_every=10):
    scorer = rouge_scorer.RougeScorer(METRICS, use_stemmer=True)
    scores = {m: {k: [] for k in METRICS} for m in methods}
    words = {m: [] for m in methods}
    seconds = {m: 0.0 for m in methods}
    n = 0
    for article, reference in pairs:
        n += 1
        for m in methods:
            t = time.perf_counter()
            summary = summarizers[m](article)
            seconds[m] += time.perf_counter() - t
            words[m].append(len(summary.split()))
            for k, v in scorer.score(reference, summary).items():
                scores[m][k].append(v.fmeasure)
        if log_every and n % log_every == 0:
            print(f"  {n} articles done", flush=True)

    rows = []
    for m in methods:
        rows.append({
            "method": LABELS[m],
            "rouge1": round(100 * mean(scores[m]["rouge1"]), 2),
            "rouge2": round(100 * mean(scores[m]["rouge2"]), 2),
            "rougeL": round(100 * mean(scores[m]["rougeL"]), 2),
            "avg_words": round(mean(words[m]), 1),
            "sec_per_article": round(seconds[m] / n, 2),
        })

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "rouge_scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    table = ["| Method | ROUGE-1 | ROUGE-2 | ROUGE-L | Avg. words | Sec / article |",
             "|---|---|---|---|---|---|"]
    table += [f"| {r['method']} | {r['rouge1']} | {r['rouge2']} | {r['rougeL']} | {r['avg_words']} | {r['sec_per_article']} |"
              for r in rows]
    (out_dir / "rouge_scores.md").write_text("\n".join(table) + "\n")
    (out_dir / "run_info.json").write_text(json.dumps({
        "articles": n,
        "dataset": "abisee/cnn_dailymail 3.0.0, test split (first N articles)",
        "metric": "ROUGE F1 x100, Porter stemmer",
        "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "machine": f"{platform.system()} {platform.machine()}",
    }, indent=2))
    return rows, table, n


def update_readme(table, n, readme="README.md"):
    """Insert or replace a '## Results' section, placed just before '## Run it'."""
    path = Path(readme)
    text = path.read_text(encoding="utf-8")
    section = (f"## Results\n\nROUGE F1 (×100) on {n} CNN/DailyMail test articles. Higher is better.\n\n"
               + "\n".join(table) + "\n\n")
    start = text.find("## Results")
    if start != -1:
        end = text.find("\n## ", start + 1)
        text = text[:start] + section + (text[end + 1:] if end != -1 else "")
    else:
        anchor = text.find("## Run it")
        text = text[:anchor] + section + text[anchor:] if anchor != -1 else text.rstrip() + "\n\n" + section
    path.write_text(text, encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=100, help="number of test articles (default 100)")
    p.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    p.add_argument("--out", default="results")
    p.add_argument("--update-readme", action="store_true", help="write the results table into README.md")
    a = p.parse_args()

    device = pick_device()
    print(f"Device: {device}. Loading models...")
    summarizers = build(a.methods, device)
    print(f"Scoring {a.n} CNN/DailyMail test articles (streamed, nothing saved)...")
    _, table, n = evaluate(stream_articles(a.n), summarizers, a.methods, a.out)
    print(f"\nROUGE F1 on {n} articles:\n")
    print("\n".join(table))
    print(f"\nSaved to {a.out}/")
    if a.update_readme:
        update_readme(table, n)
        print("README.md updated with the results table.")


if __name__ == "__main__":
    main()
