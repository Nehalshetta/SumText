"""Summarize a text with Pegasus, BERT (extractive) and the hybrid of both.

Examples:
    python summarize.py examples/sample_article.txt
    python summarize.py --text "Paste a long paragraph here..."
    python summarize.py examples/sample_article.txt --method hybrid
"""
import argparse
import sys
import textwrap
from pathlib import Path

from summarizers import BertExtractive, HybridSummarizer, PegasusSummarizer, lead3, pick_device


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file", nargs="?", help="text file to summarize")
    p.add_argument("--text", help="text to summarize (instead of a file)")
    p.add_argument("--method", choices=["all", "pegasus", "bert", "hybrid", "lead3"], default="all")
    a = p.parse_args()

    if a.text:
        text = a.text
    elif a.file:
        text = Path(a.file).read_text(encoding="utf-8")
    elif not sys.stdin.isatty():
        text = sys.stdin.read()
    else:
        p.error("give a file, --text, or pipe text in")

    methods = ["lead3", "bert", "pegasus", "hybrid"] if a.method == "all" else [a.method]
    device = pick_device()
    print(f"Device: {device}   Input: {len(text.split())} words\n")

    bert = BertExtractive(device=device) if {"bert", "hybrid"} & set(methods) else None
    pegasus = PegasusSummarizer(device=device) if {"pegasus", "hybrid"} & set(methods) else None
    run = {
        "lead3": lead3,
        "bert": bert,
        "pegasus": pegasus,
        "hybrid": HybridSummarizer(bert, pegasus) if bert and pegasus else None,
    }
    labels = {"lead3": "Lead-3 baseline", "bert": "BERT (extractive)",
              "pegasus": "Pegasus (abstractive)", "hybrid": "Hybrid (BERT -> Pegasus)"}
    for m in methods:
        summary = run[m](text)
        print(f"== {labels[m]} ({len(summary.split())} words)")
        print(textwrap.fill(summary, width=90), "\n")


if __name__ == "__main__":
    main()
