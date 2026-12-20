"""SumText summarizers.

Three approaches, plus a simple baseline:
- PegasusSummarizer: abstractive. Pegasus fine-tuned on CNN/DailyMail writes a new summary.
- BertExtractive: extractive. Encodes each sentence with BERT and keeps the top-scoring sentences.
- HybridSummarizer: BERT picks the key sentences, then Pegasus rewrites them.
- lead3: the first three sentences, a standard baseline for news articles.
"""
import re

import torch

PEGASUS_NAME = "google/pegasus-cnn_dailymail"
BERT_NAME = "bert-base-uncased"


def pick_device():
    """Use the Apple GPU (MPS) or CUDA when available, otherwise the CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


_nltk_ready = None  # None = not checked yet


def _nltk_available():
    """Check once for NLTK's sentence tokenizer, downloading its small data file (about 4 MB) if needed."""
    global _nltk_ready
    if _nltk_ready is None:
        try:
            import nltk
            try:
                nltk.sent_tokenize("Test. Test.")
            except LookupError:
                nltk.download("punkt_tab", quiet=True)
                nltk.sent_tokenize("Test. Test.")
            _nltk_ready = True
        except Exception:
            _nltk_ready = False
    return _nltk_ready


def split_sentences(text):
    """Sentence split with NLTK when available, else a simple regex."""
    if _nltk_available():
        import nltk
        return [s.strip() for s in nltk.sent_tokenize(text) if s.strip()]
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", text.strip())
    return [p.strip() for p in parts if p.strip()]


def lead3(text):
    return " ".join(split_sentences(text)[:3])


class PegasusSummarizer:
    def __init__(self, name=PEGASUS_NAME, device=None, model=None, tokenizer=None):
        from transformers import PegasusForConditionalGeneration, PegasusTokenizer

        self.device = device or pick_device()
        self.tokenizer = tokenizer or PegasusTokenizer.from_pretrained(name)
        self.model = (model or PegasusForConditionalGeneration.from_pretrained(name)).to(self.device).eval()

    @torch.no_grad()
    def __call__(self, text, max_length=100, num_beams=5):
        inputs = self.tokenizer(text, truncation=True, max_length=1024, return_tensors="pt").to(self.device)
        ids = self.model.generate(
            **inputs,
            max_length=max_length,
            num_beams=num_beams,
            no_repeat_ngram_size=2,
            length_penalty=2.0,
        )
        summary = self.tokenizer.decode(ids[0], skip_special_tokens=True)
        # Pegasus marks sentence breaks with <n>
        return re.sub(r"\s*<n>\s*", " ", summary).strip()


class BertExtractive:
    """Scores sentences by the size of BERT's [CLS] embedding and keeps the top ones in their original order."""

    def __init__(self, name=BERT_NAME, device=None, model=None, tokenizer=None, batch_size=32):
        from transformers import BertModel, BertTokenizer

        self.device = device or pick_device()
        self.tokenizer = tokenizer or BertTokenizer.from_pretrained(name)
        self.model = (model or BertModel.from_pretrained(name)).to(self.device).eval()
        self.batch_size = batch_size

    @torch.no_grad()
    def __call__(self, text, num_sentences=2):
        sentences = split_sentences(text)
        if len(sentences) <= num_sentences:
            return " ".join(sentences)
        scores = []
        for i in range(0, len(sentences), self.batch_size):
            batch = sentences[i:i + self.batch_size]
            enc = self.tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to(self.device)
            cls = self.model(**enc).last_hidden_state[:, 0, :]
            scores.append(torch.linalg.norm(cls, dim=1).cpu())
        scores = torch.cat(scores)
        top = sorted(torch.topk(scores, num_sentences).indices.tolist())
        return " ".join(sentences[i] for i in top)


class HybridSummarizer:
    """Extract the key sentences with BERT, then rewrite them with Pegasus."""

    def __init__(self, bert, pegasus):
        self.bert, self.pegasus = bert, pegasus

    def __call__(self, text, num_sentences=2):
        return self.pegasus(self.bert(text, num_sentences=num_sentences))
