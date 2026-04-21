"""
News Summarization System
=========================
Fetches a news article from a URL and produces:
  - Extracted topics
  - Extractive summary (TF-IDF sentence ranking)
  - Abstractive summary (HuggingFace BART-large-CNN)
"""

import re
import requests
from bs4 import BeautifulSoup

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize

from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

from transformers import pipeline
from transformers import BartTokenizer

import warnings
warnings.filterwarnings("ignore")

# ── Download required NLTK data (runs once) ─────────────────────────────────
for pkg in ("punkt", "stopwords", "averaged_perceptron_tagger", "punkt_tab"):
    try:
        nltk.data.find(f"tokenizers/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)


# ── 1. WEB SCRAPING ──────────────────────────────────────────────────────────

def fetch_article(url: str) -> str:
    """
    Downloads a webpage and extracts the main article text.
    Strips scripts, styles, navbars, footers, and ads.
    """
    headers = {"User-Agent": "Mozilla/5.0 (compatible; NewsSummarizer/1.0)"}
    response = requests.get(url, headers=headers, timeout=15)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    # Remove noise tags
    for tag in soup(["script", "style", "nav", "footer", "header",
                     "aside", "advertisement", "figure", "noscript"]):
        tag.decompose()

    # Try to find the main article body
    article = (soup.find("article") or
               soup.find("div", class_=re.compile(r"article|content|story|body", re.I)) or
               soup)

    paragraphs = article.find_all("p")
    text = " ".join(p.get_text(strip=True) for p in paragraphs if len(p.get_text(strip=True)) > 40)

    if not text:
        # Fallback: grab all visible text
        text = soup.get_text(separator=" ", strip=True)

    return text


# ── 2. TEXT PREPROCESSING ────────────────────────────────────────────────────

def preprocess_text(text: str) -> str:
    """Basic text cleanup: collapse whitespace, fix encoding artefacts."""
    text = re.sub(r"\s+", " ", text)
    text = text.strip()
    return text


# ── 3. TOPIC EXTRACTION ──────────────────────────────────────────────────────

def extract_topics(text: str, top_k: int = 8) -> list[str]:
    """
    Returns the top-k most frequent meaningful words (excluding stop-words).
    """
    stop_words = set(stopwords.words("english"))
    tokens = word_tokenize(text.lower())
    # Keep only alphabetic tokens that are not stop-words and length > 3
    meaningful = [w for w in tokens
                  if w.isalpha() and w not in stop_words and len(w) > 3]

    freq = nltk.FreqDist(meaningful)
    return [word for word, _ in freq.most_common(top_k)]


# ── 4. EXTRACTIVE SUMMARY (TF-IDF) ──────────────────────────────────────────

def extractive_summary(text: str, top_n: int = 3) -> str:
    """
    Selects the top-N most informative sentences using TF-IDF scoring.
    Sentences are returned in their original order.
    """
    sentences = sent_tokenize(text)

    if len(sentences) <= top_n:
        return " ".join(sentences)

    tfidf = TfidfVectorizer(stop_words="english")
    matrix = tfidf.fit_transform(sentences)

    # Sum TF-IDF weights per sentence
    scores = np.array(matrix.sum(axis=1)).flatten()

    # Pick top-N sentence indices, preserve original order
    top_indices = sorted(scores.argsort()[::-1][:top_n])
    return " ".join(sentences[i] for i in top_indices)


# ── 5. ABSTRACTIVE SUMMARY (HuggingFace Transformer) ────────────────────────

_summarizer_model = None  # lazy-loaded

def _get_summarizer():
    global _summarizer_model
    if _summarizer_model is None:
        print("  Loading BART model (first run may take a moment)...")
        _tokenizer = BartTokenizer.from_pretrained("facebook/bart-large-cnn")
        _summarizer_model = pipeline(
                "summarization",
                model="facebook/bart-large-cnn",
                tokenizer=_tokenizer,
                clean_up_tokenization_spaces=True,
            )
    return _summarizer_model


def abstractive_summary(text: str,
                        max_length: int = 150,
                        min_length: int = 50) -> str:
    """
    Generates a fluent, abstractive summary using BART-large-CNN.
    Input is chunked to fit within the model's 1024-token limit.
    """
    # Split into ~900-word chunks so we stay inside the token window
    words = text.split()
    chunk_size = 300
    chunks = [" ".join(words[i:i + chunk_size])
          for i in range(0, min(len(words), 900), chunk_size)]  # 3 x 300 = 900 words max
    summarizer = _get_summarizer()
    chunk_summaries = []
    for chunk in chunks[:3]:           # Cap at 3 chunks for speed
        result = summarizer(
            chunk,
            max_length=max_length,
            min_length=min_length,
            do_sample=False,
            truncation=True,
        )
        # Handle both output key formats
        output = result[0]
        text = output.get("summary_text") or output.get("generated_text", "")
        chunk_summaries.append(text)

    # If multiple chunks, run one final pass to merge
    if len(chunk_summaries) > 1:
        merged = " ".join(chunk_summaries)
        final = summarizer(
            merged,
            max_length=max_length,
            min_length=min_length,
            do_sample=False,
            truncation=True,
        )
        output = final[0]
        return output.get("summary_text") or output.get("generated_text", "")


# ── 6. FULL PIPELINE ─────────────────────────────────────────────────────────

def summarize_url(url: str,
                  top_n_sentences: int = 3,
                  top_k_topics: int = 8,
                  use_abstractive: bool = True) -> dict:
    """
    End-to-end pipeline: fetch → preprocess → extract topics →
    extractive summary → (optionally) abstractive summary.

    Returns a dict with keys:
        url, topics, extractive, abstractive (if enabled), word_count
    """
    print(f"\n[1/5] Fetching article from: {url}")
    raw_text = fetch_article(url)

    print("[2/5] Preprocessing text...")
    text = preprocess_text(raw_text)
    word_count = len(text.split())
    print(f"      → {word_count} words extracted")

    print("[3/5] Extracting topics...")
    topics = extract_topics(text, top_k=top_k_topics)

    print("[4/5] Generating extractive summary (TF-IDF)...")
    ext_summary = extractive_summary(text, top_n=top_n_sentences)

    abs_summary = None
    if use_abstractive:
        print("[5/5] Generating abstractive summary (BART)...")
        abs_summary = abstractive_summary(text)
    else:
        print("[5/5] Skipped abstractive summary (use_abstractive=False)")

    return {
        "url": url,
        "word_count": word_count,
        "topics": topics,
        "extractive": ext_summary,
        "abstractive": abs_summary,
    }