"""
main.py — Run the News Summarization System
============================================
Usage:
    python main.py                         # uses the default demo URL
    python main.py <url>                   # summarize any news article
    python main.py --no-abstractive <url>  # skip the BART model (faster)

Examples:
    python main.py https://www.bbc.com/news/articles/c9dl3xg3x0xo
    python main.py --no-abstractive https://edition.cnn.com/...
"""

import sys
import textwrap
from summarizer import summarize_url

# ── Default demo URL (swap for any news article) ─────────────────────────────
DEFAULT_URL = "https://edition.cnn.com/2026/04/02/us/us-army-new-grenade-intl-hnk-ml"


def print_separator(char: str = "─", width: int = 70) -> None:
    print(char * width)


def pretty_print(result: dict) -> None:
    """Nicely format the summarization results in the terminal."""
    print()
    print_separator("═")
    print("  NEWS SUMMARIZATION SYSTEM — Results")
    print_separator("═")

    print(f"\n📰 URL        : {result['url']}")
    print(f"📊 Word count : {result['word_count']:,} words")

    print_separator()
    print("🔑 KEY TOPICS")
    print_separator()
    print("  " + "  ·  ".join(f"#{t}" for t in result["topics"]))

    print_separator()
    print("📝 EXTRACTIVE SUMMARY  (TF-IDF sentence ranking)")
    print_separator()
    wrapped = textwrap.fill(result["extractive"], width=68,
                            initial_indent="  ", subsequent_indent="  ")
    print(wrapped)

    if result.get("abstractive"):
        print_separator()
        print("🤖 ABSTRACTIVE SUMMARY  (BART-large-CNN)")
        print_separator()
        wrapped_abs = textwrap.fill(result["abstractive"], width=68,
                                    initial_indent="  ", subsequent_indent="  ")
        print(wrapped_abs)
    else:
        print_separator()
        print("ℹ️  Abstractive summary was skipped.")

    print_separator("═")
    print()


def main():
    # Parse simple CLI args
    args = sys.argv[1:]
    use_abstractive = True

    if "--no-abstractive" in args:
        use_abstractive = False
        args = [a for a in args if a != "--no-abstractive"]

    url = args[0] if args else DEFAULT_URL

    try:
        result = summarize_url(url, use_abstractive=use_abstractive)
        pretty_print(result)
    except Exception as err:
        print(f"\n❌ Error: {err}")
        print("   Make sure the URL is accessible and try again.\n")
        sys.exit(1)


if __name__ == "__main__":
    main()