# News Summarization System

An automated tool that takes a news article URL, extracts its content, and generates concise summaries. The system provides two types of summaries:
1. **Extractive Summary**: Uses TF-IDF sentence ranking to pull the most important sentences directly from the text.
2. **Abstractive Summary**: Uses the `BART-large-CNN` machine learning model (via Hugging Face Transformers) to generate a human-like, newly written summary.

## Installation

1. Clone this repository (or download the files).
2. Create and activate a Python virtual environment:
   ```powershell
   python -m venv venv
   .\venv\Scripts\activate
   ```
3. Install the required dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

## Usage

You can run the project via the `main.py` entry point. 

**1. Run with the default built-in demo URL:**
```powershell
python main.py
```

**2. Summarize any specific news article:**
```powershell
python main.py https://www.bbc.com/news/articles/c9dl3xg3x0xo
```

**3. Fast Mode (Skip Abstractive Summary):**
The BART model is heavy and can take time to run. If you want a quick summary using only the TF-IDF method, use the `--no-abstractive` flag:
```powershell
python main.py --no-abstractive https://edition.cnn.com/2026/04/02/us/us-army-new-grenade-intl-hnk-ml
```

## Technologies Used
* **BeautifulSoup4 / lxml**: For web scraping and parsing HTML.
* **scikit-learn**: For TF-IDF calculations.
* **NLTK**: For natural language processing and tokenization.
* **PyTorch & Transformers**: For the advanced abstractive text summarization model.
