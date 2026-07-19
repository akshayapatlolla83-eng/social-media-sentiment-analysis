# Social Media Sentiment Analysis

## 📌 Overview
This project performs sentiment analysis on short social media-style text using **Python**, **NLP**, and **Machine Learning**. It includes:
- A **CLI script (`main.py`)** to train/evaluate and run predictions.
- A **Streamlit web app (`app.py`)** to interactively predict sentiment for custom inputs.

## 🚀 Features
- **Data Preprocessing**: lowercasing, URL/emoji/punctuation cleanup, tokenization, stopword removal.
- **Feature Extraction**: TF-IDF vectorization.
- **Sentiment Classification**: Logistic Regression (easily swappable).
- **Custom Prediction**: classify any user input (CLI or Web UI).
- **Xquik CSV Imports**: batch-predict saved exports using common text column names.
- **Sample Dataset**: small CSV included to try the pipeline quickly.
- **Scalable Design**: ready to plug in real social media APIs (Twitter/X, Reddit).
- **Optional Deep Learning**: easily extend to BERT/RoBERTa with `transformers`.

## 🔮 Future Enhancements
- Real-time predictions from live APIs (Twitter/X, Reddit) with streaming dashboards.
- Interactive analytics dashboard (Streamlit) for sentiment timelines and word clouds.
- Multi-language support and domain-specific sentiment lexicons.
- Stronger models (BERT, RoBERTa) and hyperparameter tuning.
- Topic modeling and trend detection.
- Database integration for storing results.

---

## 🧰 Tech Stack
- **Python 3.9+**
- **Libraries**: nltk, scikit-learn, pandas, numpy, streamlit, matplotlib
- **(Optional)**: transformers, torch, tensorflow

---

## 📂 Project Structure
```
social-media-sentiment-analysis/
├── README.md
├── requirements.txt
├── main.py
├── app.py
├── xquik_export.py
├── test_xquik_export.py
├── .gitignore
├── LICENSE
├── sample_dataset.csv
├── app_demo.png
└── example_output.txt
```

---

## ⚙️ Setup

### 1) Create and activate a virtual environment (recommended)
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
```

### 2) Install dependencies
```bash
pip install -r requirements.txt
```

> If you're not using deep learning, you can remove `torch`, `tensorflow`, and `transformers` from `requirements.txt` to make installs faster.

---

## ▶️ Run the CLI
```bash
python main.py --train sample_dataset.csv --save-model models/model.pkl
python main.py --predict "I love this project!" --load-model models/model.pkl
```

Example output is saved in `example_output.txt`.

---

## 🖥️ Run the Web App (Streamlit)
```bash
streamlit run app.py
```
Then open the local URL that appears (usually http://localhost:8501).

---

## 📝 Notes
- The first run may download NLTK resources (stopwords, punkt).
- `models/` folder is created automatically when training with `--save-model`.
- To use your own dataset, provide a CSV with columns: `text,label`.

## Xquik CSV Imports

The Streamlit batch uploader accepts standard `text` CSVs and [Xquik tweet-search exports](https://docs.xquik.com/guides/tweet-search-export). It recognizes `tweet_text`, `full_text`, `content`, `body`, `message`, and `comment` as text fields while preserving a source ID in downloaded predictions.

Xquik is an independent third-party service. Not affiliated with X Corp. "Twitter" and "X" are trademarks of X Corp.

---

## 📜 License
Licensed under the **MIT License**. See [LICENSE](LICENSE).

---

## 🙌 Acknowledgements
Built with ❤️ for learning NLP + ML basics. Contributions and suggestions are welcome!
