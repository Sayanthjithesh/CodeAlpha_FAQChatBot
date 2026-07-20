# CodeAlpha_FAQChatBot

An AI-powered FAQ chatbot built for the CodeAlpha Artificial Intelligence Internship — Task 2.

## How It Works

1. **Data Collection** — FAQs (question/answer pairs) are stored in `faqs.csv`.
2. **Preprocessing** — Each question is lowercased, tokenized, stripped of punctuation and stopwords, and lemmatized using **NLTK**.
3. **Matching** — All FAQ questions are converted into TF-IDF vectors (`scikit-learn`). A user's question is vectorized the same way, and **cosine similarity** finds the closest matching FAQ.
4. **Response** — The answer belonging to the best-matching FAQ is returned. If nothing scores above a similarity threshold, the bot asks the user to rephrase.
5. **UI (optional)** — A simple chat interface is built with **Streamlit**.

## Project Structure

```
CodeAlpha_FAQChatBot/
├── faqs.csv            # FAQ dataset (question, answer)
├── chatbot.py           # Core chatbot logic (preprocessing + matching) + CLI mode
├── streamlit_app.py      # Optional web chat UI
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Run — Command Line Version

```bash
python chatbot.py
```

Type your questions, and type `quit` to exit.

## Run — Web Chat UI (optional, recommended for the video demo)

```bash
streamlit run streamlit_app.py
```

This opens a browser-based chat window at `http://localhost:8501`.

## Customizing for Your Own Topic

Replace the contents of `faqs.csv` with your own question/answer pairs (any topic/product works — e.g. a college's admission FAQs, a product's support FAQs, etc.). No code changes are needed — the chatbot automatically adapts to whatever FAQs you provide.

## Example

```
You: how do I apply for internship
Bot: You can apply through the official CodeAlpha website by filling out the internship application form.

You: is it a paid internship
Bot: Most CodeAlpha internships are unpaid but provide certificates, letters of recommendation, and real-world project experience.
```

## Notes

- Similarity threshold (default `0.3`) controls how "confident" the bot must be before answering. Lower it if the bot is too often saying "I don't understand"; raise it if it's giving wrong matches for unrelated questions.
- Built with: Python, pandas, NLTK, scikit-learn, Streamlit.
