"""
FAQ Chatbot - Core Engine
CodeAlpha AI Internship - Task 2

How it works:
1. Load FAQ dataset (question, answer pairs)
2. Preprocess all questions using NLTK (lowercase, tokenize, remove stopwords, lemmatize)
3. Convert preprocessed questions into TF-IDF vectors
4. When user asks something, preprocess it the same way and vectorize it
5. Compute cosine similarity between user question and all FAQ questions
6. Return the answer of the FAQ with the highest similarity score
"""

import pandas as pd
import nltk
import string
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---- One-time NLTK downloads (safe to call every run, it skips if already present) ----
for pkg in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    try:
        nltk.data.find(f"tokenizers/{pkg}") if "punkt" in pkg else nltk.data.find(f"corpora/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))


def preprocess(text: str) -> str:
    """Lowercase, tokenize, remove punctuation/stopwords, lemmatize."""
    text = text.lower()
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in string.punctuation]
    tokens = [t for t in tokens if t not in stop_words]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(tokens)


class FAQChatbot:
    def __init__(self, csv_path: str, similarity_threshold: float = 0.3):
        self.df = pd.read_csv(csv_path)
        self.similarity_threshold = similarity_threshold

        # Preprocess every FAQ question once, upfront
        self.df["processed_question"] = self.df["question"].apply(preprocess)

        # Build TF-IDF matrix from all FAQ questions
        self.vectorizer = TfidfVectorizer()
        self.tfidf_matrix = self.vectorizer.fit_transform(self.df["processed_question"])

    def get_response(self, user_question: str):
        """Return (answer, matched_question, score) for the best matching FAQ."""
        processed_input = preprocess(user_question)
        user_vector = self.vectorizer.transform([processed_input])

        similarities = cosine_similarity(user_vector, self.tfidf_matrix).flatten()
        best_idx = similarities.argmax()
        best_score = similarities[best_idx]

        if best_score < self.similarity_threshold:
            return (
                "Sorry, I couldn't find a close match for that. "
                "Could you rephrase your question?",
                None,
                best_score,
            )

        answer = self.df.iloc[best_idx]["answer"]
        matched_question = self.df.iloc[best_idx]["question"]
        return answer, matched_question, best_score


if __name__ == "__main__":
    bot = FAQChatbot("faqs.csv")
    print("FAQ Chatbot is ready! Type 'quit' to exit.\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("quit", "exit"):
            print("Bot: Goodbye!")
            break
        if not user_input:
            continue

        answer, matched_q, score = bot.get_response(user_input)
        print(f"Bot: {answer}")
        if matched_q:
            print(f"      (matched FAQ: '{matched_q}', similarity: {score:.2f})")
        print()
