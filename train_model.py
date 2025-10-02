import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import os

def main():
    data = {
        "text": [
            "I love this product, it's amazing!",
            "This is the worst experience ever.",
            "I feel okay, nothing special.",
            "Absolutely fantastic service, very happy.",
            "Terrible! I hate it.",
            "Not bad, could be better."
        ],
        "label": ["Positive", "Negative", "Neutral", "Positive", "Negative", "Neutral"]
    }
    df = pd.DataFrame(data)

    X_train, X_test, y_train, y_test = train_test_split(df["text"], df["label"], test_size=0.2, random_state=42)

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", LogisticRegression(max_iter=200))
    ])

    pipeline.fit(X_train, y_train)
    print("Model trained. Accuracy on training data:", pipeline.score(X_train, y_train))

    os.makedirs("models", exist_ok=True)
    joblib.dump(pipeline, "models/mood_classifier.pkl")
    print("Model saved to models/mood_classifier.pkl")

if __name__ == "__main__":
    main()
