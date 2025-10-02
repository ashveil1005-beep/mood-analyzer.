import joblib
import argparse

def predict_sentiment(text):
    model = joblib.load("models/mood_classifier.pkl")
    prediction = model.predict([text])[0]
    return prediction

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Mood Analyzer - Predict sentiment of text")
    parser.add_argument("--text", type=str, required=True, help="Input text to analyze")
    args = parser.parse_args()

    sentiment = predict_sentiment(args.text)
    print(f"Text: {args.text}\nPredicted Sentiment: {sentiment}")
