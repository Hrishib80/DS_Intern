import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


def load_data(path=None):
    data_path = Path(path) if path else Path(__file__).parent / "spam.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    try:
        df = pd.read_csv(data_path, encoding="latin-1")
    except UnicodeDecodeError:
        df = pd.read_csv(data_path)

    print(f"Loaded dataset: {data_path} -> shape={df.shape}")
    return df


def clean_data(df):
    df = df.copy()

    if {"v1", "v2"}.issubset(df.columns):
        df = df[["v1", "v2"]]
        df.columns = ["label", "message"]
    elif {"label", "message"}.issubset(df.columns):
        df = df[["label", "message"]]
    else:
        raise ValueError("Expected columns 'v1' and 'v2', or 'label' and 'message'.")

    df = df.dropna()
    df["label"] = df["label"].str.strip().str.lower()
    df["message"] = df["message"].astype(str).str.strip()
    df = df[df["label"].isin(["ham", "spam"])]
    df = df[df["message"] != ""]
    df["target"] = df["label"].map({"ham": 0, "spam": 1})

    return df.drop_duplicates(subset=["label", "message"])


def summarize_data(df):
    print("\n=== Dataset Summary ===")
    print(f"Rows: {df.shape[0]}")
    print(f"Spam messages: {(df['label'] == 'spam').sum()}")
    print(f"Ham messages : {(df['label'] == 'ham').sum()}")
    print("\nSample messages:")
    print(df[["label", "message"]].head(8).to_string(index=False))


def train_models(X_train, X_test, y_train, y_test):
    models = {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    }

    results = {}
    for name, classifier in models.items():
        pipeline = Pipeline(
            steps=[
                (
                    "tfidf",
                    TfidfVectorizer(
                        lowercase=True,
                        stop_words="english",
                        ngram_range=(1, 2),
                        min_df=2,
                    ),
                ),
                ("model", classifier),
            ]
        )

        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(y_test, predictions)
        recall = recall_score(y_test, predictions)
        f1 = f1_score(y_test, predictions)

        results[name] = {
            "model": pipeline,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "predictions": predictions,
        }

        print(f"\n{name}")
        print(f"Accuracy : {accuracy:.3f}")
        print(f"Precision: {precision:.3f}")
        print(f"Recall   : {recall:.3f}")
        print(f"F1 Score : {f1:.3f}")
        print("Confusion Matrix:")
        print(confusion_matrix(y_test, predictions))

    return results


def save_best_model(results):
    best_name = max(results, key=lambda name: results[name]["f1"])
    model_path = Path(__file__).parent / "best_spam_detector.joblib"
    joblib.dump(results[best_name]["model"], model_path)
    print(f"\nBest model: {best_name}")
    print(f"Saved model to: {model_path}")
    return best_name, model_path


def show_detailed_report(name, results, y_test):
    predictions = results[name]["predictions"]
    print("\nClassification report for best model:")
    print(classification_report(y_test, predictions, target_names=["ham", "spam"]))


def predict_examples(model):
    examples = [
        "Congratulations! You won a free ticket. Text WIN to claim your prize now.",
        "Hey, are we still meeting for lunch tomorrow?",
        "Urgent! Your account has been selected for a cash reward. Call now.",
    ]

    predictions = model.predict(examples)
    print("\nExample predictions:")
    for message, prediction in zip(examples, predictions):
        label = "spam" if prediction == 1 else "ham"
        print(f"{label.upper():4} -> {message}")


def main():
    df = clean_data(load_data())
    summarize_data(df)

    X_train, X_test, y_train, y_test = train_test_split(
        df["message"],
        df["target"],
        test_size=0.2,
        random_state=42,
        stratify=df["target"],
    )

    results = train_models(X_train, X_test, y_train, y_test)
    best_name, _ = save_best_model(results)
    show_detailed_report(best_name, results, y_test)
    predict_examples(results[best_name]["model"])


if __name__ == "__main__":
    main()
