import numpy as np
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix


def evaluate_model(name, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
    }

    print(f"\nModel: {name}")
    print("----------------------------------------")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Precision (macro): {metrics['precision_macro']:.4f}")
    print(f"Recall (macro): {metrics['recall_macro']:.4f}")
    print(f"F1 score (macro): {metrics['f1_macro']:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=iris.target_names, zero_division=0))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    return metrics


if __name__ == "__main__":
    iris = datasets.load_iris()
    X = iris.data
    y = iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    models = [
        (
            "Logistic Regression",
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=200, random_state=42)),
            ]),
        ),
        (
            "K-Nearest Neighbors",
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_neighbors=5)),
            ]),
        ),
        (
            "Support Vector Machine",
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", probability=False, random_state=42)),
            ]),
        ),
        (
            "Decision Tree",
            DecisionTreeClassifier(random_state=42),
        ),
        (
            "Random Forest",
            RandomForestClassifier(n_estimators=100, random_state=42),
        ),
        (
            "Gaussian Naive Bayes",
            GaussianNB(),
        ),
    ]

    all_metrics = []
    print("Iris Flower Classification Metrics for Multiple Models")
    print("===============================================")

    for name, model in models:
        metrics = evaluate_model(name, model, X_train, X_test, y_train, y_test)
        all_metrics.append((name, metrics))

    print("\nSummary Table")
    print("----------------------------------------")
    print("{:<22} {:<10} {:<12} {:<10} {:<10}".format("Model", "Accuracy", "Precision", "Recall", "F1"))
    for name, metrics in all_metrics:
        print(
            "{:<22} {:<10.4f} {:<12.4f} {:<10.4f} {:<10.4f}".format(
                name,
                metrics["accuracy"],
                metrics["precision_macro"],
                metrics["recall_macro"],
                metrics["f1_macro"],
            )
        )
