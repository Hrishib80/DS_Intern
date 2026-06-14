import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


def load_data(path=None):
    data_path = Path(path) if path else Path(__file__).parent / "Advertising.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    df = pd.read_csv(data_path)
    print(f"Loaded dataset: {data_path} -> shape={df.shape}")
    return df


def clean_data(df):
    df = df.copy()
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

    expected_columns = ["TV", "Radio", "Newspaper", "Sales"]
    missing_columns = [col for col in expected_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    for col in expected_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df.dropna(subset=expected_columns).drop_duplicates()


def summarize_data(df):
    print("\n=== Dataset Summary ===")
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.columns.tolist()}")
    print("\nMissing values:")
    print(df.isna().sum())
    print("\nStatistics:")
    print(df.describe().to_string())
    print("\nCorrelation with Sales:")
    print(df.corr(numeric_only=True)["Sales"].sort_values(ascending=False).to_string())


def train_models(X_train, X_test, y_train, y_test):
    models = {
        "Linear Regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ]
        ),
        "Ridge Regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=1.0)),
            ]
        ),
        "Polynomial Regression": Pipeline(
            steps=[
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ]
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            random_state=42,
            n_jobs=-1,
        ),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        mae = mean_absolute_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)

        results[name] = {
            "model": model,
            "rmse": rmse,
            "mae": mae,
            "r2": r2,
            "predictions": predictions,
        }

        print(f"\n{name}")
        print(f"RMSE: {rmse:.3f}")
        print(f"MAE : {mae:.3f}")
        print(f"R2  : {r2:.3f}")

    return results


def save_best_model(results):
    best_name = min(results, key=lambda name: results[name]["rmse"])
    model_path = Path(__file__).parent / "best_sales_prediction_model.joblib"
    joblib.dump(results[best_name]["model"], model_path)
    print(f"\nBest model: {best_name}")
    print(f"Saved model to: {model_path}")
    return best_name, model_path


def show_sample_predictions(model, X_test, y_test):
    output = X_test.copy()
    output["Actual_Sales"] = y_test
    output["Predicted_Sales"] = model.predict(X_test)
    print("\nSample predictions:")
    print(output.head(10).to_string(index=False))


def predict_custom_budget(model):
    examples = pd.DataFrame(
        [
            {"TV": 230.0, "Radio": 38.0, "Newspaper": 69.0},
            {"TV": 75.0, "Radio": 20.0, "Newspaper": 30.0},
            {"TV": 150.0, "Radio": 10.0, "Newspaper": 15.0},
        ]
    )
    examples["Predicted_Sales"] = model.predict(examples)
    print("\nCustom advertising budget predictions:")
    print(examples.to_string(index=False))


def main():
    df = clean_data(load_data())
    summarize_data(df)

    features = ["TV", "Radio", "Newspaper"]
    target = "Sales"
    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    results = train_models(X_train, X_test, y_train, y_test)
    best_name, _ = save_best_model(results)
    best_model = results[best_name]["model"]

    show_sample_predictions(best_model, X_test, y_test)
    predict_custom_budget(best_model)


if __name__ == "__main__":
    main()
