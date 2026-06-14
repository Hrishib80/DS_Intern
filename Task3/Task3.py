import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from urllib.request import urlretrieve

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_URL = "https://raw.githubusercontent.com/amankharwal/Website-data/master/CarPrice.csv"


def load_data(path=None):
    task_dir = Path(__file__).parent
    linked_dataset = task_dir / "CarPrice.csv"
    fallback_paths = [task_dir / "car data.csv", task_dir.parent / "car data.csv"]

    if path:
        data_path = Path(path)
    else:
        data_path = linked_dataset

    if not data_path.exists():
        if data_path == linked_dataset:
            print("Downloading CarPrice.csv from the project link...")
            try:
                urlretrieve(DATA_URL, data_path)
            except Exception as exc:
                fallback = next((item for item in fallback_paths if item.exists()), None)
                if fallback is None:
                    raise FileNotFoundError(
                        "Could not download CarPrice.csv and no fallback car dataset was found."
                    ) from exc
                print(f"Download failed, using fallback dataset: {fallback}")
                data_path = fallback
        else:
            raise FileNotFoundError(f"Dataset not found: {data_path}")

    df = pd.read_csv(data_path)
    print(f"Loaded dataset: {data_path} -> shape={df.shape}")
    return df


def clean_data(df):
    df = df.copy()
    df.columns = [col.strip() for col in df.columns]

    if "CarName" in df.columns:
        df["Brand"] = df["CarName"].astype(str).str.split().str[0].str.lower()
        df = df.drop(columns=["CarName"])

    if "car_ID" in df.columns:
        df = df.drop(columns=["car_ID"])

    if "Year" in df.columns:
        latest_year = int(df["Year"].max())
        df["Car_Age"] = latest_year - df["Year"]
        df = df.drop(columns=["Year"])

    return df.drop_duplicates()


def split_features_target(df):
    target = "price" if "price" in df.columns else "Selling_Price"
    if target not in df.columns:
        raise ValueError("Could not find the target column. Expected 'price' or 'Selling_Price'.")

    df = df.dropna(subset=[target]).copy()
    y = pd.to_numeric(df[target], errors="coerce")
    df = df.loc[y.notna()].copy()
    y = y.loc[y.notna()]

    X = df.drop(columns=[target])
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    for col in numeric_features:
        X[col] = pd.to_numeric(X[col], errors="coerce")
        X[col] = X[col].fillna(X[col].median())

    for col in categorical_features:
        X[col] = X[col].astype(str).fillna("Unknown")

    return X, y, numeric_features, categorical_features, target


def summarize_data(df, target):
    print("\n=== Dataset Summary ===")
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")
    print("\nMissing values:")
    print(df.isna().sum())
    print("\nTarget summary:")
    print(df[target].describe())


def build_preprocessor(numeric_features, categorical_features):
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ],
        remainder="drop",
    )


def train_models(X, y, numeric_features, categorical_features):
    preprocessor = build_preprocessor(numeric_features, categorical_features)
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            random_state=42,
            n_jobs=-1,
        ),
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    results = {}
    for name, model in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        mae = mean_absolute_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)

        results[name] = {
            "model": pipeline,
            "rmse": rmse,
            "mae": mae,
            "r2": r2,
        }

        print(f"\n{name}")
        print(f"RMSE: {rmse:.2f}")
        print(f"MAE : {mae:.2f}")
        print(f"R2  : {r2:.3f}")

    return results


def save_best_model(results):
    best_name = min(results, key=lambda name: results[name]["rmse"])
    model_path = Path(__file__).parent / "best_car_price_model.joblib"
    joblib.dump(results[best_name]["model"], model_path)
    print(f"\nBest model: {best_name}")
    print(f"Saved model to: {model_path}")
    return best_name, model_path


def predict_sample(best_model, X):
    sample = X.head(5)
    predictions = best_model.predict(sample)
    output = sample.copy()
    output["Predicted_Price"] = predictions
    print("\nSample predictions:")
    print(output.to_string(index=False))


def main():
    df = clean_data(load_data())
    X, y, numeric_features, categorical_features, target = split_features_target(df)

    summarize_data(df, target)
    print("\nNumeric features:", numeric_features)
    print("Categorical features:", categorical_features)

    results = train_models(X, y, numeric_features, categorical_features)
    best_name, _ = save_best_model(results)
    predict_sample(results[best_name]["model"], X)


if __name__ == "__main__":
    main()
