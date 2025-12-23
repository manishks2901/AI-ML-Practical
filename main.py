from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


def print_section(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def print_dataframe_info(df: pd.DataFrame, label: str) -> None:
    print(f"\n{label} - first 5 rows:")
    print(df.head())
    print(f"\n{label} - column names:")
    print(list(df.columns))
    print(f"\n{label} - summary statistics:")
    print(df.describe(include="all"))


def ensure_login_attempts_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        rng = np.random.default_rng(42)
        hours = np.arange(1, 11)
        data = {
            "Hour": hours,
            "Successful_Logins": rng.integers(80, 180, size=10),
            "Failed_Logins": rng.integers(5, 60, size=10),
        }
        df = pd.DataFrame(data)
        df.to_csv(path, index=False)
    return pd.read_csv(path)


def ensure_firewall_logs_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        rng = np.random.default_rng(123)
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        data = {
            "Date": dates.date,
            "Blocked_IPs": rng.integers(30, 140, size=10),
            "Allowed_IPs": rng.integers(500, 1200, size=10),
            "Alerts_Count": rng.integers(20, 120, size=10),
        }
        df = pd.DataFrame(data)
        df.to_csv(path, index=False)
    return pd.read_csv(path)


def plot_failed_logins(df: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(8, 4))
    plt.bar(df["Hour"].astype(str), df["Failed_Logins"], color="#d95f02")
    plt.title("Failed Logins per Hour")
    plt.xlabel("Hour")
    plt.ylabel("Failed Logins")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_firewall_alerts(df: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(8, 4))
    plt.plot(df["Date"], df["Alerts_Count"], marker="o", color="#1b9e77")
    plt.title("Firewall Alerts Count Over Days")
    plt.xlabel("Date")
    plt.ylabel("Alerts Count")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def correlation_analysis(df: pd.DataFrame, target_col: str) -> None:
    numeric_df = df.select_dtypes(include=[np.number]).copy()
    numeric_df = numeric_df.fillna(numeric_df.median())
    if target_col not in numeric_df.columns:
        print(f"Target column '{target_col}' not found for correlation analysis.")
        return
    correlations = numeric_df.corr()[target_col].drop(target_col)
    correlations = correlations.reindex(
        correlations.abs().sort_values(ascending=False).index
    )
    print("\nCorrelation with target (absolute descending):")
    print(correlations)


def find_dataset_csv() -> Optional[Path]:
    candidates = []
    known_files = ["housing.csv", "california_housing_prices.csv", "california_housing.csv"]
    for filename in known_files:
        candidates.extend(Path.cwd().rglob(filename))
    if candidates:
        return candidates[0]

    cache_root = Path.home() / ".cache" / "kagglehub" / "datasets"
    if cache_root.exists():
        for filename in known_files:
            matches = list(cache_root.rglob(filename))
            if matches:
                return matches[0]
    return None


def load_california_housing() -> Optional[pd.DataFrame]:
    csv_path = find_dataset_csv()
    if csv_path is None:
        try:
            import kagglehub

            dataset_path = Path(
                kagglehub.dataset_download("camnugent/california-housing-prices")
            )
            for filename in ["housing.csv", "california_housing_prices.csv"]:
                candidate = dataset_path / filename
                if candidate.exists():
                    csv_path = candidate
                    break
            if csv_path is None:
                matches = list(dataset_path.rglob("housing.csv"))
                if matches:
                    csv_path = matches[0]
        except Exception as exc:
            print("Could not download dataset via kagglehub.")
            print(f"Details: {exc}")
            print("Run `python dataset.py` and try again.")
            return None

    if csv_path is None or not csv_path.exists():
        print("California housing dataset not found.")
        print("Run `python dataset.py` to download the dataset and try again.")
        return None

    print(f"Loaded dataset from: {csv_path}")
    return pd.read_csv(csv_path)


def get_feature_names(preprocessor: ColumnTransformer) -> Optional[List[str]]:
    try:
        return list(preprocessor.get_feature_names_out())
    except Exception:
        return None


def run_regression_models(df: pd.DataFrame, target_col: str) -> None:
    print_section("3. Regression Dataset Analysis (California Housing)")
    if target_col not in df.columns:
        print(f"Target column '{target_col}' not found in dataset.")
        return

    correlation_analysis(df, target_col)

    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    preprocessor.fit(X_train)
    feature_names = get_feature_names(preprocessor)
    feature_count = len(feature_names) if feature_names else preprocessor.transform(
        X_train.iloc[:1]
    ).shape[1]
    k = min(8, feature_count)

    selector = SelectKBest(score_func=f_regression, k=k)
    X_train_processed = preprocessor.transform(X_train)
    selector.fit(X_train_processed, y_train)

    print(f"\nSelectKBest chosen k: {k}")
    if feature_names:
        selected_features = [
            name for name, keep in zip(feature_names, selector.get_support()) if keep
        ]
        print("Selected features (SelectKBest):")
        print(selected_features)
    else:
        print("Selected features count (SelectKBest):", selector.get_support().sum())

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(random_state=42),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200, random_state=42
        ),
    }

    results = []
    for name, model in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("select", SelectKBest(score_func=f_regression, k=k)),
                ("model", model),
            ]
        )
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        mse = mean_squared_error(y_test, predictions)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, predictions)

        results.append(
            {
                "Model": name,
                "MAE": mae,
                "MSE": mse,
                "RMSE": rmse,
                "R2": r2,
            }
        )

    results_df = pd.DataFrame(results).set_index("Model").sort_values(
        by="R2", ascending=False
    )
    print("\nModel performance comparison:")
    print(results_df)

    best_model = results_df.index[0]
    best_row = results_df.iloc[0]
    print(
        f"\nBest model: {best_model} (highest R2={best_row['R2']:.4f}, "
        f"lowest RMSE among compared models)."
    )


def main() -> None:
    np.random.seed(42)

    print_section("1. Network Login Attempt Analysis")
    login_attempts = np.random.randint(50, 200, size=10)
    print("Login attempts per hour:", login_attempts)
    print(f"Mean login attempts: {np.mean(login_attempts):.2f}")
    print(f"Standard deviation: {np.std(login_attempts):.2f}")

    login_csv_path = Path("login_attempts.csv")
    login_df = ensure_login_attempts_csv(login_csv_path)
    print_dataframe_info(login_df, "login_attempts.csv")

    failed_logins_plot = Path("failed_logins_bar.png")
    plot_failed_logins(login_df, failed_logins_plot)
    print(f"\nSaved bar chart to: {failed_logins_plot}")

    print_section("2. Firewall Alert Trend Monitoring")
    firewall_alerts = np.random.randint(20, 120, size=10)
    print("Firewall alerts per day:", firewall_alerts)
    print(f"Mean firewall alerts: {np.mean(firewall_alerts):.2f}")
    print(f"Standard deviation: {np.std(firewall_alerts):.2f}")

    firewall_csv_path = Path("firewall_logs.csv")
    firewall_df = ensure_firewall_logs_csv(firewall_csv_path)
    print_dataframe_info(firewall_df, "firewall_logs.csv")

    firewall_plot = Path("firewall_alerts_line.png")
    plot_firewall_alerts(firewall_df, firewall_plot)
    print(f"\nSaved line chart to: {firewall_plot}")

    housing_df = load_california_housing()
    if housing_df is not None:
        run_regression_models(housing_df, target_col="median_house_value")


if __name__ == "__main__":
    main()
