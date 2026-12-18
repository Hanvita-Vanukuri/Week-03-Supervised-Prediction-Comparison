"""Independent Week 3 task: wine classification + fictional delivery-time regression."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report,
    mean_absolute_error, mean_squared_error, r2_score
)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
DATA = ROOT / "data"
OUT.mkdir(exist_ok=True)
DATA.mkdir(exist_ok=True)
RANDOM_STATE = 42


def make_delivery_data(n=120, seed=42):
    """Create fictional, reproducible store-delivery examples; no real customer data."""
    if n < 2:
        raise ValueError("At least 2 rows are required to create development and test sets.")
    rng = np.random.default_rng(seed)
    distance = rng.uniform(1.0, 25.0, n)
    items = rng.integers(1, 16, n)
    traffic = rng.uniform(0.0, 1.0, n)
    weather = rng.uniform(0.0, 20.0, n)
    noise = rng.normal(0.0, 3.0, n)
    minutes = 12 + 2.1 * distance + 0.7 * items + 18 * traffic + 0.55 * weather + noise
    return pd.DataFrame({
        "distance_km": distance.round(2),
        "item_count": items,
        "traffic_index": traffic.round(3),
        "weather_delay_min": weather.round(2),
        "delivery_time_min": minutes.round(2),
    })


def validate_prediction_batch(rows, expected_features):
    """Small input-contract helper used by tests and the report."""
    arr = np.asarray(rows, dtype=float)
    if arr.size == 0:
        raise ValueError("Prediction input cannot be empty.")
    if arr.ndim != 2 or arr.shape[1] != expected_features:
        raise ValueError(f"Expected a 2D batch with {expected_features} features.")
    if not np.isfinite(arr).all():
        raise ValueError("Prediction input must contain only finite numbers.")
    return arr


def run():
    report = []
    report.append("WEEK 3 — INDEPENDENT SUPERVISED PREDICTION COMPARISON")
    report.append("=" * 58)

    # Regression: create once, then use identical development folds for all candidates.
    delivery = make_delivery_data()
    delivery.to_csv(DATA / "synthetic_delivery_data.csv", index=False)
    feature_cols = ["distance_km", "item_count", "traffic_index", "weather_delay_min"]
    X_reg = delivery[feature_cols].to_numpy()
    y_reg = delivery["delivery_time_min"].to_numpy()
    X_reg_dev, X_reg_test, y_reg_dev, y_reg_test = train_test_split(
        X_reg, y_reg, test_size=0.20, random_state=RANDOM_STATE
    )
    regressors = {
        "dummy_mean": DummyRegressor(strategy="mean"),
        "linear": LinearRegression(),
        "polynomial_degree_2": make_pipeline(
            PolynomialFeatures(degree=2, include_bias=False), LinearRegression()
        ),
    }
    reg_scores = {}
    for name, estimator in regressors.items():
        scores = -cross_val_score(
            estimator, X_reg_dev, y_reg_dev, cv=5,
            scoring="neg_mean_absolute_error"
        )
        reg_scores[name] = float(scores.mean())
    selected_reg_name = min(reg_scores, key=reg_scores.get)
    selected_reg = regressors[selected_reg_name]
    selected_reg.fit(X_reg_dev, y_reg_dev)
    reg_pred = selected_reg.predict(X_reg_test)
    reg_mae = mean_absolute_error(y_reg_test, reg_pred)
    reg_rmse = float(np.sqrt(mean_squared_error(y_reg_test, reg_pred)))
    reg_r2 = r2_score(y_reg_test, reg_pred)
    pd.DataFrame({
        "actual_delivery_time_min": y_reg_test.round(2),
        "predicted_delivery_time_min": reg_pred.round(2),
        "absolute_error_min": np.abs(y_reg_test - reg_pred).round(2),
    }).to_csv(OUT / "delivery_test_predictions.csv", index=False)

    report += [
        "", "REGRESSION — FICTIONAL STORE DELIVERY TIME",
        f"Features: {feature_cols}",
        "Target: delivery_time_min (numeric minutes)",
        f"Rows: {len(delivery)} total; {len(X_reg_dev)} development; {len(X_reg_test)} held-out test",
        "5-fold development validation MAE (lower is better):",
    ]
    for name, score in reg_scores.items():
        report.append(f"  {name}: {score:.3f}")
    report += [
        f"Selected using development validation only: {selected_reg_name}",
        f"Held-out MAE: {reg_mae:.3f} minutes",
        f"Held-out RMSE: {reg_rmse:.3f} minutes",
        f"Held-out R2: {reg_r2:.3f}",
        f"Held-out prediction shape: {reg_pred.shape}",
    ]

    # Controlled variation: degree 3 compared on the same development folds only.
    degree3 = make_pipeline(
        PolynomialFeatures(degree=3, include_bias=False), LinearRegression()
    )
    degree3_scores = -cross_val_score(
        degree3, X_reg_dev, y_reg_dev, cv=5, scoring="neg_mean_absolute_error"
    )
    report.append(
        f"Controlled variation — polynomial degree 3 validation MAE: {degree3_scores.mean():.3f} "
        f"(degree 2 validation MAE: {reg_scores['polynomial_degree_2']:.3f}); "
        "test data was not used for this comparison."
    )

    plt.figure(figsize=(7, 5))
    names = list(reg_scores.keys())
    vals = [reg_scores[k] for k in names]
    plt.bar(names, vals)
    plt.ylabel("5-fold validation MAE (minutes)")
    plt.title("Delivery-time regressor comparison")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(OUT / "regression_validation_comparison.png", dpi=150)
    plt.close()

    # Classification: built-in Wine data, same stratified development split for all models.
    wine = load_wine()
    X_cls, y_cls = wine.data, wine.target
    X_cls_dev, X_cls_test, y_cls_dev, y_cls_test = train_test_split(
        X_cls, y_cls, test_size=0.20, random_state=RANDOM_STATE, stratify=y_cls
    )
    classifiers = {
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000)
        ),
        "knn_k5": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "svm_rbf": make_pipeline(StandardScaler(), SVC(kernel="rbf")),
    }
    cls_scores = {}
    for name, estimator in classifiers.items():
        scores = cross_val_score(
            estimator, X_cls_dev, y_cls_dev, cv=5, scoring="f1_macro"
        )
        cls_scores[name] = float(scores.mean())
    selected_cls_name = max(cls_scores, key=cls_scores.get)
    selected_cls = classifiers[selected_cls_name]
    selected_cls.fit(X_cls_dev, y_cls_dev)
    cls_pred = selected_cls.predict(X_cls_test)
    cls_accuracy = accuracy_score(y_cls_test, cls_pred)
    cls_f1 = f1_score(y_cls_test, cls_pred, average="macro")
    report += [
        "", "CLASSIFICATION — BUILT-IN WINE DATASET",
        f"Features: {X_cls.shape[1]} numeric wine measurements",
        "Target: wine class label (one of 3 categories)",
        f"Rows: {len(X_cls)} total; {len(X_cls_dev)} development; {len(X_cls_test)} held-out test",
        "5-fold development validation macro-F1 (higher is better):",
    ]
    for name, score in cls_scores.items():
        report.append(f"  {name}: {score:.3f}")
    report += [
        f"Selected using development validation only: {selected_cls_name}",
        f"Held-out accuracy: {cls_accuracy:.3f}",
        f"Held-out macro-F1: {cls_f1:.3f}",
        f"Held-out prediction shape: {cls_pred.shape}",
        "Held-out classification report:",
        classification_report(y_cls_test, cls_pred, target_names=wine.target_names, zero_division=0),
    ]

    # Controlled variation: KNN k=3 vs k=5 on development folds only.
    knn3 = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3))
    knn3_scores = cross_val_score(
        knn3, X_cls_dev, y_cls_dev, cv=5, scoring="f1_macro"
    )
    report.append(
        f"Controlled variation — KNN k=3 validation macro-F1: {knn3_scores.mean():.3f}; "
        f"KNN k=5 validation macro-F1: {cls_scores['knn_k5']:.3f}. "
        "Only development folds were used to compare k."
    )

    # Boundary/contract evidence.
    valid_batch = validate_prediction_batch(X_reg_test[:1], expected_features=4)
    report.append(f"Boundary check — one delivery row accepted with shape {valid_batch.shape}.")
    try:
        validate_prediction_batch([], expected_features=4)
        empty_result = "UNEXPECTEDLY ACCEPTED"
    except ValueError as exc:
        empty_result = f"Correctly rejected empty input: {exc}"
    report.append(f"Boundary check — empty prediction batch: {empty_result}.")
    try:
        validate_prediction_batch([[1, 2]], expected_features=4)
        shape_result = "UNEXPECTEDLY ACCEPTED"
    except ValueError as exc:
        shape_result = f"Correctly rejected wrong feature count: {exc}"
    report.append(f"Boundary check — wrong feature count: {shape_result}.")

    (OUT / "independent_task_report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    summary = {
        "regression_validation_mae": reg_scores,
        "selected_regressor": selected_reg_name,
        "regression_test_mae": float(reg_mae),
        "regression_test_rmse": reg_rmse,
        "regression_test_r2": float(reg_r2),
        "classification_validation_macro_f1": cls_scores,
        "selected_classifier": selected_cls_name,
        "classification_test_accuracy": float(cls_accuracy),
        "classification_test_macro_f1": float(cls_f1),
        "regression_split_sizes": {"development": len(X_reg_dev), "test": len(X_reg_test)},
        "classification_split_sizes": {"development": len(X_cls_dev), "test": len(X_cls_test)},
        "controlled_variation": {
            "polynomial_degree_3_validation_mae": float(degree3_scores.mean()),
            "knn_k3_validation_macro_f1": float(knn3_scores.mean()),
        },
    }
    (OUT / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n".join(report[:25]))
    print(f"\nFull report saved to: {OUT / 'independent_task_report.txt'}")


if __name__ == "__main__":
    run()
