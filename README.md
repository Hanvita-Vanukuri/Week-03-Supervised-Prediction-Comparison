# Week 3 — Supervised Prediction Comparison

## Purpose
This project demonstrates supervised **regression** and **classification** using scikit-learn. It reproduces the supplied Sheet 3 walkthrough and completes the independent Sheet 5 task with different inputs. Regression predicts a numeric delivery time in minutes; classification predicts a wine category.

This is a small teaching exercise. Results on built-in or synthetic data do not establish performance in a real store, logistics operation, or other deployment.

## Data provenance
- Iris, Diabetes, and Wine are built-in teaching datasets provided by scikit-learn; no external download is needed.
- `data/synthetic_delivery_data.csv` is generated locally by `independent_task.py` using a fixed random seed. It contains fictional examples only, not real customer or delivery records.

## Requirements
- Python 3.10 or newer recommended.
- Dependencies are listed in `requirements.txt`: NumPy, pandas, Matplotlib, and scikit-learn.
- No GPU, API key, internet connection, or separately downloaded dataset is required.

## Setup

### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Windows
```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Check the selected interpreter if needed:
```bash
python --version
python -c "import sys; print(sys.executable)"
python -m pip --version
```

## Execution order
Run commands from this project folder with the virtual environment activated.

1. Reproduce the Sheet 3 main walkthrough:
   ```bash
   python lesson.py
   ```
2. Reproduce the Sheet 3 extended comparison:
   ```bash
   python supervised_comparison.py
   ```
3. Reproduce the prediction input-shape contract:
   ```bash
   python prediction_contract.py
   ```
   The intended line is `y = 2x + 5`; predictions for 5 and 6 should be approximately 15 and 17.
4. Run the independent Sheet 5 task and generate evidence:
   ```bash
   python independent_task.py
   ```
5. Run boundary and regression tests:
   ```bash
   python -m unittest discover -s tests -v
   ```

## Independent task design

### Regression — fictional store delivery time
- Input features: `distance_km`, `item_count`, `traffic_index`, `weather_delay_min`.
- Target: `delivery_time_min`, a numeric value in minutes.
- Candidates: mean `DummyRegressor`, `LinearRegression`, and a degree-2 polynomial-feature pipeline with linear regression.
- Model choice: 5-fold cross-validation on the development split using mean absolute error (MAE); lower is better.
- Final evaluation: the selected model is fitted on all development rows and evaluated once on the held-out test rows.
- Controlled variation: degree 3 is compared with degree 2 on development folds only.

### Classification — built-in Wine dataset
- Inputs: 13 numeric chemical measurements from scikit-learn's built-in Wine dataset.
- Target: one of three labeled wine classes (a category).
- Candidates: logistic regression, 5-nearest-neighbors (KNN), and RBF support vector machine (SVM).
- Standardization is inside each pipeline so the scaler is fitted only on the relevant training fold.
- Model choice: 5-fold development cross-validation using macro-F1; higher is better.
- Final evaluation: the selected model is fitted on development rows and evaluated once on held-out test rows.
- Controlled variation: KNN k=3 is compared with k=5 using development folds only.

## Outputs
After running `independent_task.py`, inspect:
- `outputs/independent_task_report.txt` — actual validation scores, selected models, held-out metrics, classification report, split sizes, and boundary observations.
- `outputs/metrics_summary.json` — machine-readable metric summary.
- `outputs/delivery_test_predictions.csv` — actual and predicted held-out delivery times and absolute errors.
- `outputs/regression_validation_comparison.png` — validation MAE comparison plot.
- `data/synthetic_delivery_data.csv` — generated fictional input rows.

The report is generated from the actual run on your environment. Exact metric values can vary slightly across scikit-learn versions.

## Test evidence and observations
`tests/test_independent_task.py` checks the synthetic data shape and positivity, a valid single-row prediction input, empty input rejection, wrong feature-count rejection, non-finite input rejection, and the minimum dataset size. Test outcomes are recorded by the unittest command in the terminal; rerun tests after code changes.

At least one expected boundary behavior is that an empty prediction batch is rejected with a clear `ValueError`, rather than silently passed to a model. A one-row batch is accepted when it has the expected four features.

## Interpretation
- Regression output is numeric because the target is delivery duration measured in minutes. MAE/RMSE are therefore measured in minutes.
- Classification output is a category because the target is a wine class label. Accuracy and macro-F1 compare predicted labels with known categories.
- The dummy regressor is a simple baseline. A more flexible polynomial model can fit more complex patterns but can also overfit.
- Scaling matters for distance/kernel-based classifiers such as KNN and RBF SVM; placing it inside a pipeline prevents validation-fold information from leaking into preprocessing.

## Limitations
- The delivery data is fictional and generated from a simple formula with random noise; it does not capture real operational factors or prove real-world delivery accuracy.
- Wine and other scikit-learn datasets are small teaching datasets and may not represent future or external data.
- A single held-out split is only one estimate of performance. The validation scores and test results should not be generalized to unrelated deployments.
