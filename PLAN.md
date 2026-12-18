# Practical plan — Week 3: Supervised Prediction Comparison

## Inputs
- **Walkthrough classification:** built-in Iris dataset from scikit-learn.
- **Walkthrough regression:** built-in Diabetes teaching dataset from scikit-learn (used only as a numerical teaching benchmark, not medical advice).
- **Independent classification:** built-in Wine dataset from scikit-learn; 13 numeric chemical measurements and a three-class wine target.
- **Independent regression:** self-created fictional store-delivery dataset with 120 rows and four numeric features: distance (km), item count, traffic index, and weather delay (minutes). Target: delivery time (minutes).

## Expected outputs
- Validation metrics for candidate models, selected model names, held-out test metrics, split sizes, and prediction shape checks.
- CSV files containing synthetic regression inputs and held-out predictions.
- Text/JSON evidence and a regression comparison plot.

## Order of operations
1. Create/activate a virtual environment and install `requirements.txt`.
2. Run `lesson.py` to reproduce the supplied Sheet 3 example.
3. Run `supervised_comparison.py` to reproduce the additional Sheet 3 comparison.
4. Run `prediction_contract.py` to check the prediction input shape.
5. Run `independent_task.py` for the Sheet 5 task.
6. Run `python -m unittest discover -s tests -v` for boundary and regression tests.

## Dependencies
Python 3.10+ recommended; numpy, pandas, matplotlib, and scikit-learn. No external dataset download or network access is required.
