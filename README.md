# Week 03 – Supervised Prediction Comparison

A beginner-friendly Python practical comparing supervised classification and regression models.

## Project contents

- `classification.py`: compares Logistic Regression, KNN and RBF-SVM on scikit-learn's built-in Wine dataset.
- `regression.py`: compares a Dummy Regressor, Linear Regression and degree-2 Polynomial Features + Ridge on the same synthetic development split.
- `walkthrough/walkthrough.py`: a small reproducible linear-regression walkthrough with sample inputs written directly in the code.
- `outputs/`: actual console results saved by the scripts after execution.

## Requirements

- Python 3.9 or newer
- Packages listed in `requirements.txt` (`numpy`, `scikit-learn`)

## Run on Windows (PowerShell)

1. Extract the ZIP file.
2. Open the extracted `week-03-supervised-prediction` folder in VS Code.
3. Open Terminal → New Terminal.
4. Create and activate a virtual environment:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that terminal, then activate again. Alternatively use `.venv\Scripts\python.exe` directly.

5. Install dependencies:

   ```powershell
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

6. Run each script from the project folder:

   ```powershell
   python walkthrough\walkthrough.py
   python classification.py
   python regression.py
   ```

   If the `python` command is unavailable, use `py` instead.

7. Open the `outputs` folder to view the generated `.txt` result files. Each script refreshes its own output file when run.

## Data provenance and definitions

- Classification data: built-in Wine recognition dataset supplied by scikit-learn; 13 numeric chemical features; target is one of three wine classes (0, 1, 2).
- Regression data: 30-row fictional dataset generated in `regression.py` with a fixed random seed; input is a numeric measurement from 1 to 30 and target is a fictional continuous numeric outcome.
- Walkthrough data: eight fictional study-hour and quiz-mark pairs defined directly in `walkthrough/walkthrough.py`.

## Validation and leakage prevention

For classification, the data is stratified into 60% training, 20% validation and 20% held-out test portions. For regression, 60% training, 20% validation and 20% held-out test portions are used. All candidate models use identical split rows. Classifier scaling is inside each Pipeline, so the scaler is fitted only on the training rows. The test set is not used to select models. The selected model is refitted on all development rows before its one-time held-out test evaluation.

## Algorithms and metrics

- Classification: Logistic Regression, 5-neighbour KNN and RBF Support Vector Classifier. Validation accuracy selects the model; test accuracy and a classification report describe held-out performance.
- Regression: Dummy mean baseline, Linear Regression and degree-2 PolynomialFeatures + Ridge. Validation MAE selects the model; held-out MAE, RMSE and R-squared are reported.

## Why the outputs differ

Classification predicts a category (wine class), even if the model internally calculates scores or probabilities. Regression predicts a numeric quantity on a continuous scale, so its output is a number rather than a class label.

## Boundary checks and common pitfalls

The scripts include small boundary checks in `tests/test_edge_cases.py`: empty arrays, one sample, zero, negative values and duplicate values. These checks validate basic input behavior; they do not claim the models are suitable for every dataset. Run them with:

```powershell
python -m unittest discover -s tests -v
```

Avoid using customer IDs as measurements, fitting preprocessing on the full dataset before splitting, repeatedly tuning against the test set, interpreting coefficients as causal effects, or using high polynomial degrees without justification. A high predicted probability is not a guarantee. Read the final exception line in a traceback first and distinguish syntax, runtime, logic and environment errors before changing code.

## Key observations

1. Scaling is part of the classifier pipelines and is learned only from training rows.
2. The dummy regressor is a baseline; a more complex model should be judged against it on the same validation examples.
3. A degree-2 polynomial model can represent curvature, but this small synthetic experiment does not demonstrate real-world performance.

## Limitations

These are small teaching experiments. Results depend on the fixed split and random seed, and must not be presented as evidence of performance on an unrelated real deployment. No external/private customer data is used.
