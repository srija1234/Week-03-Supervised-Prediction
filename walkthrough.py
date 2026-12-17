"""Small self-contained walkthrough using supplied-in-code sample inputs."""
from pathlib import Path
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

def main():
    # Sample inputs are intentionally written here so the walkthrough is reproducible.
    study_hours = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=float).reshape(-1, 1)
    quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88], dtype=float)
    X_train, X_test, y_train, y_test = train_test_split(
        study_hours, quiz_marks, test_size=0.25, random_state=42
    )
    model = LinearRegression().fit(X_train, y_train)
    predictions = model.predict(X_test)
    result = (
        "WEEK 03 - WALKTHROUGH REPRODUCTION\n"
        "Input: 8 fictional study-hour / quiz-mark pairs defined in this file\n"
        f"Training rows: {len(X_train)}; test rows: {len(X_test)}\n"
        f"Learned slope: {model.coef_[0]:.4f}\n"
        f"Learned intercept: {model.intercept_:.4f}\n"
        f"Test MAE: {mean_absolute_error(y_test, predictions):.4f}\n"
        f"Actual test marks: {y_test.astype(int).tolist()}\n"
        f"Predicted test marks: {np.round(predictions, 2).tolist()}\n"
        "Observation: predicted marks are numeric because this is a regression task.\n"
    )
    print(result)
    (OUT / "walkthrough_results.txt").write_text(result, encoding="utf-8")

if __name__ == "__main__":
    main()
