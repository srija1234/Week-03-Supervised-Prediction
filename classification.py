"""Compare Logistic Regression, KNN and SVM on the built-in Wine dataset."""
from pathlib import Path
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
RANDOM_STATE = 42

def main():
    data = load_wine()
    X, y = data.data, data.target
    # Keep the test set untouched until model selection is complete.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, random_state=RANDOM_STATE, stratify=y_dev
    )
    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=3000, random_state=RANDOM_STATE))
        ]),
        "KNN (k=5)": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=5))
        ]),
        "SVM (RBF)": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(kernel="rbf"))
        ]),
    }
    lines = [
        "WEEK 03 - CLASSIFICATION RESULTS",
        "Dataset: scikit-learn built-in Wine dataset",
        f"Features: {X.shape[1]} numeric chemical measurements",
        "Target: wine class (0, 1, 2); stratified 60/20/20 train/validation/test split",
        "Preprocessing: StandardScaler fitted inside each training pipeline",
        ""
    ]
    scores = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_val)
        score = accuracy_score(y_val, pred)
        scores[name] = score
        lines.append(f"{name} validation accuracy: {score:.4f}")
    selected_name = max(scores, key=scores.get)
    selected = models[selected_name]
    # Refit selected configuration on all development rows, then evaluate once on test.
    selected.fit(X_dev, y_dev)
    test_pred = selected.predict(X_test)
    lines += [
        "",
        f"Selected by validation accuracy: {selected_name}",
        f"Held-out test accuracy: {accuracy_score(y_test, test_pred):.4f}",
        "Held-out classification report:",
        classification_report(y_test, test_pred, target_names=data.target_names, zero_division=0),
        "Held-out confusion matrix:",
        str(confusion_matrix(y_test, test_pred)),
        "",
        "Observation: scaling is important for distance- and margin-based models. "
        "Validation scores choose a model; the held-out test score is reported only after selection.",
        "Limit: this benchmark uses a small teaching dataset and does not establish real-world deployment performance."
    ]
    result = "\n".join(lines)
    print(result)
    (OUT / "classification_results.txt").write_text(result + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
