import os
import json
import time
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)

from preprocess import load_and_preprocess
from feature_select import select_features

os.makedirs("models", exist_ok=True)


def calculate_fpr(cm):
    fp = cm.sum(axis=0) - np.diag(cm)
    tn = cm.sum() - (fp + (cm.sum(axis=1) - np.diag(cm)) + np.diag(cm))
    fpr_per_class = np.divide(fp, fp + tn, out=np.zeros_like(fp, dtype=float), where=(fp + tn) != 0)
    return float(np.mean(fpr_per_class))


def main():
    print("1. Loading and preprocessing NSL-KDD dataset...")
    X, y, fit_objects = load_and_preprocess("data/KDDTrain+.txt")

    print("2. Running feature selection (Variance Threshold + Mutual Info)...")
    X_sel, selector_bundle = select_features(X, y, k=20)
    print(f"   Selected {len(selector_bundle['selected_features'])} features.")

    # 80/20 train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_sel, y, test_size=0.20, random_state=42, stratify=y
    )

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "SVM (Linear)": LinearSVC(random_state=42, max_iter=2000),
        "KNN": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "MLP": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=50, random_state=42),
    }

    results = {}
    best_model_name = None
    best_f1 = -1.0
    best_model = None
    best_cm = None

    print("3. Training and evaluating classifiers...")
    for name, model in models.items():
        model.fit(X_train, y_train)
        t0 = time.time()
        y_pred = model.predict(X_test)
        infer_time = time.time() - t0

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        fpr = calculate_fpr(cm)

        results[name] = {
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1-Score": round(f1, 4),
            "FPR": round(fpr, 4),
            "Inference Time (s)": round(infer_time, 4),
        }
        print(f"   {name:15s} | Acc: {acc:.4f} | F1: {f1:.4f} | FPR: {fpr:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_model = model
            best_cm = cm.tolist()

    print(f"\nBest Model: {best_model_name} (F1-Score: {best_f1:.4f})")

    joblib.dump(best_model, "models/best_model.joblib")
    joblib.dump(fit_objects, "models/preprocess_objects.joblib")
    joblib.dump(selector_bundle, "models/feature_selector.joblib")

    summary = {
        "best_model": best_model_name,
        "classes": list(fit_objects["label_encoder"].classes_),
        "selected_features": selector_bundle["selected_features"],
        "metrics": results,
        "best_confusion_matrix": best_cm,
    }
    with open("models/metrics.json", "w") as f:
        json.dump(summary, f, indent=4)

    print("Saved model and metrics to models/ folder.")


if __name__ == "__main__":
    main()