import numpy as np
import pandas as pd
import matplotlib.pyplot as plt  # використовується опціонально для EDA
import seaborn as sns            # використовується опціонально для EDA

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


def evaluate_model(name: str, y_true, y_pred, target_names, metrics_list):
    """
    Обчислює метрики для моделі, друкує їх і додає у список для підсумкової таблиці.
    """
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    print(f"\n{'=' * 70}")
    print(f"Модель: {name}")
    print("=" * 70)
    print("Матриця плутанини (confusion matrix):")
    print(cm)

    print("\nClassification report:")
    print(classification_report(y_true, y_pred, target_names=target_names))

    metrics_list.append(
        {
            "model": name,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        }
    )


def main():
    # ---------------------------------------------------------------------
    # Етап 1: Завантаження даних та підготовка DataFrame
    # ---------------------------------------------------------------------
    data = load_breast_cancer()
    X = data.data
    y = data.target
    feature_names = data.feature_names
    target_names = data.target_names  # ['malignant', 'benign']

    df = pd.DataFrame(X, columns=feature_names)
    df["target"] = y

    print("=== Перші 5 рядків датафрейму (df.head()) ===")
    print(df.head(), "\n")

    print("=== Інформація про датафрейм (df.info()) ===")
    print(df.info(), "\n")

    print("=== Описова статистика ознак (df.describe().T) ===")
    print(df.describe().T, "\n")

    # ---------------------------------------------------------------------
    # Етап 2: Перевірка балансу класів
    # ---------------------------------------------------------------------
    print("=== Баланс класів (target) ===")
    class_counts = df["target"].value_counts().sort_index()
    for cls_idx, count in class_counts.items():
        print(f"{cls_idx} ({target_names[cls_idx]}): {count}")
    print()

    # ---------------------------------------------------------------------
    # Етап 3: Підготовка даних – розділення на X, y та train/test
    # ---------------------------------------------------------------------
    X = df.drop("target", axis=1).values
    y = df["target"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,  # збереження пропорцій класів
    )

    # Масштабування ознак (тільки для LR та SVM)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)  # fit тільки на train
    X_test_scaled = scaler.transform(X_test)        # transform на test

    # Список для зведеної таблиці метрик
    metrics_summary = []

    # ---------------------------------------------------------------------
    # Етап 4: Модель 1 — Логістична Регресія (на масштабованих даних)
    # ---------------------------------------------------------------------
    model_lr = LogisticRegression(max_iter=1000, random_state=42)
    model_lr.fit(X_train_scaled, y_train)
    y_pred_lr = model_lr.predict(X_test_scaled)

    evaluate_model(
        name="Logistic Regression",
        y_true=y_test,
        y_pred=y_pred_lr,
        target_names=target_names,
        metrics_list=metrics_summary,
    )

    # ---------------------------------------------------------------------
    # Етап 4: Модель 2 — SVM (Linear kernel) на масштабованих даних
    # ---------------------------------------------------------------------
    model_svm_linear = SVC(kernel="linear", random_state=42)
    model_svm_linear.fit(X_train_scaled, y_train)
    y_pred_svm_linear = model_svm_linear.predict(X_test_scaled)

    evaluate_model(
        name="SVM (linear kernel)",
        y_true=y_test,
        y_pred=y_pred_svm_linear,
        target_names=target_names,
        metrics_list=metrics_summary,
    )

    # ---------------------------------------------------------------------
    # Етап 4: Модель 2 — SVM (RBF kernel) на масштабованих даних
    # ---------------------------------------------------------------------
    model_svm_rbf = SVC(kernel="rbf", random_state=42)
    model_svm_rbf.fit(X_train_scaled, y_train)
    y_pred_svm_rbf = model_svm_rbf.predict(X_test_scaled)

    evaluate_model(
        name="SVM (RBF kernel)",
        y_true=y_test,
        y_pred=y_pred_svm_rbf,
        target_names=target_names,
        metrics_list=metrics_summary,
    )

    # ---------------------------------------------------------------------
    # Етап 4: Модель 3 — Random Forest (НА НЕМАСШТАБОВАНИХ ДАНИХ)
    # ---------------------------------------------------------------------
    model_rf = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
    )
    model_rf.fit(X_train, y_train)          # оригінальні X_train
    y_pred_rf = model_rf.predict(X_test)    # оригінальні X_test

    evaluate_model(
        name="Random Forest",
        y_true=y_test,
        y_pred=y_pred_rf,
        target_names=target_names,
        metrics_list=metrics_summary,
    )

    # ---------------------------------------------------------------------
    # Етап 5: Зведена таблиця метрик
    # ---------------------------------------------------------------------
    summary_df = pd.DataFrame(metrics_summary)
    summary_df = summary_df.set_index("model")

    print("\n" + "=" * 70)
    print("Зведена таблиця метрик для всіх моделей")
    print("=" * 70)
    print(summary_df)

    # Зберігаємо підсумкову таблицю в CSV (можна прикласти до звіту)
    summary_df.to_csv("metrics_summary.csv", index=True)
    print("\nФайл з метриками збережено як 'metrics_summary.csv'.")


if __name__ == "__main__":
    main()
