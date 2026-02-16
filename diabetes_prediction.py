# diabetes_prediction.py
# Task: Diabetes prediction using baseline LR and proposed Balanced Random Forest

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# 1. Load dataset
df = pd.read_csv("diabetes.csv")

print("First 5 rows of data:")
print(df.head())
print("\nDataset shape:", df.shape)
print("\nClass distribution:\n", df["Outcome"].value_counts())

# 2. Basic cleaning: treat zeros as missing in some medical columns
cols_with_zero_as_missing = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

for col in cols_with_zero_as_missing:
    df[col] = df[col].replace(0, np.nan)
    median_value = df[col].median()
    df[col] = df[col].fillna(median_value)

# 3. Features and target
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# 4. Train-test split (stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTrain shape:", X_train.shape, "Test shape:", X_test.shape)

# 5. Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 7. Baseline model: Logistic Regression
baseline_clf = LogisticRegression(max_iter=1000, random_state=42)
baseline_clf.fit(X_train_scaled, y_train)

y_pred_base = baseline_clf.predict(X_test_scaled)
y_prob_base = baseline_clf.predict_proba(X_test_scaled)[:, 1]

# 8. Proposed model: Balanced Random Forest + Grid Search
rf = RandomForestClassifier(random_state=42, class_weight="balanced")

param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [None, 5, 10],
    "min_samples_split": [2, 5]
}

grid_search = GridSearchCV(
    rf,
    param_grid,
    cv=5,
    scoring="f1",
    n_jobs=-1
)

grid_search.fit(X_train_scaled, y_train)

best_rf = grid_search.best_estimator_
print("\nBest RF parameters:", grid_search.best_params_)

y_pred_rf = best_rf.predict(X_test_scaled)
y_prob_rf = best_rf.predict_proba(X_test_scaled)[:, 1]

# 9. Evaluation function
def evaluate_model(name, y_true, y_pred, y_prob):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    roc_auc = roc_auc_score(y_true, y_prob)

    print(f"\n=== {name} ===")
    print("Accuracy :", round(acc, 4))
    print("Precision:", round(prec, 4))
    print("Recall   :", round(rec, 4))
    print("F1-score :", round(f1, 4))
    print("ROC-AUC  :", round(roc_auc, 4))
    print("\nClassification report:\n", classification_report(y_true, y_pred))

    return acc, prec, rec, f1, roc_auc

metrics_base = evaluate_model("Baseline Logistic Regression", y_test, y_pred_base, y_prob_base)
metrics_rf = evaluate_model("Proposed Balanced Random Forest", y_test, y_pred_rf, y_prob_rf)

# 10. Confusion matrices
def plot_confusion_matrix(cm, title):
    fig, ax = plt.subplots()
    im = ax.imshow(cm)

    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["No Diabetes", "Diabetes"])
    ax.set_yticklabels(["No Diabetes", "Diabetes"])

    # Annotate cells
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center")

    fig.tight_layout()
    plt.show()

cm_base = confusion_matrix(y_test, y_pred_base)
cm_rf = confusion_matrix(y_test, y_pred_rf)

plot_confusion_matrix(cm_base, "Confusion Matrix - Baseline LR")
plot_confusion_matrix(cm_rf, "Confusion Matrix - Proposed RF")

# 11. ROC curves
fpr_base, tpr_base, _ = roc_curve(y_test, y_prob_base)
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_prob_rf)

plt.figure()
plt.plot(fpr_base, tpr_base, label="Baseline LR")
plt.plot(fpr_rf, tpr_rf, label="Proposed RF")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Diabetes Prediction")
plt.legend()
plt.tight_layout()
plt.show()

# 12. Feature importance from Random Forest
feature_importances = pd.Series(best_rf.feature_importances_, index=X.columns)
feature_ihttps://github.com/divyashrma18/photobooth.gitmportances = feature_importances.sort_values(ascending=False)

plt.figure()
feature_importances.plot(kind="bar")
plt.title("Feature Importance - Proposed Random Forest")
plt.ylabel("Importance")
plt.tight_layout()
plt.show()

print("\nDone. Use the printed metrics and graphs in your report.")
