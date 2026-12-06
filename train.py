"""Train and compare Logistic Regression vs Decision Tree on the Titanic dataset.

Run:  python train.py
Output: model.pkl (best model) and plots in plots/
"""
import os
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, ConfusionMatrixDisplay)

from preprocess import fit_fill_values, preprocess

os.makedirs("plots", exist_ok=True)

# ---------------- 1. Load and explore ----------------
df = pd.read_csv("data/titanic.csv").rename(columns={"Sex": "Gender"})
print("Shape:", df.shape)
print("\nMissing values:\n", df.isnull().sum()[df.isnull().sum() > 0])
print("\nSurvival rate overall:", round(df["Survived"].mean(), 3))
print("Survival rate by gender:\n", df.groupby("Gender")["Survived"].mean().round(3))
print("Survival rate by class:\n", df.groupby("Pclass")["Survived"].mean().round(3))

# ---------------- 2. Train/test split ----------------
# stratify=y keeps the same survived/died ratio in train and test
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42,
                                     stratify=df["Survived"])

fill_values = fit_fill_values(train_df)          # learned from train only (no data leakage)
X_train = preprocess(train_df, fill_values)
X_test = preprocess(test_df, fill_values)
y_train = train_df["Survived"]
y_test = test_df["Survived"]

# ---------------- 3. Models ----------------
# Logistic regression needs scaled features (gradient descent + regularization)
log_reg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

# Decision tree: pick max_depth with 5-fold stratified cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
print("\nDecision tree depth search (5-fold CV accuracy):")
depth_scores = {}
for depth in range(1, 11):
    tree = DecisionTreeClassifier(max_depth=depth, criterion="entropy", random_state=42)
    depth_scores[depth] = cross_val_score(tree, X_train, y_train, cv=cv).mean()
    print(f"  max_depth={depth:2d}  CV accuracy={depth_scores[depth]:.3f}")
# Deeper tree = lower bias but higher variance (overfitting).
# Take the SIMPLEST tree within 1% of the best CV score.
top = max(depth_scores.values())
best_depth = min(d for d, s in depth_scores.items() if s >= top - 0.01)
print("Chosen depth:", best_depth)

plt.plot(list(depth_scores), list(depth_scores.values()), marker="o")
plt.xlabel("max_depth"); plt.ylabel("5-fold CV accuracy"); plt.title("Choosing tree depth")
plt.savefig("plots/tree_depth.png", dpi=120)
plt.close("all")

dec_tree = DecisionTreeClassifier(max_depth=best_depth, criterion="entropy", random_state=42)

models = {"Logistic Regression": log_reg, "Decision Tree": dec_tree}

# ---------------- 4. Train + evaluate ----------------
results = {}
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, (name, model) in zip(axes, models.items()):
    cv_acc = cross_val_score(model, X_train, y_train, cv=cv).mean()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    results[name] = {
        "CV accuracy": cv_acc,
        "Test accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
    }
    ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred),
                           display_labels=["Died", "Survived"]).plot(ax=ax, colorbar=False)
    ax.set_title(name)
plt.tight_layout()
plt.savefig("plots/confusion_matrices.png", dpi=120)

results_df = pd.DataFrame(results).T.round(3)
print("\nResults:\n", results_df)

# ---------------- 5. Interpretation ----------------
coefs = pd.Series(log_reg[-1].coef_[0], index=X_train.columns).sort_values()
print("\nLogistic regression coefficients (+ = more likely to survive):\n", coefs.round(3))

importances = pd.Series(dec_tree.feature_importances_, index=X_train.columns).sort_values()
importances.plot.barh(title="Decision tree feature importance")
plt.tight_layout()
plt.savefig("plots/feature_importance.png", dpi=120)
plt.close("all")

plt.figure(figsize=(18, 8))
plot_tree(dec_tree, feature_names=list(X_train.columns), class_names=["Died", "Survived"],
          filled=True, max_depth=3, fontsize=8)
plt.savefig("plots/decision_tree.png", dpi=120)
plt.close("all")

# ---------------- 6. Save the best model ----------------
best_name = results_df["CV accuracy"].idxmax()
print("\nBest model (by CV accuracy):", best_name)
joblib.dump({"model": models[best_name], "fill_values": fill_values,
             "name": best_name, "results": results_df}, "model.pkl")
print("Saved model.pkl")
