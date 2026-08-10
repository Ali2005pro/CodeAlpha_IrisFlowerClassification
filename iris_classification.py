"""
CodeAlpha Data Science Internship - Task 1
Iris Flower Classification

This script:
1. Loads the Iris dataset (setosa, versicolor, virginica)
2. Performs exploratory data analysis (EDA)
3. Preprocesses the data
4. Trains multiple classification models
5. Evaluates and compares model performance
6. Saves visualizations and a trained model
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
import joblib

# ---------------------------------------------------------
# 1. Load Data
# ---------------------------------------------------------
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["species"] = iris.target
df["species_name"] = df["species"].map(dict(enumerate(iris.target_names)))

print("Dataset shape:", df.shape)
print("\nFirst 5 rows:\n", df.head())
print("\nClass distribution:\n", df["species_name"].value_counts())
print("\nMissing values:\n", df.isnull().sum())
print("\nSummary statistics:\n", df.describe())

# ---------------------------------------------------------
# 2. Exploratory Data Analysis
# ---------------------------------------------------------
sns.set_style("whitegrid")

# Pairplot of features colored by species
pairplot = sns.pairplot(df, hue="species_name", vars=iris.feature_names, palette="Set2")
pairplot.fig.suptitle("Iris Features Pairplot by Species", y=1.02)
pairplot.savefig("outputs/pairplot.png", dpi=150, bbox_inches="tight")
plt.close("all")

# Correlation heatmap
plt.figure(figsize=(7, 5))
sns.heatmap(df[iris.feature_names].corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("outputs/correlation_heatmap.png", dpi=150)
plt.close()

# Boxplots of each feature by species
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for ax, feature in zip(axes.flatten(), iris.feature_names):
    sns.boxplot(data=df, x="species_name", y=feature, ax=ax, palette="Set2")
    ax.set_title(f"{feature} by species")
plt.tight_layout()
plt.savefig("outputs/boxplots.png", dpi=150)
plt.close()

# ---------------------------------------------------------
# 3. Preprocessing
# ---------------------------------------------------------
X = df[iris.feature_names]
y = df["species"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------
# 4. Train Multiple Models
# ---------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=200),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
    "Support Vector Machine": SVC(kernel="linear", probability=True),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
}

results = {}
trained_models = {}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    preds = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, preds)
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)

    results[name] = {
        "test_accuracy": acc,
        "cv_mean_accuracy": cv_scores.mean(),
        "cv_std": cv_scores.std(),
    }
    trained_models[name] = model
    print(f"\n{'='*50}\n{name}\n{'='*50}")
    print(f"Test Accuracy: {acc:.4f}")
    print(f"Cross-Val Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    print("\nClassification Report:\n", classification_report(y_test, preds, target_names=iris.target_names))

# ---------------------------------------------------------
# 5. Compare Models
# ---------------------------------------------------------
results_df = pd.DataFrame(results).T.sort_values("test_accuracy", ascending=False)
print("\n\nModel Comparison:\n", results_df)

plt.figure(figsize=(9, 5))
sns.barplot(x=results_df.index, y=results_df["test_accuracy"], palette="viridis")
plt.title("Model Comparison - Test Accuracy")
plt.ylabel("Accuracy")
plt.xticks(rotation=20)
plt.ylim(0.8, 1.02)
plt.tight_layout()
plt.savefig("outputs/model_comparison.png", dpi=150)
plt.close()

# Best model
best_model_name = results_df.index[0]
best_model = trained_models[best_model_name]
print(f"\nBest Model: {best_model_name} with test accuracy {results_df.iloc[0]['test_accuracy']:.4f}")

# Confusion matrix for the best model
preds_best = best_model.predict(X_test_scaled)
cm = confusion_matrix(y_test, preds_best)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=iris.target_names, yticklabels=iris.target_names)
plt.title(f"Confusion Matrix - {best_model_name}")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig("outputs/confusion_matrix_best_model.png", dpi=150)
plt.close()

# ---------------------------------------------------------
# 6. Feature Importance (Random Forest)
# ---------------------------------------------------------
rf_model = trained_models["Random Forest"]
importances = pd.Series(rf_model.feature_importances_, index=iris.feature_names).sort_values(ascending=False)
plt.figure(figsize=(7, 5))
sns.barplot(x=importances.values, y=importances.index, palette="mako")
plt.title("Feature Importance (Random Forest)")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("outputs/feature_importance.png", dpi=150)
plt.close()

# ---------------------------------------------------------
# 7. Save Best Model
# ---------------------------------------------------------
joblib.dump(best_model, "outputs/best_iris_model.pkl")
joblib.dump(scaler, "outputs/scaler.pkl")

results_df.to_csv("outputs/model_comparison_results.csv")

print("\nAll outputs saved to the 'outputs/' folder.")
print("Script complete.")
