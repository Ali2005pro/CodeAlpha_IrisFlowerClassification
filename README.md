# CodeAlpha - Iris Flower Classification 🌸

**Task 1 of the CodeAlpha Data Science Internship**

## 📌 Objective
Build a machine learning model that classifies Iris flowers into one of three species —
**Setosa**, **Versicolor**, or **Virginica** — based on four measurements: sepal length,
sepal width, petal length, and petal width.

## 📊 Dataset
The classic Iris dataset (150 samples, 3 classes, 4 features), loaded directly via
`sklearn.datasets.load_iris()`. This is the same dataset originally collected by
Ronald Fisher and used widely for classification benchmarks.

## 🔧 Approach
1. **EDA** — inspected class balance, summary statistics, and visualized feature
   relationships (pairplot, correlation heatmap, boxplots by species).
2. **Preprocessing** — train/test split (80/20, stratified) + feature standardization.
3. **Modeling** — trained and compared 5 classifiers:
   - Logistic Regression
   - Decision Tree
   - K-Nearest Neighbors
   - Support Vector Machine (linear kernel)
   - Random Forest
4. **Evaluation** — accuracy, 5-fold cross-validation, classification report,
   and confusion matrix for the best model.
5. **Feature importance** — via Random Forest, to see which measurements matter most.

## 🏆 Results

| Model                   | Test Accuracy | CV Mean Accuracy |
|--------------------------|:-------------:|:-----------------:|
| **Support Vector Machine** | **1.00**   | 0.975             |
| Logistic Regression      | 0.933         | 0.958             |
| Decision Tree            | 0.933         | 0.942             |
| K-Nearest Neighbors      | 0.933         | 0.967             |
| Random Forest            | 0.900         | 0.950             |

The **Support Vector Machine (linear kernel)** achieved perfect accuracy (100%) on the
held-out test set and the strongest cross-validated performance, and was saved as the
final model.

Petal length and petal width were the most predictive features — consistent with the
well-known fact that Setosa is linearly separable from the other two species, and
petal measurements separate Versicolor from Virginica far better than sepal measurements.

## 📁 Project Structure
```
CodeAlpha_IrisFlowerClassification/
├── iris_classification.py       # Main script: EDA, training, evaluation
├── requirements.txt
├── README.md
└── outputs/
    ├── pairplot.png
    ├── correlation_heatmap.png
    ├── boxplots.png
    ├── model_comparison.png
    ├── confusion_matrix_best_model.png
    ├── feature_importance.png
    ├── model_comparison_results.csv
    ├── best_iris_model.pkl       # Saved trained model (SVM)
    └── scaler.pkl                # Saved StandardScaler
```

## ▶️ How to Run
```bash
pip install -r requirements.txt
python iris_classification.py
```
All plots, the trained model, and results table will be generated in `outputs/`.

## 🛠 Tech Stack
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn

---
*Part of the CodeAlpha Data Science Internship*
