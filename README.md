# 🌸 Task 3: K-Nearest Neighbors (KNN) Classifier – Iris Dataset

## Project Overview
Build a **KNN Classifier** to classify Iris flowers into 3 species using 4 morphological features.

---

## Dataset
| Property | Detail |
|----------|--------|
| File | `iris.csv` |
| Samples | 150 (50 per class) |
| Features | 4 |
| Classes | Setosa / Versicolor / Virginica |

### Feature Descriptions
| Feature | Description |
|---------|-------------|
| sepal_length | Sepal length (cm) |
| sepal_width | Sepal width (cm) |
| petal_length | Petal length (cm) |
| petal_width | Petal width (cm) |
| **species** | **TARGET class label** |

---

## Project Structure
```
knn_iris_classifier/
│
├── iris.csv                        ← Dataset
├── knn_classifier.py               ← Main Python script
├── KNN_Iris_Classifier.ipynb       ← Jupyter Notebook
├── requirements.txt                ← Dependencies
├── README.md                       ← This file
│
└── outputs/
    ├── 1_pair_plot.png             ← EDA pair plot
    ├── 2_boxplots.png              ← Per-class box plots
    ├── 3_correlation_heatmap.png   ← Feature correlations
    ├── 4_k_vs_accuracy.png         ← K selection curve
    ├── 5_confusion_matrix.png      ← Counts + normalised
    ├── 6_per_class_metrics.png     ← Precision/Recall/F1 per class
    ├── 7_decision_boundary.png     ← PCA 2D decision boundary
    ├── 8_k_comparison_heatmap.png  ← Metrics for K = 1,3,5,7,9,11,15
    ├── predictions.csv             ← Actual vs Predicted labels
    └── k_comparison.csv            ← K comparison table
```

---

## How to Run

### Option A – Python Script
```bash
pip install -r requirements.txt
python knn_classifier.py
```

### Option B – Jupyter Notebook
```bash
pip install -r requirements.txt
jupyter notebook KNN_Iris_Classifier.ipynb
```

---

## Results Summary
| Metric | Value |
|--------|-------|
| Best K | 9 |
| Test Accuracy | ~96.67% |
| Precision (weighted) | ~96.72% |
| Recall (weighted) | ~96.67% |
| F1-Score (weighted) | ~96.66% |

---

## Key Findings
- **Setosa** is perfectly classified — it is linearly separable from the other two classes
- **Versicolor & Virginica** share overlapping features → occasional misclassification
- `StandardScaler` is critical for KNN (distance-based algorithm)
- K = 9 gives the best generalisation via cross-validation
- Larger K → smoother decision boundary; smaller K → risk of overfitting

---

## Tools Used
- **Python 3.x**
- **pandas** – data loading & manipulation
- **scikit-learn** – KNN model, evaluation, scaling, PCA
- **matplotlib / seaborn** – visualisations
