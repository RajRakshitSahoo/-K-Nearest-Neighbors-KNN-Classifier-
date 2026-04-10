"""
=============================================================
  Task 3: K-Nearest Neighbors (KNN) Classifier
  Dataset : Iris Dataset (150 samples · 4 features · 3 classes)
  Tools   : Python · pandas · scikit-learn · matplotlib · seaborn
=============================================================
"""

import os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (accuracy_score, confusion_matrix, classification_report,
                              precision_score, recall_score, f1_score, ConfusionMatrixDisplay)
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore")
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

PALETTE   = ["#E53935", "#1E88E5", "#43A047"]
CLASS_NAMES = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]

# ─────────────────────────────────────────────
# 1. LOAD & INSPECT DATA
# ─────────────────────────────────────────────
df = pd.read_csv("iris.csv")

print("=" * 65)
print("   TASK 3 – K-NEAREST NEIGHBORS (KNN) IRIS CLASSIFIER")
print("=" * 65)
print(f"\n[1] Shape          : {df.shape}")
print(f"[2] Classes        : {df['species'].unique()}")
print(f"[3] Class balance  :\n{df['species'].value_counts()}")
print(f"\n[4] Descriptive Statistics:\n{df.describe().round(3)}")
print(f"\n[5] Missing values :\n{df.isnull().sum()}")

# ─────────────────────────────────────────────
# 2. EDA VISUALISATIONS
# ─────────────────────────────────────────────
features = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
label_col = "species"

# --- Fig 1 : Pair Plot ---
pair_data = df.copy()
pair_data["species"] = pair_data["species"].map(
    {"setosa": 0, "versicolor": 1, "virginica": 2})
fig = plt.figure(figsize=(13, 11))
n = len(features)
for i in range(n):
    for j in range(n):
        ax = fig.add_subplot(n, n, i * n + j + 1)
        if i == j:
            for k, (sp, col) in enumerate(zip(["setosa","versicolor","virginica"], PALETTE)):
                data = df[df["species"] == sp][features[i]]
                ax.hist(data, bins=14, color=col, alpha=0.7, edgecolor="white")
        else:
            for k, (sp, col) in enumerate(zip(["setosa","versicolor","virginica"], PALETTE)):
                sub = df[df["species"] == sp]
                ax.scatter(sub[features[j]], sub[features[i]], s=18, color=col, alpha=0.7)
        if i == n - 1: ax.set_xlabel(features[j], fontsize=8)
        if j == 0:     ax.set_ylabel(features[i], fontsize=8)
        ax.tick_params(labelsize=7)

legend_handles = [Patch(color=c, label=s)
                  for c, s in zip(PALETTE, ["Setosa", "Versicolor", "Virginica"])]
fig.legend(handles=legend_handles, loc="upper right", fontsize=10)
fig.suptitle("Pair Plot – Iris Dataset", fontsize=15, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/1_pair_plot.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n[Saved] 1_pair_plot.png")

# --- Fig 2 : Box plots per class ---
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
axes = axes.flatten()
for i, feat in enumerate(features):
    data_by_class = [df[df["species"] == sp][feat].values
                     for sp in ["setosa", "versicolor", "virginica"]]
    bp = axes[i].boxplot(data_by_class, patch_artist=True,
                         medianprops=dict(color="white", linewidth=2.5))
    for patch, color in zip(bp["boxes"], PALETTE):
        patch.set_facecolor(color)
    axes[i].set_xticklabels(["Setosa", "Versicolor", "Virginica"], fontsize=10)
    axes[i].set_title(feat.replace("_", " ").title(), fontweight="bold")
    axes[i].set_ylabel("cm")
fig.suptitle("Feature Distribution by Species", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/2_boxplots.png", dpi=150)
plt.close()
print("[Saved] 2_boxplots.png")

# --- Fig 3 : Correlation heatmap ---
fig, ax = plt.subplots(figsize=(7, 6))
corr = df[features].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".3f", cmap="coolwarm",
            center=0, linewidths=0.6, ax=ax, annot_kws={"size": 12})
ax.set_title("Feature Correlation Heatmap", fontsize=13, fontweight="bold", pad=12)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/3_correlation_heatmap.png", dpi=150)
plt.close()
print("[Saved] 3_correlation_heatmap.png")

# ─────────────────────────────────────────────
# 3. PREPROCESSING
# ─────────────────────────────────────────────
X = df[features].values
le = LabelEncoder()
y = le.fit_transform(df[label_col])          # 0 / 1 / 2

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"\n[6] Train: {X_train.shape[0]} samples  |  Test: {X_test.shape[0]} samples")

# ─────────────────────────────────────────────
# 4. FIND BEST K  (k = 1 … 20)
# ─────────────────────────────────────────────
k_range   = range(1, 21)
cv_scores = []
train_acc = []
test_acc  = []

for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    cv   = cross_val_score(knn, X_train_sc, y_train,
                            cv=StratifiedKFold(5, shuffle=True, random_state=42),
                            scoring="accuracy")
    cv_scores.append(cv.mean())
    knn.fit(X_train_sc, y_train)
    train_acc.append(accuracy_score(y_train, knn.predict(X_train_sc)))
    test_acc.append(accuracy_score(y_test,  knn.predict(X_test_sc)))

best_k    = k_range[np.argmax(cv_scores)]
best_cv   = max(cv_scores)
print(f"\n[7] Best K (by 5-fold CV) : K = {best_k}  (CV acc = {best_cv:.4f})")

# --- Fig 4 : K vs Accuracy ---
fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(k_range, train_acc, "o-", color="#1E88E5", linewidth=2,
        markersize=6, label="Train Accuracy")
ax.plot(k_range, test_acc,  "s-", color="#E53935", linewidth=2,
        markersize=6, label="Test Accuracy")
ax.plot(k_range, cv_scores, "^--", color="#43A047", linewidth=2,
        markersize=6, label="5-Fold CV Accuracy")
ax.axvline(best_k, color="black", linestyle=":", linewidth=2,
           label=f"Best K = {best_k}")
ax.set_xlabel("Number of Neighbors (K)", fontsize=12)
ax.set_ylabel("Accuracy", fontsize=12)
ax.set_title("K vs Accuracy – Train / Test / Cross-Validation", fontsize=13, fontweight="bold")
ax.set_xticks(list(k_range))
ax.set_ylim(0.85, 1.02)
ax.legend(fontsize=11)
for spine in ["top", "right"]: ax.spines[spine].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/4_k_vs_accuracy.png", dpi=150)
plt.close()
print("[Saved] 4_k_vs_accuracy.png")

# ─────────────────────────────────────────────
# 5. TRAIN FINAL MODEL WITH BEST K
# ─────────────────────────────────────────────
knn_best = KNeighborsClassifier(n_neighbors=best_k)
knn_best.fit(X_train_sc, y_train)
y_pred = knn_best.predict(X_test_sc)

# ─────────────────────────────────────────────
# 6. EVALUATION METRICS
# ─────────────────────────────────────────────
acc  = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average="weighted")
rec  = recall_score(y_test, y_pred, average="weighted")
f1   = f1_score(y_test, y_pred, average="weighted")
cm   = confusion_matrix(y_test, y_pred)
cr   = classification_report(y_test, y_pred,
                              target_names=le.classes_, digits=4)

print("\n" + "=" * 55)
print(f"  FINAL MODEL RESULTS  (K = {best_k})")
print("=" * 55)
print(f"  Accuracy           : {acc:.4f}")
print(f"  Precision (weighted): {prec:.4f}")
print(f"  Recall    (weighted): {rec:.4f}")
print(f"  F1-Score  (weighted): {f1:.4f}")
print(f"\n  Classification Report:\n{cr}")
print("=" * 55)

# ─────────────────────────────────────────────
# 7. CONFUSION MATRIX PLOT
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Raw counts
disp1 = ConfusionMatrixDisplay(confusion_matrix=cm,
                                display_labels=le.classes_)
disp1.plot(ax=axes[0], colorbar=False, cmap="Blues")
axes[0].set_title(f"Confusion Matrix – Counts  (K={best_k})",
                  fontsize=12, fontweight="bold")

# Normalised
cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
disp2   = ConfusionMatrixDisplay(confusion_matrix=cm_norm,
                                  display_labels=le.classes_)
disp2.plot(ax=axes[1], colorbar=False, cmap="Greens",
           values_format=".2f")
axes[1].set_title(f"Confusion Matrix – Normalised  (K={best_k})",
                  fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/5_confusion_matrix.png", dpi=150)
plt.close()
print("[Saved] 5_confusion_matrix.png")

# ─────────────────────────────────────────────
# 8. PER-CLASS METRICS BAR CHART
# ─────────────────────────────────────────────
cr_dict = classification_report(y_test, y_pred,
                                 target_names=le.classes_,
                                 output_dict=True)
classes  = le.classes_
precs    = [cr_dict[c]["precision"] for c in classes]
recalls  = [cr_dict[c]["recall"]    for c in classes]
f1s      = [cr_dict[c]["f1-score"]  for c in classes]

x = np.arange(len(classes))
width = 0.25
fig, ax = plt.subplots(figsize=(10, 6))
b1 = ax.bar(x - width, precs,   width, label="Precision", color="#1E88E5", edgecolor="white")
b2 = ax.bar(x,         recalls, width, label="Recall",    color="#43A047", edgecolor="white")
b3 = ax.bar(x + width, f1s,     width, label="F1-Score",  color="#E53935", edgecolor="white")
ax.set_xticks(x)
ax.set_xticklabels(classes, fontsize=11)
ax.set_ylim(0, 1.12)
ax.set_ylabel("Score"); ax.set_title("Per-Class Metrics", fontsize=13, fontweight="bold")
ax.legend(fontsize=11)
for bars in [b1, b2, b3]:
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=9)
for spine in ["top", "right"]: ax.spines[spine].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/6_per_class_metrics.png", dpi=150)
plt.close()
print("[Saved] 6_per_class_metrics.png")

# ─────────────────────────────────────────────
# 9. DECISION BOUNDARY  (PCA 2-D projection)
# ─────────────────────────────────────────────
pca = PCA(n_components=2, random_state=42)
X_train_2d = pca.fit_transform(X_train_sc)
X_test_2d  = pca.transform(X_test_sc)

knn_2d = KNeighborsClassifier(n_neighbors=best_k)
knn_2d.fit(X_train_2d, y_train)

h = 0.04
x_min, x_max = X_train_2d[:, 0].min() - 1, X_train_2d[:, 0].max() + 1
y_min, y_max = X_train_2d[:, 1].min() - 1, X_train_2d[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                     np.arange(y_min, y_max, h))
Z = knn_2d.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

cmap_bg = ListedColormap(["#FFCDD2", "#BBDEFB", "#C8E6C9"])
cmap_pt = ListedColormap(PALETTE)

fig, ax = plt.subplots(figsize=(10, 7))
ax.contourf(xx, yy, Z, alpha=0.4, cmap=cmap_bg)
scatter = ax.scatter(X_test_2d[:, 0], X_test_2d[:, 1],
                     c=y_test, cmap=cmap_pt,
                     s=90, edgecolors="black", linewidths=0.8, zorder=3)
legend_handles2 = [Patch(facecolor=c, label=s, edgecolor="black")
                   for c, s in zip(PALETTE, le.classes_)]
ax.legend(handles=legend_handles2, fontsize=11, title="Species")
ax.set_xlabel(f"PCA Component 1  ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
ax.set_ylabel(f"PCA Component 2  ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
ax.set_title(f"Decision Boundary – KNN (K={best_k}) on PCA-2D Projection",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/7_decision_boundary.png", dpi=150)
plt.close()
print("[Saved] 7_decision_boundary.png")

# ─────────────────────────────────────────────
# 10. K COMPARISON TABLE  (k=1,3,5,7,9,11,15)
# ─────────────────────────────────────────────
compare_ks = [1, 3, 5, 7, 9, 11, 15]
rows = []
for k in compare_ks:
    knn_k = KNeighborsClassifier(n_neighbors=k)
    knn_k.fit(X_train_sc, y_train)
    yp = knn_k.predict(X_test_sc)
    cv_k = cross_val_score(knn_k, X_train_sc, y_train, cv=5, scoring="accuracy").mean()
    rows.append({
        "K"               : k,
        "Train Acc"       : round(accuracy_score(y_train, knn_k.predict(X_train_sc)), 4),
        "Test  Acc"       : round(accuracy_score(y_test, yp), 4),
        "5-Fold CV"       : round(cv_k, 4),
        "Precision"       : round(precision_score(y_test, yp, average="weighted"), 4),
        "Recall"          : round(recall_score(y_test, yp, average="weighted"), 4),
        "F1-Score"        : round(f1_score(y_test, yp, average="weighted"), 4),
        "Best?" : "✔" if k == best_k else "",
    })
compare_df = pd.DataFrame(rows)
print("\n[10] K Comparison Table:\n")
print(compare_df.to_string(index=False))

# --- Fig 8 : K comparison heatmap ---
heat_data = compare_df.set_index("K")[
    ["Train Acc", "Test  Acc", "5-Fold CV", "Precision", "Recall", "F1-Score"]
].astype(float)
fig, ax = plt.subplots(figsize=(10, 5))
sns.heatmap(heat_data, annot=True, fmt=".4f", cmap="YlGnBu",
            linewidths=0.5, ax=ax, vmin=0.85, vmax=1.0,
            annot_kws={"size": 11})
ax.set_title("K Comparison – All Metrics", fontsize=13, fontweight="bold")
ax.set_ylabel("K Value")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/8_k_comparison_heatmap.png", dpi=150)
plt.close()
print("[Saved] 8_k_comparison_heatmap.png")

# ─────────────────────────────────────────────
# 11. SAVE OUTPUTS
# ─────────────────────────────────────────────
results_df = pd.DataFrame({
    "Actual"   : le.inverse_transform(y_test),
    "Predicted": le.inverse_transform(y_pred),
    "Correct"  : y_test == y_pred,
})
results_df.to_csv(f"{OUTPUT_DIR}/predictions.csv", index=False)

compare_df.to_csv(f"{OUTPUT_DIR}/k_comparison.csv", index=False)
print("[Saved] predictions.csv")
print("[Saved] k_comparison.csv")

print(f"\n✅ All outputs saved to '{OUTPUT_DIR}/'")
print("=" * 65)
