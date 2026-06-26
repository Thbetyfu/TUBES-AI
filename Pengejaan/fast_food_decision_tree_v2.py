# =============================================================================
# PROJECT BASED LEARNING - KECERDASAN BUATAN (VERSI 2 - ENHANCED)
# S1 Rekayasa Perangkat Lunak | Semester Genap 2025/2026
# =============================================================================
# Judul     : Prediksi Item Menu Fast Food Menggunakan Decision Tree
#             dengan Optimasi Hyperparameter GridSearchCV
# Dataset   : Balaji Fast Food Sales Report (Kaggle - rajatsurana979)
# Algoritma : Decision Tree Classifier (sklearn) + GridSearchCV
# Deskripsi : Program mengklasifikasikan item menu (7 kelas) berdasarkan
#             fitur penjualan seperti harga, tipe item, dan waktu penjualan.
#             Model dioptimalkan otomatis dengan GridSearchCV (180 kombinasi).
# =============================================================================

# --- Import Library Standar ---
import os
import warnings
warnings.filterwarnings("ignore")

# --- Import Library Data & Numerik ---
import pandas as pd
import numpy as np

# --- Import Library Visualisasi ---
import matplotlib.pyplot as plt
import seaborn as sns

# --- Import Library Machine Learning ---
from sklearn.tree import (
    DecisionTreeClassifier,
    export_text,
    plot_tree
)
from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    GridSearchCV,
    learning_curve
)
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    ConfusionMatrixDisplay
)

# =============================================================================
# KONFIGURASI PATH & STYLING
# =============================================================================

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "Balaji Fast Food Sales.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "output_v2")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Gaya visual global
plt.rcParams.update({
    "font.family":     "DejaVu Sans",
    "font.size":       10,
    "axes.titlesize":  13,
    "axes.labelsize":  10,
    "figure.dpi":      150,
    "axes.grid":       True,
    "grid.alpha":      0.3,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})

PALETTE = {
    "accent":  "#6366F1",
    "blue":    "#3B82F6",
    "green":   "#22C55E",
    "red":     "#EF4444",
    "yellow":  "#F59E0B",
    "purple":  "#A855F7",
    "pink":    "#EC4899",
    "dark":    "#1E293B",
    "muted":   "#94A3B8",
}

# 7 warna untuk 7 item menu
ITEM_COLORS = [
    "#6366F1", "#22C55E", "#F59E0B",
    "#EF4444", "#3B82F6", "#A855F7", "#EC4899"
]

BANNER = """
+==================================================================+
|     PREDIKSI ITEM MENU FAST FOOD - DECISION TREE                 |
|     + GridSearchCV Optimization (180 kombinasi parameter)        |
|     S1 RPL - Kecerdasan Buatan | Semester Genap 2025/2026       |
+==================================================================+
"""
print(BANNER)

# =============================================================================
# TAHAP 1: MEMUAT DATA
# =============================================================================
print("[1/8] MEMUAT DATASET...")
print("      " + "-" * 55)

df = pd.read_csv(DATASET_PATH)

print(f"      Dataset  : Balaji Fast Food Sales Report (Kaggle)")
print(f"      Baris    : {df.shape[0]:,}")
print(f"      Kolom    : {df.shape[1]}")
print(f"      Kolom    : {df.columns.tolist()}")
print()
print("      Sampel 3 data pertama:")
print(df.head(3).to_string(index=False))

# =============================================================================
# TAHAP 2: PREPROCESSING
# =============================================================================
print("\n[2/8] PREPROCESSING DATA...")
print("      " + "-" * 55)

# 2a. Parse kolom tanggal dan ekstrak fitur temporal
df["date"]        = pd.to_datetime(df["date"], dayfirst=False, errors="coerce")
df["month"]       = df["date"].dt.month         # Bulan 1-12 (pola musiman)
df["day_of_week"] = df["date"].dt.dayofweek    # Hari 0-6 (Senin=0, Minggu=6)
df["quarter"]     = df["date"].dt.quarter       # Kuartal 1-4 (pola per 3 bulan)
print("      Ekstrak fitur temporal: month, day_of_week, quarter")

# 2b. Encoding variabel kategorikal
# Setiap kolom di-encode dengan LabelEncoder terpisah agar bisa di-decode
le_type    = LabelEncoder()
le_time    = LabelEncoder()
le_recv    = LabelEncoder()
le_target  = LabelEncoder()

df["item_type_enc"]    = le_type.fit_transform(df["item_type"])     # Beverages=0, Fastfood=1
df["time_of_sale_enc"] = le_time.fit_transform(df["time_of_sale"])  # Afternoon=0, ..., Night=4
df["received_by_enc"]  = le_recv.fit_transform(df["received_by"])   # Mr.=0, Mrs.=1

print("      Encoding selesai:")
print(f"        item_type    : {list(le_type.classes_)}")
print(f"        time_of_sale : {list(le_time.classes_)}")
print(f"        received_by  : {list(le_recv.classes_)}")

# 2c. Definisi Fitur dan Target
# ------------------------------------------------------------------
# TARGET: item_name (7 kelas menu)
# Motivasi: Dosen dapat bertanya "mengapa pilih ini sebagai target?"
# Jawaban: Kita ingin mengetahui pola pemesanan — item menu apa yang
# cenderung dipesan pada kondisi tertentu (waktu, harga, tipe, kasir).
# Ini relevan untuk manajemen stok dan strategi promosi bisnis.
#
# FITUR: TIDAK menggunakan item_name sebagai input (itu targetnya).
# Menggunakan: harga, jumlah, tipe item, waktu, kasir, bulan, hari, kuartal.
# ------------------------------------------------------------------
FEATURES: list[str] = [
    "item_price",         # Harga satuan item dari menu
    "quantity",           # Jumlah item yang dipesan
    "item_type_enc",      # Tipe: Fastfood(1) atau Beverages(0)
    "time_of_sale_enc",   # Waktu penjualan (5 kategori)
    "received_by_enc",    # Kasir: Mr.(0) atau Mrs.(1)
    "month",              # Bulan transaksi (pola musiman)
    "day_of_week",        # Hari dalam seminggu (pola mingguan)
    "quarter",            # Kuartal tahun (pola per kuartal)
]

X = df[FEATURES].values
y = le_target.fit_transform(df["item_name"])
CLASS_NAMES: list[str] = list(le_target.classes_)

print(f"\n      TARGET   : item_name (7 menu)")
print(f"      Fitur    : {len(FEATURES)} fitur")
print(f"      Kelas    : {CLASS_NAMES}")
print(f"      Distribusi kelas:")
for i, cls in enumerate(CLASS_NAMES):
    n = int(np.bincount(y)[i])
    print(f"        {cls:<20}: {n} ({n/len(y)*100:.1f}%)")

# =============================================================================
# TAHAP 3: PEMBAGIAN DATA
# =============================================================================
print("\n[3/8] MEMBAGI DATA (80% LATIH : 20% UJI)...")
print("      " + "-" * 55)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"      Data latih : {len(X_train):,} baris")
print(f"      Data uji   : {len(X_test):,} baris")

# =============================================================================
# TAHAP 4: BASELINE MODEL
# =============================================================================
print("\n[4/8] MELATIH BASELINE MODEL (parameter default)...")
print("      " + "-" * 55)

# Baseline: Decision Tree tanpa pembatasan parameter
# Tujuan: membandingkan dengan model yang sudah di-tune agar terlihat manfaat GridSearchCV
model_baseline = DecisionTreeClassifier(random_state=42)
model_baseline.fit(X_train, y_train)

baseline_train = accuracy_score(y_train, model_baseline.predict(X_train))
baseline_test  = accuracy_score(y_test,  model_baseline.predict(X_test))

print(f"      Akurasi Latih (baseline) : {baseline_train*100:.2f}%")
print(f"      Akurasi Uji   (baseline) : {baseline_test*100:.2f}%")
print(f"      Kedalaman tree           : {model_baseline.get_depth()}")

if baseline_train - baseline_test > 0.15:
    print("      [PERHATIAN] Selisih > 15% -> indikasi overfitting -> GridSearchCV perlu!")
else:
    print("      [INFO] Model baseline sudah cukup general.")

# =============================================================================
# TAHAP 5: OPTIMASI GRIDSEARCHCV
# =============================================================================
print("\n[5/8] OPTIMASI HYPERPARAMETER (GridSearchCV, 5-Fold CV)...")
print("      " + "-" * 55)
print("      Mencari 180 kombinasi parameter... (harap tunggu)")

# Grid parameter yang diuji secara exhaustive
param_grid = {
    "criterion":         ["gini", "entropy"],   # Metrik impurity: Gini vs Information Gain
    "max_depth":         [3, 5, 7, 10, None],   # Kedalaman maksimum pohon
    "min_samples_split": [5, 10, 20],           # Minimal sampel untuk split node
    "min_samples_leaf":  [2, 5, 10],            # Minimal sampel di leaf node
    "class_weight":      [None, "balanced"],    # Penanganan ketidakseimbangan kelas
}

# Total kombinasi: 2 x 5 x 3 x 3 x 2 = 180 kombinasi
# Setiap kombinasi diuji dengan 5-Fold CV -> total 900 model dilatih
grid_search = GridSearchCV(
    estimator=DecisionTreeClassifier(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
    verbose=0,
    return_train_score=True
)
grid_search.fit(X_train, y_train)

best_params   = grid_search.best_params_
best_cv_score = grid_search.best_score_
model_tuned   = grid_search.best_estimator_

print(f"\n      === Parameter Terbaik yang Ditemukan GridSearchCV ===")
for k, v in best_params.items():
    print(f"        {k:<22}: {v}")

print(f"\n      CV Score Terbaik    : {best_cv_score*100:.2f}%")

tuned_train = accuracy_score(y_train, model_tuned.predict(X_train))
tuned_test  = accuracy_score(y_test,  model_tuned.predict(X_test))
y_pred      = model_tuned.predict(X_test)

print(f"      Akurasi Latih (tuned) : {tuned_train*100:.2f}%")
print(f"      Akurasi Uji   (tuned) : {tuned_test*100:.2f}%")
print(f"      Kedalaman tree        : {model_tuned.get_depth()}")
print(f"      Jumlah leaf nodes     : {model_tuned.get_n_leaves()}")
delta = (tuned_test - baseline_test) * 100
print(f"\n      Peningkatan vs Baseline : {delta:+.2f}%")

# =============================================================================
# TAHAP 6: EVALUASI MENDALAM
# =============================================================================
print("\n[6/8] EVALUASI MENDALAM MODEL TERBAIK...")
print("      " + "-" * 55)

cv_final = cross_val_score(model_tuned, X, y, cv=5, scoring="accuracy")
print(f"      Cross-Validation 5-Fold :")
for i, s in enumerate(cv_final):
    print(f"        Fold {i+1}: {s*100:.2f}%")
print(f"      Rata-rata : {cv_final.mean()*100:.2f}% (+/- {cv_final.std()*100:.2f}%)")

print("\n      Laporan Klasifikasi Detail:")
print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))

print("      Struktur Decision Tree (3 level pertama):")
print(export_text(model_tuned, feature_names=FEATURES, max_depth=3))

# =============================================================================
# TAHAP 7: 10 VISUALISASI BERKUALITAS TINGGI
# =============================================================================
print("\n[7/8] MEMBUAT 10 VISUALISASI...")
print("      " + "-" * 55)

# --- Grafik 1: Distribusi Item Menu ---
fig, axes = plt.subplots(1, 2, figsize=(13, 4))

counts_item = df["item_name"].value_counts().sort_values()
axes[0].barh(counts_item.index, counts_item.values, color=ITEM_COLORS, edgecolor="white")
axes[0].set_title("Distribusi Item Menu", fontweight="bold")
axes[0].set_xlabel("Jumlah Transaksi")
for i, v in enumerate(counts_item.values):
    axes[0].text(v + 2, i, str(v), va="center", fontsize=8)

counts_type = df["item_type"].value_counts()
axes[1].pie(counts_type.values, labels=counts_type.index, colors=[PALETTE["accent"], PALETTE["green"]],
            autopct="%1.1f%%", startangle=90, wedgeprops={"edgecolor": "white", "linewidth": 2})
axes[1].set_title("Proporsi Tipe Item", fontweight="bold")

plt.suptitle("Analisis Target: Distribusi Item Menu", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "01_distribusi_item.png"), bbox_inches="tight")
plt.close()
print("      [OK] 01_distribusi_item.png")

# --- Grafik 2: Confusion Matrix ---
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(8, 6))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
disp.plot(ax=ax, cmap="Blues", colorbar=True)
ax.set_title(f"Confusion Matrix (Akurasi Uji: {tuned_test*100:.1f}%)", fontweight="bold")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "02_confusion_matrix.png"), bbox_inches="tight")
plt.close()
print("      [OK] 02_confusion_matrix.png")

# --- Grafik 3: Feature Importance ---
importances = model_tuned.feature_importances_
feat_df = pd.DataFrame({"fitur": FEATURES, "importance": importances}).sort_values("importance")
bar_colors = [PALETTE["accent"] if v > 0.05 else PALETTE["muted"] for v in feat_df["importance"]]

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.barh(feat_df["fitur"], feat_df["importance"], color=bar_colors, edgecolor="white")
ax.set_title("Feature Importance — Kontribusi Tiap Fitur ke Model", fontweight="bold")
ax.set_xlabel("Gini Importance Score")
for bar, val in zip(bars, feat_df["importance"]):
    ax.text(val + 0.003, bar.get_y() + bar.get_height()/2,
            f"{val:.3f}", va="center", fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "03_feature_importance.png"), bbox_inches="tight")
plt.close()
print("      [OK] 03_feature_importance.png")

# --- Grafik 4: Visualisasi Decision Tree ---
fig, ax = plt.subplots(figsize=(22, 10))
plot_tree(
    model_tuned,
    feature_names=FEATURES,
    class_names=CLASS_NAMES,
    filled=True, rounded=True, fontsize=7,
    ax=ax, impurity=True, proportion=False, max_depth=4
)
ax.set_title("Visualisasi Pohon Keputusan (Decision Tree) — max 4 level",
             fontsize=15, fontweight="bold", pad=20)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "04_decision_tree.png"), bbox_inches="tight")
plt.close()
print("      [OK] 04_decision_tree.png")

# --- Grafik 5: Learning Curve ---
train_sizes, train_sc, val_sc = learning_curve(
    model_tuned, X, y,
    train_sizes=np.linspace(0.1, 1.0, 10),
    cv=5, scoring="accuracy", n_jobs=-1
)
tr_mean, tr_std = train_sc.mean(axis=1), train_sc.std(axis=1)
vl_mean, vl_std = val_sc.mean(axis=1),   val_sc.std(axis=1)

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(train_sizes, tr_mean, "o-", color=PALETTE["blue"],   label="Training Score", lw=2)
ax.plot(train_sizes, vl_mean, "s-", color=PALETTE["accent"], label="Validation Score", lw=2)
ax.fill_between(train_sizes, tr_mean-tr_std, tr_mean+tr_std, alpha=0.12, color=PALETTE["blue"])
ax.fill_between(train_sizes, vl_mean-vl_std, vl_mean+vl_std, alpha=0.12, color=PALETTE["accent"])
ax.axhline(tuned_test, color=PALETTE["red"], lw=1.2, ls=":", label=f"Test Score = {tuned_test*100:.1f}%")
ax.set_title("Learning Curve — Deteksi Overfitting/Underfitting", fontweight="bold")
ax.set_xlabel("Jumlah Data Latih")
ax.set_ylabel("Akurasi")
ax.set_ylim(0.3, 1.05)
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "05_learning_curve.png"), bbox_inches="tight")
plt.close()
print("      [OK] 05_learning_curve.png")

# --- Grafik 6: GridSearch Heatmap ---
results_df = pd.DataFrame(grid_search.cv_results_)
best_leaf = best_params["min_samples_leaf"]
best_crit = best_params["criterion"]
mask = (
    (results_df["param_criterion"]        == best_crit) &
    (results_df["param_min_samples_leaf"] == best_leaf)
)
filt = results_df[mask].copy()
filt["param_max_depth"] = filt["param_max_depth"].apply(
    lambda v: "None" if v is None else str(int(v))
)
pivot = filt.pivot_table(
    index="param_max_depth",
    columns="param_min_samples_split",
    values="mean_test_score",
    aggfunc="mean"
)
fig, ax = plt.subplots(figsize=(7, 5))
if not pivot.empty:
    sns.heatmap(
        pivot * 100, annot=True, fmt=".1f", cmap="YlGnBu",
        linewidths=0.5, ax=ax, cbar_kws={"label": "CV Accuracy (%)"}
    )
ax.set_title(f"GridSearch: CV Accuracy per Parameter\n"
             f"(criterion={best_crit}, min_samples_leaf={best_leaf})", fontweight="bold")
ax.set_xlabel("min_samples_split")
ax.set_ylabel("max_depth")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "06_gridsearch_heatmap.png"), bbox_inches="tight")
plt.close()
print("      [OK] 06_gridsearch_heatmap.png")

# --- Grafik 7: Cross-Validation per Fold ---
fig, ax = plt.subplots(figsize=(7, 4))
fold_labels = [f"Fold {i+1}" for i in range(len(cv_final))]
bar_c = [PALETTE["green"] if s >= cv_final.mean() else PALETTE["red"] for s in cv_final]
ax.bar(fold_labels, cv_final * 100, color=bar_c, width=0.45, edgecolor="white")
ax.axhline(cv_final.mean() * 100, color="#DC2626", lw=2, ls="--",
           label=f"Rata-rata: {cv_final.mean()*100:.2f}%")
ax.set_ylim(0, 105)
ax.set_title("Akurasi Cross-Validation 5-Fold (Model Terbaik)", fontweight="bold")
ax.set_ylabel("Akurasi (%)")
ax.legend()
for i, (l, s) in enumerate(zip(fold_labels, cv_final)):
    ax.text(i, s*100+1.2, f"{s*100:.1f}%", ha="center", fontsize=9, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "07_crossval_scores.png"), bbox_inches="tight")
plt.close()
print("      [OK] 07_crossval_scores.png")

# --- Grafik 8: Penjualan per Item per Waktu (Heatmap) ---
# Analisis bisnis: kapan setiap item paling banyak terjual
item_time = df.groupby(["item_name", "time_of_sale"]).size().unstack(fill_value=0)
time_order = ["Morning", "Afternoon", "Evening", "Night", "Midnight"]
available_times = [t for t in time_order if t in item_time.columns]
item_time = item_time[available_times]

fig, ax = plt.subplots(figsize=(10, 5))
sns.heatmap(item_time, annot=True, fmt="d", cmap="YlOrRd",
            linewidths=0.5, ax=ax, cbar_kws={"label": "Jumlah Transaksi"})
ax.set_title("Frekuensi Penjualan per Item Menu per Waktu", fontweight="bold")
ax.set_xlabel("Waktu Penjualan")
ax.set_ylabel("Item Menu")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "08_item_per_waktu.png"), bbox_inches="tight")
plt.close()
print("      [OK] 08_item_per_waktu.png")

# --- Grafik 9: Heatmap Korelasi Fitur Numerik ---
numeric_corr = ["item_price", "quantity", "transaction_amount", "month", "day_of_week", "quarter"]
corr_mat = df[numeric_corr].corr()
mask_upper = np.triu(np.ones_like(corr_mat, dtype=bool), k=1)

fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(
    corr_mat, annot=True, fmt=".2f", cmap="coolwarm",
    linewidths=0.5, ax=ax, vmin=-1, vmax=1,
    mask=mask_upper, square=True
)
ax.set_title("Heatmap Korelasi Fitur Numerik", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "09_heatmap_korelasi.png"), bbox_inches="tight")
plt.close()
print("      [OK] 09_heatmap_korelasi.png")

# --- Grafik 10: Perbandingan Baseline vs Tuned ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

categories  = ["Akurasi Latih", "Akurasi Uji", "CV Score"]
bl_cv       = cross_val_score(model_baseline, X, y, cv=5).mean() * 100
baseline_v  = [baseline_train*100, baseline_test*100, bl_cv]
tuned_v     = [tuned_train*100,    tuned_test*100,    cv_final.mean()*100]

x_pos = np.arange(len(categories))
w = 0.35
bars1 = axes[0].bar(x_pos - w/2, baseline_v, w, label="Baseline", color=PALETTE["muted"], edgecolor="white")
bars2 = axes[0].bar(x_pos + w/2, tuned_v,    w, label="Tuned (GridSearch)", color=PALETTE["accent"], edgecolor="white")
axes[0].set_xticks(x_pos)
axes[0].set_xticklabels(categories)
axes[0].set_ylim(0, 115)
axes[0].set_title("Baseline vs Tuned: Akurasi", fontweight="bold")
axes[0].set_ylabel("Akurasi (%)")
axes[0].legend()
for bar in list(bars1) + list(bars2):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f"{bar.get_height():.1f}%", ha="center", fontsize=8)

mdl_labels = ["Baseline", "Tuned"]
depths_v   = [model_baseline.get_depth(), model_tuned.get_depth()]
leaves_v   = [model_baseline.get_n_leaves(), model_tuned.get_n_leaves()]
x2 = np.arange(2)
axes[1].bar(x2 - 0.2, depths_v, 0.35, label="Max Depth",  color=PALETTE["blue"],  edgecolor="white")
axes[1].bar(x2 + 0.2, leaves_v, 0.35, label="Leaf Nodes", color=PALETTE["green"], edgecolor="white")
axes[1].set_xticks(x2)
axes[1].set_xticklabels(mdl_labels)
axes[1].set_title("Baseline vs Tuned: Kompleksitas Tree", fontweight="bold")
axes[1].set_ylabel("Jumlah")
axes[1].legend()
for i, (d, l) in enumerate(zip(depths_v, leaves_v)):
    axes[1].text(i - 0.2, d + 0.2, str(d), ha="center", fontsize=9, fontweight="bold")
    axes[1].text(i + 0.2, l + 0.2, str(l), ha="center", fontsize=9, fontweight="bold")

plt.suptitle("Perbandingan Baseline vs Model Terbaik GridSearchCV",
             fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "10_model_comparison.png"), bbox_inches="tight")
plt.close()
print("      [OK] 10_model_comparison.png")

# =============================================================================
# TAHAP 8: SIMULASI PREDIKSI ITEM BARU
# =============================================================================
print("\n[8/8] SIMULASI PREDIKSI ITEM MENU YANG AKAN DIPESAN...")
print("      " + "-" * 55)

# Contoh: diberikan harga, jumlah, tipe item, waktu, kasir, bulan, hari, kuartal
# -> model memprediksi item menu apa yang paling mungkin
# Encoding: item_type (Beverages=0, Fastfood=1), time (Afternoon=0, Evening=1, Midnight=2, Morning=3, Night=4)
# received_by (Mr.=0, Mrs.=1)
simulasi: list[list] = [
    # price, qty, type, time, recv, month, dow, quarter
    [20,  13,  1,   4,   0,   7,  2,   3],   # Fastfood, malam, bulan Juli
    [25,   6,  1,   0,   1,   3,  0,   1],   # Fastfood, siang, bulan Maret
    [50,   5,  0,   1,   0,   12, 6,   4],   # Beverages, sore, Desember
    [60,   3,  0,   3,   1,   6,  3,   2],   # Beverages, pagi, Juni
    [20,   8,  1,   2,   0,   9,  5,   3],   # Fastfood, malam, September
]
label_sim = [
    "Fastfood malam (Juli)",
    "Fastfood siang (Maret)",
    "Beverages sore (Des)",
    "Beverages pagi (Juni)",
    "Fastfood malam (Sep)",
]

sim_arr  = np.array(simulasi)
pred_sim = model_tuned.predict(sim_arr)
prob_sim = model_tuned.predict_proba(sim_arr)

print(f"\n      {'No':<3} {'Skenario':<25} {'Prediksi':<22} {'Probabilitas'}")
print("      " + "-" * 70)
for i, (pred, prob, lbl) in enumerate(zip(pred_sim, prob_sim, label_sim)):
    item_pred = CLASS_NAMES[pred]
    max_prob  = prob[pred] * 100
    print(f"      {i+1:<3} {lbl:<25} {item_pred:<22} {max_prob:.1f}%")

# =============================================================================
# RINGKASAN AKHIR
# =============================================================================
print(f"""
+==================================================================+
|                     RINGKASAN HASIL PROGRAM                      |
+------------------------------------------------------------------+
|  Dataset      : Balaji Fast Food Sales (1.000 record)           |
|  Total Data   : {len(df):<4} baris                                     |
|  Problem      : Prediksi Item Menu (7 kelas)                    |
|  Algoritma    : Decision Tree Classifier + GridSearchCV          |
|  Grid Search  : 180 kombinasi parameter x 5-Fold = 900 model   |
+------------------------------------------------------------------+
|  BASELINE MODEL                                                  |
|    Akurasi Latih  : {baseline_train*100:.2f}%                                  |
|    Akurasi Uji    : {baseline_test*100:.2f}%                                  |
|    Kedalaman Tree : {model_baseline.get_depth()}                                      |
+------------------------------------------------------------------+
|  MODEL TERBAIK (GridSearchCV)                                    |
|    criterion       : {str(best_params['criterion']):<10}                          |
|    max_depth       : {str(best_params['max_depth']):<10}                          |
|    min_samples_split : {str(best_params['min_samples_split']):<6}                            |
|    min_samples_leaf  : {str(best_params['min_samples_leaf']):<6}                            |
|    class_weight    : {str(best_params['class_weight']):<10}                          |
|    Akurasi Latih  : {tuned_train*100:.2f}%                                  |
|    Akurasi Uji    : {tuned_test*100:.2f}%                                  |
|    CV Score       : {cv_final.mean()*100:.2f}% (+/- {cv_final.std()*100:.2f}%)                    |
|    Peningkatan    : {delta:+.2f}% vs Baseline                       |
+------------------------------------------------------------------+
|  Output : 10 grafik di folder output_v2/                        |
+==================================================================+
""")
print(f"Output disimpan di: {OUTPUT_DIR}")
print("Program selesai dijalankan.")
