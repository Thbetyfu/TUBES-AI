# =============================================================================
# PROJECT BASED LEARNING - KECERDASAN BUATAN
# S1 Rekayasa Perangkat Lunak | Semester Genap 2025/2026
# =============================================================================
# Judul   : Prediksi Metode Transaksi Fast Food Menggunakan Decision Tree
# Dataset : Balaji Fast Food Sales Report (Kaggle)
# Algoritma: Decision Tree Classifier (sklearn)
# Deskripsi: Program ini memprediksi apakah sebuah transaksi akan dilakukan
#             secara Cash atau Online berdasarkan fitur-fitur penjualan.
# =============================================================================

# --- Import Library ---
import pandas as pd                          # Untuk manipulasi dan analisis data
import numpy as np                           # Untuk operasi numerik
import matplotlib.pyplot as plt              # Untuk visualisasi grafik
import matplotlib.patches as mpatches       # Untuk elemen grafik tambahan
import seaborn as sns                        # Untuk heatmap dan visualisasi statistik
import os                                    # Untuk manajemen path file output

from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree  # Model dan visualisasi tree
from sklearn.model_selection import train_test_split, cross_val_score     # Pembagian data & validasi
from sklearn.preprocessing import LabelEncoder                            # Encoding data kategorikal
from sklearn.metrics import (                                              # Metrik evaluasi model
    classification_report,
    confusion_matrix,
    accuracy_score,
    ConfusionMatrixDisplay
)

# =============================================================================
# KONFIGURASI PATH
# =============================================================================

# Direktori tempat dataset berada
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Path ke file dataset CSV
DATASET_PATH = os.path.join(BASE_DIR, "Balaji Fast Food Sales.csv")

# Direktori output untuk menyimpan gambar hasil visualisasi
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)   # Buat folder output jika belum ada

print("=" * 65)
print("  PREDIKSI METODE TRANSAKSI FAST FOOD | DECISION TREE")
print("=" * 65)

# =============================================================================
# TAHAP 1: MEMUAT DATA (LOAD DATASET)
# =============================================================================
print("\n[1] MEMUAT DATASET...")

df_raw = pd.read_csv(DATASET_PATH)  # Membaca file CSV ke dalam DataFrame

print(f"    Jumlah baris  : {df_raw.shape[0]}")
print(f"    Jumlah kolom  : {df_raw.shape[1]}")
print(f"    Kolom         : {df_raw.columns.tolist()}")
print("\n--- 5 Data Pertama ---")
print(df_raw.head(5).to_string())

# =============================================================================
# TAHAP 2: PREPROCESSING DATA
# =============================================================================
print("\n[2] PREPROCESSING DATA...")

# --- 2a. Duplikasi DataFrame agar data asli tidak berubah ---
df = df_raw.copy()

# --- 2b. Hapus baris yang target labelnya kosong (transaction_type = NaN) ---
# Terdapat 107 baris tanpa informasi transaction_type — baris ini tidak berguna
# untuk pelatihan model karena tidak memiliki label kelas.
sebelum = len(df)
df = df.dropna(subset=["transaction_type"])
sesudah = len(df)
print(f"    Baris dihapus (target NaN) : {sebelum - sesudah} baris")
print(f"    Sisa data valid            : {sesudah} baris")

# --- 2c. Standarisasi kolom 'date' ---
# Format tanggal dalam dataset tidak konsisten (ada yg MM-DD-YYYY dan MM/DD/YYYY).
# Kita parse ke datetime, lalu ekstrak fitur yang berguna: bulan dan hari dalam seminggu.
df["date"] = pd.to_datetime(df["date"], dayfirst=False, errors="coerce")
df["month"]      = df["date"].dt.month           # Ekstrak bulan (1-12)
df["day_of_week"] = df["date"].dt.dayofweek     # Ekstrak hari (0=Senin, 6=Minggu)
print("    Kolom 'date' berhasil di-parse dan diekstrak fitur bulan & hari.")

# --- 2d. Encoding fitur-fitur kategorikal ---
# Decision Tree membutuhkan input numerik. Kita encode kolom object ke angka.
le = LabelEncoder()   # Inisialisasi encoder

# Mapping nama item ke angka (misal: Cold coffee -> 0, Frankie -> 1, dst.)
df["item_name_enc"]     = le.fit_transform(df["item_name"])

# Mapping tipe item: Fastfood -> 0 atau 1, Beverages -> nilai lain
df["item_type_enc"]     = le.fit_transform(df["item_type"])

# Mapping waktu penjualan: Morning, Afternoon, Evening, Night, Midnight
df["time_of_sale_enc"]  = le.fit_transform(df["time_of_sale"])

# Mapping penerima pesanan: Mr. atau Ms.
df["received_by_enc"]   = le.fit_transform(df["received_by"])

print("    Encoding kategorikal selesai.")
print(f"    Kategori time_of_sale : {sorted(df['time_of_sale'].unique())}")
print(f"    Kategori item_type    : {sorted(df['item_type'].unique())}")

# --- 2e. Definisi fitur (X) dan target (y) ---
# Fitur yang digunakan sebagai input model
FEATURES = [
    "item_price",       # Harga satuan item (numerik)
    "quantity",         # Jumlah item yang dibeli (numerik)
    "transaction_amount",# Total nilai transaksi (numerik)
    "item_name_enc",    # Nama item (sudah di-encode)
    "item_type_enc",    # Tipe item: Fast food vs Beverage (sudah di-encode)
    "time_of_sale_enc", # Waktu penjualan (sudah di-encode)
    "received_by_enc",  # Identitas kasir/penerima (sudah di-encode)
    "month",            # Bulan transaksi (diekstrak dari date)
    "day_of_week",      # Hari dalam seminggu (diekstrak dari date)
]

X = df[FEATURES]                    # Matriks fitur input
y = le.fit_transform(df["transaction_type"])  # Label target: Cash=0, Online=1
class_names = le.classes_           # ['Cash', 'Online']

print(f"\n    Fitur yang digunakan ({len(FEATURES)}) : {FEATURES}")
print(f"    Label kelas           : {class_names.tolist()}")
print(f"    Distribusi kelas      :")
for cls, cnt in zip(class_names, np.bincount(y)):
    print(f"      - {cls}: {cnt} ({cnt/len(y)*100:.1f}%)")

# =============================================================================
# TAHAP 3: PEMBAGIAN DATA LATIH DAN UJI
# =============================================================================
print("\n[3] MEMBAGI DATA LATIH DAN UJI (80% : 20%)...")

# Membagi data menjadi training set (80%) dan testing set (20%).
# random_state=42 memastikan hasil reproducible (pembagian selalu sama).
# stratify=y memastikan proporsi kelas Cash & Online seimbang di kedua set.
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
# type: ignore
print(f"    Data latih : {len(X_train)} baris")# type: ignore
print(f"    Data uji   : {len(X_test)} baris")# type: ignore

# =============================================================================
# TAHAP 4: MEMBANGUN DAN MELATIH MODEL DECISION TREE
# =============================================================================
print("\n[4] MEMBANGUN MODEL DECISION TREE...")

# Decision Tree Classifier dengan parameter yang sudah di-tune:
# - criterion='gini' : menggunakan Gini Impurity sebagai kriteria split
# - max_depth=5      : membatasi kedalaman tree agar tidak overfit
# - min_samples_split=10 : node hanya di-split jika minimal ada 10 sampel
# - min_samples_leaf=5   : setiap leaf minimal berisi 5 sampel
# - random_state=42  : reproducibility
model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=5,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
)

# Melatih model menggunakan data latih
model.fit(X_train, y_train) # type: ignore
print("    Model berhasil dilatih.")
print(f"    Kedalaman tree aktual : {model.get_depth()}")
print(f"    Jumlah leaf nodes     : {model.get_n_leaves()}")

# --- Tampilkan struktur Decision Tree dalam bentuk teks ---
print("\n--- Struktur Decision Tree (5 level pertama) ---")
tree_rules = export_text(model, feature_names=FEATURES, max_depth=3)
print(tree_rules)

# =============================================================================
# TAHAP 5: EVALUASI MODEL
# =============================================================================
print("\n[5] EVALUASI MODEL...")

# --- Prediksi pada data uji ---
y_pred = model.predict(X_test)

# --- Akurasi pada data latih dan uji ---
train_acc = accuracy_score(y_train, model.predict(X_train))
test_acc  = accuracy_score(y_test, y_pred)
print(f"    Akurasi Data Latih : {train_acc*100:.2f}%")
print(f"    Akurasi Data Uji   : {test_acc*100:.2f}%")

# --- Cross-Validation (5-Fold) ---
# Teknik ini mengevaluasi model dengan membagi data menjadi 5 bagian
# secara bergantian untuk menghindari bias pada satu pembagian tertentu.
cv_scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")
print(f"\n    Cross-Validation (5-Fold) :")
print(f"      Akurasi per fold : {[f'{s*100:.2f}%' for s in cv_scores]}")
print(f"      Rata-rata        : {cv_scores.mean()*100:.2f}%")
print(f"      Standar Deviasi  : {cv_scores.std()*100:.2f}%")

# --- Laporan Klasifikasi lengkap ---
print("\n--- Laporan Klasifikasi ---")
print(classification_report(y_test, y_pred, target_names=class_names))

# =============================================================================
# TAHAP 6: VISUALISASI
# =============================================================================
print("\n[6] MEMBUAT VISUALISASI...")
plt.rcParams.update({"font.size": 10, "figure.dpi": 120})  # Pengaturan default plot

# ----- Gambar 1: Distribusi Kelas Target -----
fig, ax = plt.subplots(figsize=(6, 4))
counts = pd.Series(y).map({0: "Cash", 1: "Online"}).value_counts()
bars = ax.bar(counts.index, counts.values,
              color=["#2563EB", "#16A34A"], width=0.4, edgecolor="white")
ax.set_title("Distribusi Metode Transaksi", fontsize=13, fontweight="bold")
ax.set_xlabel("Metode Transaksi")
ax.set_ylabel("Jumlah Transaksi")
for bar in bars:
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 5,
            str(bar.get_height()), ha="center", va="bottom", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "1_distribusi_kelas.png"))
plt.close()
print("    [OK] 1_distribusi_kelas.png")

# ----- Gambar 2: Confusion Matrix -----
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
fig, ax = plt.subplots(figsize=(5, 4))
disp.plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title("Confusion Matrix — Data Uji", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "2_confusion_matrix.png"))
plt.close()
print("    [OK] 2_confusion_matrix.png")

# ----- Gambar 3: Feature Importance -----
importances = model.feature_importances_   # Nilai kepentingan setiap fitur
feat_df = pd.DataFrame({"fitur": FEATURES, "importance": importances})
feat_df = feat_df.sort_values("importance", ascending=True)

fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.barh(feat_df["fitur"], feat_df["importance"],
               color="#7C3AED", edgecolor="white")
ax.set_title("Feature Importance — Decision Tree", fontsize=13, fontweight="bold")
ax.set_xlabel("Tingkat Kepentingan (Gini)")
for bar, val in zip(bars, feat_df["importance"]):
    ax.text(val + 0.001, bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}", va="center", fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "3_feature_importance.png"))
plt.close()
print("    [OK] 3_feature_importance.png")

# ----- Gambar 4: Visualisasi Pohon Keputusan -----
fig, ax = plt.subplots(figsize=(20, 10))
plot_tree(
    model,
    feature_names=FEATURES,
    class_names=class_names,
    filled=True,          # Warnai node sesuai kelas dominan
    rounded=True,         # Sudut membulat
    fontsize=8,
    ax=ax,
    impurity=True,        # Tampilkan nilai Gini
    proportion=False      # Tampilkan jumlah sampel, bukan proporsi
)
ax.set_title("Visualisasi Decision Tree — Prediksi Metode Transaksi",
             fontsize=14, fontweight="bold", pad=15)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "4_decision_tree.png"), bbox_inches="tight")
plt.close()
print("    [OK] 4_decision_tree.png")

# ----- Gambar 5: Cross-Validation Score per Fold -----
fig, ax = plt.subplots(figsize=(6, 4))
folds = [f"Fold {i+1}" for i in range(len(cv_scores))]
ax.bar(folds, cv_scores * 100, color="#0EA5E9", edgecolor="white", width=0.4)
ax.axhline(cv_scores.mean() * 100, color="#DC2626", linewidth=1.5,
           linestyle="--", label=f"Rata-rata: {cv_scores.mean()*100:.2f}%")
ax.set_ylim(0, 100)
ax.set_title("Akurasi Cross-Validation (5-Fold)", fontsize=13, fontweight="bold")
ax.set_ylabel("Akurasi (%)")
ax.legend()
for i, (fold, score) in enumerate(zip(folds, cv_scores)):
    ax.text(i, score * 100 + 1, f"{score*100:.1f}%", ha="center", fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "5_crossval_scores.png"))
plt.close()
print("    [OK] 5_crossval_scores.png")

# ----- Gambar 6: Heatmap Korelasi Fitur Numerik -----
numeric_cols = ["item_price", "quantity", "transaction_amount", "month", "day_of_week"]
corr_matrix = df[numeric_cols].corr()  # Hitung matriks korelasi Pearson
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm",
            linewidths=0.5, ax=ax, vmin=-1, vmax=1)
ax.set_title("Heatmap Korelasi Fitur Numerik", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "6_heatmap_korelasi.png"))
plt.close()
print("    [OK] 6_heatmap_korelasi.png")

# =============================================================================
# TAHAP 7: CONTOH PREDIKSI (SIMULASI TRANSAKSI BARU)
# =============================================================================
print("\n[7] CONTOH PREDIKSI TRANSAKSI BARU...")

# Mendefinisikan contoh data transaksi baru yang belum diketahui jenis pembayarannya
# Urutan fitur harus sama persis dengan list FEATURES di atas
contoh_data = pd.DataFrame([
    # item_price, qty, total, item_name_enc, item_type_enc, time_enc, recv_enc, month, dow
    [20,  10, 200, 0, 0, 3, 0, 3, 2],   # Contoh 1: harga murah, malam
    [60,   2, 120, 2, 1, 1, 1, 7, 4],   # Contoh 2: harga mahal, siang
    [25,  15, 375, 4, 1, 4, 0, 11, 0],  # Contoh 3: minuman, malam mingggu
], columns=FEATURES)

prediksi     = model.predict(contoh_data)
probabilitas = model.predict_proba(contoh_data)

print(f"\n    {'No':<5} {'Prediksi':<10} {'P(Cash)':<12} {'P(Online)'}")
print("    " + "-" * 40)
for i, (pred, prob) in enumerate(zip(prediksi, probabilitas)):
    label = class_names[pred]
    print(f"    {i+1:<5} {label:<10} {prob[0]*100:.1f}%{'':<6} {prob[1]*100:.1f}%")

# =============================================================================
# RINGKASAN AKHIR
# =============================================================================
print("\n" + "=" * 65)
print("  RINGKASAN HASIL")
print("=" * 65)
print(f"  Algoritma        : Decision Tree Classifier")
print(f"  Dataset          : Balaji Fast Food Sales Report (Kaggle)")
print(f"  Total Data Valid : {len(df)} baris")
print(f"  Fitur Input      : {len(FEATURES)} fitur")
print(f"  Kelas Target     : Cash vs Online")
print(f"  Kedalaman Tree   : {model.get_depth()}")
print(f"  Akurasi Latih    : {train_acc*100:.2f}%")
print(f"  Akurasi Uji      : {test_acc*100:.2f}%")
print(f"  CV Rata-rata     : {cv_scores.mean()*100:.2f}% (+/- {cv_scores.std()*100:.2f}%)")
print(f"\n  Output tersimpan di: {OUTPUT_DIR}")
print("=" * 65)
print("  Program selesai dijalankan.")
print("=" * 65)
