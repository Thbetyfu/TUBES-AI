import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, learning_curve
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.inspection import permutation_importance
import os

# ==========================================
# KONFIGURASI AWAL
# ==========================================
# Mengatur tema visualisasi agar konsisten dan mudah dibaca
sns.set_theme(style="whitegrid")
import warnings
# Menekan pesan peringatan agar output terminal lebih bersih
warnings.filterwarnings('ignore')

# ==========================================
# 0. MEMUAT DATA & PREPROCESSING DASAR
# ==========================================
print("=" * 60)
print("  SISTEM KLASIFIKASI METODE PEMBAYARAN K-NN")
print("  Dataset: Balaji Fast Food Sales")
print("=" * 60)

# Menentukan path file CSV secara dinamis relatif terhadap lokasi script ini,
# sehingga program dapat berjalan dari direktori manapun tanpa error.
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, '..', 'Balaji Fast Food Sales.csv')

print(f"\n[INFO] Memuat data dari: {os.path.normpath(csv_path)}")
df = pd.read_csv(csv_path)

print(f"[INFO] Data berhasil dimuat. Total baris awal: {len(df)}")
print(f"[INFO] Kolom tersedia: {df.columns.tolist()}")

# Menghapus baris yang memiliki nilai kosong (NaN) pada kolom-kolom krusial.
# Kolom 'transaction_type' diketahui memiliki 107 nilai kosong, sehingga
# baris tersebut tidak dapat digunakan sebagai data latih/uji yang valid.
cols_to_check = ['item_name', 'item_type', 'item_price', 'transaction_amount',
                 'quantity', 'time_of_sale', 'transaction_type']
df = df.dropna(subset=cols_to_check)
print(f"[INFO] Setelah drop NaN pada kolom krusial, sisa baris: {len(df)}")

# ---- Encoding Variabel Kategori ----
# Algoritma K-NN hanya menerima input numerik. Oleh karena itu,
# variabel bertipe string (kategori) perlu dikonversi ke angka menggunakan LabelEncoder.
le_item = LabelEncoder()
le_time = LabelEncoder()
le_type = LabelEncoder()   # Encoder baru untuk item_type (Fastfood / Beverages)
le_target = LabelEncoder()

# Mengubah nama item (misal: "Vadapav", "Aalopuri") menjadi angka integer
df['item_encoded'] = le_item.fit_transform(df['item_name'])

# Mengubah waktu penjualan (misal: "Morning", "Afternoon", "Evening", "Night") menjadi angka
df['time_encoded'] = le_time.fit_transform(df['time_of_sale'])

# Mengubah tipe item (misal: "Fastfood" -> 0, "Beverages" -> 1) menjadi angka
# item_type merepresentasikan kategori produk, mungkin berpengaruh terhadap preferensi pembayaran
df['item_type_encoded'] = le_type.fit_transform(df['item_type'])

# Mengubah label target: "Cash" dan "Online" menjadi 0 dan 1
# Ini adalah variabel yang ingin kita prediksi (metode pembayaran)
df['target'] = le_target.fit_transform(df['transaction_type'])

print(f"\n[INFO] Mapping target label: {dict(zip(le_target.classes_, le_target.transform(le_target.classes_)))}")
print(f"[INFO] Mapping item_type  : {dict(zip(le_type.classes_, le_type.transform(le_type.classes_)))}")

# ==========================================
# BAGIAN 1: EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================
# Tahap EDA bertujuan memahami distribusi data sebelum pemodelan,
# sehingga kita dapat mengidentifikasi pola dan anomali secara visual.
print("\n[BAGIAN 1] Menampilkan Exploratory Data Analysis (EDA)...")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Exploratory Data Analysis (EDA) - Keputusan Bisnis', fontsize=16, fontweight='bold')

# --- Plot 1: Distribusi Penjualan per Item ---
# Menunjukkan item mana yang paling sering terjual (frekuensi transaksi tertinggi)
sns.countplot(y='item_name', data=df, order=df['item_name'].value_counts().index,
              ax=axes[0, 0], palette='viridis')
axes[0, 0].set_title('Distribusi Penjualan per Item')
axes[0, 0].set_xlabel('Jumlah Transaksi')
axes[0, 0].set_ylabel('Nama Item')

# --- Plot 2: Distribusi Target (Metode Pembayaran) ---
# Menunjukkan proporsi transaksi Cash vs Online; penting untuk deteksi class imbalance
sns.countplot(x='transaction_type', data=df, ax=axes[0, 1], palette='Set2')
axes[0, 1].set_title('Distribusi Target (Metode Pembayaran)')
axes[0, 1].set_xlabel('Metode Pembayaran')
axes[0, 1].set_ylabel('Jumlah Transaksi')

# --- Plot 3: Distribusi Item per Waktu ---
# Menunjukkan pola penjualan: kapan suatu item paling banyak dibeli
sns.countplot(y='item_name', hue='time_of_sale', data=df, ax=axes[1, 0], palette='magma')
axes[1, 0].set_title('Distribusi Item per Waktu (Pagi/Siang/Malam)')
axes[1, 0].set_xlabel('Jumlah Transaksi')

# --- Plot 4: Total Revenue per Item ---
# Menjumlahkan total pendapatan per item untuk mengetahui kontribusi finansial tiap produk
revenue_df = df.groupby('item_name')['transaction_amount'].sum().sort_values(ascending=False).reset_index()
sns.barplot(y='item_name', x='transaction_amount', data=revenue_df, ax=axes[1, 1], palette='crest')
axes[1, 1].set_title('Total Revenue per Item')
axes[1, 1].set_xlabel('Total Pendapatan (Rp)')

plt.tight_layout()
plt.savefig(os.path.join(script_dir, 'output_eda.png'), dpi=100, bbox_inches='tight')
plt.show()

# ==========================================
# BAGIAN 2: KORELASI & FEATURE ENGINEERING
# ==========================================
# Analisis korelasi digunakan untuk memahami hubungan antar fitur numerik
# dan membantu mengidentifikasi fitur mana yang paling berpengaruh terhadap target.
print("\n[BAGIAN 2] Menampilkan Heatmap Korelasi (termasuk fitur baru)...")

plt.figure(figsize=(10, 8))
# Sekarang menyertakan item_type_encoded dan item_price untuk melihat korelasinya dengan target
korelasi_cols = ['quantity', 'transaction_amount', 'item_price',
                 'item_encoded', 'item_type_encoded', 'time_encoded', 'target']
corr_matrix = df[korelasi_cols].corr()

sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
plt.title('Heatmap Korelasi Antar Fitur (Termasuk item_type & item_price)')
plt.tight_layout()
plt.savefig(os.path.join(script_dir, 'output_korelasi.png'), dpi=100, bbox_inches='tight')
plt.show()

# ==========================================
# BAGIAN 3: EKSPERIMEN PERBANDINGAN FITUR
# ==========================================
# Tujuan: mencari kombinasi fitur yang menghasilkan akurasi K-NN terbaik.
# Kita uji 4 kombinasi secara sistematis agar dapat membandingkan kontribusi setiap fitur.
print("\n[BAGIAN 3] Eksperimen Perbandingan Kombinasi Fitur...")

# Mendefinisikan 4 eksperimen dengan kombinasi fitur yang berbeda:
# - Baseline     : fitur awal (tanpa item_type dan item_price)
# - +item_price  : menambahkan harga satuan item
# - +item_type   : menambahkan kategori item (Fastfood/Beverages)
# - All Features : semua fitur digabungkan
eksperimen = {
    'Baseline\n(4 Fitur Awal)': ['transaction_amount', 'quantity', 'time_encoded', 'item_encoded'],
    '+item_price\n(5 Fitur)':   ['transaction_amount', 'quantity', 'time_encoded', 'item_encoded', 'item_price'],
    '+item_type\n(5 Fitur)':    ['transaction_amount', 'quantity', 'time_encoded', 'item_encoded', 'item_type_encoded'],
    'All Features\n(6 Fitur)':  ['transaction_amount', 'quantity', 'time_encoded', 'item_encoded', 'item_price', 'item_type_encoded'],
}

# Parameter GridSearch yang sama digunakan di semua eksperimen agar perbandingan adil
param_grid = {
    'n_neighbors': np.arange(1, 15),
    'weights': ['uniform', 'distance']
}

# Menyimpan hasil setiap eksperimen untuk divisualisasikan
hasil_eksperimen = {}

print("\n" + "=" * 60)
print("  HASIL PERBANDINGAN KOMBINASI FITUR")
print("=" * 60)

for nama_eksp, fitur_list in eksperimen.items():
    # Bersihkan nama untuk label print (hapus newline)
    nama_bersih = nama_eksp.replace('\n', ' ')

    # Menyiapkan fitur dan target untuk eksperimen ini
    X_eksp = df[fitur_list]
    y_eksp = df['target']

    # Standarisasi wajib dilakukan ulang untuk setiap kombinasi fitur
    # karena skala antar fitur bisa berbeda signifikan
    scaler_eksp = StandardScaler()
    X_scaled_eksp = scaler_eksp.fit_transform(X_eksp)

    # Split data dengan stratify untuk menjaga proporsi Cash/Online di train dan test
    X_train_e, X_test_e, y_train_e, y_test_e = train_test_split(
        X_scaled_eksp, y_eksp, test_size=0.2, random_state=42, stratify=y_eksp
    )

    # GridSearchCV dengan CV=5 untuk mencari K dan weights terbaik
    gs = GridSearchCV(KNeighborsClassifier(), param_grid, cv=5, scoring='accuracy', n_jobs=-1)
    gs.fit(X_train_e, y_train_e)

    # Mengambil prediksi dari model terbaik dan menghitung akurasi
    best_model = gs.best_estimator_
    y_pred_e = best_model.predict(X_test_e)
    akurasi_e = accuracy_score(y_test_e, y_pred_e)

    # Menyimpan hasil lengkap untuk digunakan di visualisasi dan laporan
    hasil_eksperimen[nama_eksp] = {
        'akurasi': akurasi_e,
        'cv_score': gs.best_score_,
        'best_k': gs.best_params_['n_neighbors'],
        'best_weight': gs.best_params_['weights'],
        'fitur': fitur_list,
        'model': best_model,
        'X_test': X_test_e,
        'y_test': y_test_e,
        'y_pred': y_pred_e,
    }

    print(f"\n  [{nama_bersih}]")
    print(f"    Fitur          : {fitur_list}")
    print(f"    K terbaik      : {gs.best_params_['n_neighbors']}")
    print(f"    Weights        : {gs.best_params_['weights']}")
    print(f"    CV Score       : {gs.best_score_ * 100:.2f}%")
    print(f"    Akurasi Test   : {akurasi_e * 100:.2f}%")

print("\n" + "=" * 60)

# ==========================================
# BAGIAN 4: VISUALISASI PERBANDINGAN
# ==========================================
print("\n[BAGIAN 4] Menampilkan Visualisasi Perbandingan Fitur...")

nama_labels = list(hasil_eksperimen.keys())
akurasi_vals = [v['akurasi'] * 100 for v in hasil_eksperimen.values()]
cv_vals = [v['cv_score'] * 100 for v in hasil_eksperimen.values()]

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('Perbandingan Akurasi Berdasarkan Kombinasi Fitur', fontsize=14, fontweight='bold')

# --- Plot 1: Bar Chart Akurasi Test vs CV Score per Eksperimen ---
x = np.arange(len(nama_labels))
width = 0.35

bars1 = axes[0].bar(x - width/2, akurasi_vals, width, label='Akurasi Test', color='steelblue', alpha=0.85)
bars2 = axes[0].bar(x + width/2, cv_vals, width, label='CV Score (GridSearch)', color='darkorange', alpha=0.85)

# Menambahkan label nilai di atas setiap bar agar mudah dibaca
for bar in bars1:
    axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                 f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
for bar in bars2:
    axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                 f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')

axes[0].set_xticks(x)
axes[0].set_xticklabels(nama_labels, fontsize=9)
axes[0].set_ylabel('Akurasi (%)')
axes[0].set_title('Akurasi Test vs CV Score per Eksperimen')
axes[0].legend()
axes[0].set_ylim(0, 75)
axes[0].axhline(y=50, color='red', linestyle='--', alpha=0.5, label='Random Baseline (50%)')
axes[0].text(len(nama_labels) - 0.5, 51, 'Random Baseline', color='red', fontsize=8, alpha=0.7)

# --- Plot 2: Highlight Eksperimen Terbaik dengan Confusion Matrix ---
# Mencari eksperimen dengan akurasi test tertinggi
best_nama = max(hasil_eksperimen, key=lambda k: hasil_eksperimen[k]['akurasi'])
best_data = hasil_eksperimen[best_nama]

cm = confusion_matrix(best_data['y_test'], best_data['y_pred'])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1],
            xticklabels=le_target.classes_, yticklabels=le_target.classes_)
axes[1].set_title(f'Confusion Matrix - Eksperimen Terbaik\n({best_nama.replace(chr(10), " ")})\nAkurasi: {best_data["akurasi"]*100:.2f}%')
axes[1].set_xlabel('Prediksi')
axes[1].set_ylabel('Aktual')

plt.tight_layout()
plt.savefig(os.path.join(script_dir, 'output_perbandingan_fitur.png'), dpi=100, bbox_inches='tight')
plt.show()

# ==========================================
# BAGIAN 5: EVALUASI MODEL TERBAIK FINAL
# ==========================================
# Menggunakan kombinasi fitur terbaik untuk evaluasi lengkap (Permutation Importance + Learning Curve)
print(f"\n[BAGIAN 5] Evaluasi Lengkap Model Terbaik...")
print(f"[INFO] Eksperimen terbaik: {best_nama.replace(chr(10), ' ')}")
print(f"[INFO] Fitur yang digunakan: {best_data['fitur']}")

# ---- Classification Report Model Terbaik ----
print("\n[DETAIL] Classification Report (Model Terbaik):")
print(classification_report(best_data['y_test'], best_data['y_pred'], target_names=le_target.classes_))

# ---- Menyiapkan data skala penuh untuk Learning Curve ----
X_best_full = df[best_data['fitur']]
scaler_best = StandardScaler()
X_best_scaled = scaler_best.fit_transform(X_best_full)
y_best_full = df['target']

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle(f'Evaluasi Model Terbaik: {best_nama.replace(chr(10), " ")}', fontsize=13, fontweight='bold')

# ---- Plot 1: Feature Importance (Permutation) ----
# Mengukur seberapa besar penurunan akurasi jika nilai suatu fitur diacak secara acak.
# Fitur dengan penurunan terbesar = fitur paling penting untuk prediksi model.
result = permutation_importance(best_data['model'], best_data['X_test'], best_data['y_test'],
                                n_repeats=15, random_state=42, n_jobs=-1)
importances = result.importances_mean
feature_names = best_data['fitur']
sorted_idx = np.argsort(importances)

# Memberi warna berbeda untuk fitur baru (item_price / item_type) agar mudah dibandingkan
colors = ['tomato' if f in ['item_price', 'item_type_encoded'] else 'steelblue'
          for f in np.array(feature_names)[sorted_idx]]

axes[0].barh(np.array(feature_names)[sorted_idx], importances[sorted_idx], color=colors)
axes[0].set_title('Feature Importance (Permutation)\nMerah = Fitur Baru')
axes[0].set_xlabel('Rata-rata Penurunan Akurasi')
axes[0].set_ylabel('Fitur')

# ---- Plot 2: Learning Curve ----
# Menunjukkan performa model seiring bertambahnya data training.
# Gap kecil antara training dan CV score = model yang generalize dengan baik.
train_sizes, train_scores, test_scores = learning_curve(
    best_data['model'], X_best_scaled, y_best_full, cv=5, n_jobs=-1,
    train_sizes=np.linspace(0.1, 1.0, 8)
)
train_mean = np.mean(train_scores, axis=1)
train_std = np.std(train_scores, axis=1)
test_mean = np.mean(test_scores, axis=1)
test_std = np.std(test_scores, axis=1)

axes[1].plot(train_sizes, train_mean, label='Training Score', color='royalblue', marker='o')
axes[1].fill_between(train_sizes, train_mean - train_std, train_mean + train_std,
                     alpha=0.15, color='royalblue')
axes[1].plot(train_sizes, test_mean, label='Cross-Validation Score', color='seagreen', marker='s')
axes[1].fill_between(train_sizes, test_mean - test_std, test_mean + test_std,
                     alpha=0.15, color='seagreen')
axes[1].set_title('Learning Curve (Model Terbaik)')
axes[1].set_xlabel('Jumlah Sampel Training')
axes[1].set_ylabel('Akurasi')
axes[1].legend(loc='lower right')
axes[1].set_ylim([0, 1.05])

plt.tight_layout()
plt.savefig(os.path.join(script_dir, 'output_evaluasi_final.png'), dpi=100, bbox_inches='tight')
plt.show()

# ==========================================
# RINGKASAN AKHIR
# ==========================================
print("\n" + "=" * 60)
print("  RINGKASAN EKSPERIMEN")
print("=" * 60)
for nama, data in hasil_eksperimen.items():
    nama_bersih = nama.replace('\n', ' ')
    tanda = " <-- TERBAIK" if nama == best_nama else ""
    print(f"  {nama_bersih:<25} | Test: {data['akurasi']*100:.2f}% | CV: {data['cv_score']*100:.2f}% | K={data['best_k']}{tanda}")

print("\n[SELESAI] Semua proses berhasil dijalankan.")
print(f"[INFO] Gambar output tersimpan di: {script_dir}")
print("       - output_eda.png")
print("       - output_korelasi.png")
print("       - output_perbandingan_fitur.png")
print("       - output_evaluasi_final.png")
