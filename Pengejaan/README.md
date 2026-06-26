# Prediksi Metode Transaksi Fast Food
## Menggunakan Algoritma Decision Tree

**Mata Kuliah**: Kecerdasan Buatan  
**Program Studi**: S1 Rekayasa Perangkat Lunak  
**Semester**: Genap 2025/2026

---

## Deskripsi Kasus

Dataset yang digunakan adalah **Balaji Fast Food Sales Report** yang diambil dari platform Kaggle (oleh rajatsurana979). Dataset ini berisi 1.000 record transaksi penjualan dari sebuah restoran fast food bernama "Balaji", mencakup informasi seperti nama item, harga, kuantitas, total transaksi, waktu penjualan, dan metode pembayaran.

**Problem Statement:**  
Membangun model klasifikasi yang mampu memprediksi apakah sebuah transaksi akan dibayar secara **Cash** atau **Online** berdasarkan karakteristik transaksi tersebut.

---

## Struktur Proyek

```
Pengejaan/
├── fast_food_decision_tree.py   # Source code utama
├── README.md                    # Dokumentasi ini
└── output/
    ├── 1_distribusi_kelas.png   # Distribusi Cash vs Online
    ├── 2_confusion_matrix.png   # Confusion matrix hasil prediksi
    ├── 3_feature_importance.png # Tingkat kepentingan tiap fitur
    ├── 4_decision_tree.png      # Visualisasi pohon keputusan
    ├── 5_crossval_scores.png    # Akurasi cross-validation 5-fold
    └── 6_heatmap_korelasi.png   # Korelasi antar fitur numerik
```

---

## Dataset

| Kolom | Tipe | Deskripsi |
|---|---|---|
| `order_id` | int | ID unik transaksi |
| `date` | object | Tanggal transaksi |
| `item_name` | object | Nama item yang dibeli |
| `item_type` | object | Kategori item (Fastfood / Beverages) |
| `item_price` | int | Harga satuan (Rupee) |
| `quantity` | int | Jumlah item dibeli |
| `transaction_amount` | int | Total nilai transaksi |
| `transaction_type` | object | **[TARGET]** Cash / Online |
| `received_by` | object | Kasir penerima (Mr. / Ms.) |
| `time_of_sale` | object | Waktu penjualan (Morning/Afternoon/Evening/Night/Midnight) |

**Catatan:** 107 baris memiliki nilai `transaction_type` kosong (NaN) dan dihapus pada tahap preprocessing.

---

## Alur Program

### 1. Preprocessing
- Membuang 107 baris tanpa label (`transaction_type = NaN`)
- Parsing kolom `date` ke format datetime, lalu mengekstrak `month` dan `day_of_week`
- Label encoding untuk semua kolom kategorikal (`item_name`, `item_type`, `time_of_sale`, `received_by`)

### 2. Algoritma: Decision Tree
Algoritma Decision Tree membangun model berupa pohon keputusan di mana setiap node mewakili sebuah kondisi pada fitur, dan setiap leaf mewakili prediksi kelas. Pemilihan split menggunakan **Gini Impurity** sebagai kriteria.

**Parameter yang digunakan:**
```python
DecisionTreeClassifier(
    criterion="gini",
    max_depth=5,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
)
```

### 3. Evaluasi Model
- **Train-Test Split**: 80% latih, 20% uji
- **Cross-Validation**: 5-Fold stratified
- Metrik: Accuracy, Precision, Recall, F1-Score, Confusion Matrix

---

## Cara Menjalankan

```bash
# Pastikan berada di folder Pengejaan
cd "d:\4. Thoriq_KULIAH\4. Matkul\Semester 4\Kecerdasan Buatan\Week-16\Pengejaan"

# Jalankan program
python fast_food_decision_tree.py
```

**Dependensi library:**
```
pandas
numpy
matplotlib
seaborn
scikit-learn
```

---

## Hasil

| Metrik | Nilai |
|---|---|
| Akurasi Data Latih | 65.41% |
| Akurasi Data Uji | 53.07% |
| CV Rata-rata (5-Fold) | 51.84% |
| CV Standar Deviasi | ±3.84% |

### Laporan Klasifikasi

| Kelas | Precision | Recall | F1-Score |
|---|---|---|---|
| Cash | 0.57 | 0.48 | 0.52 |
| Online | 0.50 | 0.58 | 0.54 |
| **Rata-rata** | **0.53** | **0.53** | **0.53** |

### Analisis Hasil
Akurasi ~53% berada sedikit di atas baseline (50%) untuk kasus biner. Hal ini wajar mengingat distribusi kelas hampir seimbang (53.3% Cash vs 46.7% Online) dan **data tidak memiliki fitur yang secara kuat membedakan metode pembayaran** — artinya keputusan Cash vs Online lebih bersifat preferensi personal pelanggan, bukan karakteristik transaksi yang bisa diprediksi secara deterministik dari fitur yang tersedia.
