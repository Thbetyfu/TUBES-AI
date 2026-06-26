# Bagian 4: Hasil dan Pembahasan

---

## 3. Hasil dan Pembahasan

### 3.1 Hasil Exploratory Data Analysis (EDA)

Analisis eksplorasi data dilakukan untuk memahami distribusi dan karakteristik dataset sebelum pemodelan. Berdasarkan Gambar 1, terdapat beberapa temuan utama:

- **Item terlaris** berdasarkan frekuensi transaksi adalah *Sugarcane juice* dan *Vadapav*, sedangkan *Aalopuri* memiliki frekuensi terendah.
- **Distribusi metode pembayaran** menunjukkan proporsi yang relatif seimbang antara *Cash* (sekitar 53%) dan *Online* (sekitar 47%) setelah penghapusan nilai hilang.
- **Pola waktu penjualan** menunjukkan bahwa sebagian besar item terjual merata di semua sesi waktu (pagi, siang, malam), tanpa perbedaan dramatis.
- **Total revenue** tertinggi diperoleh dari item *Cold coffee* meskipun bukan item dengan frekuensi tertinggi, menunjukkan harga satuan yang lebih tinggi.

> **[Sisipkan di sini: Gambar 1 — output_eda.png]**
>
> *Gambar 1. Hasil Exploratory Data Analysis: (a) Distribusi penjualan per item, (b) Distribusi metode pembayaran, (c) Distribusi item per waktu penjualan, (d) Total revenue per item.*

---

### 3.2 Analisis Korelasi

Heatmap korelasi Pearson (Gambar 2) menampilkan hubungan antar fitur numerik termasuk variabel target. Temuan utama:

- Korelasi antara **`transaction_amount`** dan **`item_price`** sangat tinggi (mendekati 1.0), yang wajar karena nilai transaksi merupakan hasil kali harga satuan dan kuantitas.
- Semua fitur memiliki korelasi yang **sangat rendah terhadap variabel target** (`target`), dengan nilai korelasi Pearson berkisar antara -0.05 hingga 0.05.
- Temuan ini mengindikasikan bahwa fitur-fitur transaksional yang tersedia tidak memiliki hubungan linear yang kuat dengan keputusan metode pembayaran.

> **[Sisipkan di sini: Gambar 2 — output_korelasi.png]**
>
> *Gambar 2. Heatmap korelasi Pearson antar fitur (termasuk fitur item_type dan item_price).*

---

### 3.3 Hasil Pemilihan Hyperparameter (GridSearchCV)

Proses GridSearchCV berhasil mengidentifikasi hyperparameter optimal. Pada seluruh eksperimen, parameter terbaik yang konsisten ditemukan adalah:

- **n_neighbors (K) = 2**
- **weights = distance**

Penggunaan `weights='distance'` berarti tetangga yang lebih dekat mendapatkan bobot yang lebih besar dalam voting kelas, sehingga model lebih sensitif terhadap pola lokal dalam data. Nilai K=2 yang kecil mengindikasikan bahwa model cenderung mengandalkan tetangga sangat dekat, meskipun ini juga meningkatkan risiko *overfitting* terhadap data latih.

> **[Sisipkan di sini: Gambar 3 — output_gridsearch.png]**
>
> *Gambar 3. Heatmap GridSearchCV menampilkan akurasi CV rata-rata untuk setiap kombinasi K (n_neighbors) dan strategi pembobotan (weights).*

---

### 3.4 Hasil Perbandingan Kombinasi Fitur

Tabel 2 merangkum hasil keempat eksperimen kombinasi fitur yang dilakukan.

**Tabel 2.** Perbandingan akurasi berdasarkan kombinasi fitur

| Eksperimen | Fitur Digunakan | K | Weights | CV Score | Akurasi Test |
|---|---|---|---|---|---|
| Baseline (4 Fitur) | transaction_amount, quantity, time, item | 2 | distance | 49,86% | 44,69% |
| +item_price (5 Fitur) | Baseline + item_price | 2 | distance | 49,30% | **46,93%** |
| +item_type (5 Fitur) | Baseline + item_type | 2 | distance | 50,28% | 44,69% |
| All Features (6 Fitur) | Semua fitur | 2 | distance | 49,72% | **46,93%** |

Eksperimen terbaik diperoleh pada kombinasi **+item_price (5 Fitur)** dan **All Features (6 Fitur)** dengan akurasi test sebesar **46,93%**.

> **[Sisipkan di sini: Gambar 4 — output_perbandingan_fitur.png]**
>
> *Gambar 4. (a) Perbandingan akurasi test dan CV Score antar eksperimen kombinasi fitur; (b) Confusion Matrix eksperimen terbaik.*

---

### 3.5 Evaluasi Model Terbaik

Model terbaik (+item_price, 5 Fitur) dievaluasi secara lengkap menggunakan *Classification Report*, *Permutation Importance*, dan *Learning Curve*.

**Classification Report** model terbaik disajikan pada Tabel 3.

**Tabel 3.** Classification Report model K-NN terbaik

| Kelas | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Cash | 0.50 | 0.60 | 0.55 | 95 |
| Online | 0.42 | 0.32 | 0.36 | 84 |
| **Accuracy** | | | **0.47** | **179** |
| Macro Avg | 0.46 | 0.46 | 0.45 | 179 |
| Weighted Avg | 0.46 | 0.47 | 0.46 | 179 |

Berdasarkan Tabel 3, model memiliki performa yang lebih baik dalam mengenali kelas **Cash** (F1-Score = 0.55) dibandingkan kelas **Online** (F1-Score = 0.36). Hal ini disebabkan oleh tingginya *recall* untuk Cash (0.60), namun diikuti dengan *precision* yang rendah (0.50), yang berarti model cenderung memprediksi Cash secara berlebihan (*over-predicting*).

**Permutation Importance** menunjukkan bahwa fitur **`transaction_amount`** dan **`item_price`** memiliki kontribusi paling signifikan terhadap prediksi model, sementara `time_encoded` dan `item_encoded` memiliki pengaruh yang relatif kecil.

**Learning Curve** menunjukkan bahwa kurva *training score* dan *cross-validation score* relatif berdekatan di angka yang rendah (~50%), mengindikasikan model mengalami **underfitting**—bukan *overfitting*. Kondisi ini menunjukkan bahwa penambahan data latih lebih lanjut tidak akan secara signifikan meningkatkan performa, dan diperlukan fitur yang lebih informatif.

> **[Sisipkan di sini: Gambar 5 — output_evaluasi_final.png]**
>
> *Gambar 5. (a) Feature Importance berbasis Permutation; (b) Learning Curve model K-NN terbaik.*

---

### 3.6 Pembahasan

Akurasi model K-NN terbaik sebesar 46,93% berada di bawah *random baseline* (50%), yang mengindikasikan bahwa fitur-fitur transaksional yang tersedia dalam dataset—seperti jumlah transaksi, kuantitas, waktu penjualan, nama item, dan harga—**tidak memiliki daya prediksi yang memadai** terhadap keputusan metode pembayaran pelanggan.

Hal ini dapat dijelaskan oleh beberapa faktor:

1. **Keputusan metode pembayaran bersifat individual**: Pilihan antara Cash dan Online dipengaruhi oleh faktor pribadi seperti kebiasaan, kepercayaan terhadap teknologi, dan kondisi perangkat yang tidak tercermin dalam data transaksi.
2. **Korelasi rendah antara fitur dan target**: Hasil heatmap korelasi membuktikan bahwa tidak ada fitur tunggal yang memiliki hubungan linear signifikan dengan `transaction_type`.
3. **Nilai K=2 terlalu kecil**: Nilai K yang sangat kecil menyebabkan model sangat sensitif terhadap *noise* lokal, namun GridSearchCV tidak menemukan nilai K yang lebih besar yang memberikan hasil lebih baik—mengkonfirmasi bahwa permasalahannya ada pada kualitas fitur, bukan pada konfigurasi model.

Penambahan fitur `item_price` memberikan peningkatan akurasi kecil (+2,24%), mengindikasikan harga satuan item sedikit berkaitan dengan preferensi pembayaran. Sebaliknya, penambahan `item_type` tidak memberikan kontribusi, karena kategori Fastfood vs Beverages tidak berkorelasi dengan metode pembayaran.
