# Bagian 3: Metode

---

## 2. Metode

Penelitian ini menggunakan pendekatan *supervised learning* dengan algoritma K-Nearest Neighbour (K-NN) untuk mengklasifikasikan metode pembayaran pada transaksi *fast food*. Alur penelitian terdiri atas empat tahap utama: pengumpulan dan pemuatan data, *preprocessing*, pemodelan, serta evaluasi.

---

### 2.1 Dataset

Dataset yang digunakan adalah *Balaji Fast Food Sales Dataset* yang bersumber dari repositori publik Kaggle. Dataset ini mencatat 1.000 transaksi penjualan dari sebuah gerai *fast food* di India. Tabel 1 menjelaskan atribut-atribut yang terdapat dalam dataset.

**Tabel 1.** Deskripsi atribut dataset

| No | Nama Kolom | Tipe Data | Deskripsi |
|---|---|---|---|
| 1 | `order_id` | Integer | Nomor unik transaksi |
| 2 | `date` | String | Tanggal transaksi |
| 3 | `item_name` | String | Nama menu yang dibeli |
| 4 | `item_type` | String | Kategori produk (Fastfood / Beverages) |
| 5 | `item_price` | Integer | Harga satuan item (dalam Rupee) |
| 6 | `quantity` | Integer | Jumlah item yang dibeli |
| 7 | `transaction_amount` | Integer | Total nilai transaksi (Rupee) |
| 8 | `transaction_type` | String | **Variabel target**: Cash / Online |
| 9 | `received_by` | String | Identitas penerima pesanan |
| 10 | `time_of_sale` | String | Waktu penjualan (Morning/Afternoon/Evening/Night) |

---

### 2.2 Preprocessing

Tahap *preprocessing* dilakukan untuk memastikan data dalam kondisi bersih dan siap digunakan oleh algoritma K-NN.

**a. Penanganan Missing Values**

Kolom `transaction_type` (variabel target) diketahui memiliki 107 nilai kosong (*NaN*) dari total 1.000 baris. Baris-baris tersebut tidak dapat digunakan sebagai data latih maupun uji karena tidak memiliki label kelas, sehingga dihapus menggunakan metode *dropna*. Setelah pembersihan, diperoleh **893 baris data valid**.

**b. Encoding Variabel Kategori**

Algoritma K-NN hanya menerima masukan numerik. Oleh karena itu, seluruh variabel bertipe string dikonversi menggunakan *Label Encoder* dari library scikit-learn:

| Variabel Asal | Kolom Hasil | Keterangan |
|---|---|---|
| `item_name` | `item_encoded` | Nama menu → angka integer |
| `time_of_sale` | `time_encoded` | Waktu penjualan → angka integer |
| `item_type` | `item_type_encoded` | Fastfood=1, Beverages=0 |
| `transaction_type` | `target` | Cash=0, Online=1 |

**c. Standarisasi Fitur**

*StandardScaler* digunakan untuk menstandarisasi seluruh fitur input sehingga memiliki mean=0 dan standar deviasi=1. Langkah ini **wajib** dilakukan untuk K-NN karena algoritma ini berbasis jarak Euclidean—tanpa standarisasi, fitur berskala besar (seperti `transaction_amount` yang bernilai ratusan) akan mendominasi perhitungan jarak dibandingkan fitur berskala kecil (seperti `quantity` yang bernilai 1–20).

**d. Pembagian Data**

Data dibagi menjadi **80% data latih** (714 sampel) dan **20% data uji** (179 sampel) menggunakan fungsi `train_test_split` dengan parameter `stratify=y` untuk memastikan proporsi kelas Cash dan Online tetap seimbang di kedua subset.

---

### 2.3 Desain Algoritma K-Nearest Neighbour

Algoritma K-NN mengklasifikasikan data baru berdasarkan label mayoritas dari K tetangga terdekatnya. Jarak antara dua titik dihitung menggunakan formula **Euclidean Distance**:

```
d(p, q) = sqrt( sum( (p_i - q_i)^2 ) )
```

di mana `p` dan `q` adalah dua titik data dalam ruang fitur berdimensi-n.

Parameter K (jumlah tetangga) dan strategi pembobotan (*weights*) merupakan hyperparameter kritis yang dipilih melalui **GridSearchCV** dengan konfigurasi:

| Hyperparameter | Nilai yang Diuji |
|---|---|
| `n_neighbors` | 1, 2, 3, ..., 14 |
| `weights` | `uniform`, `distance` |

GridSearchCV menjalankan **5-fold Cross Validation** untuk setiap kombinasi, menghasilkan total 14 × 2 × 5 = **140 iterasi pelatihan**. Kombinasi dengan skor akurasi CV rata-rata tertinggi dipilih sebagai model terbaik.

---

### 2.4 Eksperimen Kombinasi Fitur

Untuk mengidentifikasi subset fitur optimal, dilakukan eksperimen sistematis terhadap **empat kombinasi fitur**:

| Eksperimen | Fitur yang Digunakan | Jumlah Fitur |
|---|---|---|
| Baseline | transaction_amount, quantity, time_encoded, item_encoded | 4 |
| +item_price | Baseline + item_price | 5 |
| +item_type | Baseline + item_type_encoded | 5 |
| All Features | Semua fitur di atas | 6 |

Setiap eksperimen menggunakan GridSearchCV dan StandardScaler yang diinisialisasi ulang agar perbandingan antar eksperimen bersifat adil (*fair comparison*).

---

### 2.5 Evaluasi Model

Performa model dievaluasi menggunakan empat metrik:

- **Akurasi**: proporsi prediksi benar dari total seluruh prediksi.
- **Precision**: dari semua yang diprediksi sebagai kelas X, berapa persen yang benar-benar kelas X.
- **Recall**: dari semua yang sebenarnya kelas X, berapa persen yang berhasil dideteksi.
- **F1-Score**: rata-rata harmonik Precision dan Recall.

Visualisasi tambahan yang digunakan:
- **Confusion Matrix**: menampilkan distribusi True Positive, True Negative, False Positive, dan False Negative.
- **Permutation Importance**: mengukur kontribusi tiap fitur terhadap akurasi model.
- **Learning Curve**: mendiagnosis potensi *overfitting* atau *underfitting*.
