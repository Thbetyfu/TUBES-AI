# Bagian 1: Abstrak & Abstract

---

## Abstrak

Metode pembayaran merupakan salah satu aspek penting dalam ekosistem bisnis ritel makanan cepat saji. Penelitian ini bertujuan untuk mengklasifikasikan preferensi metode pembayaran pelanggan—antara tunai (*cash*) dan nontunai (*online*)—menggunakan algoritma *K-Nearest Neighbour* (K-NN) pada dataset transaksi penjualan *fast food* Balaji yang berjumlah 1.000 data. Proses *preprocessing* meliputi penghapusan nilai hilang (*missing values*) pada kolom target sehingga diperoleh 893 data valid, serta pengkodean variabel kategorikal menggunakan *Label Encoder* dan standarisasi fitur menggunakan *Standard Scaler*. Pemilihan hyperparameter dilakukan melalui *GridSearchCV* dengan pengujian nilai K dari 1 hingga 14 dan dua strategi pembobotan (*uniform* dan *distance*). Eksperimen dilakukan terhadap empat kombinasi fitur untuk mengidentifikasi subset fitur terbaik. Hasil terbaik diperoleh menggunakan lima fitur—*transaction amount*, *quantity*, *time of sale*, *item name*, dan *item price*—dengan nilai K=2 dan bobot *distance*, menghasilkan akurasi sebesar 46,93%. Hasil ini mengindikasikan bahwa fitur-fitur transaksi yang tersedia belum cukup untuk memprediksi metode pembayaran secara akurat, sehingga membuka peluang penelitian lanjutan dengan penambahan fitur demografis pelanggan.

**Kata Kunci:** *fast food*, K-Nearest Neighbour, klasifikasi, metode pembayaran, *machine learning*

---

## Abstract

Payment method is one of the important aspects in the retail ecosystem of fast food businesses. This study aims to classify customer payment method preferences—between cash and online—using the *K-Nearest Neighbour* (K-NN) algorithm on the Balaji fast food sales transaction dataset consisting of 1,000 records. The preprocessing stage involved removing missing values from the target column, resulting in 893 valid records, as well as encoding categorical variables using *Label Encoder* and standardizing features using *Standard Scaler*. Hyperparameter selection was performed using *GridSearchCV* by testing K values from 1 to 14 and two weighting strategies (*uniform* and *distance*). Experiments were conducted on four feature combinations to identify the best feature subset. The best result was obtained using five features—transaction amount, quantity, time of sale, item name, and item price—with K=2 and *distance* weighting, achieving an accuracy of 46.93%. This result indicates that the available transactional features are insufficient to accurately predict payment methods, opening opportunities for further research incorporating customer demographic features.

**Keywords:** classification, fast food, K-Nearest Neighbour, machine learning, payment method
