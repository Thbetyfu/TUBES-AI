# Bagian 5: Simpulan

---

## 4. Simpulan

Penelitian ini berhasil membangun model klasifikasi metode pembayaran transaksi *fast food* menggunakan algoritma K-Nearest Neighbour (K-NN) pada dataset Balaji Fast Food Sales. Beberapa simpulan yang dapat ditarik adalah sebagai berikut:

1. **Model K-NN berhasil dibangun** dengan hyperparameter terbaik K=2 dan strategi pembobotan *distance*, yang diperoleh melalui proses *GridSearchCV* dengan 5-fold cross validation.

2. **Akurasi terbaik yang diperoleh adalah 46,93%**, dicapai dengan kombinasi fitur *transaction amount*, *quantity*, *time of sale*, *item name*, dan *item price*. Penambahan fitur `item_price` memberikan peningkatan akurasi sebesar 2,24% dibandingkan model baseline (44,69%).

3. **Fitur `item_type` tidak memberikan kontribusi** terhadap peningkatan akurasi, karena kategori produk (Fastfood vs Beverages) terbukti tidak berkorelasi dengan keputusan metode pembayaran.

4. **Dataset yang tersedia tidak cukup informatif** untuk tugas klasifikasi ini. Analisis korelasi menunjukkan bahwa seluruh fitur transaksional memiliki korelasi yang sangat rendah terhadap variabel target, dan *learning curve* mengindikasikan kondisi *underfitting* pada model.

5. Untuk penelitian selanjutnya, disarankan untuk menambahkan fitur demografis pelanggan (usia, jenis kelamin, wilayah) atau fitur kontekstual (ketersediaan sinyal internet, hari libur/kerja) yang lebih berkorelasi dengan keputusan metode pembayaran. Penggunaan algoritma lain seperti *Random Forest* atau *Naive Bayes* juga dapat dipertimbangkan sebagai pembanding.
