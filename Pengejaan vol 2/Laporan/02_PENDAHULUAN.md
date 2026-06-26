# Bagian 2: Pendahuluan

---

## 1. Pendahuluan

Perkembangan teknologi digital telah mengubah perilaku konsumen secara signifikan, termasuk dalam hal preferensi metode pembayaran. Di sektor kuliner, khususnya usaha *fast food* berskala kecil dan menengah, pemahaman terhadap pola pembayaran pelanggan memiliki nilai strategis yang tinggi. Pengetahuan ini dapat digunakan oleh pemilik usaha untuk merencanakan infrastruktur pembayaran yang lebih tepat sasaran, misalnya menentukan apakah perlu memperluas fasilitas QRIS/pembayaran digital atau mempertahankan dominasi transaksi tunai.

Teknik *machine learning* menawarkan pendekatan berbasis data untuk mengenali pola tersembunyi dari rekaman transaksi historis. Salah satu algoritma yang banyak digunakan dalam permasalahan klasifikasi biner adalah *K-Nearest Neighbour* (K-NN). Algoritma ini bekerja berdasarkan prinsip kedekatan: suatu data baru diklasifikasikan berdasarkan label mayoritas dari K tetangga terdekatnya di ruang fitur [1]. K-NN dikenal sederhana, tidak membutuhkan asumsi distribusi data, dan cukup efektif untuk dataset berukuran kecil hingga menengah [2].

Beberapa penelitian sebelumnya telah menerapkan K-NN dalam konteks klasifikasi perilaku konsumen. Penelitian oleh Rismayanti *et al.* (2021) menerapkan K-NN untuk memprediksi preferensi produk konsumen dengan akurasi rata-rata di atas 70% ketika fitur yang digunakan memiliki korelasi tinggi terhadap target [3]. Di sisi lain, penelitian pada dataset transaksi ritel umumnya menunjukkan tantangan tersendiri karena keputusan pembayaran dipengaruhi oleh faktor ekstrinsik yang tidak selalu tercatat, seperti ketersediaan sinyal internet, kebiasaan pribadi, atau kebijakan promosi [4].

Dataset yang digunakan dalam penelitian ini adalah *Balaji Fast Food Sales Dataset* yang mencatat 1.000 transaksi penjualan harian pada sebuah gerai *fast food* di India, mencakup informasi nama item, tipe item, harga satuan, kuantitas, total transaksi, waktu penjualan, penerima pesanan, dan metode pembayaran.

Tujuan penelitian ini adalah:
1. Membangun model klasifikasi metode pembayaran (*cash* vs *online*) menggunakan algoritma K-NN.
2. Mengidentifikasi kombinasi fitur yang paling optimal melalui eksperimen perbandingan fitur.
3. Mengevaluasi performa model menggunakan metrik akurasi, *precision*, *recall*, dan F1-*score*.

---

> **Catatan untuk referensi:** Daftar pustaka di bagian akhir laporan. Nomor [1]–[4] di atas adalah placeholder—ganti dengan referensi aktual yang kamu gunakan atau referensi dari buku/slide mata kuliah Kecerdasan Buatan.
