# Import library yang dibutuhkan
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler, LabelEncoder

# ==========================================
# 1. TAHAP PREPROCESSING
# ==========================================

# Memuat dataset dari file CSV Kaggle (Pastikan nama file sesuai dengan yang Anda unduh)
df = pd.read_csv('Balaji Fast Food Sales.csv')

# Membersihkan data: Menghapus baris jika ada nilai kosong (NaN) di kolom penting
df = df.dropna(subset=['transaction_amount', 'quantity', 'time_of_sale', 'transaction_type'])

# Encoding data kategori (Waktu Beli). 
# K-NN butuh angka, jadi teks seperti "Morning", "Night" harus diubah jadi angka.
encoder = LabelEncoder()
df['time_of_sale_encoded'] = encoder.fit_transform(df['time_of_sale'])

# Menentukan Fitur (X) dan Target/Label (y)
X = df[['transaction_amount', 'quantity', 'time_of_sale_encoded']]
y = df['transaction_type'] # Target yang ingin diprediksi: Cash atau Online

# Standarisasi data (Mencegah kolom harga mendominasi kolom jumlah beli)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Membagi data latih (80%) dan data uji (20%)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# ==========================================
# 2. DESAIN ALGORITMA (K-NEAREST NEIGHBOUR)
# ==========================================

# Inisialisasi model K-NN dengan 5 tetangga terdekat
model_knn = KNeighborsClassifier(n_neighbors=5)

# Melatih model dengan data latih
model_knn.fit(X_train, y_train)

# ==========================================
# 3. MODEL EVALUASI
# ==========================================

# Melakukan prediksi menggunakan data uji
y_pred = model_knn.predict(X_test)

# Evaluasi Akurasi
akurasi = accuracy_score(y_test, y_pred)
print(f"Akurasi Model K-NN: {akurasi * 100:.2f}%\n")

# Menampilkan Laporan Klasifikasi Lengkap
print("Laporan Klasifikasi K-NN:")
print(classification_report(y_test, y_pred))