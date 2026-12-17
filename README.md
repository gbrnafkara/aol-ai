# Deteksi Karat Daun Kopi Robusta (RoCoLe) - Jalankan Lokal

Struktur:
```
coffee-rust/
├── training/train_rocole.py   # dijalankan di Google Colab
├── backend/                   # FastAPI (lokal)
└── app/                       # React Native (Expo)
```

## 1. Training (Google Colab)
1. Unduh RoCoLe dari https://doi.org/10.17632/c5yvn32dzg.2 dan unggah zip ke Google Drive.
2. Buka Colab (Runtime > GPU), salin isi `training/train_rocole.py` per sel (pemisah `# %%`).
3. Jalankan sel 1 dan 3, lihat nama kolom CSV, lalu isi KONFIGURASI di sel 2
   (IMG_COL, LABEL_COL, PLANT_COL, CSV_PATH, IMG_DIR).
4. Jalankan sisa sel. Hasil unduhan: rust_model.keras, class_names.json,
   model_meta.json, rust_model.tflite, confusion_matrix.png, training_curves.png.

## 2. Backend
```bash
cd backend
# salin rust_model.keras, class_names.json, model_meta.json ke folder ini
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```
Tes: `curl -X POST -F "file=@daun.jpg" http://localhost:8000/predict`
atau buka http://localhost:8000/docs

## 3. Aplikasi
```bash
cd app
npm install
npx expo install --fix            # menyelaraskan versi paket dengan Expo Go
npx expo start
```
Scan QR dengan Expo Go. Ganti alamat server di `src/config.js`
(atau lewat "Pengaturan server" di dalam aplikasi) ke IP laptop, misalnya
http://192.168.1.10:8000. HP dan laptop harus satu WiFi, dan firewall laptop
harus mengizinkan port 8000. Tes dulu http://IP-LAPTOP:8000/health di browser HP.
