// Ganti dengan IP laptop di jaringan WiFi yang sama (cek: ipconfig / ifconfig).
// Alamat ini juga bisa diubah langsung di dalam aplikasi.
export const DEFAULT_API_URL = "https://gbrnafkara.tailbd66ab.ts.net:8433";

// Tampilan hasil per nama kelas dari class_names.json (huruf kecil).
// Kelas yang tidak ada di sini memakai tampilan "perlu perhatian".
export const LABEL_INFO = {
  "coffee___healthy": {
    title: "Daun sehat",
    note: "Tidak ditemukan tanda penyakit pada foto ini.",
    color: "#2E7D4F",
    bg: "#E6F2EA",
  },

  "coffee___red_spider_mite": {
    title: "Terindikasi serangan tungau merah",
    note: "Terdeteksi indikasi serangan red spider mite pada daun.",
    color: "#B5471F",
    bg: "#F8E9E1",
  },

  "coffee___rust": {
    title: "Terindikasi karat daun",
    note: "Terdeteksi gejala penyakit karat daun kopi. Periksa daun secara langsung.",
    color: "#B5471F",
    bg: "#F8E9E1",
  },

  "not_coffee_leaf": {
    title: "Bukan daun kopi",
    note: "Gambar tidak terdeteksi sebagai daun kopi Robusta. Mohon foto ulang daun kopi dengan jelas.",
    color: "#8A5A00",
    bg: "#FFF4D6",
  },
};