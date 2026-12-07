PLER WA REACTION - REFERENCE BUILD

Build ini memakai sistem dari file reaction-filter yang kamu kirim.
Gesture dikenali oleh MediaPipe Gesture Recognizer, bukan deteksi jari manual.
Reaksi bisa dipicu dari satu atau dua tangan. Tombol 1-9 juga bisa memicu reaksi manual.

CARA JALANKAN
1. Extract folder ini.
2. Jalankan install_and_run.bat.
3. Tunggu instalasi selesai. Saat pertama kali jalan, program mengunduh model gesture dari internet.
4. Izinkan akses kamera jika Windows meminta.
5. Klik jendela preview, lalu tes gesture. Tekan Q untuk keluar.

GESTURE
Thumb Up, Thumb Down, Victory/Peace, I Love You, Open Palm, Closed Fist,
Pointing Up, dua jempol, dan dua gesture Victory.

CATATAN
- Build ini memakai Python 3.11 dalam virtual environment sendiri.
- Python 3.15 untuk Pler AI tidak disentuh.
- Default-nya mencoba membuka virtual camera lewat pyvirtualcam. Jika tidak tersedia,
  program tetap jalan dalam mode preview. Untuk preview saja, jalankan run_preview.bat.
- Untuk WhatsApp, pilih kamera virtual yang tersedia jika berhasil aktif.
  Kalau belum muncul, kirim screenshot pesan CMD agar kita cocokkan backend kameranya.
- Koneksi internet dibutuhkan saat instal library dan unduh model pertama kali.
