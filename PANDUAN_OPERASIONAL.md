# Panduan Operasional Smart ATCS Banyumas

Panduan singkat ini ditujukan bagi petugas operasional Dinas Perhubungan Kabupaten Banyumas untuk menyalakan, memantau, mengelola simpang, dan mematikan sistem **Smart ATCS** melalui 1 aplikasi **Panel Kontrol Desktop** tanpa perlu membuka editor kode atau terminal.

---

## 1. Membuka Panel Kontrol dan Menyalakan Sistem

1. Di layar Desktop Windows, klik ganda ikon **`Smart ATCS`**.
2. Jendela **Panel Kontrol Operasional CCTV** akan terbuka (tanpa jendela hitam terminal):
   - Jika sistem belum menyala, kotak status berwarna **merah** dengan keterangan **`STATUS: OFF`** - **`Project diberhentikan`**.
   - Jika sistem sudah aktif di latar belakang, kotak status otomatis berwarna **hijau** dengan keterangan **`STATUS: RUNNING`** - **`Program dinyalakan`**.
3. Untuk menyalakan sistem, klik tombol hijau **`ON (Nyalakan)`**.
4. Status berubah menjadi kuning (**`STATUS: MENYALAKAN`** - **`Memuat model AI & kamera CCTV...`**). Setelah siap (biasanya 5 sampai 30 detik), status otomatis berubah menjadi hijau (**`Program dinyalakan`**) dan browser default langsung membuka Dashboard WebGIS di **`http://127.0.0.1:8000`**.
5. Kapan saja saat status **RUNNING**, Anda dapat mengklik **`Buka WebGIS Dashboard`** untuk membuka kembali tab Dashboard di browser.

---

## 2. Mematikan Sistem dengan Aman

Selalu matikan sistem melalui tombol **`OFF (Matikan)`** agar seluruh hitungan kendaraan harian (`logs/daily_stats.json`), rekaman video audit, dan aliran kamera CCTV ditutup dengan bersih.

1. Buka jendela **`Smart ATCS`** (jika sebelumnya ditutup, klik ganda ikon **`Smart ATCS`** di Desktop, status otomatis mendeteksi sistem sedang **`RUNNING`**).
2. Klik tombol merah **`OFF (Matikan)`**.
3. Tunggu beberapa detik hingga status berubah menjadi merah (**`STATUS: OFF`** - **`Project diberhentikan`**).
4. **Jika menekan tombol `X` (Tutup Jendela) saat sistem masih RUNNING**, akan muncul pilihan:
   - **Yes:** Mematikan sistem secara aman terlebih dahulu lalu menutup jendela.
   - **No:** Menutup jendela panel kontrol saja, sementara sistem tetap berjalan di latar belakang.
   - **Cancel:** Batal menutup jendela.

---

## 3. Mengakses Dashboard dari PC Server maupun PC Lain di Jaringan Lokal

- **Dari PC Server (komputer tempat Smart ATCS berjalan):**
  - Klik **`Buka WebGIS Dashboard`** pada panel kontrol, atau buka **`http://127.0.0.1:8000`** di browser.
- **Dari PC Petugas Lain di Jaringan Kantor (LAN):**
  1. Pastikan status Smart ATCS di PC Server adalah **`RUNNING`** (hijau) dan kedua PC terhubung ke jaringan kantor (LAN/Wi-Fi) yang sama.
  2. Alamat IP LAN PC Server tampil langsung di kotak status panel kontrol pada baris **`LAN: http://<IP_PC_SERVER>:8000`** (contoh: `http://192.168.1.50:8000`).
  3. Ketik alamat tersebut di browser PC petugas lain.
  4. Jika halaman belum terbuka dari PC lain, pastikan **Windows Defender Firewall** pada PC Server mengizinkan koneksi masuk ke port **8000** (TCP).

> **Catatan Keamanan:** Perintah mematikan server (`shutdown`) hanya diizinkan dari PC Server itu sendiri (`127.0.0.1`), sehingga PC lain di jaringan hanya bisa memantau dan mengoperasikan dashboard.

---

## 4. Menambah, Mengedit, atau Menghapus Simpang melalui WebGIS

Semua pengaturan titik simpang dapat dilakukan langsung dari Dashboard:

1. Pada tampilan peta, klik tombol **`Kelola Simpang`** di bilah atas peta (atau tombol **`+ Tambah`** di panel kanan).
2. **Menambah Simpang Baru:**
   - Isi **Nama Simpang** dan **URL Stream** kamera (RTSP / HLS / perangkat).
   - Klik **`Pilih Titik di Peta`**, klik lokasi simpang pada peta, lalu klik **`Gunakan Titik Ini`**.
   - Jika perlu menyesuaikan deteksi truk atau arah arus, buka bagian **Kalibrasi Perspektif & Arah (Opsional)**. Arahkan kursor atau klik ikon tanda seru (**`!`**) di sebelah tiap kolom untuk membaca penjelasan sederhana fungsi parameternya.
   - Klik **`Tambah Simpang`**.
3. **Mengedit atau Menghapus Simpang:**
   - Pada daftar sebelah kiri modal Kelola Simpang, klik **`Edit`** untuk mengubah nama, URL, koordinat, atau parameter kalibrasi, lalu klik **`Simpan Perubahan`**. (Biarkan kolom URL Stream apa adanya jika tidak ingin mengubah URL/kata sandi kamera lama).
   - Klik **`Hapus`** jika ingin menonaktifkan dan menghapus titik pantau dari daftar.
4. **Mengatur Area Deteksi (Zona) di Kamera:**
   - Klik kartu simpang di panel kanan atau pin di peta untuk membuka tampilan CCTV.
   - Klik **`Gambar Zona`**, klik titik-titik sudut area jalan pada video (minimal 3 titik), lalu klik **`Simpan Zona`**.

---

## 5. Langkah Cepat Jika Status Kamera Tampil `RECONNECTING`

Status **`RECONNECTING`** berarti aliran gambar dari kamera CCTV simpang tersebut sedang terputus atau tersendat. Lakukan langkah berikut secara berurutan:

1. **Tunggu 15 sampai 30 detik:** Sistem memiliki fitur sambung-ulang otomatis (*auto-reconnect*). Jika gangguan jaringan hanya sesaat, status akan kembali menjadi **`LIVE`** dengan sendirinya.
2. **Periksa koneksi kamera:** Pastikan kabel jaringan / router / NVR simpang menyala dan IP kamera dapat dijangkau dari PC Server.
3. **Periksa URL Stream dan kredensial:** Buka **`Kelola Simpang`** -> **`Edit`** pada simpang terkait, pastikan alamat IP/jalur RTSP benar dan username/password pada file `.env` (`CCTV_USER`, `CCTV_PASS`) masih berlaku.
4. **Periksa catatan sistem:** Jika masih bermasalah, buka file `logs/app.log` di folder proyek untuk melihat pesan kendala terbaru.
5. **Restart sistem dengan aman:** Di panel kontrol **`Smart ATCS`**, klik **`OFF (Matikan)`** hingga status merah (**`Project diberhentikan`**), lalu klik **`ON (Nyalakan)`** kembali.

---

## 6. Alat Validasi / Manual Counting

Panel kontrol **`Smart ATCS`** juga menyediakan alat hitung manual (**`Manual Counting`**) untuk membandingkan hitungan petugas dengan deteksi AI secara langsung:

1. Pada seksi **Alat Validasi / Manual Counting**, pilih simpang yang ingin divalidasi dari daftar dropdown (contoh: `node_01 - Simpang Omnia`).
2. Klik tombol kuning **`Manual Counting`** untuk membuka jendela hitung manual (dapat dijalankan baik saat server `RUNNING` maupun `OFF` dalam mode *standalone*).
3. Kontrol di dalam jendela **Manual Counter**:
   - Tambah hitungan: tekan **`q`** (Motor), **`w`** (Mobil), **`l`** (Bis/Truk), atau klik tombol **`+`** / **`-`** pada kartu kelas kendaraan.
   - Kurangi hitungan: tekan **`Shift + q/w/l`**.
   - Mulai / hentikan sesi hitung berdurasi: tekan **`SPACE`**.
   - Simpan laporan akurasi ke folder `logs/benchmarks/`: tekan **`S`**.
   - Reset hitungan: tekan **`R`**, ganti simpang: tekan **`N`**.
   - Tutup jendela: tekan **`ESC`** atau tombol **`X`** (otomatis menyimpan laporan jika sudah ada hitungan).
4. Selama jendela **Manual Counting** terbuka, tombol akan bertuliskan **`Sedang Berjalan`** agar tidak terbuka ganda, dan otomatis kembali aktif setelah jendela ditutup.

---

## 7. Opsional: Menjalankan Otomatis Saat PC Menyala

Jika PC Server kantor diinginkan langsung menjalankan Smart ATCS secara otomatis setiap kali Windows login (berjalan di latar belakang):

1. Buka folder `scripts\launcher\` di dalam direktori proyek (`e:\Semester 5\DISHUB\Hebat\scripts\launcher\`).
2. Klik kanan file **`install_autostart.ps1`** -> pilih **Run with PowerShell** (atau jalankan lewat PowerShell: `powershell -ExecutionPolicy Bypass -File "scripts\launcher\install_autostart.ps1"`).
3. Setelah PC menyala, buka ikon **`Smart ATCS`** di Desktop untuk melihat status yang sudah **`RUNNING`** (hijau) dan membuka Dashboard.
4. Untuk menonaktifkan auto-start di kemudian hari, jalankan:
   `powershell -ExecutionPolicy Bypass -File "scripts\launcher\install_autostart.ps1" -Uninstall`
