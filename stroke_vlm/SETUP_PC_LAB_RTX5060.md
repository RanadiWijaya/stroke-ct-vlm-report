# Persiapan PC Lab (RTX 5060)

RTX 5060 = arsitektur Blackwell (compute capability sm_120). Pada Blackwell, PyTorch lama (build CUDA 12.1 ke bawah, termasuk `cu121` di notebook Anda) **tidak punya kernel untuk GPU ini**. Wajib PyTorch dengan CUDA 12.8 atau lebih baru.

## 1. Cek sebelum berangkat / saat tiba (5 menit)
```powershell
nvidia-smi
```
- Driver minimal seri 570 (yang mendukung CUDA 12.8). Bila lebih lama, update driver dulu.
- Catat VRAM: 5060 umumnya **8 GB**. Seluruh rencana di bawah disesuaikan ke 8 GB.
- Cek ruang disk: sediakan **minimal 60 GB** kosong (data mentah sekitar 7 GB, hasil konversi + preprocessed + checkpoint + model VLM sekitar 30 sampai 50 GB).
- Cek RAM: 16 GB cukup; 32 GB lebih nyaman.

## 2. Perangkat lunak
- Python 3.10 sampai 3.12 (64-bit). Buat venv/conda baru, jangan pakai env lama lab.
- Git, dan (Windows) tidak perlu Visual Studio untuk jalur ini.
- ITK-SNAP atau 3D Slicer (untuk cek mask).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# PyTorch dengan CUDA 12.8 (wajib untuk Blackwell). Verifikasi perintah terbaru di pytorch.org bila gagal.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
```
Harus tercetak `True`, nama GPU 5060, dan capability `(12, 0)`. Jika `False` atau ada peringatan "sm_120 is not compatible", versi torch salah, jangan lanjut.

Lalu:
```powershell
pip install nnunetv2 nibabel pydicom SimpleITK scipy pandas matplotlib imageio imageio-ffmpeg requests tqdm
pip install transformers accelerate bitsandbytes
```
`pip install nnunetv2` bisa menimpa torch dengan versi CPU/lama. Setelah itu **jalankan ulang cek torch di atas**; bila berubah, pasang ulang torch cu128.

## 3. Data yang dibawa / diunduh
Dari Drive `Stroke_Segmentation/Stroke_segmentation/`:
- `stroke_ct_work/nnUNet_raw/Dataset501_StrokeCT` (imagesTr, labelsTr, dataset.json) dan `case_summary.csv`. Ini cukup untuk mulai, tidak perlu mengunduh ulang 7 GB data mentah.
- Notebook `nnUNetTrainerPartialLabel_StrokeCT_second_run.ipynb`.
- Folder `stroke_vlm/` ini.
- Data mentah (`MBH_*`, `dataset`) hanya bila konversi harus diulang.
- TEKNOFEST (uji eksternal): perlu login ke portal, siapkan akun/unduhan lebih dulu. Tidak untuk training.

## 4. Pengaturan khusus 8 GB VRAM
- Training nnU-Net `3d_fullres` pada 8 GB bisa kehabisan memori dengan patch default. Siapkan cadangan: `2d` configuration (`-c 2d`), atau kecilkan batch/patch di plans. Mulai dengan smoke test dulu.
- Pertahankan `nnUNet_compile=false` (sudah di notebook; Triton tidak ada di Windows).
- Jalankan **training dan VLM bergantian, bukan bersamaan**: 8 GB tidak cukup untuk keduanya. Jadwal: training malam, VLM siang (atau VLM di PC lain/CPU untuk uji awal).
- VLM yang muat di 8 GB: Qwen2.5-VL-3B (bf16, ketat) atau Qwen2.5-VL-7B dengan kuantisasi 4-bit (bitsandbytes). Model 7B bf16 tidak muat.
- Unduh bobot VLM di rumah/jaringan cepat lebih dulu (3B sekitar 7 GB, 7B sekitar 16 GB) dan bawa lewat SSD, supaya hari 1 tidak habis untuk mengunduh.

## 5. Perbaikan kode sebelum training (Hari 1)
1. Notebook sel konversi: sudah ada `ANNOTATED['MBHV'] = [0, 2]`, tetapi di **trainer** (`TRAINER_SRC`) tabel `ANNOTATED` harus memuat `'MBHV'` juga (di versi yang saya baca sudah ada; pastikan file trainer yang terpasang di `nnunetv2/training/nnUNetTrainer/variants/` memang versi itu).
2. Ganti perintah instal torch di notebook dari `cu121` ke `cu128`.
3. Cek satu kasus CPAISD dengan slice 0,25 mm (kemungkinan salah hitung jarak slice).
4. Verifikasi orientasi kiri/kanan untuk `findings.py` pada 3 kasus nyata.

## 6. Tes cepat setelah semua terpasang
```powershell
python -I stroke_vlm\tests\test_pipeline.py
nnUNetv2_train 501 3d_fullres 0 -tr nnUNetTrainerPartialLabel_Smoke
```
Keduanya harus lolos sebelum training penuh dimulai.

## 7. Ringkasan: bawa / pastikan
| Item | Status |
|---|---|
| Driver NVIDIA seri 570+ | cek |
| PyTorch cu128 (bukan cu121) | pasang |
| Disk kosong 60 GB+ | cek |
| Dataset501 + case_summary.csv + notebook | salin dari Drive |
| Bobot VLM (Qwen2.5-VL 3B/7B) | unduh sebelum ke lab |
| Akun/unduhan TEKNOFEST | siapkan |
| Izin dari pengelola lab: instal software, berjalan semalaman, ruang disk | konfirmasi |
