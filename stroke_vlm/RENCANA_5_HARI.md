# Rencana 5 Hari: Lapisan VLM di atas Segmentasi Stroke CT (J3 / P4)

Prinsip dari ringkasan riset: VLM **bukan pendeteksi**. Ia menerima temuan terstruktur (mask, volume, sisi, ABC/2) dan menulis ringkasan. Ukuran keberhasilan: laju halusinasi (gate G7), bukan akurasi diagnosis.

## Yang sudah ada di folder ini (diuji, 3 tes lolos)
- `findings.py`: mask -> temuan terstruktur (volume ml, sisi, rentang slice, ABC/2).
- `summarize.py`: prompt sistem, baseline template (tanpa VLM), antarmuka `vlm_summary(findings, generate)` untuk backend VLM apa pun.
- `hallucination.py`: pemeriksa otomatis (klaim tak didukung, angka tak didukung, kelas tak terdeteksi, peringatan hilang, kata terlarang) dan `rate()`.

## Jadwal
| Hari | Target | Selesai bila |
|---|---|---|
| 1 | Data dan GPU. Ambil `stroke_ct_work` dari Drive, perbaiki prefix `MBHV` di `ANNOTATED`, cek kasus slice 0,25 mm. Mulai latih nnU-Net (atau U-Net 2D bila waktu GPU sempit) di latar belakang. Verifikasi orientasi kiri/kanan `_side` pada 3 kasus nyata | Training berjalan; sisi kiri/kanan terverifikasi visual |
| 2 | Temuan nyata. Jalankan `extract_findings` pada mask anotasi MBH/CPAISD (tanpa menunggu model). Bangun set uji: sekitar 100 kasus, termasuk 20 tanpa lesi dan kasus multi-lesi | `findings.json` per kasus; set uji terkunci |
| 3 | Backend VLM. Pasang satu VLM terbuka (disarankan Qwen2.5-VL-7B atau MedGemma, 4-bit bila VRAM kecil) lewat `generate()`. Dua kondisi: (a) hanya teks temuan, (b) teks temuan + gambar overlay | Ringkasan terbentuk untuk seluruh set uji, 3 kondisi (template, VLM-teks, VLM-gambar) |
| 4 | Evaluasi halusinasi. Hitung `rate()` per kondisi, rincian per jenis error, uji adversarial (kasus tanpa lesi, lesi sangat kecil, dua sisi). Tambah penilaian 20 ringkasan oleh dokter bila ada | Tabel halusinasi per kondisi dengan interval kepercayaan |
| 5 | Ganti anotasi dengan prediksi model (bila training selesai), buat demo di viewer, tulis draf J3 (metode, tabel, keterbatasan) dan ringkas pembaruan untuk tim kedokteran | Demo berjalan end-to-end; draf 4 sampai 6 halaman |

## Risiko 5 hari
- **GPU**: tanpa GPU laboratorium, training penuh tidak selesai. Jalur aman: lapisan VLM tetap memakai mask anotasi (sesuai catatan P4 di ringkasan), prediksi model menyusul.
- **Klaim**: J3 belum dicek kebaruannya; lakukan pencarian literatur singkat di Hari 2 paralel.
- **Jangan** mengirim CT atau metadata pasien ke API eksternal; pakai VLM lokal.
- Jangan klaim "siap klinis". Semua angka saat ini berasal dari uji kode, bukan performa model.
