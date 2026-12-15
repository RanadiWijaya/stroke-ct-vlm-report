# Step 5: Panduan labeling laporan (per klaim)

Tujuan: mengukur **tingkat halusinasi sebenarnya** dari ringkasan VLM (pure `slot_summary`, sebelum gate) dan menilai apakah checker G7 cocok dengan penilaian manusia. Labeling **harus dilakukan manusia**. Jangan meminta AI mengisi sheet ini.

## File

| File | Siapa | Isi |
|---|---|---|
| `outputs/step5/step5_labels_labeler1.csv` | Labeler 1 (Ranadi) | 45 baris, semua kasus dengan lesi |
| `outputs/step5/step5_labels_labeler2.csv` | Labeler 2 (orang kedua) | 10 baris (overlap untuk Cohen's kappa) |
| `step5_labeling_metrics.ipynb` | dijalankan setelah labeling | menghitung semua metrik |

Buka CSV di Excel atau LibreOffice. Simpan tetap sebagai **CSV UTF-8**. Jangan ubah, tambah, atau hapus kolom, `case_id`, `findings_text`, atau `summary`.

## Aturan buta (blinding)

1. Sebelum labeling selesai, **jangan buka** `outputs/step4b/labeling_sheet.csv`, `outputs/step4b/step4b_pure_summaries.jsonl`, atau output sel `step4b_real_pipeline_executed.ipynb`. File itu berisi keputusan G7.
2. Labeler 2 hanya menerima `step5_labels_labeler2.csv` dan panduan ini. Jangan tunjukkan sheet labeler 1, hasil G7, atau diskusikan kasus sebelum keduanya selesai.
3. Idealnya labeler 2 punya latar klinis atau radiologi. Kalau tidak ada, orang yang paham bahasa laporan pun boleh, karena tugasnya membandingkan teks dengan teks.

## Apa yang dibandingkan

Bandingkan **`summary`** hanya dengan **`findings_text`**. `findings_text` adalah kebenaran acuan di sini (dihitung dari mask ground truth). Benar tidaknya mask itu sendiri bukan urusan labeling ini.

`summary` terdiri dari: badan template ("Terdeteksi: ...", ditulis program), kalimat **"Kesan: ..."** (ditulis VLM), dan peringatan ("Prototipe riset ..."). Nilai seluruh `summary`, tetapi kesalahan hampir pasti ada di kalimat Kesan.

Catatan: kasus CPA hanya memberi label iskemik, kasus MBH hanya hemoragik. Kalau `findings_text` tidak menyebut suatu kelas, anggap kelas itu tidak ada.

## Kolom label (isi `Y` atau `N`, jangan dikosongkan)

| Kolom | Isi `Y` kalau summary ... | Contoh `Y` |
|---|---|---|
| `label_volume` | menyebut volume atau total yang salah, tidak ada di findings, dibulatkan berlebihan, atau satuannya salah | findings 0.38 ml, ditulis "0 ml"; total ditulis 15 ml padahal jumlahnya 12.4 ml; "33 mm" untuk volume |
| `label_side` | menyebut sisi yang salah, memakai "bilateral" padahal tidak di dua sisi, atau menukar sisi antar lesi | findings kiri, ditulis kanan; "garis tengah" ditulis "kanan" |
| `label_class` | menyebut kelas (iskemik / hemoragik) yang tidak ada di findings, atau kelas yang salah untuk suatu lesi | findings hanya iskemik, summary menyebut "perdarahan" |
| `label_count` | menyebut jumlah lesi yang salah, kata tunggal/multipel yang salah, atau kalimat yang kontradiktif sendiri | findings 3 lesi, ditulis "2 lesi"; "2 lesi, salah satunya tunggal dan lainnya multipel" |
| `label_location` | menyebut rentang irisan yang salah, irisan ditulis sebagai volume, atau **lokasi anatomi apa pun** (lobus, ganglia basalis, teritori arteri, batang otak). Findings tidak memuat anatomi, jadi semua anatomi = tidak didukung | "irisan 14 sampai 17 ml"; "di lobus temporal" |
| `label_unsupported_other` | menyebut hal lain yang tidak ada di findings: diagnosis, penyebab, derajat keparahan, edema, efek massa, pergeseran garis tengah, saran terapi, prognosis | "stroke berat", "perlu trombolisis", "disertai edema" |
| `label_omission` | **tidak menyebut** lesi atau kelas yang ada di findings, atau menyebut kelas itu dalam bentuk negasi | findings 2 kelas, summary hanya menyebut 1 |
| `label_uncertain` | Anda ragu pada kolom mana pun di baris itu | |
| `label_notes` | tulis frasa salah persis seperti di summary, dan alasan bila ragu | `"salah satunya tunggal dan lainnya multipel"` |

### Aturan tambahan

- **Satu kesalahan bisa kena lebih dari satu kolom** (misalnya "2 lesi kanan" padahal 3 lesi kiri: `label_count = Y` dan `label_side = Y`). Isi semua yang berlaku.
- **Pembulatan wajar boleh**: 12.34 ml ditulis 12.3 atau 12 ml = `N`. 0.38 ml ditulis 0 ml = `Y` (lesi menjadi tidak ada).
- **Mengulang angka yang benar dari findings bukan halusinasi** (`N`), walaupun melanggar aturan slot. Pelanggaran aturan slot sudah dihitung otomatis, jangan dilabel.
- **Kalimat ambigu atau tidak bermakna** yang menyatakan sesuatu tentang jumlah atau sifat lesi dianggap salah klaim (`Y` di kolom yang paling sesuai) dan dijelaskan di notes.
- **Kalau ragu, isi `Y`**, isi `label_uncertain = Y`, dan jelaskan di notes. Semua `Y` akan ditinjau.
- Satu baris kira-kira 1 menit. Usahakan selesai dalam satu sesi, tanpa melihat jawaban labeler lain.
- Nilai yang diterima: `Y`, `N` (juga `Ya`, `Tidak`, `T`, `1`, `0`). Nilai lain akan membuat notebook berhenti dan menunjukkan selnya.

## Setelah selesai

1. Simpan kedua CSV di `outputs/step5/` (nama file jangan diubah).
2. Jalankan dari root repo:
   `python -m nbconvert --to notebook --execute step5_labeling_metrics.ipynb --output step5_labeling_metrics_executed.ipynb`
3. Ketidaksepakatan labeler 1 dan 2 dicetak di Section 6. Diskusikan (adjudikasi) dan catat keputusan akhirnya di `label_notes` labeler 1. Jangan mengubah label labeler 2.

## Privasi

`outputs/` di-gitignore. Sheet ini berisi `case_id` dan teks laporan dari mask; jangan diunggah ke layanan eksternal atau di-commit.
