# Analisis Gaya Penulisan Paper Referensi (`penulisan.md`)

Dokumen ini merangkum hasil analisis mendalam terhadap gaya penulisan paper referensi utama ([Han et al., 2026 — *npj Digital Medicine*](file:///home/turusore08/Desktop/Semester%205/Biomed/FP/FP-BIOMEDIC---Parkinson-Mobile-FOG/docs/references/main%20reference/Han_2025_npj_Digital_Medicine_smartphone_gait.pdf)) serta referensi biomedis pendukung ([Lim et al., 2025 — *npj Parkinson's Disease*](file:///home/turusore08/Desktop/Semester%205/Biomed/FP/FP-BIOMEDIC---Parkinson-Mobile-FOG/docs/references/english/Lim_2025_npj_Parkinsons_Disease_multimodal_smartphone.pdf) dan [Filtjens et al., 2022 — *JNER*](file:///home/turusore08/Desktop/Semester%205/Biomed/FP/FP-BIOMEDIC---Parkinson-Mobile-FOG/docs/references/english/Filtjens_2021_MS_GCN_FoG.pdf)), sekaligus memetakan mengapa draf `main.tex` sebelumnya masih terasa buruk dan bagaimana memperbaikinya.

---

## 1. Diagnosis Utama: Mengapa Draf `main.tex` Sebelumnya Terasa Buruk?

Jika dibandingkan langsung dengan `Han_2025`, `Lim_2025`, dan `Filtjens_2021`, ada **5 masalah utama** pada draf kita sebelumnya:
1. **Terlalu banyak gaya *README/slide* (bullet list, bold di tengah paragraf, dan font kode `\texttt{}`):**
   Paper referensi tidak pernah membombardir paragraf dengan `\textbf{...}`, `\texttt{...}`, dan daftar poin (`itemize`/`enumerate`) di setiap bagian. Draf kita terlihat seperti laporan teknis GitHub, bukan artikel jurnal ilmiah.
2. **Nama variabel kode mentah masuk ke prosa:**
   Istilah seperti `ens_s2_acausal_upper_bound`, `inside_imu_mask`, `clean_causal`, `raw_mask`, dan `inner_val` membuat pembaca klinis tersandung. Paper referensi selalu menerjemahkan konsep tersebut ke istilah ilmiah berbahasa Inggris yang natural.
3. **Kalimat terlalu terpotong-potong (*staccato*):**
   Pemaksaan kalimat sangat pendek tanpa transisi logis membuat bacaan terasa seperti daftar fakta yang kaku, bukan narasi ilmiah yang mengalir.
4. **Penumpukan angka (*number dumping*) di dalam teks:**
   Terlalu banyak angka dan rincian dalam tanda kurung diletakkan di paragraf padahal angka lengkapnya sudah ada di tabel.
5. **Alur paragraf belum mengikuti struktur deduktif-kohesif:**
   Beberapa bagian langsung melompat ke detail teknis sebelum memberi konteks klinis/tujuan paragraf.

---

## 2. Tipografi: Penggunaan Bold, Italic, Underline, dan Font Kode

Hasil inspeksi langsung terhadap font di PDF `Han_2025_npj_Digital_Medicine_smartphone_gait.pdf` menunjukkan aturan tipografi yang sangat ketat dan bersih:

| Elemen Tipografi | Aturan di Paper Referensi (`Han_2025`, `Lim_2025`, `Filtjens_2021`) | Yang Harus Diterapkan di `main.tex` |
| :--- | :--- | :--- |
| **Bold (`\textbf{}`)** | **Hanya** dipakai untuk judul paper, nama penulis, *heading* bagian/subbagian, label gambar (mis. **Fig. 1a**), dan nilai terbaik pada sel tabel. **Tidak pernah** dipakai untuk menebalkan kata/angka di dalam paragraf isi. | Hapus semua `\textbf{}` dari dalam kalimat paragraf (termasuk `\textbf{0.8608}`, `\textbf{clean68}`, `\textbf{hip-free...}`). Gunakan `\textbf{}` hanya untuk judul, heading, dan angka terbaik di tabel. |
| **Italic (`\textit{}`)** | Dipakai sangat selektif **hanya** untuk: (1) simbol statistik/matematika (*p*, *r*, *ρ*, *N*, *F*, *χ²*); (2) istilah Latin standar (*et al.*, *i.e.*, *e.g.*, *versus*); (3) nama jurnal di referensi. Tidak dipakai untuk penekanan emosional. | Gunakan miring hanya untuk simbol statistik/matematika (via math mode `$p < 0.05$`, `$N = 33$`), istilah Latin, dan nama jurnal. |
| **Underline (`\underline{}`)** | **Nol (0%).** Tidak pernah digunakan di mana pun. | Jangan gunakan underline sama sekali. |
| **Monospace / Code (`\texttt{}`)** | **Nol (0%)** di badan teks biomedis. Nama model (`CatBoost`, `XGBoost`, `MS-GCN`, `DWPose`, `ST-GCN`), dataset, dan metode selalu ditulis dalam **font Roman normal**. | Hapus seluruh `\texttt{}` dari nama model, tracker, dan konsep metode di badan teks (kecuali untuk URL via `\url{...}` atau jika memang merujuk nama file/kode eksplisit di bagian ketersediaan kode). |

---

## 3. Struktur Kalimat (SPOK / Subject–Predicate–Object–Complement) & Irama

Paper referensi menggunakan pola **S–P–O–K** (*Subject–Verb–Object–Complement/Adverbial*) yang jernih, langsung, dan bervariasi secara wajar:

### A. Pola SPOK yang Konsisten
* **Subjek (S):** Selalu konkret dan ilmiah—misalnya *We*, *The model*, *Freezing of gait*, *Our framework*, *The ensemble*, *Post-processing*. Hindari subjek abstrak yang panjang (nominalisasi bertumpuk).
* **Predikat / Kata Kerja (P):** Gunakan kata kerja aktif yang presisi dan netral sesuai bagiannya:
  - *Introduction:* `impairs`, `causes`, `increases`, `remains`, `provides`, `presents`, `addresses`.
  - *Methods:* `used`, `aligned`, `excluded`, `extracted`, `normalized`, `divided`, `trained`, `evaluated`, `selected`.
  - *Results:* `achieved`, `reached`, `outperformed`, `exceeded`, `improved`, `reduced`, `exhibited`, `showed`.
  - *Discussion:* `indicates`, `suggests`, `reflects`, `explains`, `highlights`, `warrants`.
* **Objek (O) & Keterangan (K):** Satu klausa utama menyampaikan **satu temuan atau satu langkah**, diikuti keterangan konteks/metrik secukupnya (tanpa menumpuk 3–4 kurung dalam satu kalimat).

### B. Konsistensi *Tense* (Kala Waktu)
* **Present Tense:** Untuk fakta medis/klinis yang berlaku umum (*"Freezing of gait is a disabling motor symptom of Parkinson's disease."*) serta rujukan tabel/gambar (*"Table 1 summarizes the single-model results."*).
* **Past Tense:** Untuk seluruh prosedur yang telah dilakukan dan hasil eksperimen yang diperoleh (*"We evaluated six pose trackers..."*, *"The causal ensemble achieved a window PR-AUC of 0.8702."*).

### C. Keseimbangan ASD-STE100 dan Alur Narasi (Menghindari Gaya *Staccato*)
* **Target panjang kalimat:** Rata-rata **15–22 kata**, tetap mematuhi kejelasan ASD-STE100 (satu ide pokok per kalimat, *active voice*, tanpa anak kalimat berlapis).
* **Gunakan kata transisi logis (*discourse markers*)** agar kalimat saling terhubung dan tidak terpatah-patah:
  - Kontras: *However*, *In contrast*, *Although*, *Whereas*
  - Sebab-akibat: *Therefore*, *Consequently*, *As a result*
  - Penambahan / elaborasi: *Furthermore*, *In addition*, *Specifically*, *Similarly*
  - Urutan prosedur: *First*, *Next*, *Finally*, *Subsequently*

**Contoh Perbandingan (Buruk vs Sesuai Referensi):**
> **Buruk (terlalu teknis + *staccato* + bold/texttt):**
> `Across all 6 trackers, \texttt{CatBoost} ranks first in window PR-AUC. \texttt{PMPose-S} \texttt{LogReg} attains \textbf{0.9357} ROC-AUC. \texttt{XGBoost} with causal post-processing reaches \textbf{0.6208} episode F1 at \textbf{22.12 FA/h}.`
>
> **Baik (SPOK rapi + ASD-STE100 + alur klinis `Han_2025`):**
> `Across all six pose trackers, CatBoost achieved the highest window PR-AUC, followed by LightGBM and logistic regression. Specifically, logistic regression on PMPose-S achieved the highest single-model ROC-AUC of 0.9357. When paired with causal hysteresis post-processing, XGBoost on RTMPose-M achieved the highest single-model episode F1 of 0.6208 while reducing false alarms from 71.3 to 22.1 per hour.`

---

## 4. Struktur Paragraf dan Struktur Makro Paper

### A. Prosa Mengalir, Bukan Daftar Poin (*Bullet List*)
Di `Han_2025`, `Lim_2025`, dan `Filtjens_2021`, seluruh bagian utama ditulis dalam **paragraf prosa yang utuh**.
* **Hapus** `itemize` dan `enumerate` di *Introduction*, *Model Families*, *Results*, dan *Error Analysis* (kecuali bila benar-benar diperlukan untuk langkah algoritma berurutan yang ringkas, atau ubah sepenuhnya ke prosa terstruktur dengan penanda *First, ... Second, ... Finally, ...*).
* **Setiap paragraf** harus terdiri dari 3–6 kalimat dengan pola:
  1. **Kalimat Topik:** Menyatakan gagasan utama paragraf secara lugas.
  2. **Bukti & Elaborasi:** Menyajikan metode, hasil utama, dan rujukan `Fig.` / `Table`.
  3. **Makna / Transisi:** Menjelaskan arti klinis/ilmiah temuan tersebut dan menyambungkannya ke paragraf berikutnya.

### B. Alur per Bagian (Tetap dalam Template `neurips_2026.sty`)
1. **Abstract (1 paragraf utuh, ±200–250 kata):**
   - Kalimat 1–2: Masalah klinis PD/FoG dan keterbatasan sensor wearable/video klinis.
   - Kalimat 3–4: Kerangka eksperimental yang diusulkan (isolasi pasien dua tahap + normalisasi tanpa pinggul + protokol 33-fold LOSO).
   - Kalimat 5–7: Hanya 3–4 angka hasil paling penting (single-model terbaik, episode F1 + reduksi false alarm, ensemble kausal/akausal, dan keunggulan atas baseline IMU-distilled).
   - Kalimat 8: Implikasi klinis dan tautan repositori kode eksperimen serta aplikasi pendamping.
2. **Introduction (3–4 paragraf prosa, tanpa bullet list):**
   - Paragraf 1: Konteks klinis Parkinson & FoG (jatuh, kehilangan kemandirian, muncul saat berputar, sulit terpantau di klinik singkat).
   - Paragraf 2: Keterbatasan IMU vs potensi video smartphone, diikuti uraian mengalir mengenai empat tantangan klinis video monokular (*lower-limb framing*, keberadaan pengawas 97,2%, oklusi putaran 360°, heterogenitas pasien 0–98,7%).
   - Paragraf 3: Rumusan tujuan eksperimental (*apakah video monokular murni tanpa wearable dapat mendeteksi FoG secara akurat tanpa kebocoran data?*) dan ringkasan kontribusi utama (3 pilar eksperimental) dalam prosa yang tenang.
3. **Related Work (3 paragraf terfokus dengan subheading halus atau pembuka paragraf yang jelas):**
   - Paragraf 1: Deteksi FoG berbasis IMU dan fitur spektral (*Freeze Index*).
   - Paragraf 2: Analisis gait & FoG berbasis video (Li et al., Filtjens et al., Han et al., ACESO) serta celah penelitian yang kita jawab.
   - Paragraf 3: Perkembangan pose estimator (`RTMPose`, `DWPose`, `PMPose`, `YOLO-Pose`) dan model sekuensial waktu-linear (`MultiROCKET`, `Mamba`).
4. **Dataset, Patient Isolation, and Preprocessing (Methods Bagian 1):**
   - Menggunakan `\subsection{...}` yang rapi (bukan `\textbf{Lead-in.}` yang padat), menjelaskan kohort klinis, sinkronisasi video–IMU, mekanisme `PatientLock-2Pass`, kurasi 68 trial + hasil ablasi pilot 16-run secara ringkas, serta normalisasi berbasis kotak pembatas dan pembersihan kausal.
5. **Model Families and Evaluation Protocol (Methods Bagian 2):**
   - Menjelaskan empat keluarga model, protokol validasi silang 33-fold LOSO tanpa kebocoran data, tiga tingkat metrik klinis (window, per-patient, episode), dan pasca-pemrosesan histeresis kausal dalam paragraf yang jernih.
6. **Results and Comparative Analysis:**
   - Dibagi menjadi subbagian yang logis (`Pose Tracker and Single-Model Performance`, `Full-Trial Sequence Models and the 3D-to-2D Domain Gap`, `Multi-Family Ensembles and Literature Comparison`).
   - Narasi menafsirkan pola dari tabel/gambar, bukan menyalin semua angka dari tabel ke teks.
7. **Discussion, Error Analysis, and Limitations (atau `Per-Patient Error Analysis, Limitations, and Conclusion`):**
   - Menjelaskan kalibrasi global dan konsistensi per pasien, membedah dua mekanisme kesalahan klinis/statistik secara mendalam, menyatakan keterbatasan studi dengan jujur, dan menutup dengan kesimpulan yang terukur.
8. **Data, Code, and Application Availability:**
   - Bagian singkat dan formal di akhir paper (persis gaya *npj Digital Medicine*).

---

## 5. Pemilihan Diksi & Penulisan Istilah Ilmiah

1. **Ganti Nama Variabel Kode dengan Istilah Ilmiah:**
   - `s1_dwpose_m_lb8_clean_catboost` → *CatBoost trained on outlier-filtered 8-joint DWPose-m trajectories*
   - `ens_s2_causal_cross_top` → *the causal cross-tracker ensemble*
   - `ens_s2_acausal_upper_bound` → *the offline acausal ensemble*
   - `inside_imu_mask` → *the valid IMU-synchronized interval*
   - `inner_val` / `inner_train` → *the inner validation split* / *the inner training split*
   - `raw_mask` / `clean_causal` → *unfiltered masked trajectories* / *causally filtered trajectories*
   - `clean68` → *the curated 68-trial cohort* (cukup didefinisikan sekali jika singkatan digunakan di tabel/gambar)
2. **Diksi Klinis yang Objektif (Nol Hiperbola):**
   - Hindari: *crucially*, *dramatically*, *heavily*, *dominates*, *proves*, *remarkably*, *strictly superior*.
   - Gunakan: *demonstrated*, *achieved*, *exceeded*, *reduced*, *indicated*, *suggested*, *was comparable to*, *remained consistent*.
3. **Konvensi Angka, Simbol, dan Satuan:**
   - Eja angka satu sampai sembilan dalam konteks naratif (*three trials*, *four model families*, *six pose trackers*, *two error mechanisms*).
   - Gunakan angka numeral untuk $\ge 10$, persentase, metrik, atau nilai bersatuan (*33 subjects*, *68 trials*, *2 s*, *30 Hz*, *97.2%*, *0.8608*).
   - Tulis rentang dengan *en-dash* (`--` di LaTeX): `3--8 Hz`, `0.5--3 Hz`, `6--7`.
   - Rujuk gambar dan tabel secara konsisten: `Fig.~\ref{...}` atau `Figure~\ref{...}`, `Table~\ref{...}` (seragam di seluruh dokumen).

---

## 6. Temuan Tambahan dari Analisis Mendalam (Fase 2)

Penelusuran lanjutan terhadap bagian *Discussion*, caption gambar/tabel, serta konvensi penulisan di `Han_2025`, `Lim_2025`, dan `Filtjens_2021` mengungkap **7 detail penting tambahan** yang sebelumnya belum tercakup:

### A. Konvensi Judul & Subheading (*Sentence Case* & Berorientasi Temuan)
* Paper referensi (`Han_2025`, `Lim_2025`) menulis subheading dengan ***sentence case*** (hanya kata pertama dan nama diri yang berhuruf kapital), misalnya `Model performance in predicting gait impairment severity` dan `Model alignment with scores rated by clinical experts`.
* Subheading bersifat **deskriptif terhadap temuan/tujuan klinis**, bukan label teknis seperti *leaderboard* atau jargon kode.

### B. Caption Gambar & Tabel yang Mandiri (*Self-Contained*)
* Di `Han_2025`, setiap caption dibuka dengan satu kalimat/frasa judul ringkas, lalu diikuti penjelasan eksplisit tiap panel (`a`, `b`, `c`), ukuran sampel (*N*), serta definisi seluruh singkatan yang muncul di gambar/tabel.
* **Perbaikan untuk `main.tex`:**
  - Semua singkatan di tabel (`Win PR`, `Win ROC`, `Win F1`, `Bal Acc`, `Pat PR`, `Ep F1`, `PP`, `FA/h`, `Cau.`, `Aca.`) **wajib didefinisikan** pada caption atau catatan kaki tabel.
  - Nama baris di tabel (mis. `ens_s2_acausal_upper_bound`) sebaiknya diubah menjadi nama deskriptif yang rapi (mis. *Acausal multi-family ensemble*), bukan nama identifier skrip Python.

### C. Disiplin Pengenalan Singkatan (*Acronym Rules*)
* Setiap singkatan didefinisikan **sekali di Abstract** dan **sekali lagi saat kemunculan pertama di Main Text** (mis. `Parkinson's disease (PD)`, `freezing of gait (FoG)`, `leave-one-subject-out (LOSO)`).
* **Konsistensi kapitalisasi:** Gunakan `FoG` secara seragam di seluruh teks (jangan mencampur `FoG` dan `FOG` kecuali dalam nama resmi sistem `Mobile-FOG` atau kutipan persis).
* **Hindari singkatan sekali pakai:** Jangan membuat singkatan baru jika istilah tersebut hanya muncul satu kali di seluruh paper.

### D. Cara Merujuk Gambar, Tabel, dan Sitasi
* **Gambar & Tabel sebagai rujukan parentetik:** Di `Han_2025`, rujukan tabel/gambar umumnya diletakkan dalam tanda kurung di akhir klausa—mis. `...achieved a window PR-AUC of 0.8608 (Table 1).`—bukan selalu menjadikan `Table 1 shows...` sebagai subjek kalimat. Pola ini menjaga fokus kalimat tetap pada **temuan ilmiahnya**.
* **Sitasi integral vs non-integral:** Gunakan sitasi non-integral (`\citep{...}`) untuk latar belakang/fakta umum, dan sitasi integral (`\citet{...}`) saat membandingkan langsung hasil atau metode dari studi tertentu (mis. *Filtjens et al.* atau *Li et al.*).

### E. Integrasi Persamaan Matematika ke Dalam Kalimat
* Persamaan matematika merupakan bagian utuh dari kalimat: akhiri persamaan dengan koma (`,`) jika dilanjutkan klausa `where ...`, atau titik (`.`) jika kalimat berakhir.
* Klausa `where ...` setelah persamaan **tidak** dimulai sebagai paragraf baru (tanpa baris kosong / indentasi baru).
* Gunakan huruf miring untuk variabel tunggal (`x`, `y`, `t`) dan huruf tegak (`\mathrm{...}`) untuk subskrip kata (`\mathrm{anchor}`, `\mathrm{med}`, `\mathrm{on}`, `\mathrm{off}`).

### F. Arsitektur Bagian *Discussion* (4 Langkah Terstruktur)
Mengikuti pola *Discussion* di `Han_2025`, bagian akhir tidak boleh hanya berupa daftar kesalahan singkat, melainkan mengikuti alur 4 paragraf yang runtut:
1. **Sintesis temuan utama:** Merangkum jawaban atas pertanyaan penelitian secara klinis tanpa menyalin ulang tabel.
2. **Penjelasan mekanistik & posisi terhadap literatur:** Menjelaskan *mengapa* isolasi pasien, landmark `LB8`, dan ensembling tabular–sekuensial berhasil, serta mengapa domain 2D membalik peringkat `MS-GCN` pada 3D MoCap.
3. **Interpretasi klinis analisis kesalahan per pasien:** Mengaitkan *false positive* (konfunder *voluntary stop/bradykinesia* vs *akinetic FoG*) dan *false negative* (variansi threshold validasi dalam) ke implikasi klinis nyata.
4. **Keterbatasan, reprodusibilitas, & arah riset lanjutan:** Menyatakan batasan kohort/metode secara transparan diikuti kesimpulan terukur.

### G. Konsistensi Presisi Desimal & Pelaporan Sebaran
* Samakan jumlah angka di belakang koma per jenis metrik di seluruh teks dan tabel: misalnya 4 desimal untuk PR-AUC/ROC-AUC/F1 (`0.8608`), 1 desimal untuk persentase (`87.8%`, `94.1%`) dan laju *false alarm* (`22.1 FA/h`).
* Ketika distribusi per pasien miring (*skewed*), laporkan **mean sekaligus median** atau **95% confidence interval** agar pembaca melihat gambaran sebaran yang jujur.

---

## 7. Temuan Lanjutan dari Analisis Mendalam (Fase 3)

Pemeriksaan tambahan terhadap bagian *Statistical analysis*, *Data/Code availability*, alur kohort klinis, serta *micro-typography* di `Han_2025` dan `Li_2022` melengkapi 4 kaidah terakhir:

### A. Pola Elegan Menyebutkan Aplikasi Pendamping (Mengikuti `Han_2025`)
* Di `Han_2025`, aplikasi/sistem online (`FAGI-PD`) tidak dibahas sebagai fokus penelitian. Aplikasi hanya disebut singkat dalam **1 kalimat di akhir Discussion** dan **1 kalimat resmi di Code availability**.
* Pola ini sangat cocok untuk paper kita: fokus penuh tetap pada studi eksperimental, sementara repositori aplikasi (`Front-End-FP-Biomedic-ParkinStep`) ditempatkan secara profesional di bagian *Code and Application Availability* (dan dapat disinggung satu kalimat ringkas di akhir *Abstract* / *Discussion*).

### B. Alur Inklusi–Eksklusi Kohort Klinis & Transparansi Statistik
* Paper biomedis selalu memaparkan alur kurasi data secara transparan dan kronologis (*initial recordings → excluded due to missing labels → excluded due to severe line-of-sight overlap → final analyzed cohort*), lengkap dengan alasan klinis/teknis setiap eksklusi.
* Metode evaluasi statistik dijelaskan secara eksplisit: pembagian ketat di level subjek (*subject-level splitting*), alasan penggunaan metrik tahan ketidakseimbangan kelas (`PR-AUC`, `Balanced Accuracy`), serta prosedur *1,000-resample bootstrap* untuk *95% confidence interval*.

### C. *Micro-Typography* & Tanda Baca Akademik
* **Hindari *em-dash* (`---`) di prosa biomedis:** `Han_2025` hampir tidak pernah memakai `---` di dalam kalimat. Gunakan koma atau pecah menjadi kalimat baru agar ritme bacaan lebih formal dan tenang.
* **Gunakan *hyphen* (`-`) secara tepat pada kata majemuk sebelum kata benda:** `vision-only framework`, `two-pass filter`, `hip-free normalization`, `subject-disjoint validation`, `two-second window`, `360-degree turning`.
* **Gunakan *en-dash* (`--`) untuk rentang dan pasangan konsep:** `3--8 Hz`, `0.5--3 Hz`, `video--IMU synchronization`.
* **Hindari tanda kurung panjang atau bertumpuk:** Jangan memasukkan rincian 20+ kata ke dalam satu tanda kurung di tengah kalimat.
* **Konsisten dengan *American English* (US) dan *Oxford comma*:** Gunakan ejaan US (`normalized`, `modeling`, `labeled`, `center`, `generalize`) dan koma sebelum `and` pada deret tiga item atau lebih.

### D. Rincian Spesifik pada `Data availability` dan `Code availability`
* `Data availability` menyatakan lisensi dataset publik (CC0), menegaskan bahwa tidak ada pengambilan data subjek manusia baru, dan menyebutkan ketersediaan prediksi *out-of-fold*.
* `Code availability` merinci fungsi kode yang tersedia (*pose extraction, patient isolation, causal preprocessing, model training, nested cross-validation, and post-processing*) beserta tautan GitHub kode eksperimen dan GitHub aplikasi pendamping secara terpisah dan jelas.

---

## 8. Checklist Standar Kualitas Sebelum Revisi `main.tex` Berikutnya

- [x] Tidak ada `\textbf{}` di dalam paragraf isi (hanya judul, heading, dan angka terbaik tabel).
- [x] Tidak ada `\texttt{}` untuk nama model, tracker, atau metode di dalam prosa.
- [x] Tidak ada `\underline{}` di mana pun.
- [x] Tidak ada nama identifier kode mentah (`_`) di dalam kalimat prosa maupun label baris tabel.
- [x] Tidak ada *em-dash* (`---`) yang mengganggu ritme prosa formal.
- [x] Paragraf ditulis sebagai prosa mengalir (tanpa daftar bullet/nomor yang memecah narasi).
- [x] Setiap paragraf memiliki kalimat topik, bukti/analisis, dan transisi logis.
- [x] Panjang kalimat terkendali (ASD-STE100: jelas, aktif, ~15–22 kata rata-rata; hasil aktual: 21,6 kata/kalimat) namun tetap mengalir halus dengan *discourse markers*.
- [x] Kala waktu konsisten (*present tense* untuk fakta umum & rujukan tabel/gambar; *past tense* untuk metode & hasil eksperimen), ejaan US English, dan *Oxford comma* konsisten.
- [x] Semua singkatan didefinisikan di Abstract dan kemunculan pertama Main Text, serta seluruh singkatan tabel dijelaskan di caption/catatan kaki.
- [x] Rujukan gambar/tabel lebih banyak menggunakan gaya parentetik `(Table 1)` / `(Fig. 1a)` agar fokus kalimat tetap pada temuan.
- [x] Persamaan matematika terintegrasi gramatikal dengan tanda baca yang benar.
- [x] Bagian *Discussion* mengikuti alur 4 langkah, dan aplikasi pendamping disebut ringkas mengikuti pola `Han_2025`.
- [x] Seluruh angka 100% akurat dan presisi desimalnya konsisten sesuai `BENCHMARK_66RUNS_AND_LITERATURE_COMPARISON.md`, serta kompilasi `pdflatex` bebas error/warning.
