# Panduan Gaya Penulisan dan Tata Letak Paper (`penulisan.md`)

Dokumen ini merupakan panduan resmi penulisan dan pemformatan naskah ilmiah untuk proyek **Safe Offline-to-Online RLHF Bioremediasi POME (*Chlorella vulgaris*)**, disusun langsung berdasarkan inspeksi visual dan struktural terhadap naskah acuan ***Cleaner Engineering and Technology* (Elsevier)** milik Mirda et al. ([Rev2_FINAL_Paper_HCR_CET.pdf](file:///home/turusore08/Desktop/KP/referensi/Rev2_FINAL_Paper_HCR_CET.pdf)).

---

## 1. Struktur Makro Naskah (*Cleaner Engineering and Technology*)

Naskah mengikuti arsitektur empat bab standar *Cleaner Engineering and Technology* (Elsevier), dengan total panjang sekitar 14–17 halaman A4:
1. **Blok Judul dan Penulis (Halaman 1):** Judul tengah tebal (*Title Case*), daftar penulis tengah dengan superskrip afiliasi, afiliasi miring (*italic*) di bawahnya, diikuti satu garis tipis pemisah horizontal sebelum *Abstract*.
2. **Abstract dan Keywords:** Judul `Abstract` rata kiri tebal (tanpa garis kotak di bawahnya), isi satu paragraf utuh (±200–250 kata, menjorok baris pertama), diikuti baris `Keywords:` seluruhnya ditulis miring (*italic*).
3. **1. Introduction:** Konteks POME dan regulasi PerMenLHK No. 5/2014, keterbatasan studi terbuka/HCR satu-langkah, sintesis literatur RL pengolahan limbah beserta `Table 1` perbandingan literatur, daftar bernomor 4 kontribusi spesifik, serta paragraf pemetaan struktur naskah (*"The remainder of this paper is organized as follows..."*).
4. **2. Materials and Methods:** Sub-bab bernomor `2.1.`, `2.2.`, `2.3.`, `2.4.` dengan *Title Case* mencakup sistem fotobioreaktor dan lingkungan mekanistik terkalibrasi, formulasi CMDP dan model preferensi, arsitektur Safe RLHF V6.1, serta dokumentasi *benchmark* seragam (PI, PI-FF, NMPC, HCR, 11 RL) dan protokol uji statistik-ekonomi.
5. **3. Results and Discussion:** Sub-bab bernomor `3.1.` hingga `3.7.` yang memadukan temuan kuantitatif dengan pembahasan mekanistik dan keterbatasan jujur.
6. **4. Conclusions:** Ringkasan hasil kuantitatif berimbang (tanpa hiperbola) dan tiga arah kerja lanjutan yang konkret.
7. **Bagian Penutup Standar Elsevier:** `CRediT authorship contribution statement`, `Declaration of generative AI in scientific writing`, `Declaration of competing interest`, `Data availability`, dan `References`.

---

## 2. Tata Letak Halaman dan Tipografi (Cermin Langsung Paper HCR *CET*)

| Elemen Tata Letak | Standar pada `Rev2_FINAL_Paper_HCR_CET.pdf` | Implementasi Wajib di `paper/main.tex` |
| :--- | :--- | :--- |
| **Font dan ukuran** | Times New Roman 11 pt, spasi baris 1,15, rata kanan-kiri (*justified*). | `\usepackage{mathptmx}`, `11pt`, `\setstretch{1.15}`. |
| **Pemenggalan kata (*hyphenation*)** | **Nol (0%) pemenggalan kata di akhir baris** (tidak ada `In-donesian`, `ef-ficiencies`, `pho-tobioreactors`). | `\usepackage[none]{hyphenat}` ditambah `\sloppy` / `\emergencystretch=3em`. |
| **Header & nomor halaman** | Header kanan atas miring `Cleaner Engineering and Technology` dengan garis tipis di bawahnya; nomor halaman berada di **tengah bawah**. | `\fancyhead[R]{\footnotesize\textit{Cleaner Engineering and Technology}}` dan `\fancyfoot[C]{\footnotesize\thepage}`. |
| **Warna sitasi & rujukan silang** | **Hitam penuh** untuk seluruh sitasi `(Mirda et al., 2026)`, `Table 1`, dan `Fig. 1`. Warna biru hanya untuk tautan URL di `Data availability` atau DOI. | `colorlinks=true, citecolor=black, linkcolor=black, urlcolor=blue`. |
| **Paragraf & indentasi** | Rata kanan-kiri, baris pertama menjorok ke dalam (`\parindent = 2.0em`), tanpa jarak kosong berlebihan antarparagraf (`\parskip = 0.25em`). | Mengikuti ritme manuskrip Elsevier Word/LaTeX yang rapat dan bersih. |
| **Penomoran bab & sub-bab** | Menggunakan titik penutup setelah nomor dan *Title Case*: `1. Introduction`, `2.1. Photobioreactor Setup...`. | `\usepackage{titlesec}` dengan `\titlelabel{\thetitle.\quad}` agar referensi silang tetap bersih tanpa titik ganda. |
| **Bold (`\textbf{}`)** | **Hanya** pada judul naskah, *heading* bab/sub-bab, label `Table X.` / `Fig. X.`, tajuk kolom tabel, dan angka terbaik di sel tabel. **Nol** di dalam kalimat prosa (termasuk di *CRediT statement* mengikuti HCR). | Hapus seluruh `\textbf{}` di dalam paragraf isi. |
| **Italic (`\textit{}`)** | Hanya untuk nama spesies (`\textit{Chlorella vulgaris}`, `\textit{C. vulgaris}`), simbol statistik/variabel matematika, istilah Latin (*et al.*, *versus*), nama jurnal di daftar pustaka, header, afiliasi, dan `Keywords`. | Tidak dipakai untuk penekanan emosional. |
| **Underline (`\underline{}`) & Monospace (`\texttt{}`)** | **Nol (0%)** pada badan teks, tabel, dan nama model. Gunakan simbol catatan kaki (`$^{\dagger}$`) pada tabel bila perlu menandai nilai terbaik sub-keluarga. | Jangan menuliskan nama berkas atau variabel kode mentah (`_`, `.py`, `.pt`, `.csv`) dalam prosa. |

---

## 3. Aturan Keterangan Tabel, Gambar, dan Persamaan

1. **Tabel (`Table 1.`):**
   - Keterangan tabel diletakkan **di atas tabel**, rata kiri (*flush left*), diawali label tebal **`Table 1.`** diikuti titik (tanpa titik dua), misalnya: `Table 1. Positioning of the present study against prior wastewater control literature.`
   - Menggunakan garis horizontal tipis gaya `booktabs` (`\toprule`, `\midrule`, `\bottomrule`) tanpa garis vertikal, seluruh teks hitam, tajuk kolom tebal, serta muat penuh dalam lebar teks (`\resizebox{\textwidth}{!}{...}` bila kolom padat).
   - Semua singkatan di tajuk tabel (`Comp.`, `hVR`, `EpVR`, `n.a.`, `n.s.`) wajib didefinisikan pada keterangan tabel.
2. **Gambar (`Fig. 1.`):**
   - Keterangan gambar diletakkan **di bawah gambar**, diawali label tebal **`Fig. 1.`** (disingkat `Fig.`, tanpa titik dua), diikuti ringkasan menyeluruh setiap panel `(a)`, `(b)`, `(c)` agar mandiri (*self-contained*).
   - Di dalam prosa, rujuk secara konsisten dengan `Fig. 1` dan `Table 1` (sejalan dengan `Rev2_FINAL_Paper_HCR_CET.pdf`), utamakan penempatan parentetik di akhir klausa seperti `...reached 80.33 (Table 2; Fig. 3a).`
   - Seluruh label sumbu, legenda, dan anotasi di dalam gambar wajib berbahasa Inggris, beresolusi minimal 300 DPI / vektor PDF, dan bebas dari label bertumpuk.
3. **Persamaan Matematika:**
   - Persamaan merupakan bagian gramatikal dari kalimat: diakhiri koma (`,`) jika dilanjutkan klausa `where ...` tanpa indentasi baru, atau titik (`.`) bila mengakhiri kalimat.
   - Variabel tunggal ditulis miring, sedangkan subskrip kata ditulis tegak (`\mathrm{...}`, misalnya $z_{\mathrm{net}}$, $\mathrm{COD}_{\mathrm{fast}}$, $r_{\mathrm{rig}}$).

---

## 4. Gaya Bahasa, Struktur Kalimat SPOK, dan Kejujuran Ilmiah

1. **Prosa Mengalir (Bukan Daftar Poin):** Seluruh isi *Introduction* (kecuali daftar bernomor kontribusi seperti pada paper HCR), *Materials and Methods*, *Results and Discussion*, dan *Conclusions* ditulis dalam paragraf prosa utuh dengan struktur deduktif (kalimat topik, bukti kuantitatif + rujukan tabel/gambar, lalu interpretasi mekanistik/transisi).
2. **Pola Kalimat SPOK & Panjang Terkendali:** Gunakan kalimat aktif yang lugas (rata-rata 15–22 kata) dengan penanda transisi logis (*However*, *In contrast*, *Consequently*, *Furthermore*, *Specifically*, *Nevertheless*). Hindari tanda pisah panjang (*em-dash* `---`); gunakan koma, tanda kurung ringkas, atau pecah menjadi kalimat baru. Gunakan *en-dash* (`--`) hanya untuk rentang angka atau pasangan konsep (`6.0--9.0`, `K1--K16`).
3. **Konsistensi Kala Waktu (*Tense*) & Ejaan:**
   - *Present tense* untuk fakta bioproses/regulasi umum serta rujukan isi tabel dan gambar (*"Table 2 summarizes..."*).
   - *Past tense* untuk prosedur eksperimen dan hasil yang telah diperoleh (*"We evaluated 18 controllers..."*, *"Safe RLHF V6.1 reduced electrical energy by 20.7%..."*).
   - Gunakan *American English* dan *Oxford comma* secara konsisten di seluruh naskah.
4. **Diksi Netral dan Kejujuran Ilmiah (Nol Hiperbola):**
   - Dilarang memakai kata hiperbolis (*groundbreaking*, *champion model*, *dramatically dominates*, *zero degradation*, *strictly superior*).
   - Laporkan ketidakpastian dan keterbatasan secara terbuka: mean ± SD atau median, 95% *bootstrap CI*, nilai $p$ eksak (Wilcoxon/McNemar), variansi 3-seed, batas *sim-to-sim* (RF $\mathrm{AUC} = 0.971$; PETS COD $R^2 = 0.39$), keunggulan `NMPC` dan `PI-FF` pada model fisika eksak, ambang non-signifikansi pompa 15 W ($p = 0.154$), dan status validasi pakar 150 pasangan yang menunggu skor *Cohen's $\kappa$*.

---

## 5. Sitasi dan Daftar Pustaka (Gaya APA / Elsevier Harvard)

- **Sitasi dalam teks:** Gunakan format *author-year* tanda kurung hitam melalui `natbib` (`\setcitestyle{authoryear,round}`): `\citep{Mirda2026HCR}` $\rightarrow$ `(Mirda et al., 2026)` untuk sitasi non-integral, dan `\citet{Mirda2026HCR}` $\rightarrow$ `Mirda et al. (2026)` saat membandingkan studi secara langsung.
- **Daftar pustaka:** Menggunakan `\bibliographystyle{apalike}` (urut abjad penulis, *hanging indent*, tahun setelah nama penulis, nama jurnal miring, lengkap dengan volume, halaman, dan DOI), sesuai dengan format referensi halaman 13–15 pada `Rev2_FINAL_Paper_HCR_CET.pdf`.

---

## 6. Checklist Verifikasi Sebelum Kompilasi dan Pengumpulan

- [x] Penulis dan afiliasi sesuai persis (Arya Pratama Rhama Putra¹ dan Irfan Mirda¹, Department of Informatics, ITS).
- [x] Nol pemenggalan kata (*hyphenation*) di akhir baris (`\usepackage[none]{hyphenat}`).
- [x] Seluruh sitasi, rujukan tabel, dan rujukan gambar berwarna hitam polos (hanya URL yang biru).
- [x] Header kanan atas miring `Cleaner Engineering and Technology` + garis tipis, nomor halaman di tengah bawah.
- [x] Judul `Abstract` rata kiri tebal, `Keywords:` miring, nomor bab/sub-bab memakai titik (`1.`, `2.1.`) dan *Title Case*.
- [x] Keterangan `Table X.` rata kiri di atas tabel dan `Fig. X.` di bawah gambar tanpa titik dua.
- [x] Nol `\textbf{}` / `\texttt{}` / `\underline{}` / *em-dash* `---` / nama berkas kode di dalam prosa isi.
- [x] Seluruh angka terverifikasi 100% dari log CSV/JSON Opsi 1, Opsi 2, Opsi 3, dan audit 6-dimensi.
- [x] Kompilasi `pdflatex` + `bibtex` bersih (0 error, 0 sitasi tak terdefinisi, 0 tabel keluar margin).
