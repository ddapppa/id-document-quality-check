# 00. Definisi Masalah

Ditulis 26 Desember 2026, sebelum ada model yang dilatih. Kalau ada aturan yang berubah setelah hasil keluar, perubahannya dicatat di bagian paling bawah.

## Masalah

Pada pendaftaran online (e-KYC), pengguna memotret kartu identitasnya sendiri. Foto yang buram, silau, terpotong, atau gelap baru ketahuan setelah dikirim, lalu pengguna harus mengulang. Proyek ini memeriksa foto sejak awal: menemukan letak dokumen, meluruskannya, lalu menilai apakah fotonya layak.

Ini prototipe portofolio, bukan sistem yang siap dipakai untuk e-KYC sungguhan.

## Pertanyaan yang dijawab

1. Seberapa tepat model menemukan letak dan keempat sudut dokumen?
2. Seberapa tepat model mengenali masalah kualitas, per jenis masalah?
3. Seberapa cepat model di CPU sebelum dan sesudah kuantisasi INT8, dan berapa akurasi yang hilang?
4. Apakah model tetap bekerja pada jenis dokumen yang tidak pernah dilihat saat training?

## Data

MIDV-2020: 1.000 dokumen tiruan (10 jenis x 100 contoh), masing-masing punya foto, scan, dan klip video. Wajahnya buatan komputer. Tidak ada KTP Indonesia dan tidak ada dokumen orang sungguhan.

Yang dipakai: `photo.tar` (1.000 foto) dan `clips.tar` (frame dari 1.000 klip video).

### Pembagian data

| Bagian | Isi | Gunanya |
|---|---|---|
| `train` | 8 jenis dokumen, nomor dengan sisa bagi 5 = 0, 1, 2 | Melatih model dan memilih setelan baseline |
| `val` | 8 jenis dokumen, sisa bagi 5 = 3 | Memilih model dan ambang batas |
| `test` | 8 jenis dokumen, sisa bagi 5 = 4 | Angka akhir |
| `test_unseen` | Semua nomor dari `alb_id` dan `aze_passport` | Angka akhir untuk jenis dokumen baru |

- Dokumen yang sama muncul di foto dan di video, jadi pembagian memakai **nomor dokumen**, bukan nomor file atau klip. Dokumen di `test` tidak pernah muncul di `train` dari sumber mana pun.
- Kondisi pemotretan disusun per 5 atau 10 nomor. Sisa bagi 5 membuat setiap kondisi dan kedua HP terbagi 60/20/20.
- Dua jenis dokumen yang disisihkan dipilih acak dengan seed 42, satu kartu dan satu paspor.

### Foto tanpa dokumen

Semua foto MIDV-2020 berisi dokumen, padahal pengguna bisa saja mengunggah foto meja kosong. Karena itu dari setiap foto diambil satu potongan latar yang tidak menyentuh dokumen. Sebanyak 240 potongan ikut dilatih (sekitar 9% dari data training), dan semua potongan `val`, `test`, dan `test_unseen` dipakai untuk mengukur alarm palsu.

Potongan ini berasal dari tempat pemotretan yang sama, jadi hasilnya belum tentu berlaku untuk foto sembarang, misalnya foto wajah atau struk belanja.

### Label kualitas

Dibuat lewat augmentasi. Satu foto boleh punya lebih dari satu masalah, misalnya buram sekaligus gelap.

| Label | Cara membuat | Contoh asli untuk pengujian |
|---|---|---|
| Buram | Gaussian blur dan motion blur | Frame video. Dari 12 frame per klip, 192 yang paling tidak tajam dilihat satu per satu |
| Silau | Pita cahaya bergelombang yang meniru pantulan laminasi pada foto asli | 100 foto berkondisi `highlight` |
| Terpotong | Sebagian dokumen keluar dari gambar | Frame video, terlihat langsung dari anotasi sudutnya. Tidak ada foto yang benar-benar terpotong |
| Gelap / terlalu terang | Mengubah kecerahan | 200 foto berkondisi `low_light` |

Dokumen dianggap **terpotong** kalau lebih dari 2% luasnya berada di luar gambar. Kebanyakan frame yang sudutnya keluar gambar hanya kehilangan ujung sudut (median 0,8%) dan masih terbaca utuh.

Batas untuk data buatan, dihitung pada dokumen yang sudah diluruskan selebar 800 piksel. Cahaya dibandingkan dengan dokumen sejenis yang normal. Daerah di antara "baik" dan "bermasalah" sengaja tidak dibuat supaya labelnya pasti:

| Label | Dianggap bermasalah | Dianggap baik |
|---|---|---|
| Buram | Fokus meleset 2 sampai 4,5 piksel, atau goyang 11 sampai 28 piksel | Fokus paling meleset 0,9 piksel, goyang paling jauh 4 piksel |
| Silau | Pantulan menutup minimal 2% luas dokumen | Tanpa pantulan tambahan |
| Gelap | Cahaya tinggal 6% sampai 45% | Cahaya 65% sampai 160% |
| Terlalu terang | Cahaya 3 sampai 7 kali lipat, tidak digabung dengan masalah lain | Cahaya 65% sampai 160% |

Dokumen yang lebih besar dari 800 piksel dikecilkan dengan merata-ratakan piksel. Tanpa itu tepi huruf bergerigi dan foto dari dekat tampak lebih tajam daripada foto dari jauh, padahal fokusnya sama.

Bahan dasarnya foto di meja, kain, keyboard, kertas bertulisan, dan yang miring. Foto luar ruangan tidak dipakai karena sebagian punya pantulan langit asli.

Khusus `train`, bahannya ditambah contoh asli. Frame videonya dilihat satu per satu oleh AI (Claude), bukan manusia, dan daftarnya ada di `data/labels/train_frames.csv`:

| Bahan tambahan | Jumlah | Gunanya |
|---|---|---|
| Foto berkondisi `highlight` | 48 | Bentuk pantulan yang sebenarnya |
| Frame video yang berpantulan | 92 | Letak dan bentuk pantulan yang lebih beragam |
| Frame video yang agak kabur tetapi nama dan nomornya masih terbaca | 87 | Supaya gambar yang sedikit lembut tidak dianggap buram |
| Frame video yang tajam dan tanpa pantulan | 87 | Pasangan untuk frame berpantulan, supaya video yang tajam tidak otomatis dianggap silau |

Pantulan asli tidak ditambah pantulan buatan dan tidak digelapkan sampai masuk kelompok gelap. Bagian `val`, `test`, dan `test_unseen` tidak diberi bahan tambahan, jadi ukurannya tetap sama.

Tanda kondisi dari dataset tidak sama dengan "bermasalah", jadi foto asli di `val`, `test`, dan `test_unseen` dilihat satu per satu. Pemeriksanya AI (Claude), **bukan manusia**, dan dilakukan sebelum model kualitas dilatih. Aturannya:

- **Buram**: nama atau nomor sulit dibaca. Dari 192 frame calon: 58 buram, 39 kurang tajam tetapi masih terbaca, dan 95 meragukan sehingga tidak dipakai. Semua foto (bukan video) masih terbaca.
- **Silau**: pantulan menghapus atau hampir menghapus isi dokumen di minimal 2% luasnya.
- **Gelap**: dihitung, bukan dilihat, karena penilaian mata terlalu subjektif. Cahayanya paling banyak 45% dari dokumen sejenis di kondisi normal. Di atas 65% dianggap baik, di antaranya ragu.
- **Terlalu terang**: sebagian besar isi dokumen memutih.
- Kalau ragu, labelnya dikosongkan, tidak ikut dihitung, dan jumlahnya dilaporkan.

## Ukuran keberhasilan

**Letak dokumen**
- mAP50-95 untuk kotak (ukuran umum pada YOLO).
- IoU segi empat: luas irisan dibagi luas gabungan antara 4 sudut tebakan dan 4 sudut sebenarnya. Dokumen yang tidak ditemukan dihitung 0.
- Persentase foto dengan IoU minimal 0,90. **Ini ukuran utama**, karena setiap foto hanya berisi satu dokumen sehingga mAP saja kemungkinan mendekati sempurna dan kurang membedakan.
- Rata-rata jarak sudut dibagi diagonal dokumen.
- Alarm palsu: persentase latar kosong yang dikira berisi dokumen. Batas keyakinannya dipilih dari data `val`.

**Kualitas foto**: precision, recall, dan F1 per jenis masalah, dilaporkan terpisah untuk augmentasi dan contoh asli.

**Kecepatan**: median milidetik per foto di CPU yang sama (Ryzen 5 5600), dan ukuran file model.

## Baseline

- Letak dokumen: deteksi tepi Canny dan kontur OpenCV. Setelannya dipilih dari data `train`.
- Kualitas: variansi Laplacian untuk buram, persentase piksel sangat terang untuk silau, rata-rata kecerahan untuk gelap.

Model harus mengalahkan baseline ini.

## Risiko yang sudah diketahui

- **Rotasi EXIF.** Foto Samsung disimpan menyamping dengan tanda rotasi, sedangkan titik anotasinya mengikuti posisi tegak. Tanpa koreksi, label separuh foto meleset. Koreksinya ada di `src/dataset.py` dan diuji di `tests/`.
- **INT8 belum tentu lebih cepat.** Dokumentasi ONNX Runtime menyebut CPU tanpa instruksi VNNI bisa melambat, dan Ryzen 5 5600 tidak punya VNNI. Hasilnya dilaporkan apa adanya.
- **Augmentasi tidak sama dengan foto asli.** Karena itu ada pengujian terpisah pada contoh asli.

## Yang dikunci sebelum data uji dibuka

Ditulis 27 Desember 2026. Semua pilihan ini dibuat dari `train` dan `val`, dan tidak diubah lagi setelah angka akhir keluar.

- **Versi untuk aplikasi: FP32.** Di Ryzen 5 5600 kecepatannya setara dengan INT8, sedangkan sudutnya lebih tepat. INT8 tetap diukur dan dilaporkan sebagai pembanding.
- **Dokumen dianggap ditemukan** kalau keyakinan YOLO minimal 0,50. Di `val`, batas ini menemukan semua 160 foto dan 639 dari 640 frame, tanpa alarm palsu pada 160 latar kosong.
- **Terpotong** kalau menurut sudut tebakan YOLO lebih dari 2% luas dokumen berada di luar gambar.
- **Batas buram, silau, gelap, dan terlalu terang** ada di `summary.json` hasil training, dan sama untuk FP32 dan INT8.

| Hasil di `val` | FP32 | INT8 |
|---|---|---|
| YOLO, gambar dengan IoU minimal 0,90 | 791 dari 800 | 790 dari 800 |
| YOLO, jarak sudut (median, terhadap diagonal dokumen) | 0,50% | 0,81% |
| Dokumen terpotong yang ditemukan | 34 dari 44, salah tuduh 9 dari 756 | 33 dari 44, salah tuduh 11 dari 756 |
| Silau, gelap, dan buram asli yang ditemukan | 17/17, 27/27, 12/13, tanpa salah tuduh | sama |
| Ukuran file YOLO dan model kualitas | 10,2 MB dan 6,1 MB | 3,3 MB dan 1,9 MB |
| Waktu per gambar di 1 inti CPU | 63,0 ms dan 5,0 ms | 57,1 ms dan 6,0 ms |
| Waktu per gambar di 2 inti CPU | 35,0 ms dan 3,1 ms | 35,4 ms dan 4,0 ms |

Dokumen terpotong yang salah dinilai semuanya kasus tipis: bagian yang sebenarnya hilang 0,5% sampai 3,8%. Semua frame yang kehilangan 5% atau lebih ditemukan.

## Hasil akhir di data uji

Diukur 27 Desember 2026 pukul 06.57, satu kali, setelah semua setelan di atas dikunci. Sidik jari SHA-256 model yang diukur (12 huruf pertama): `detector_fp32` b054b3a93f07, `detector_int8` 3cc40d5c1580, `quality_fp32` 33345bd0ab82, `quality_int8` 9c758db198c7. Tabel lengkapnya di `reports/tables/`.

| Ukuran | `test` | `test_unseen` |
|---|---|---|
| Gambar dengan IoU minimal 0,90, YOLO FP32 (**ukuran utama**) | **796/800 (99,5%)** | **985/1.000 (98,5%)** |
| Sama, YOLO INT8 | 793/800 (99,1%) | 980/1.000 (98,0%) |
| Sama, baseline OpenCV | 332/800 (41,5%) | 415/1.000 (41,5%) |
| Jarak sudut (median, terhadap diagonal), FP32 dan INT8 | 0,48% dan 0,78% | 0,63% dan 0,89% |
| mAP50-95 kotak FP32, foto dan video | 0,994 dan 0,988 | 0,993 dan 0,976 |
| Latar kosong yang dikira dokumen | 1/160 | 0/200 |
| Dokumen terpotong | 20/29, salah tuduh 8/771 | 44/54, salah tuduh 13/946 |
| Silau asli, model | 15/16, salah tuduh 0/137 | 20/20, salah tuduh 0/169 |
| Silau asli, aturan sederhana | 13/16, salah tuduh 11/137 | 15/20, salah tuduh 13/169 |
| Gelap asli, model | 20/20, salah tuduh 0/121 | 27/27, salah tuduh 0/148 |
| Gelap asli, aturan sederhana | 20/20, salah tuduh 2/121 | 27/27, salah tuduh 0/148 |
| Buram asli (frame video), model | 16/18, salah tuduh 1/12 | 23/27, salah tuduh 0/15 |
| Buram asli (frame video), aturan sederhana | 15/18, salah tuduh 7/12 | 26/27, salah tuduh 7/15 |
| Alur lengkap: foto bermasalah yang ditolak | 35/36 | 47/47 |
| Alur lengkap: foto baik yang ikut ditolak | 0/99 | 1/122 |

- "Salah tuduh" berarti gambar yang baik tetapi dikira bermasalah.
- Silau, gelap, dan buram dihitung dari label yang diperiksa AI, bukan manusia. Yang meragukan tidak ikut dihitung.
- "Alur lengkap" memakai sudut tebakan YOLO, seperti di aplikasi. Baris kualitas di atasnya memakai sudut yang benar.
- INT8 memberi keputusan kualitas yang sama dengan FP32 pada semua foto dan frame asli yang labelnya pasti.
- Data uji tidak punya foto asli yang terlalu terang, jadi masalah itu baru teruji pada data buatan (177 dari 177 ditemukan).

### Keterbatasan yang terlihat dari kasus yang salah

1. **Dokumen yang menyamping hampir selalu tidak ditemukan.** Dua frame paspor yang tampak jelas tidak ditemukan sama sekali karena tulisannya tegak lurus. Kelemahan ini lalu diperiksa pada 160 foto `val` yang sengaja diputar: tegak 160 ditemukan, menyamping hanya 14 dan 3, terbalik 122. Penyebabnya, 99,7% dokumen di `train` posisinya tegak, dan saat training gambarnya hanya diputar sampai 20 derajat. Di data uji hanya 17 dari 1.800 dokumen yang berputar lebih dari 45 derajat, jadi angka akhir di atas tidak memperlihatkan kelemahan ini. Perbaikannya dipasang sesudah angka akhir keluar, lihat bagian terakhir.
2. **Dokumen yang dipegang sangat miring.** Dari 19 gambar yang meleset, 13 adalah video berkondisi `projective`.
3. **Dokumen terpotong.** YOLO kadang meletakkan sudut di tepi gambar, bukan di luarnya. Dari 30 dokumen yang kehilangan 5% atau lebih, 4 terlewat, termasuk satu yang kehilangan 20%. Sebaliknya, tidak ada dokumen utuh yang dituduh terpotong (0 dari 1.488).
4. **Buram yang tidak merata.** Keenam frame buram yang terlewat kabur di satu sisi dan masih tajam di sisi lain, sedangkan buram buatan merata di seluruh dokumen.
5. **Tempat pemotretan yang sama.** Foto uji diambil di tempat yang sama dengan foto training. Di tempat lain hasilnya bisa lebih rendah.
6. **Ketat soal cahaya.** Ini baru terlihat saat membuat notebook hasil. Dari 56 foto uji yang labelnya ragu, 28 ditolak, dan 25 di antaranya karena dianggap gelap padahal tulisannya masih terbaca. Pada foto dengan cahaya 45% sampai 55% dari biasanya, 20 dari 22 ditolak. Batasnya sengaja tidak diubah, karena mengubahnya sesudah melihat data uji berarti menyetel model pada data uji.

## Perubahan setelah hasil keluar

- **26 Desember 2026, baseline diperkuat.** Versi pertama (gambar abu-abu, satu setelan) hanya tepat pada 28% foto uji, dan setelan terbaiknya jatuh di ujung pilihan yang dicoba. Pembanding selemah itu tidak adil, jadi ditambah sudut pandang warna dan cara memilih yang lebih baik. Hasilnya 46%. Setelan tetap dipilih dari data `train`, dan hasil kedua versi disimpan di `reports/tables/`.
- **26 Desember 2026, tanda silau.** Batas piksel "sangat terang" diturunkan dari 250 ke 225 karena jauh lebih membedakan foto berpantulan pada data `train`.
- **26 Desember 2026, baseline diukur ulang.** Gambar kerja sempat dibuat ulang setelah pengukuran pertama, jadi kedua versi baseline diukur lagi pada gambar yang baru. Pada foto uji, versi pertama menjadi 27% (tadinya 28%) dan versi yang diperkuat menjadi 50% (tadinya 46%). Pada bagian data lain selisihnya paling banyak 3 poin persen.
- **26 Desember 2026, kotak training YOLO dirapatkan.** Pada uji training 12 menit, kotak training ternyata rata-rata 15% lebih besar dari dokumennya setelah gambarnya diputar secara acak. Sebelum training sungguhan, kotak itu dihitung ulang dari keempat sudut. Cara menilai modelnya tidak berubah.
- **26 Desember 2026, data kualitas buatan diperbaiki.** Model kualitas versi pertama hampir sempurna pada data buatan, tetapi hanya menemukan 4 dari 27 foto gelap asli di `val`. Penyebabnya ada di resep datanya: foto gelap selalu diberi lebih banyak bintik (2 sampai 7, lainnya 0,5 sampai 2,5), jadi model mengenali bintiknya, bukan gelapnya. Buktinya, 25 dari 27 foto gelap yang sama dikenali setelah ditambah bintik. Sekarang bintiknya sama untuk semua gambar (0,5 sampai 5), dan cahaya dihitung dibanding dokumen sejenis seperti aturan foto asli. Sebelumnya cahaya dihitung dari fotonya sendiri, dan hanya 37% foto gelap buatan yang gelapnya mirip foto asli. Patokan cahayanya diambil dari `train` saja.
- **26 Desember 2026, batas nilai kualitas.** Batas setiap masalah sekarang dipilih pada seluruh `val`, termasuk contoh asli, bukan dari data buatan saja. Aturan sederhana pembandingnya diperlakukan sama supaya adil. Kedua perubahan dibuat sebelum model diukur pada `test` dan `test_unseen`.
- **27 Desember 2026, contoh asli ditambahkan ke data training kualitas.** Setelah perbaikan di atas, model menemukan semua foto gelap asli di `val`, tetapi baru 14 dari 17 foto silau, dan 4 dari 12 frame yang masih terbaca dianggap buram. Penyebabnya, pantulan asli berupa banyak garis tipis yang berkerut, sedangkan silau buatan hanya satu pita yang mulus. Bahan `train` lalu ditambah contoh asli (tabelnya di bagian Label kualitas), sedangkan gambar `val`, `test`, dan `test_unseen` tidak berubah sama sekali. Hasilnya di `val`: silau 17 dari 17 tanpa salah tuduh pada 140 foto lain, buram 12 dari 13 tanpa salah tuduh pada 12 frame yang terbaca, dan gelap tetap 27 dari 27. Keterbatasannya: contohnya sedikit, dan semua pantulan asli berasal dari kondisi pemotretan yang sama, jadi pantulan jenis lain seperti lampu kilat HP belum teruji. Data uji masih belum dibuka.
- **27 Desember 2026, INT8 hanya untuk sebagian lapisan.** Versi INT8 pertama mengubah semua lapisan konvolusi. YOLO tetap baik, tetapi model kualitas rusak: di `val`, silau asli yang ditemukan turun dari 17 menjadi 1. Penyebabnya dicari dengan mengubah satu lapisan setiap kali pada gambar `train`, dan hampir semuanya berasal dari dua lapisan pertama. Di sana satu kanal bernilai sampai 249, sehingga satu langkah INT8 (1,84) lebih besar daripada sebaran 14 dari 16 kanal. Sekarang blok awal kedua model tetap FP32, dan hasil model kualitas di `val` kembali sama dengan FP32. Aturannya ada di `scripts/export_onnx.py`.
- **27 Desember 2026, dokumen terpotong dan bentuk dokumen.** Penilaian dokumen terpotong baru ditambahkan ke skrip YOLO. Pemilihan bentuk kartu atau paspor saat meluruskan dokumen juga diperbaiki. Tadinya hanya benar pada 148 dari 185 gambar `val`, karena dokumen yang miring tampak lebih pendek. Setelah kemiringannya dihitung, menjadi 179. Satu setelannya (jarak fokus kamera) dipilih dari `train`.
- **27 Desember 2026, skrip penilaian dilengkapi sebelum data uji dibuka.** Ditambah mAP50-95 kotak dan alur lengkap (`scripts/evaluate_pipeline.py`), supaya semua ukuran keluar dalam satu kali pengukuran. Model dan setelannya tidak berubah.
- **27 Desember 2026, foto menyamping, ketahuan sesudah data uji dibuka.** Calon perbaikannya: kalau dokumen tidak ditemukan, foto diputar 90, 180, dan 270 derajat lalu dicari lagi. Pada 160 foto `val`, dokumen di keempat arah semuanya ditemukan (152 sampai 160 di antaranya dengan IoU minimal 0,90), dan alarm palsunya menjadi 1 dari 160 latar kosong. Perbaikan ini belum dipasang. Kalau nanti dipasang, angka akhir di atas tetap angka tanpa perbaikan ini.
- **27 Desember 2026, percobaan putar dipasang.** Foto diputar kalau keyakinan YOLO di bawah 0,90, bukan hanya kalau dokumennya tidak ditemukan. Batas itu dipilih di `val` karena hasil lurusnya lebih sering tegak, dan hanya sekitar 2 dari 100 gambar yang dokumennya tegak ikut diputar. Pada 160 foto `val` yang sengaja diputar (`scripts/evaluate_rotation.py`), semuanya ditemukan di keempat arah dengan IoU minimal 0,90. Hasil foto `val` yang tidak diputar sama persis dengan sebelumnya. Kekurangannya: dokumen yang terbalik ditemukan dan kualitasnya tetap dinilai dengan benar, tetapi gambar lurusnya masih terbalik pada 99 dari 160 foto. Data uji tidak diukur ulang, jadi angka akhir di atas adalah angka tanpa perbaikan ini.
- **27 Desember 2026, API diuji dengan foto asli.** Model FP32 yang sama dengan pengukuran akhir disalin ke `FastAPI/app/ml` (`scripts/prepare_api_models.py`). Dari foto dikirim sampai jawaban diterima: median 206 ms dan persentil ke-95 226 ms, pada 40 foto `val` berukuran 9 megapiksel dengan 2 inti CPU Ryzen 5 5600.
- **27 Desember 2026, satu angka baseline dikoreksi.** Hasil OpenCV di `test_unseen` tadinya tertulis 416, seharusnya 415 dari 1.000. Satu gambar ber-IoU 0,89996 tersimpan sebagai 0,9000 di tabel per gambar, sehingga ikut terhitung berhasil. Tabel per gambar sekarang disimpan dengan 6 angka di belakang koma. Angka YOLO dan model kualitas tidak terpengaruh.
- **27 Desember 2026, notebook hasil dan README ditambahkan.** `03_final_results.ipynb` memuat hasil akhir beserta contoh kesalahannya. Angka di README dicocokkan lagi dengan tabel di `reports/tables/`. Model dan hasil akhirnya tidak berubah.
- **27 Desember 2026, pembaca data paspor ditambahkan.** Tujuannya supaya formulir nasabah terisi sendiri. Empat jenis paspor di dataset (`aze`, `grc`, `lva`, `srb`) punya dua baris kode berisi 44 karakter di bagian bawah. Yang membacanya model pengenal tulisan PP-OCRv4 dari paket RapidOCR, dipakai apa adanya tanpa training. Nomor dan kedua tanggalnya dijaga angka pemeriksa, dan kalau ada yang tidak cocok, datanya dikosongkan. Patokan yang ditetapkan sebelum mulai: minimal 9 dari 10 foto yang diterima sistem harus terbaca benar. Kodenya dikembangkan pada foto `train`. Di sana 124 dari 124 paspor yang diterima terbaca, begitu juga 49 dari 56 yang ditolak, jadi pemeriksa fotonya lebih ketat daripada yang dibutuhkan pembaca ini. Di `val` hasilnya 39 dari 39 benar semua.
- **27 Desember 2026, pembaca paspor diukur satu kali di data uji.** Kodenya dikunci pukul 09.25, sebelum dijalankan pada foto uji (`src/passport.py`, 12 huruf pertama SHA-256: fbd985db9bb8). Pembandingnya nama dan jenis kelamin yang diketik AI (Claude) dari gambarnya sebelum melihat hasil pembacanya, dan belum dicek manusia. Di `test` 41 dari 60 paspor diterima, 40 terbaca, dan 38 benar semua. Di `test_unseen` 66 dari 100 diterima, 65 terbaca, dan 65 benar semua. Dari 142 dokumen tanpa kode yang diterima, tidak ada yang dikira paspor. Yang meleset ada empat: satu angka tertutup rumput dan satu foto agak buram (keduanya dikosongkan), satu tanda `<` di antara nama terbaca K, dan satu huruf Z hilang. Pembacanya tidak diubah setelah hasil ini keluar. Tabelnya di `reports/tables/passport.csv`.
- **27 Desember 2026, paspor terbalik dicek di `val`.** Dari 60 foto paspor yang diputar 180 derajat, 39 diterima dan 26 terbaca, semuanya cocok dengan nama yang diketik. Tiga belas sisanya dikosongkan.
- **27 Desember 2026, demo Streamlit.** Halaman `streamlit_app/demo.py` menirukan pendaftaran rekening. Setelah fotonya diterima, formulirnya terisi dari paspor, nasabah bisa membetulkannya, dan yang berbeda dari paspor ditandai untuk dicek ulang. FastAPI tetap ada untuk program lain, dan jawabannya sekarang punya kolom `passport`. Waktu per foto `val` 9 megapiksel dengan 2 inti CPU (median): 191 ms kalau ditolak (19 foto), 374 ms kalau diterima tetapi tidak punya kode (17 foto), dan 447 ms kalau paspornya dibaca (19 foto).
