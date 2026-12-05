# Gaussian Naive Bayes vs Decision Tree CART

Proyek ini membandingkan kompleksitas waktu dan ruang fase pelatihan antara **Gaussian Naive Bayes Incremental (Welford)** dan **Decision Tree CART Brute-Force Split** menggunakan Dry Bean Dataset.

## Struktur Folder

```text
.
├── README.md
├── requirements.txt
├── Dry_Bean_Dataset_CSV.csv
├── src/
│   └── benchmark.py
└── hasil/
```

## Dataset

- 13.611 sampel
- 16 fitur numerik
- 7 kelas
- Nama dataset: Dry Bean

Jika dataset belum tersedia, unduh file CSV ke root dengan nama `Dry_Bean_Dataset_CSV.csv`.

## Instalasi

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
```

## Menjalankan Eksperimen

```bash
python src/benchmark.py
```

Untuk menjalankan dengan lokasi CSV berbeda:

```bash
python src/benchmark.py --csv /path/to/Dry_Bean_Dataset_CSV.csv
```

## Konfigurasi Eksperimen

- Ukuran sampel: `100, 200, 400, 800, 1600`
- Pengulangan: 5 kali per ukuran sampel
- Pengukuran utama: waktu minimum dari 5 pengulangan
- Data: acak terstratifikasi dan terurut berdasarkan fitur `Area`
- Seed: `42`
- Kedalaman maksimum CART: `4`
- Resolusi grafik: `300 DPI`

## Output

Program menghasilkan:

- `hasil/hasil_eksperimen_uap_dry_bean.csv`
- `hasil/tabel_tes_gandakan.csv`
- `hasil/tabel_uji_rasio_tetap.csv`
- `hasil/spesifikasi_mesin_dan_konfigurasi.txt`
- `hasil/grafik_1_waktu_vs_n.png`
- `hasil/grafik_2_tes_gandakan.png`
- `hasil/grafik_3_uji_rasio_tetap.png`
- `hasil/grafik_4_memori_dan_tradeoff.png`

## Analisis Kompleksitas

### Gaussian Naive Bayes Incremental

- Waktu pelatihan: `O(n × m)`
- Ruang tambahan: `O(C × m)`

Menggunakan pembaruan statistik Welford sehingga mean dan M2 dihitung secara bertahap.

### Decision Tree CART Brute-Force

- Waktu pelatihan pada implementasi tanpa optimasi: `O(d × m × n²)`
- Dengan kedalaman `d` dibatasi: `O(m × n²)`
- Ruang tambahan: `O(n × m)`

Implementasi mencari seluruh nilai unik fitur sebagai kandidat threshold pada setiap node.

## Metode Evaluasi

1. Ambil sampel pelatihan menggunakan stratified shuffle split.
2. Siapkan data acak terstratifikasi dan data terurut berdasarkan `Area`.
3. Latih GNB dan CART lima kali pada setiap ukuran sampel.
4. Catat waktu terkecil, rata-rata, standar deviasi, memori puncak, dan akurasi.
5. Hitung rasio gandakan dan rasio tetap untuk pembuktian empiris kompleksitas.

## Dependensi

```text
numpy
pandas
matplotlib
scikit-learn
```
