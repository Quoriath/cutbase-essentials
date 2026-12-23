# Cutbase Essentials

Repositori publik untuk **model AI Cutbase yang sudah dipangkas & dikompresi** serta **cetak biru server mandiri**.

## Struktur (2 folder utama)

```text
essentials/
├── models/                  # Semua bundel model terkompresi, metadata, lisensi, & tool packer
│   ├── manifest.json        # Katalog terpin (URL, SHA-256, ukuran, lisensi)
│   ├── tools/pack_model.py  # Tool Python (tanpa PyTorch) untuk trim, kuantisasi, & kompresi
│   ├── voice/
│   │   ├── LICENSE-Apache-2.0.txt
│   │   ├── dpdfnet2-48khz-hr.meta.json
│   │   └── target/
│   │       ├── dpdfnet2_48khz_hr.safetensors.gz   # 4.15 MB (-61.3% dari 10.74 MB .pth)
│   │       └── SHA256SUMS
│   ├── vision/              # Rencana bundel model gambar/video berikutnya
│   └── experiments/         # Sandbox pengujian model baru & catatan benchmark
└── server/                  # Cetak biru server statis mandiri (Caddy + Docker Compose)
```

## Model tersedia

| Model | Kategori | Asli (`.pth`) | Hasil kompresi | Penghematan | Kualitas vs `f32` | Lisensi |
|---|---|---:|---:|---:|---|---|
| **DPDFNet2-48kHz-HR** | `voice` | 10.74 MB | **4.15 MB** (`bf16` + `gzip -9`) | **-61.3%** | Lulus test noise >10× | Apache-2.0 (Ceva, Inc.) |
| **Real-ESRGAN x4v3** | `vision` | 4.89 MB | **2.27 MB** (`f16` + `gzip -9`) | **-53.5%** | **63.86 dB** (maks 1/255) | BSD-3-Clause (Xintao Wang) |
| **FastDVDnet** | `vision` | 9.97 MB | **3.98 MB** (`bf16` + `gzip -9`) | **-60.1%** | **54.39 dB** (maks 2/255) | MIT (Matias Tassano) |

Total unduhan: **25.60 MB → 10.40 MB (-59.4%, hemat 15.20 MB)**.

### Cara ekstrak & verifikasi

```bash
cd models/voice/target
sha256sum -c SHA256SUMS
gzip -dk dpdfnet2_48khz_hr.safetensors.gz
# Menghasilkan: dpdfnet2_48khz_hr.safetensors (langsung dipakai Cutbase)
```

## Kenapa dibuat terpisah & super-kompres?

1. **Hemat kuota** — unduhan model suara turun dari `10.74 MB` menjadi **`4.15 MB`**.
2. **Lebih ringan di perangkat mobile** — 23 tensor yang tidak dipakai saat inferensi (`num_batches_tracked`, buffer STFT/ERB, head training `enc.lsnr_fc`) sudah dipangkas; HP tidak perlu lagi mem-parse `.pth`.
3. **Siap dipakai aplikasi (tanpa dependency C baru)** — menggunakan `gzip` (dekompresi pure-Rust `flate2` yang sudah ada di Cutbase, cepat di ARM dan aman untuk `deny.toml`). Setelah diekstrak, langsung menghasilkan `dpdfnet2_48khz_hr.safetensors` (`bf16`, statistik norm `f32`).
4. **Siap pindah ke server sendiri** — untuk saat ini bisa di-host langsung lewat GitHub, lalu dipindah ke VPS pribadi menggunakan [`server/`](./server/README.md).

## Lisensi & atribusi

Setiap model tetap mengikuti lisensi aslinya. Perubahan (pemangkasan tensor & konversi `bf16` + kompresi `xz`) didokumentasikan di folder masing-masing model beserta teks lisensi asli.
