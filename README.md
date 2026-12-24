# Cutbase Essentials

Repositori publik untuk **model AI Cutbase yang sudah dipangkas & dikompresi (`CBSP` v1)** serta **cetak biru server mandiri**.

## Struktur (2 folder utama)

```text
essentials/
├── models/                  # Bundel model CBSP, metadata, lisensi, & packer Rust mandiri
│   ├── manifest.json        # Katalog terpin (SHA-256, ukuran, lisensi)
│   ├── tools/
│   │   ├── packer/          # Crate Rust murni (`cutbase-packer`) untuk trim, kuantisasi & CBSP
│   │   └── pack_model.py    # Helper awal untuk konversi .pth → .safetensors
│   ├── voice/
│   │   ├── LICENSE-Apache-2.0.txt
│   │   ├── dpdfnet2-48khz-hr.meta.json
│   │   └── target/
│   │       ├── dpdfnet2_48khz_hr.safetensors.cbsp   # 3.69 MB (-65.7% dari 10.74 MB .pth)
│   │       └── SHA256SUMS
│   ├── vision/
│   │   └── target/
│   │       ├── realesr-general-x4v3.safetensors.cbsp # 2.13 MB (-56.4% dari 4.89 MB .pth)
│   │       ├── fastdvdnet-clipped.safetensors.cbsp   # 3.51 MB (-64.8% dari 9.97 MB .pth)
│   │       ├── u2netp.safetensors.cbsp               # 1.99 MB (-56.6% dari 4.57 MB .onnx)
│   │       └── SHA256SUMS
│   └── experiments/         # Sandbox pengujian model baru & catatan benchmark
└── server/                  # Cetak biru server statis mandiri (Caddy + Docker Compose)
```

## Model tersedia

| Model | Kategori | Asli (`.pth`) | Plain `gzip -9` | **`CBSP` v1** (shuffle + `gzip -9`) | Penghematan | Kualitas vs `f32` | Lisensi |
|---|---|---:|---:|---:|---:|---|---|
| **DPDFNet2-48kHz-HR** | `voice` | 10.74 MB | 4.15 MB | **3.69 MB** | **-65.7%** | Lulus test noise >10× | Apache-2.0 (Ceva, Inc.) |
| **Real-ESRGAN x4v3** | `vision` | 4.89 MB | 2.27 MB | **2.13 MB** | **-56.4%** | **63.86 dB** (maks 1/255) | BSD-3-Clause (Xintao Wang) |
| **FastDVDnet** | `vision` | 9.97 MB | 3.98 MB | **3.51 MB** | **-64.8%** | **54.39 dB** (maks 2/255) | MIT (Matias Tassano) |
| **U-2-Netp** | `vision` | 4.57 MB | 2.12 MB | **1.99 MB** | **-56.6%** | **64.44 dB** (maks 4.5/255) | Apache-2.0 (Xuebin Qin) |

Total unduhan: **30.17 MB → 12.53 MB (`gzip`) → `11.32 MB` (`CBSP` v1, -62.5%, hemat tambahan 1.21 MB tanpa turun kualitas!)**.

### Cara ekstrak & verifikasi

```bash
cd models/tools/packer && cargo build --release
./target/release/cutbase-packer unpack ../../voice/target/dpdfnet2_48khz_hr.safetensors.cbsp dpdfnet2_48khz_hr.safetensors
./target/release/cutbase-packer verify ../../voice/target/dpdfnet2_48khz_hr.safetensors.cbsp 8ddbc30ed81362f0f22092b349d5d24bdf92be49f1270d7701ca333f1276f595
```

## Kenapa `CBSP` v1 (global 2-byte plane shuffle + `gzip -9`)?

1. **Lebih kecil bahkan dari `xz -9e` pada model suara** — `3.69 MB` (`CBSP`) vs `3.78 MB` (`xz -9e`) vs `4.15 MB` (`gzip -9`).
2. **Nol dependency C baru di Cutbase** — dekompresi di HP memakai pure-Rust `flate2` yang sudah ada di `Cargo.lock`, patuh `deny.toml`, plus ~25 baris unshuffle 2-byte aman.
3. **100% lossless terhadap `.safetensors` terverifikasi** — SHA-256 hasil ekstrak identik byte-per-byte.
4. **Satu ekosistem Rust** — packer dan decoder memakai format & logika Rust yang sama, siap pindah ke VPS pribadi menggunakan [`server/`](./server/README.md).

## Lisensi & atribusi

Setiap model tetap mengikuti lisensi aslinya. Perubahan (pemangkasan tensor, kuantisasi `f16`/`bf16`, dan pengemasan `CBSP` v1) didokumentasikan di folder masing-masing model beserta teks lisensi asli.
