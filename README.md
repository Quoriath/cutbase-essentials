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
│   │       ├── dpdfnet2_48khz_hr.safetensors.xz   # 3.78 MB (-64.8% dari 10.74 MB .pth)
│   │       └── SHA256SUMS
│   ├── vision/              # Rencana bundel model gambar/video berikutnya
│   └── experiments/         # Sandbox pengujian model baru & catatan benchmark
└── server/                  # Cetak biru server statis mandiri (Caddy + Docker Compose)
```

## Model tersedia

| Model | Kategori | Asli (`.pth`) | Hasil kompresi | Penghematan | Format setelah ekstrak | Lisensi |
|---|---|---:|---:|---:|---|---|
| **DPDFNet2-48kHz-HR** | `voice` | 10.74 MB | **3.78 MB** (`bf16` + `xz -9e`) | **-64.8%** | `dpdfnet2_48khz_hr.safetensors` (5.23 MB) | Apache-2.0 (Ceva, Inc.) |

### Cara ekstrak & verifikasi

```bash
cd models/voice/target
sha256sum -c SHA256SUMS
xz -dk dpdfnet2_48khz_hr.safetensors.xz
# Menghasilkan: dpdfnet2_48khz_hr.safetensors (langsung dipakai Cutbase)
```

## Kenapa dibuat terpisah & super-kompres?

1. **Hemat kuota** — unduhan model suara turun dari `10.74 MB` menjadi **`3.78 MB`**.
2. **Lebih ringan di perangkat mobile** — 23 tensor yang tidak dipakai saat inferensi (`num_batches_tracked`, buffer STFT/ERB, head training `enc.lsnr_fc`) sudah dipangkas; HP tidak perlu lagi mem-parse `.pth`.
3. **Siap dipakai aplikasi** — setelah diekstrak, file langsung bernama `dpdfnet2_48khz_hr.safetensors` dengan bobot `bf16` (statistik norm tetap `f32`) yang langsung didukung oleh `cutbase-ml` & `cutbase-audio`.
4. **Siap pindah ke server sendiri** — untuk saat ini bisa di-host langsung lewat GitHub, lalu dipindah ke VPS pribadi menggunakan [`server/`](./server/README.md).

## Lisensi & atribusi

Setiap model tetap mengikuti lisensi aslinya. Perubahan (pemangkasan tensor & konversi `bf16` + kompresi `xz`) didokumentasikan di folder masing-masing model beserta teks lisensi asli.
