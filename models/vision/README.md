# Vision Models

Bundel model gambar/video yang sudah diverifikasi kualitas (PSNR & selisih piksel maks) dan dikemas ke format **`CBSP` v1** (*global 2-byte plane shuffle + `gzip -9`*, pure-Rust `flate2` di perangkat tanpa dependency C baru).

## Hasil benchmark nyata

| Model | Asli (`.pth`) | Varian | Safetensors | Plain `+ gz` | **`+ CBSP v1`** | Hemat total | Maks diff | **PSNR vs `f32`** |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **Real-ESRGAN `realesr-general-x4v3`** | 4,885,111 B | **`f16`** (dipilih) | 2,435,336 B | 2,273,348 B | **`2,132,192 B`** | **-56.4%** | **1 / 255** | **63.86 dB** |
| **FastDVDnet `model_clipped_noise`** | 9,971,551 B | **`bf16`** (dipilih) | 4,991,304 B | 3,978,282 B | **`3,507,086 B`** | **-64.8%** | **2 / 255** | **54.39 dB** |

> **Alasan pemilihan**:
> - **Real-ESRGAN** memakai **`f16`** (`63.86 dB`, maks 1 level) karena layer PReLU rentan sedikit overshoot di `bf16` (maks 6 level).
> - **FastDVDnet** memakai **`bf16`** (statistik BatchNorm tetap `f32`) karena tetap sangat tajam (`54.39 dB`, maks 2 level) sambil menghemat jauh lebih besar dibanding `f16`.

## File di `target/`

- `realesr-general-x4v3.safetensors.cbsp` (**`2,132,192`** B, SHA-256: `8a5e6b0e73b26086b3388a6d664fa90781930927d566646f10f855e55f140ee7`) → ekstrak: `realesr-general-x4v3.safetensors` (`2,435,336` B, `47c40179...`)
- `fastdvdnet-clipped.safetensors.cbsp` (**`3,507,086`** B, SHA-256: `af1d936b6d8e05dfc6a3d8b5712e74daecfaabe7123986ef50ab1149b3cc46a4`) → ekstrak: `fastdvdnet-clipped.safetensors` (`4,991,304` B, `58bd9900...`)
- `SHA256SUMS`

## Catatan perubahan & lisensi

- **Real-ESRGAN `realesr-general-x4v3`** (BSD-3-Clause, [`LICENSE-Real-ESRGAN-BSD3.txt`](./LICENSE-Real-ESRGAN-BSD3.txt)): 101/101 tensor dipertahankan, dikonversi ke `f16`, dikemas `CBSP` v1.
- **FastDVDnet `model_clipped_noise`** (MIT, [`LICENSE-FastDVDnet-MIT.txt`](./LICENSE-FastDVDnet-MIT.txt)): 26 buffer `num_batches_tracked` dihapus (136 tensor tersisa), bobot dikonversi ke `bf16` dengan statistik normalisasi tetap `f32`, dikemas `CBSP` v1.

## Target berikutnya

- `interpolate`: RIFE v4.26 (MIT, 22.9 MB)
- `depth`: Depth Anything V2 Small (Apache-2.0, 99.2 MB)
- `beats`: Beat This! small0 (MIT, 8.5 MB)
