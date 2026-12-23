# Vision Models

Bundel model gambar/video yang sudah diverifikasi kualitas (PSNR & selisih piksel maks) dan dikompresi ke format `safetensors.gz` (pure-Rust `flate2`, tanpa dependency C baru).

## Hasil benchmark nyata

| Model | Asli (`.pth`) | Varian | Safetensors | `+ gz` | Hemat | Maks diff | **PSNR vs `f32`** |
|---|---:|---|---:|---:|---:|---:|---:|
| **Real-ESRGAN `realesr-general-x4v3`** | 4,885,111 B | **`f16`** (dipilih) | 2,435,336 B | **2,273,348 B** | **-53.5%** | **1 / 255** | **63.86 dB** |
| Real-ESRGAN `realesr-general-x4v3` | 4,885,111 B | `bf16` | 2,435,440 B | 1,959,374 B | -59.9% | 6 / 255 | 55.40 dB |
| **FastDVDnet `model_clipped_noise`** | 9,971,551 B | `f16` | 4,991,216 B | 4,618,625 B | -53.7% | 1 / 255 | 63.70 dB |
| **FastDVDnet `model_clipped_noise`** | 9,971,551 B | **`bf16`** (dipilih) | 4,991,304 B | **3,978,282 B** | **-60.1%** | **2 / 255** | **54.39 dB** |

> **Alasan pemilihan**:
> - **Real-ESRGAN** memakai **`f16`** (`63.86 dB`, maks 1 level) karena layer PReLU rentan sedikit overshoot di `bf16` (maks 6 level).
> - **FastDVDnet** memakai **`bf16`** (statistik BatchNorm tetap `f32`) karena tetap sangat tajam (`54.39 dB`, maks 2 level) sambil menghemat 640 KB tambahan dibanding `f16`.

## File di `target/`

- `realesr-general-x4v3.safetensors.gz` (`2,273,348` B, SHA-256: `5caf4530a0bef0cd71f08fea81fd3c6e31f505a335651094b83592f25d8f8d8e`) → ekstrak: `realesr-general-x4v3.safetensors` (`2,435,336` B, `47c40179...`)
- `fastdvdnet-clipped.safetensors.gz` (`3,978,282` B, SHA-256: `98e7d00301e0458c196c80163ae0b59c4d84a092e690c1a3082ae18a20868f5a`) → ekstrak: `fastdvdnet-clipped.safetensors` (`4,991,304` B, `58bd9900...`)
- `SHA256SUMS`

## Catatan perubahan & lisensi

- **Real-ESRGAN `realesr-general-x4v3`** (BSD-3-Clause, [`LICENSE-Real-ESRGAN-BSD3.txt`](./LICENSE-Real-ESRGAN-BSD3.txt)): 101/101 tensor dipertahankan, dikonversi ke `f16`, dikompresi `gzip -9 -n`.
- **FastDVDnet `model_clipped_noise`** (MIT, [`LICENSE-FastDVDnet-MIT.txt`](./LICENSE-FastDVDnet-MIT.txt)): 26 buffer `num_batches_tracked` dihapus (136 tensor tersisa), bobot dikonversi ke `bf16` dengan statistik normalisasi tetap `f32`, dikompresi `gzip -9 -n`.

## Target berikutnya

- `interpolate`: RIFE v4.26 (MIT, 22.9 MB)
- `depth`: Depth Anything V2 Small (Apache-2.0, 99.2 MB)
- `beats`: Beat This! small0 (MIT, 8.5 MB)
