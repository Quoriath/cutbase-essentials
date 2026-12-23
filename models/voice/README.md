# Voice Models — DPDFNet2-48kHz-HR

Model *speech enhancement* 48 kHz dari Ceva, Inc. (Apache-2.0), dipangkas dan dikompresi ke format **`CBSP` v1** (*global 2-byte plane shuffle + `gzip -9`*) agar siap didistribusikan ke Cutbase.

## Hasil benchmark kompresi nyata

Diukur langsung dari `dpdfnet2_48khz_hr.pth` (**`10,738,298` byte / `10.74 MB`**), 23 tensor tidak terpakai dipangkas (590 tersisa):

| Format | Safetensors | `+ gz` | **`+ CBSP v1` (shuffle + `gz`)** | Status di Cutbase |
|---|---:|---:|---:|---|
| `f32` | 10,395,848 B | 9,630,221 B (-10.3%) | — | Siap |
| `f16` (norm `f32`) | 5,232,580 B | 4,821,140 B (-55.1%) | — | Siap (lulus test) |
| **`bf16` (norm `f32`)** | **5,233,124 B** | **4,154,586 B (-61.3%)** | **`3,687,591 B` (-65.7%)** | **Dipilih (`CBSP v1`) & lulus test** |
| `int8-row` (norm `f32`) | 2,826,316 B | 2,429,769 B (-77.4%) | — | Roadmap (butuh loader `I8` di `cutbase-ml`) |

## File di `target/`

- `target/dpdfnet2_48khz_hr.safetensors.cbsp` (**`3,687,591`** byte, SHA-256: `b3138e0e7d98b0075afe1d21b2744774405a35eeebfbe7ea39a30b8e3b175ced`)
  - Hemat **466,995 byte (-11.2%)** lebih kecil dari `gzip -9` biasa, bahkan **lebih kecil dari `xz -9e`** (`3,781,684 B`) sambil tetap menggunakan dekompresi pure-Rust `flate2` (tanpa dependency C baru).
- Setelah diekstrak (`cutbase-packer unpack`): `dpdfnet2_48khz_hr.safetensors` (`5,233,124` byte, SHA-256: `8ddbc30ed81362f0f22092b349d5d24bdf92be49f1270d7701ca333f1276f595`)
- `target/SHA256SUMS`

## Catatan perubahan (Apache-2.0 §4b)

1. Menghapus 23 tensor yang tidak dipakai saat inferensi: `num_batches_tracked`, `erb_fb`, `erb_inv_fb`, `stft.w`, `istft.w_inv`, `istft_norm.w_inv`, `mask.erb_inv_fb`, dan `enc.lsnr_fc.*`.
2. Mengonversi bobot utama dari `f32` ke `bf16` (round-to-nearest-even), sementara statistik normalisasi (`running_mean`, `running_var`, `ln_intra`, `ln_inter`) tetap `f32` demi kestabilan numerik.
3. Mengemas safetensors ke `CBSP` v1 (global 2-byte plane shuffle lossless + `gzip -9 -n`) menggunakan `cutbase-packer`.

Teks lisensi asli tersedia di [`LICENSE-Apache-2.0.txt`](./LICENSE-Apache-2.0.txt).
