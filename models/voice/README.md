# Voice Models — DPDFNet2-48kHz-HR

Model *speech enhancement* 48 kHz dari Ceva, Inc. (Apache-2.0), dipangkas dan dikompresi agar siap didistribusikan ke Cutbase.

## Hasil benchmark kompresi nyata

Diukur langsung dari `dpdfnet2_48khz_hr.pth` (**`10,738,298` byte / `10.74 MB`**), 23 tensor tidak terpakai dipangkas (590 tersisa):

| Format | Safetensors | `+ gz` | `+ zst -22` | `+ xz -9e` | Status di Cutbase |
|---|---:|---:|---:|---:|---|
| `f32` | 10,395,848 B | 9,630,221 B (-10.3%) | 9,630,451 B (-10.3%) | 9,584,280 B (-10.7%) | Siap |
| `f16` (norm `f32`) | 5,232,580 B | 4,821,140 B (-55.1%) | 4,822,612 B (-55.1%) | 4,695,340 B (-56.3%) | Siap (lulus test) |
| **`bf16` (norm `f32`)** | **5,233,124 B** | **4,154,586 B (-61.3%)** | **4,060,569 B (-62.2%)** | **3,781,684 B (-64.8%)** | **Dipilih (`gz`) & lulus test** |
| `int8-row` (norm `f32`) | 2,826,316 B | 2,429,769 B (-77.4%) | 2,424,818 B (-77.4%) | 2,408,440 B (-77.6%) | Roadmap (butuh loader `I8` di `cutbase-ml`) |

## File di `target/`

- `target/dpdfnet2_48khz_hr.safetensors.gz` (`4,154,586` byte, SHA-256: `374d5e0951784253d9a37a6031950eb0bdf70ce6bdc4516c5f7330d248e3eae5`)
  - Dipilih `gzip -9` karena **nol dependency C baru** di Cutbase (dekompresi pure-Rust `flate2` sudah ada di `Cargo.lock`, cepat di ARM, patuh `deny.toml`) dengan selisih hanya ~373 KB dari `xz -9e`.
- Setelah diekstrak (`gzip -dk`): `dpdfnet2_48khz_hr.safetensors` (`5,233,124` byte, SHA-256: `8ddbc30ed81362f0f22092b349d5d24bdf92be49f1270d7701ca333f1276f595`)
- `target/SHA256SUMS`

## Catatan perubahan (Apache-2.0 §4b)

1. Menghapus 23 tensor yang tidak dipakai saat inferensi: `num_batches_tracked`, `erb_fb`, `erb_inv_fb`, `stft.w`, `istft.w_inv`, `istft_norm.w_inv`, `mask.erb_inv_fb`, dan `enc.lsnr_fc.*`.
2. Mengonversi bobot utama dari `f32` ke `bf16` (round-to-nearest-even), sementara statistik normalisasi (`running_mean`, `running_var`, `ln_intra`, `ln_inter`) tetap `f32` demi kestabilan numerik.
3. Mengompresi output safetensors dengan `gzip -9 -n`.

Teks lisensi asli tersedia di [`LICENSE-Apache-2.0.txt`](./LICENSE-Apache-2.0.txt).
