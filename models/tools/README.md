# Model Packer Tools

## `packer/` (Rust — utama, mandiri)

Crate Rust murni di [`packer/`](./packer/) (zero C dependency, tidak bergantung ke path luar `essentials/`). Mendukung:
- Konversi `f32` / `f16` / `bf16` / `int8-row` (tanpa `-128`, cocok dengan `cutbase-ml::bytes::Quantized`) dengan opsi `--keep-norms-f32`.
- Pemangkasan tensor (`--strip <substr>`).
- Super-kompresi lossless **`CBSP` v1** (*Cutbase Super Pack*): global 2-byte plane shuffle (`lo` bytes lalu `hi` bytes) pada area data safetensors diikuti `gzip -9 -n` deterministik.
  - Header safetensors (`8 + header_len`) disimpan apa adanya.
  - Di perangkat, dekompresi pure-Rust `flate2` + unshuffle 2-byte hanya ~25 baris kode aman tanpa dependency baru.
  - Menghemat **+1.08 MB** tambahan dibanding `gzip -9` biasa across 3 model (`10.41 MB → 9.33 MB`).

```bash
cd models/tools/packer
cargo build --release

# Repack file .safetensors.gz yang sudah ada ke .cbsp + verifikasi round-trip SHA-256
./target/release/cutbase-packer repack-gz input.safetensors.gz output.safetensors.cbsp

# Pack & trim langsung dari safetensors/.gz
./target/release/cutbase-packer pack input.safetensors output.safetensors.cbsp \
  --dtype bf16 --keep-norms-f32 --strip num_batches_tracked

# Ekstrak & verifikasi
./target/release/cutbase-packer unpack output.safetensors.cbsp restored.safetensors
./target/release/cutbase-packer verify output.safetensors.cbsp <expected_extracted_sha256>
```

## `pack_model.py` (helper awal untuk `.pth`)

Tetap disimpan untuk mengonversi checkpoint PyTorch `.pth` (format zip maupun legacy) menjadi `.safetensors` tanpa memasang PyTorch, sebelum dikemas ulang dengan `cutbase-packer`.
