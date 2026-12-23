# Model Packer Tools

`pack_model.py` adalah tool Python murni (tanpa `torch`) untuk memangkas dan mengompresi checkpoint PyTorch `.pth` (format zip torch ≥ 1.6) menjadi file **safetensors** terkompresi (`xz`, `zst`, atau `gz`).

## Contoh (resep `DPDFNet2-48kHz-HR`)

```bash
python3 models/tools/pack_model.py dpdfnet2_48khz_hr.pth \
  --out models/voice/target/dpdfnet2_48khz_hr.safetensors \
  --dtype bf16 \
  --strip-regex 'num_batches_tracked$|^erb_fb$|^erb_inv_fb$|^stft\.w$|^istft\.w_inv$|^istft_norm\.w_inv$|^mask\.erb_inv_fb$|^enc\.lsnr_fc\.' \
  --compress xz
```

Opsi `--dtype`:
- `f32`: lossless
- `f16`: half precision (norm stat tetap `f32`)
- `bf16`: bfloat16 (norm stat tetap `f32`) — rasio kompresi terbaik yang langsung didukung `cutbase-ml`
- `int8-row`: kuantisasi simetris `-127..=127` per baris (cocok dengan `cutbase-ml::bytes::Quantized`)
