# Models Registry

Semua aset model berada di dalam folder `models/`:

- [`manifest.json`](./manifest.json) — katalog terpin untuk aplikasi Cutbase.
- [`voice/`](./voice/README.md) — model suara (`DPDFNet2-48kHz-HR`, bundel siap pakai di `voice/target/`).
- [`vision/`](./vision/README.md) — rencana bundel model gambar/video.
- [`experiments/`](./experiments/README.md) — sandbox eksperimen model baru.
- [`tools/`](./tools/README.md) — skrip `pack_model.py` (Python stdlib, tanpa `torch`).

Aturan:
1. Hanya simpan bundel **terkompresi final** di `*/target/`; jangan commit checkpoint `.pth` mentah.
2. Selalu sertakan `SHA256SUMS` dan teks lisensi asli untuk setiap model.
3. Dokumentasikan setiap modifikasi (strip tensor, kuantisasi `bf16`/`f16`/`int8-row`).
