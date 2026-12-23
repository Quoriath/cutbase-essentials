# Model Experiments

Sandbox untuk mencoba kandidat model baru (audio, video, segmentasi, dll.) sebelum masuk ke Cutbase.

## Template catatan eksperimen

Setiap kandidat dicatat dengan metrik berikut agar perbandingan adil:

| Kandidat | Lisensi | Raw (MB) | Packed (MB) | Format | Kualitas (vs baseline) | Kecepatan (60s / frame) | Catatan |
|---|---|---|---|---|---|---|---|
| _contoh: dpdfnet2-48khz-hr_ | Apache-2.0 | 10.74 | _TBD_ | `f16+zst` | _SNR / dengar_ | 14.4s (PC release) | Target perangkat: Helio G99 6GB |

## Checklist promosi

- [ ] Lisensi mengizinkan redistribusi komersial & modifikasi (MIT / Apache-2.0 / BSD).
- [ ] Tidak ada penurunan kualitas berarti dibanding checkpoint asli (uji objektif + dengar/lihat manual).
- [ ] SHA-256 & ukuran byte final dicatat di `essentials/manifest.json`.
- [ ] Lolos uji memori & kecepatan di perangkat rendah (mis. Helio G99, RAM 6 GB).
