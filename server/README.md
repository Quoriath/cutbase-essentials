# Cutbase Essentials Server

Cetak biru server statis untuk meng-host model Cutbase sendiri nanti.

## Pilihan hosting (dari termurah/termudah ke penuh kendali)

1. **GitHub Releases** (rekomendasi awal): gratis, HTTPS otomatis, global CDN, cocok untuk file < 2 GB per aset.
2. **Hugging Face Hub / Cloudflare R2**: gratis/sangat murah tanpa biaya egress (R2), mendukung Range request untuk resume download `cutbase-download`.
3. **VPS sendiri (Caddy / Docker)**: pakai [`Caddyfile`](./Caddyfile) & [`docker-compose.yml`](./docker-compose.yml) di folder ini.

## Menjalankan server mandiri (nanti saat sudah siap)

```bash
cd essentials/server
# Taruh file model hasil packer ke ./data/models/<kategori>/<nama-file-berversi>
# dan salin manifest.json ke ./data/manifest.json
# Ganti DOMAIN di Caddyfile dengan domain asli Anda
docker compose up -d
```

Caddy otomatis mengurus:
- HTTPS (Let's Encrypt)
- HTTP Range requests (agar `cutbase-download` bisa **resume** unduhan yang terputus)
- `Cache-Control: public, max-age=31536000, immutable` untuk file model berversi
- `Cache-Control: public, max-age=300` untuk `manifest.json`
- CORS read-only (`GET`, `HEAD`)
