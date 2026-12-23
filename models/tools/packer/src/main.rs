mod cbsp;
mod convert;

use std::fs;
use std::path::Path;

use serde_json::json;
use sha2::{Digest, Sha256};

use cbsp::{DEFAULT_LIMIT, decode, decode_cbsp, encode, gunzip_capped};
use convert::{TargetDtype, repack_safetensors};

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn read_input(path: &Path) -> Result<Vec<u8>, String> {
    let raw = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if raw.starts_with(cbsp::MAGIC) {
        decode_cbsp(&raw, DEFAULT_LIMIT)
    } else if raw.len() >= 2 && raw[0] == 0x1F && raw[1] == 0x8B {
        gunzip_capped(&raw, DEFAULT_LIMIT)
    } else {
        Ok(raw)
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        return Err(usage());
    };

    match cmd {
        "repack-gz" => {
            if args.len() != 3 {
                return Err(usage());
            }
            let src = Path::new(&args[1]);
            let dst = Path::new(&args[2]);
            let raw_gz = fs::read(src).map_err(|e| format!("read {}: {e}", src.display()))?;
            let safetensors = gunzip_capped(&raw_gz, DEFAULT_LIMIT)?;
            let orig_sha = sha256_hex(&safetensors);
            let packed = encode(&safetensors)?;
            let roundtrip = decode_cbsp(&packed, DEFAULT_LIMIT)?;
            let rt_sha = sha256_hex(&roundtrip);
            if orig_sha != rt_sha {
                return Err("CBSP round-trip SHA-256 mismatch!".to_owned());
            }
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
            }
            fs::write(dst, &packed).map_err(|e| format!("write {}: {e}", dst.display()))?;
            let packed_sha = sha256_hex(&packed);
            let extra_saved = raw_gz.len() as i64 - packed.len() as i64;
            println!(
                "{}",
                json!({
                    "input": src.display().to_string(),
                    "output": dst.display().to_string(),
                    "plain_gz_bytes": raw_gz.len(),
                    "cbsp_bytes": packed.len(),
                    "cbsp_sha256": packed_sha,
                    "extra_saved_bytes": extra_saved,
                    "extracted_bytes": safetensors.len(),
                    "extracted_sha256": orig_sha,
                })
            );
            Ok(())
        }
        "pack" => {
            if args.len() < 3 {
                return Err(usage());
            }
            let src = Path::new(&args[1]);
            let dst = Path::new(&args[2]);
            let mut dtype = TargetDtype::Keep;
            let mut strip = Vec::new();
            let mut keep_norms_f32 = false;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--dtype" => {
                        i += 1;
                        let val = args.get(i).ok_or_else(|| "missing --dtype value".to_owned())?;
                        dtype = TargetDtype::parse(val)?;
                    }
                    "--strip" => {
                        i += 1;
                        let val = args.get(i).ok_or_else(|| "missing --strip value".to_owned())?;
                        strip.push(val.clone());
                    }
                    "--keep-norms-f32" => keep_norms_f32 = true,
                    other => return Err(format!("unknown option `{other}`\n{}", usage())),
                }
                i += 1;
            }
            let raw = read_input(src)?;
            let (repacked, stats) = repack_safetensors(&raw, dtype, &strip, keep_norms_f32)?;
            let extracted_sha = sha256_hex(&repacked);
            let is_cbsp = dst
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("cbsp"));
            let written = if is_cbsp {
                let encoded = encode(&repacked)?;
                let check = decode_cbsp(&encoded, DEFAULT_LIMIT)?;
                if sha256_hex(&check) != extracted_sha {
                    return Err("CBSP round-trip SHA-256 mismatch!".to_owned());
                }
                encoded
            } else {
                repacked.clone()
            };
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
            }
            fs::write(dst, &written).map_err(|e| format!("write {}: {e}", dst.display()))?;
            println!(
                "{}",
                json!({
                    "output": dst.display().to_string(),
                    "bytes": written.len(),
                    "sha256": sha256_hex(&written),
                    "extracted_bytes": repacked.len(),
                    "extracted_sha256": extracted_sha,
                    "tensors_kept": stats.kept,
                    "tensors_dropped": stats.dropped,
                })
            );
            Ok(())
        }
        "unpack" => {
            if args.len() != 3 {
                return Err(usage());
            }
            let src = Path::new(&args[1]);
            let dst = Path::new(&args[2]);
            let archive = fs::read(src).map_err(|e| format!("read {}: {e}", src.display()))?;
            let out = decode(&archive, DEFAULT_LIMIT)?;
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
            }
            fs::write(dst, &out).map_err(|e| format!("write {}: {e}", dst.display()))?;
            println!(
                "{}",
                json!({
                    "output": dst.display().to_string(),
                    "bytes": out.len(),
                    "sha256": sha256_hex(&out),
                })
            );
            Ok(())
        }
        "verify" => {
            if args.len() != 3 {
                return Err(usage());
            }
            let src = Path::new(&args[1]);
            let expected = &args[2];
            let archive = fs::read(src).map_err(|e| format!("read {}: {e}", src.display()))?;
            let out = decode(&archive, DEFAULT_LIMIT)?;
            let actual = sha256_hex(&out);
            if actual != *expected {
                return Err(format!("SHA-256 mismatch: expected {expected}, got {actual}"));
            }
            println!(
                "{}",
                json!({ "ok": true, "extracted_bytes": out.len(), "sha256": actual })
            );
            Ok(())
        }
        _ => Err(usage()),
    }
}

fn usage() -> String {
    "Usage:\n  cutbase-packer repack-gz <in.safetensors.gz> <out.cbsp>\n  \
     cutbase-packer pack <in> <out.cbsp|.safetensors> [--dtype keep|f32|f16|bf16|int8-row] [--strip <substr>]... [--keep-norms-f32]\n  \
     cutbase-packer unpack <in.cbsp|.gz> <out.safetensors>\n  \
     cutbase-packer verify <in.cbsp|.gz> <expected_extracted_sha256>"
        .to_owned()
}

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use convert::{bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, quantize_int8_row};

    #[test]
    fn f16_and_bf16_preserve_edge_values() {
        for v in [0.0f32, -0.0, 1.0, -1.0, 0.5, 3.25, 1024.0, f32::INFINITY, f32::NEG_INFINITY] {
            let h = f16_to_f32(f32_to_f16(v));
            assert_eq!(h.to_bits(), v.to_bits(), "f16 mismatch for {v}");
            let b = bf16_to_f32(f32_to_bf16(v));
            assert_eq!(b.to_bits(), v.to_bits(), "bf16 mismatch for {v}");
        }
        // Small subnormal round-trips cleanly.
        let sub = 1e-6f32;
        assert!((f16_to_f32(f32_to_f16(sub)) - sub).abs() < 1e-7);
    }

    #[test]
    fn int8_row_never_emits_minus_128_and_handles_zero_rows() {
        let vals = [0.0f32, 0.0, 0.0, -10.0, 5.0, 10.0];
        let (q, scales) = quantize_int8_row(&vals, 2, 3);
        assert_eq!(&q[..3], &[0, 0, 0]);
        assert_eq!(&q[3..], &[-127, 64, 127]);
        assert!(q.iter().all(|&b| b != -128));
        assert_eq!(scales.len(), 2);
        assert!((scales[1] - 10.0 / 127.0).abs() < 1e-6);
    }

    fn sample_safetensors() -> Vec<u8> {
        let mut raw = Vec::new();
        let f32_vals: Vec<f32> = (0..64).map(|i| (i as f32) * 0.03125 - 1.0).collect();
        let f32_start = raw.len();
        for &v in &f32_vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let f32_end = raw.len();

        let bf16_start = raw.len();
        for &v in &f32_vals {
            raw.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        let bf16_end = raw.len();

        let f16_start = raw.len();
        for &v in &f32_vals {
            raw.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        }
        let f16_end = raw.len();

        let header = json!({
            "__metadata__": { "format": "pt" },
            "w_f32": { "dtype": "F32", "shape": [8, 8], "data_offsets": [f32_start, f32_end] },
            "w_bf16": { "dtype": "BF16", "shape": [8, 8], "data_offsets": [bf16_start, bf16_end] },
            "w_f16": { "dtype": "F16", "shape": [8, 8], "data_offsets": [f16_start, f16_end] },
        });
        let hbytes = serde_json::to_vec(&header).unwrap();
        let mut out = Vec::with_capacity(8 + hbytes.len() + raw.len());
        out.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&hbytes);
        out.extend_from_slice(&raw);
        out
    }

    #[test]
    fn cbsp_round_trips_losslessly_and_is_deterministic() {
        let src = sample_safetensors();
        let enc1 = encode(&src).unwrap();
        let enc2 = encode(&src).unwrap();
        assert_eq!(enc1, enc2);
        assert!(enc1.starts_with(cbsp::MAGIC));
        let dec = decode_cbsp(&enc1, DEFAULT_LIMIT).unwrap();
        assert_eq!(dec, src);
    }

    #[test]
    fn cbsp_rejects_bad_magic_and_size_limit() {
        assert!(decode_cbsp(b"NOPE0123456789abcdef", DEFAULT_LIMIT).is_err());
        let src = sample_safetensors();
        let enc = encode(&src).unwrap();
        assert!(decode_cbsp(&enc, 16).is_err());
    }

    #[test]
    fn pack_strips_and_converts_while_keeping_norms_f32() {
        let src = sample_safetensors();
        let (repacked, stats) = repack_safetensors(
            &src,
            TargetDtype::Bf16,
            &["w_f16".to_owned()],
            true,
        )
        .unwrap();
        assert_eq!(stats.kept, 2);
        assert_eq!(stats.dropped, 1);
        let count = cbsp::count_safetensors_tensors(&repacked).unwrap();
        assert_eq!(count, 2);
        let enc = encode(&repacked).unwrap();
        assert_eq!(decode_cbsp(&enc, DEFAULT_LIMIT).unwrap(), repacked);
    }
}
