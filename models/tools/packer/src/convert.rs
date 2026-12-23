//! Pure-Rust numeric dtype conversion and tensor trimming for safetensors.

use serde_json::{Map, Value, json};

use crate::cbsp::safetensors_data_start;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetDtype {
    Keep,
    F32,
    F16,
    Bf16,
    /// Symmetric per-row `I8` in `[-127, 127]` (never `-128`) plus companion
    /// `<name>.scale` (`F32`) matching `cutbase-ml::bytes::Quantized`.
    Int8Row,
}

impl TargetDtype {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "keep" => Ok(Self::Keep),
            "f32" | "F32" => Ok(Self::F32),
            "f16" | "F16" => Ok(Self::F16),
            "bf16" | "BF16" => Ok(Self::Bf16),
            "int8-row" | "i8-row" => Ok(Self::Int8Row),
            other => Err(format!(
                "unknown dtype `{other}` (expected keep, f32, f16, bf16, int8-row)"
            )),
        }
    }
}

/// Statistics returned after packing a safetensors buffer.
#[derive(Clone, Debug)]
pub struct PackStats {
    pub kept: usize,
    pub dropped: usize,
}

/// IEEE-754 binary32 -> binary16 (round to nearest, ties to even).
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 0xFF {
        // Inf or NaN
        return if frac == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((frac >> 13) as u16 & 0x01FF)
        };
    }

    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        // Overflow -> Inf
        return sign | 0x7C00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        // Subnormal half: implicit leading 1 shifted right.
        let mant = frac | 0x0080_0000;
        let shift = (14 - half_exp) as u32;
        let half_mant = mant >> shift;
        let rem = mant & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        let rounded = if rem > halfway || (rem == halfway && (half_mant & 1) != 0) {
            half_mant + 1
        } else {
            half_mant
        };
        return sign | (rounded as u16);
    }

    let mut half_mant = frac >> 13;
    let rem = frac & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (half_mant & 1) != 0) {
        half_mant += 1;
        if half_mant == 0x0400 {
            return if half_exp + 1 >= 31 {
                sign | 0x7C00
            } else {
                sign | (((half_exp + 1) as u16) << 10)
            };
        }
    }
    sign | ((half_exp as u16) << 10) | (half_mant as u16)
}

/// IEEE-754 binary16 -> binary32.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut e = -14i32;
        let mut m = frac;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        let f_frac = if frac == 0 { 0 } else { (frac << 13) | 0x0040_0000 };
        return f32::from_bits(sign | 0x7F80_0000 | f_frac);
    }
    let f_exp = (exp + 127 - 15) << 23;
    f32::from_bits(sign | f_exp | (frac << 13))
}

/// IEEE-754 binary32 -> bfloat16 (round to nearest, ties to even).
pub fn f32_to_bf16(val: f32) -> u16 {
    let bits = val.to_bits();
    if val.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let bias = 0x7FFF + lsb;
    (bits.wrapping_add(bias) >> 16) as u16
}

/// bfloat16 -> IEEE-754 binary32.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// True for running normalization stats that benefit from staying in `F32`.
pub fn is_norm_stat(name: &str) -> bool {
    name.contains("running_mean")
        || name.contains("running_var")
        || name.ends_with(".bn.weight")
        || name.ends_with(".bn.bias")
        || name.contains("norm") && (name.ends_with(".weight") || name.ends_with(".bias"))
}

/// Decode a float tensor (`F32`, `F16`, `BF16`) into `Vec<f32>`.
fn decode_floats(dtype: &str, raw: &[u8]) -> Result<Vec<f32>, String> {
    match dtype {
        "F32" => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()),
        "F16" => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16_to_f32(u16::from_le_bytes(c)))
            .collect()),
        "BF16" => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
            .collect()),
        other => Err(format!("cannot convert non-float dtype `{other}`")),
    }
}

/// Symmetric per-row `int8` quantization (`[-127, 127]`, never `-128`).
pub fn quantize_int8_row(vals: &[f32], rows: usize, cols: usize) -> (Vec<i8>, Vec<f32>) {
    debug_assert_eq!(vals.len(), rows * cols);
    let mut bytes = Vec::with_capacity(vals.len());
    let mut scales = Vec::with_capacity(rows);
    for row in vals.chunks_exact(cols) {
        let max_abs = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
        let inv = if max_abs > 0.0 { 127.0 / max_abs } else { 0.0 };
        scales.push(scale);
        for &v in row {
            let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
            bytes.push(q);
        }
    }
    (bytes, scales)
}

/// Strip matching tensors and optionally convert float tensors to `target`.
pub fn repack_safetensors(
    input: &[u8],
    target: TargetDtype,
    strip: &[String],
    keep_norms_f32: bool,
) -> Result<(Vec<u8>, PackStats), String> {
    let data_start = safetensors_data_start(input)?;
    let header: Value = serde_json::from_slice(&input[8..data_start])
        .map_err(|e| format!("invalid header JSON: {e}"))?;
    let obj = header
        .as_object()
        .ok_or_else(|| "header must be object".to_owned())?;

    let mut out_header = Map::new();
    let mut out_data = Vec::with_capacity(input.len() - data_start);
    let mut kept = 0usize;
    let mut dropped = 0usize;

    // Sort keys deterministically so identical inputs always yield identical hashes.
    let mut names: Vec<&String> = obj.keys().filter(|k| k.as_str() != "__metadata__").collect();
    names.sort();

    for name in names {
        if strip.iter().any(|pat| name.contains(pat.as_str())) {
            dropped += 1;
            continue;
        }
        let meta = &obj[name];
        let dtype = meta["dtype"].as_str().ok_or("missing dtype")?;
        let shape_val = meta["shape"].as_array().ok_or("missing shape")?;
        let shape: Vec<usize> = shape_val
            .iter()
            .map(|v| usize::try_from(v.as_u64().unwrap_or(0)).unwrap_or(0))
            .collect();
        let offsets = meta["data_offsets"].as_array().ok_or("missing offsets")?;
        let s = data_start + offsets[0].as_u64().ok_or("bad offset")? as usize;
        let e = data_start + offsets[1].as_u64().ok_or("bad offset")? as usize;
        let raw = &input[s..e];

        let is_float = matches!(dtype, "F32" | "F16" | "BF16");
        let chosen = if !is_float || target == TargetDtype::Keep {
            None
        } else if keep_norms_f32 && is_norm_stat(name) {
            Some(TargetDtype::F32)
        } else {
            Some(target)
        };

        match chosen {
            None => {
                let start = out_data.len();
                out_data.extend_from_slice(raw);
                let end = out_data.len();
                out_header.insert(
                    name.clone(),
                    json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, end] }),
                );
                kept += 1;
            }
            Some(TargetDtype::F32) => {
                let vals = decode_floats(dtype, raw)?;
                let start = out_data.len();
                for v in vals {
                    out_data.extend_from_slice(&v.to_le_bytes());
                }
                let end = out_data.len();
                out_header.insert(
                    name.clone(),
                    json!({ "dtype": "F32", "shape": shape, "data_offsets": [start, end] }),
                );
                kept += 1;
            }
            Some(TargetDtype::F16) => {
                let vals = decode_floats(dtype, raw)?;
                let start = out_data.len();
                for v in vals {
                    out_data.extend_from_slice(&f32_to_f16(v).to_le_bytes());
                }
                let end = out_data.len();
                out_header.insert(
                    name.clone(),
                    json!({ "dtype": "F16", "shape": shape, "data_offsets": [start, end] }),
                );
                kept += 1;
            }
            Some(TargetDtype::Bf16) => {
                let vals = decode_floats(dtype, raw)?;
                let start = out_data.len();
                for v in vals {
                    out_data.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                }
                let end = out_data.len();
                out_header.insert(
                    name.clone(),
                    json!({ "dtype": "BF16", "shape": shape, "data_offsets": [start, end] }),
                );
                kept += 1;
            }
            Some(TargetDtype::Int8Row) if shape.len() >= 2 => {
                let vals = decode_floats(dtype, raw)?;
                let rows = shape[0];
                let cols = vals.len() / rows.max(1);
                let (qbytes, scales) = quantize_int8_row(&vals, rows, cols);
                let start = out_data.len();
                for q in qbytes {
                    out_data.push(q as u8);
                }
                let mid = out_data.len();
                for sc in scales {
                    out_data.extend_from_slice(&sc.to_le_bytes());
                }
                let end = out_data.len();
                out_header.insert(
                    name.clone(),
                    json!({ "dtype": "I8", "shape": shape, "data_offsets": [start, mid] }),
                );
                out_header.insert(
                    format!("{name}.scale"),
                    json!({ "dtype": "F32", "shape": [rows], "data_offsets": [mid, end] }),
                );
                kept += 2;
            }
            Some(TargetDtype::Int8Row) => {
                // Keep 1D biases / scalars in F32.
                let vals = decode_floats(dtype, raw)?;
                let start = out_data.len();
                for v in vals {
                    out_data.extend_from_slice(&v.to_le_bytes());
                }
                let end = out_data.len();
                out_header.insert(
                    name.clone(),
                    json!({ "dtype": "F32", "shape": shape, "data_offsets": [start, end] }),
                );
                kept += 1;
            }
            Some(TargetDtype::Keep) => unreachable!(),
        }
    }

    let header_json = serde_json::to_vec(&Value::Object(out_header))
        .map_err(|e| format!("header serialize failed: {e}"))?;
    let mut out = Vec::with_capacity(8 + header_json.len() + out_data.len());
    out.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_json);
    out.extend_from_slice(&out_data);
    Ok((out, PackStats { kept, dropped }))
}
