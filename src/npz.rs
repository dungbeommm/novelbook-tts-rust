//! Minimal .npy / .npz reader (f32/f64/i32/i64, C-order + Fortran-order).
//! Enough for the VieNeu heads/constants bundles; no external npy crate needed.

use std::collections::HashMap;
use std::io::Read;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct NpyArray {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl NpyArray {
    pub fn as_i64(&self) -> Vec<i64> {
        self.data.iter().map(|&v| v as i64).collect()
    }
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

fn parse_npy(bytes: &[u8]) -> Result<NpyArray, String> {
    if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
        return Err("not an npy file".into());
    }
    let major = bytes[6];
    let (header_len, header_start) = if major == 1 {
        (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize)
    } else {
        (
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            12usize,
        )
    };
    let header = std::str::from_utf8(&bytes[header_start..header_start + header_len])
        .map_err(|e| e.to_string())?;
    let descr = header
        .split("descr")
        .nth(1)
        .and_then(|s| s.split('\'').nth(2))
        .ok_or("npy: no descr")?
        .to_string();
    let fortran = header.contains("'fortran_order': True");
    let shape_str = header
        .split("shape")
        .nth(1)
        .and_then(|s| s.split('(').nth(1))
        .and_then(|s| s.split(')').next())
        .ok_or("npy: no shape")?;
    let mut shape: Vec<usize> = shape_str
        .split(',')
        .filter_map(|s| s.trim().parse::<usize>().ok())
        .collect();
    if shape.is_empty() {
        shape = vec![1]; // scalar
    }
    let body = &bytes[header_start + header_len..];
    let numel: usize = shape.iter().product();
    let mut data: Vec<f32> = Vec::with_capacity(numel);
    match descr.as_str() {
        "<f4" | "|f4" => {
            for i in 0..numel {
                data.push(f32::from_le_bytes([
                    body[i * 4],
                    body[i * 4 + 1],
                    body[i * 4 + 2],
                    body[i * 4 + 3],
                ]));
            }
        }
        "<f8" | "|f8" => {
            for i in 0..numel {
                let v = f64::from_le_bytes([
                    body[i * 8],
                    body[i * 8 + 1],
                    body[i * 8 + 2],
                    body[i * 8 + 3],
                    body[i * 8 + 4],
                    body[i * 8 + 5],
                    body[i * 8 + 6],
                    body[i * 8 + 7],
                ]);
                data.push(v as f32);
            }
        }
        "<i8" | "|i8" => {
            for i in 0..numel {
                let v = i64::from_le_bytes([
                    body[i * 8],
                    body[i * 8 + 1],
                    body[i * 8 + 2],
                    body[i * 8 + 3],
                    body[i * 8 + 4],
                    body[i * 8 + 5],
                    body[i * 8 + 6],
                    body[i * 8 + 7],
                ]);
                data.push(v as f32);
            }
        }
        "<i4" | "|i4" => {
            for i in 0..numel {
                let v = i32::from_le_bytes([
                    body[i * 4],
                    body[i * 4 + 1],
                    body[i * 4 + 2],
                    body[i * 4 + 3],
                ]);
                data.push(v as f32);
            }
        }
        "<i2" | "|i2" => {
            for i in 0..numel {
                let v = i16::from_le_bytes([body[i * 2], body[i * 2 + 1]]);
                data.push(v as f32);
            }
        }
        other => return Err(format!("npy: unsupported descr {other}")),
    }
    if fortran && shape.len() > 1 {
        // transpose data from Fortran order to C order
        let mut out = vec![0f32; numel];
        let mut strides_f = vec![1usize; shape.len()];
        for i in 1..shape.len() {
            strides_f[i] = strides_f[i - 1] * shape[i - 1];
        }
        let mut strides_c = vec![1usize; shape.len()];
        for i in (0..shape.len() - 1).rev() {
            strides_c[i] = strides_c[i + 1] * shape[i + 1];
        }
        for lin_f in 0..numel {
            let mut idx = vec![0usize; shape.len()];
            let mut rem = lin_f;
            for i in (0..shape.len()).rev() {
                idx[i] = rem / strides_f[i];
                rem %= strides_f[i];
            }
            let lin_c: usize = idx.iter().zip(&strides_c).map(|(a, b)| a * b).sum();
            out[lin_c] = data[lin_f];
        }
        data = out;
    }
    Ok(NpyArray { shape, data })
}

pub fn load_npz(path: &Path) -> Result<HashMap<String, NpyArray>, String> {
    let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut zip = zip::ZipArchive::new(file).map_err(|e| e.to_string())?;
    let mut out = HashMap::new();
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i).map_err(|e| e.to_string())?;
        let name = entry.name().to_string();
        if !name.ends_with(".npy") {
            continue;
        }
        let mut buf = Vec::new();
        entry.read_to_end(&mut buf).map_err(|e| e.to_string())?;
        let arr = parse_npy(&buf)?;
        out.insert(name.trim_end_matches(".npy").to_string(), arr);
    }
    Ok(out)
}
