//! Minimal, strict safetensors codec for v0.5 bundle payloads.
//!
//! Implements the published safetensors file format exactly (8-byte
//! little-endian header length, JSON header padded to an 8-byte boundary
//! *inside* the length field, data immediately after) so payloads are
//! byte-compatible with the Python `safetensors` library.
//! Serialization is deterministic (BTreeMap key order); deserialization
//! validates every offset, size, and alignment before any slice is taken.

use std::collections::BTreeMap;

/// Tensor dtypes supported by the v0.5 bundle format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorDType {
    F32,
    F16,
}

impl TensorDType {
    pub const fn byte_size(self) -> usize {
        match self {
            TensorDType::F32 => 4,
            TensorDType::F16 => 2,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            TensorDType::F32 => "F32",
            TensorDType::F16 => "F16",
        }
    }

    pub fn parse(name: &str) -> Result<TensorDType, String> {
        match name {
            "F32" => Ok(TensorDType::F32),
            "F16" => Ok(TensorDType::F16),
            other => Err(format!("unsupported safetensors dtype '{other}'")),
        }
    }
}

/// One tensor to serialize.
pub struct TensorData<'a> {
    pub name: &'a str,
    pub dtype: TensorDType,
    pub shape: &'a [usize],
    /// Little-endian bytes of the tensor (dtype-consistent length).
    pub bytes: &'a [u8],
}

/// Serialize tensors into the safetensors byte format.
///
/// Deterministic: tensors are emitted in name order (BTreeMap), the data
/// start is 8-byte aligned, and the total file length is a multiple of 8.
pub fn serialize(tensors: &[TensorData<'_>]) -> Result<Vec<u8>, String> {
    // Validate sizes and compute offsets in name order.
    let mut by_name: BTreeMap<&str, &TensorData<'_>> = BTreeMap::new();
    for tensor in tensors {
        let element_count: usize = tensor
            .shape
            .iter()
            .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
            .ok_or_else(|| format!("tensor '{}' shape product overflow", tensor.name))?;
        let expected = element_count
            .checked_mul(tensor.dtype.byte_size())
            .ok_or_else(|| format!("tensor '{}' byte size overflow", tensor.name))?;
        if tensor.bytes.len() != expected {
            return Err(format!(
                "tensor '{}': {} bytes for shape {:?} {} (expected {expected})",
                tensor.name,
                tensor.bytes.len(),
                tensor.shape,
                tensor.dtype.name()
            ));
        }
        if by_name.insert(tensor.name, tensor).is_some() {
            return Err(format!("duplicate tensor name '{}'", tensor.name));
        }
    }

    // Header JSON with data_offsets, in name order.
    let mut header = serde_json::Map::new();
    let mut data_offset = 0usize;
    for (name, tensor) in &by_name {
        let start = data_offset;
        let end = start + tensor.bytes.len();
        let mut entry = serde_json::Map::new();
        entry.insert(
            "dtype".into(),
            serde_json::Value::String(tensor.dtype.name().to_string()),
        );
        entry.insert(
            "shape".into(),
            serde_json::Value::Array(tensor.shape.iter().map(|&d| d.into()).collect()),
        );
        entry.insert(
            "data_offsets".into(),
            serde_json::Value::Array(vec![start.into(), end.into()]),
        );
        header.insert(name.to_string(), serde_json::Value::Object(entry));
        data_offset = end;
    }
    let mut header_json = serde_json::to_vec(&serde_json::Value::Object(header))
        .map_err(|error| format!("safetensors header serialization failed: {error}"))?;
    if header_json.len() > u64::MAX as usize {
        return Err("safetensors header exceeds u64 length".into());
    }
    // The published format pads the header *string itself* (ASCII spaces)
    // so that 8 + header_len is 8-byte aligned and header_len includes the
    // padding; readers then derive data_start = 8 + header_len directly.
    // (Padding the data start instead breaks spec-compliant readers such as
    // the Python `safetensors` library whenever the unpadded header length
    // is not 8-aligned.)
    let header_padding = (8 + header_json.len())
        .checked_rem(8)
        .map(|r| (8 - r) % 8)
        .unwrap_or(0);
    header_json.extend(std::iter::repeat_n(b' ', header_padding));
    let header_len = header_json.len() as u64;
    let data_start = 8 + header_json.len();
    debug_assert_eq!(data_start % 8, 0, "safetensors data must be 8-byte aligned");
    let mut out = Vec::with_capacity(data_start + data_offset);
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(&header_json);
    for tensor in by_name.values() {
        out.extend_from_slice(tensor.bytes);
    }
    // The safetensors format requires the total file length to be a
    // multiple of 8; pad the tail deterministically.
    let tail_padding = (8 - out.len() % 8) % 8;
    out.extend(std::iter::repeat_n(0u8, tail_padding));
    Ok(out)
}

/// A deserialized tensor view.
#[derive(Debug, Clone)]
pub struct TensorView {
    pub dtype: TensorDType,
    pub shape: Vec<usize>,
    pub data_offsets: (usize, usize),
}

/// Strictly parse a safetensors byte buffer.
///
/// Validates the header length, JSON structure, offsets, alignment, and
/// bounds; returns the tensors in file order plus the data slice.
///
/// The data region starts at `8 + header_len`, as the published format
/// specifies. Ember builds before 0.6.4 instead wrote an unpadded header and
/// placed the data at the next 8-byte boundary, filling the gap with padding.
/// When `8 + header_len` is not 8-aligned the two readings differ, and the
/// one consistent with the file is used: the published reading when the
/// tensors exactly fill the rest of the buffer, otherwise the legacy reading,
/// which additionally requires the gap to hold only space or zero padding
/// bytes and the tail to be under 8 bytes of zero padding.
pub fn deserialize(bytes: &[u8]) -> Result<Vec<(String, TensorView)>, String> {
    if bytes.len() < 8 {
        return Err("safetensors buffer shorter than the 8-byte header length".into());
    }
    let header_len = usize::try_from(u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes")))
        .map_err(|_| "safetensors header length overflow".to_string())?;
    let header_end = 8usize
        .checked_add(header_len)
        .ok_or_else(|| "safetensors header length overflow".to_string())?;
    if header_end > bytes.len() {
        return Err(format!(
            "safetensors header claims {header_len} bytes but the buffer has only {}",
            bytes.len()
        ));
    }
    let header: serde_json::Value = serde_json::from_slice(&bytes[8..header_end])
        .map_err(|error| format!("safetensors header is not valid JSON: {error}"))?;
    let object = header
        .as_object()
        .ok_or_else(|| "safetensors header must be a JSON object".to_string())?;
    // (name, dtype, shape, relative start, relative end)
    let mut entries = Vec::with_capacity(object.len());
    for (name, value) in object {
        if name == "__metadata__" {
            // Free-form string-to-string metadata defined by the format.
            let metadata = value
                .as_object()
                .ok_or_else(|| "safetensors __metadata__ must be an object".to_string())?;
            if metadata.values().any(|value| !value.is_string()) {
                return Err("safetensors __metadata__ values must be strings".into());
            }
            continue;
        }
        let entry = value
            .as_object()
            .ok_or_else(|| format!("safetensors entry '{name}' must be an object"))?;
        let dtype_name = entry
            .get("dtype")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("safetensors entry '{name}' lacks a dtype string"))?;
        let dtype = TensorDType::parse(dtype_name)?;
        let shape: Vec<usize> = entry
            .get("shape")
            .and_then(|v| v.as_array())
            .ok_or_else(|| format!("safetensors entry '{name}' lacks a shape array"))?
            .iter()
            .map(|dim| {
                dim.as_u64()
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or_else(|| format!("safetensors entry '{name}' has a non-integer shape"))
            })
            .collect::<Result<_, _>>()?;
        let offsets = entry
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .ok_or_else(|| format!("safetensors entry '{name}' lacks data_offsets"))?;
        if offsets.len() != 2 {
            return Err(format!(
                "safetensors entry '{name}' data_offsets must have 2 entries"
            ));
        }
        let offset = |index: usize, label: &str| {
            offsets[index]
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| format!("safetensors entry '{name}' has an invalid {label} offset"))
        };
        let start = offset(0, "start")?;
        let end = offset(1, "end")?;
        // start == end is a zero-element tensor, which the format allows.
        if start > end {
            return Err(format!(
                "safetensors entry '{name}' has a decreasing offset range"
            ));
        }
        let element_count: usize = shape
            .iter()
            .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
            .ok_or_else(|| format!("safetensors entry '{name}' shape product overflow"))?;
        let expected = element_count
            .checked_mul(dtype.byte_size())
            .ok_or_else(|| format!("safetensors entry '{name}' byte size overflow"))?;
        if end - start != expected {
            return Err(format!(
                "safetensors entry '{name}': offset range {}..{} does not match shape {:?} {} \
                 (expected {expected} bytes)",
                start,
                end,
                shape,
                dtype.name()
            ));
        }
        entries.push((name.clone(), dtype, shape, start, end));
    }
    let data_len = entries.iter().map(|entry| entry.4).max().unwrap_or(0);
    let data_start = data_start(bytes, header_end, data_len)?;
    let mut tensors = Vec::with_capacity(entries.len());
    for (name, dtype, shape, start, end) in entries {
        let absolute_start = data_start
            .checked_add(start)
            .ok_or_else(|| "safetensors offset overflow".to_string())?;
        let absolute_end = data_start
            .checked_add(end)
            .ok_or_else(|| "safetensors offset overflow".to_string())?;
        if absolute_end > bytes.len() {
            return Err(format!(
                "safetensors entry '{name}' range {}..{} exceeds the buffer",
                absolute_start, absolute_end
            ));
        }
        tensors.push((
            name,
            TensorView {
                dtype,
                shape,
                data_offsets: (absolute_start, absolute_end),
            },
        ));
    }
    Ok(tensors)
}

/// Where the data region begins (see [`deserialize`]); `data_len` is the
/// largest tensor end offset.
fn data_start(bytes: &[u8], header_end: usize, data_len: usize) -> Result<usize, String> {
    if header_end.is_multiple_of(8) {
        // Both readings coincide.
        return Ok(header_end);
    }
    if header_end.checked_add(data_len) == Some(bytes.len()) {
        // Published format: the tensors exactly fill the rest of the file.
        return Ok(header_end);
    }
    // Legacy Ember layout: padding between header and data, then zero tail
    // padding up to an 8-byte multiple.
    let legacy_start = header_end
        .checked_add(7)
        .map(|v| v & !7)
        .ok_or_else(|| "safetensors offset overflow".to_string())?;
    let legacy_end = legacy_start
        .checked_add(data_len)
        .ok_or_else(|| "safetensors offset overflow".to_string())?;
    let consistent = legacy_end <= bytes.len()
        && bytes.len() - legacy_end < 8
        && bytes[header_end..legacy_start]
            .iter()
            .all(|&byte| byte == b' ' || byte == 0)
        && bytes[legacy_end..].iter().all(|&byte| byte == 0);
    if consistent {
        Ok(legacy_start)
    } else {
        Err(format!(
            "safetensors data region is inconsistent with the header: {} bytes of tensor data \
             after a {}-byte header in a {}-byte buffer",
            data_len,
            header_end,
            bytes.len()
        ))
    }
}

/// Load one tensor's f32 data (with f16 conversion when stored as f16).
pub fn tensor_f32(bytes: &[u8], view: &TensorView) -> Result<Vec<f32>, String> {
    let raw = &bytes[view.data_offsets.0..view.data_offsets.1];
    match view.dtype {
        TensorDType::F32 => {
            if !raw.len().is_multiple_of(4) {
                return Err("f32 tensor byte length is not 4-aligned".into());
            }
            Ok(raw
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("4 bytes")))
                .collect())
        }
        TensorDType::F16 => {
            if !raw.len().is_multiple_of(2) {
                return Err("f16 tensor byte length is not 2-aligned".into());
            }
            Ok(raw
                .chunks_exact(2)
                .map(|chunk| half::f16::from_le_bytes(chunk.try_into().expect("2 bytes")).to_f32())
                .collect())
        }
    }
}

/// Convert f32 values to f16 bytes (little-endian).
pub fn f32_to_f16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&value| half::f16::from_f32(value).to_le_bytes())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unpadded_spec_file(header: &[u8], data: &[u8]) -> Vec<u8> {
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(data);
        bytes
    }

    #[test]
    fn round_trip_f16_and_determinism() {
        let a: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let b = f32_to_f16_bytes(&[0.5, -2.0, 3.25]);
        let tensors = vec![
            TensorData {
                name: "a",
                dtype: TensorDType::F32,
                shape: &[2, 2],
                bytes: &a,
            },
            TensorData {
                name: "b",
                dtype: TensorDType::F16,
                shape: &[3],
                bytes: &b,
            },
        ];
        let rev = vec![
            TensorData {
                name: "b",
                dtype: TensorDType::F16,
                shape: &[3],
                bytes: &b,
            },
            TensorData {
                name: "a",
                dtype: TensorDType::F32,
                shape: &[2, 2],
                bytes: &a,
            },
        ];
        let bytes = serialize(&tensors).unwrap();
        assert_eq!(bytes, serialize(&rev).unwrap());
        assert_eq!(bytes.len() % 8, 0);

        let views = deserialize(&bytes).unwrap();
        assert_eq!(
            tensor_f32(&bytes, &views[0].1).unwrap(),
            vec![1.0, 2.0, 3.0, 4.0]
        );
        for (got, exp) in tensor_f32(&bytes, &views[1].1)
            .unwrap()
            .into_iter()
            .zip([0.5, -2.0, 3.25])
        {
            assert!((got - exp).abs() < 1e-3);
        }

        // Size mismatch & corrupted/truncated buffers fail
        assert!(serialize(&[TensorData {
            name: "x",
            dtype: TensorDType::F32,
            shape: &[3],
            bytes: &[0; 4]
        }])
        .is_err());
        assert!(deserialize(&bytes[..bytes.len() - 5]).is_err());
        let mut bad = u64::MAX.to_le_bytes().to_vec();
        bad.extend_from_slice(&bytes);
        assert!(deserialize(&bad).is_err());
    }

    #[test]
    fn header_padding_unpadded_and_legacy_compat() {
        for name_len in 1..20usize {
            let name = format!("t{:0width$}", name_len, width = 3);
            let bytes = serialize(&[TensorData {
                name: &name,
                dtype: TensorDType::F32,
                shape: &[2],
                bytes: &[0; 8],
            }])
            .unwrap();
            let hlen = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
            assert_eq!((8 + hlen) % 8, 0);
            assert_eq!(
                tensor_f32(&bytes, &deserialize(&bytes).unwrap()[0].1).unwrap(),
                vec![0.0; 2]
            );
        }

        // Unpadded spec file reads data immediately after header
        let hdr = br#"{"x":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
        let data: Vec<u8> = [1.5f32, -2.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let unpadded = unpadded_spec_file(hdr, &data);
        let views = deserialize(&unpadded).unwrap();
        assert_eq!(views[0].1.data_offsets.0, 8 + hdr.len());
        assert_eq!(tensor_f32(&unpadded, &views[0].1).unwrap(), vec![1.5, -2.0]);

        // Legacy unaligned header padding must be spaces or zeros; junk fails
        let mut lhdr = br#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#.to_vec();
        while (8 + lhdr.len()).is_multiple_of(8) {
            lhdr.push(b' ');
        }
        let data_start = (8 + lhdr.len() + 7) & !7;
        let mut bytes = (lhdr.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(&lhdr);
        bytes.resize(data_start, b'#');
        bytes.extend_from_slice(&1.5f32.to_le_bytes());
        while !bytes.len().is_multiple_of(8) {
            bytes.push(0);
        }
        assert!(deserialize(&bytes).is_err());
        for filler in [b' ', 0u8] {
            bytes[8 + lhdr.len()..data_start].fill(filler);
            assert_eq!(
                tensor_f32(&bytes, &deserialize(&bytes).unwrap()[0].1).unwrap(),
                vec![1.5]
            );
        }
        bytes.extend_from_slice(&[0, 0xAB, 0xAB, 0xAB, 0xAB, 0xAB, 0xAB, 0xAB]);
        assert!(deserialize(&bytes).is_err());
    }

    #[test]
    fn metadata_entry_and_zero_element_tensors() {
        let hdr = br#"{"__metadata__":{"format":"pt"},"empty":{"dtype":"F32","shape":[0,4],"data_offsets":[0,0]},"x":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}}"#;
        let bytes = unpadded_spec_file(hdr, &half::f16::from_f32(0.5).to_le_bytes());
        let views = deserialize(&bytes).unwrap();
        assert_eq!(
            views.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(),
            ["empty", "x"]
        );
        assert!(tensor_f32(&bytes, &views[0].1).unwrap().is_empty());
        assert_eq!(tensor_f32(&bytes, &views[1].1).unwrap(), vec![0.5]);
        assert!(deserialize(&unpadded_spec_file(
            br#"{"__metadata__":{"format":1}}"#,
            &[]
        ))
        .is_err());
        assert!(deserialize(&unpadded_spec_file(
            br#"{"x":{"dtype":"F32","shape":[0],"data_offsets":[4,0]}}"#,
            &[0; 4]
        ))
        .is_err());
    }
}
