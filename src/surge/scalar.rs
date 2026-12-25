//! Read and write one scalar in a safetensors payload.

use crate::error::{KalwsError, Result};

pub(super) fn read_scalar(dtype: safetensors::Dtype, data: &[u8], index: usize) -> Result<f32> {
    match dtype {
        safetensors::Dtype::F32 => {
            let b = &data[index * 4..index * 4 + 4];
            Ok(f32::from_le_bytes(b.try_into().unwrap()))
        }
        safetensors::Dtype::BF16 => {
            let b = &data[index * 2..index * 2 + 2];
            let bits = u16::from_le_bytes(b.try_into().unwrap());
            Ok(bf16_to_f32(bits))
        }
        safetensors::Dtype::F16 => {
            let b = &data[index * 2..index * 2 + 2];
            let bits = u16::from_le_bytes(b.try_into().unwrap());
            Ok(half::f16::from_bits(bits).to_f32())
        }
        other => Err(KalwsError::msg(format!("unsupported dtype {other:?}"))),
    }
}

pub(super) fn write_scalar(
    dtype: safetensors::Dtype,
    data: &mut [u8],
    index: usize,
    value: f32,
) -> Result<()> {
    match dtype {
        safetensors::Dtype::F32 => {
            data[index * 4..index * 4 + 4].copy_from_slice(&value.to_le_bytes());
        }
        safetensors::Dtype::BF16 => {
            let bits = f32_to_bf16(value);
            data[index * 2..index * 2 + 2].copy_from_slice(&bits.to_le_bytes());
        }
        safetensors::Dtype::F16 => {
            let bits = half::f16::from_f32(value).to_bits();
            data[index * 2..index * 2 + 2].copy_from_slice(&bits.to_le_bytes());
        }
        other => return Err(KalwsError::msg(format!("unsupported dtype {other:?}"))),
    }
    Ok(())
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn f32_to_bf16(value: f32) -> u16 {
    // Round to nearest even, same rule as the CSAIL logs.
    let u = value.to_bits();
    let lsb = (u >> 16) & 1;
    let rounded = u + 0x7FFF + lsb;
    (rounded >> 16) as u16
}
