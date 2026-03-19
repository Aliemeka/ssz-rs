//! Tests focused on the **decoding** (deserialization) side of SSZ.
//!
//! Each test feeds raw bytes directly into `Deserialize::deserialize` and
//! asserts the resulting value or the specific error variant returned.
//! This keeps error-path and invalid-input coverage separate from the
//! encoding tests in `serializer.rs`.

use super::common::decode;
use crate::bitvec::BitVec;
use crate::deserializer::{Deserialize, DeserializationError, Deserializer};

// ─── Unsigned Integers ────────────────────────────────────────────────────────

#[test]
fn u8_decodes_from_single_byte() {
    assert_eq!(decode::<u8>(&[0x00]), 0);
    assert_eq!(decode::<u8>(&[0x01]), 1);
    assert_eq!(decode::<u8>(&[0xFF]), 255);
}

#[test]
fn u8_rejects_empty_input() {
    let err = u8::deserialize(&[]).unwrap_err();
    assert!(matches!(
        err,
        DeserializationError::NotEnoughInput { expected: 1, actual: 0 }
    ));
}

#[test]
fn u8_rejects_extra_bytes() {
    let err = u8::deserialize(&[0x01, 0x02]).unwrap_err();
    assert!(matches!(
        err,
        DeserializationError::TooMuchInput { expected: 1, actual: 2 }
    ));
}

#[test]
fn u16_decodes_little_endian() {
    // [0x02, 0x01] → 0x0102 = 258
    assert_eq!(decode::<u16>(&[0x02, 0x01]), 0x0102);
    // [0xFF, 0xFF] → u16::MAX
    assert_eq!(decode::<u16>(&[0xFF, 0xFF]), u16::MAX);
}

#[test]
fn u16_rejects_wrong_length() {
    assert!(matches!(
        u16::deserialize(&[0x01]).unwrap_err(),
        DeserializationError::NotEnoughInput { expected: 2, actual: 1 }
    ));
    assert!(matches!(
        u16::deserialize(&[0x01, 0x02, 0x03]).unwrap_err(),
        DeserializationError::TooMuchInput { expected: 2, actual: 3 }
    ));
}

#[test]
fn u32_decodes_little_endian() {
    // [0x04, 0x03, 0x02, 0x01] → 0x01020304
    assert_eq!(decode::<u32>(&[0x04, 0x03, 0x02, 0x01]), 0x01020304);
    assert_eq!(decode::<u32>(&[0xFF, 0xFF, 0xFF, 0xFF]), u32::MAX);
}

#[test]
fn u64_decodes_little_endian() {
    let bytes = [0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
    assert_eq!(decode::<u64>(&bytes), 1);
    let max_bytes = [0xFF; 8];
    assert_eq!(decode::<u64>(&max_bytes), u64::MAX);
}

#[test]
fn u128_decodes_little_endian() {
    let mut bytes = [0x00u8; 16];
    bytes[0] = 0x01;
    assert_eq!(decode::<u128>(&bytes), 1);
    assert_eq!(decode::<u128>(&[0xFF; 16]), u128::MAX);
}

// ─── Boolean ─────────────────────────────────────────────────────────────────

#[test]
fn bool_decodes_zero_as_false() {
    assert_eq!(decode::<bool>(&[0x00]), false);
}

#[test]
fn bool_decodes_one_as_true() {
    assert_eq!(decode::<bool>(&[0x01]), true);
}

#[test]
fn bool_rejects_any_byte_other_than_zero_or_one() {
    // Every value in 0x02..=0xFF must be rejected.
    for bad in [0x02u8, 0x10, 0x7F, 0xFF] {
        let err = bool::deserialize(&[bad]).unwrap_err();
        assert!(
            matches!(err, DeserializationError::InvalidByte(b) if b == bad),
            "expected InvalidByte({bad:#04x}), got something else"
        );
    }
}

// ─── Fixed-Size Vectors ([T; N]) ─────────────────────────────────────────────

#[test]
fn array_of_u8_decodes_from_concatenated_bytes() {
    // Four consecutive bytes → [u8; 4]
    let arr: [u8; 4] = decode(&[0x01, 0x02, 0x03, 0x04]);
    assert_eq!(arr, [1, 2, 3, 4]);
}

#[test]
fn array_of_u32_decodes_consecutive_le_values() {
    // [0x01,0x00,0x00,0x00, 0x02,0x00,0x00,0x00] → [1u32, 2u32]
    let arr: [u32; 2] = decode(&[0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00]);
    assert_eq!(arr, [1u32, 2u32]);
}

#[test]
fn array_rejects_input_too_short() {
    // [u32; 2] needs 8 bytes; only 4 supplied.
    let err = <[u32; 2]>::deserialize(&[0x01, 0x00, 0x00, 0x00]).unwrap_err();
    assert!(matches!(
        err,
        DeserializationError::NotEnoughInput { expected: 8, actual: 4 }
    ));
}

#[test]
fn array_rejects_input_too_long() {
    // [u8; 2] needs 2 bytes; 3 supplied.
    let err = <[u8; 2]>::deserialize(&[0x01, 0x02, 0x03]).unwrap_err();
    assert!(matches!(
        err,
        DeserializationError::TooMuchInput { expected: 2, actual: 3 }
    ));
}

// ─── Variable-Size Lists (Vec<T>) ─────────────────────────────────────────────

#[test]
fn vec_of_u8_decodes_all_bytes_as_elements() {
    let list: Vec<u8> = decode(&[0x0A, 0x14, 0x1E]);
    assert_eq!(list, [10, 20, 30]);
}

#[test]
fn vec_of_u32_infers_count_from_length() {
    // 8 bytes ÷ 4 bytes/u32 = 2 elements.
    let list: Vec<u32> = decode(&[0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00]);
    assert_eq!(list, [1u32, 2u32]);
}

#[test]
fn vec_rejects_length_not_multiple_of_element_size() {
    // 5 bytes is not a multiple of 4 (u32 size).
    let err = Vec::<u32>::deserialize(&[0x01, 0x02, 0x03, 0x04, 0x05]).unwrap_err();
    assert!(matches!(err, DeserializationError::InvalidData(_)));
}

#[test]
fn vec_of_variable_elements_decodes_offset_table() {
    // Encoding of [ [0xAA, 0xBB], [0xCC] ]:
    //   offset_0=8, offset_1=10, then data: AA BB CC
    let bytes = [0x08, 0x00, 0x00, 0x00, 0x0A, 0x00, 0x00, 0x00, 0xAA, 0xBB, 0xCC];
    let list: Vec<Vec<u8>> = decode(&bytes);
    assert_eq!(list, [vec![0xAAu8, 0xBB], vec![0xCC]]);
}

#[test]
fn vec_of_variable_elements_rejects_decreasing_offsets() {
    // offset_0=8, offset_1=7 — not strictly increasing → error.
    let bad = [
        0x08, 0x00, 0x00, 0x00, // offset_0 = 8
        0x07, 0x00, 0x00, 0x00, // offset_1 = 7 (must be > 8 — invalid)
        0xAA, 0xBB, 0xCC,
    ];
    let err = Vec::<Vec<u8>>::deserialize(&bad).unwrap_err();
    assert!(matches!(err, DeserializationError::OffsetNotIncreasing { .. }));
}

#[test]
fn empty_vec_decodes_from_empty_bytes() {
    let list: Vec<u64> = decode(&[]);
    assert!(list.is_empty());
}

// ─── Bit Vectors (BitVec<N>) ──────────────────────────────────────────────────

#[test]
fn bitvec_decodes_packed_bits() {
    // 0b1000_0001: bit 0 and bit 7 are set.
    let bv: BitVec<8> = decode(&[0b1000_0001]);
    assert!(bv.get(0));
    assert!(!bv.get(1));
    assert!(bv.get(7));
}

#[test]
fn bitvec_decodes_multi_byte() {
    // [0x01, 0x01]: bit 0 and bit 8 are set.
    let bv: BitVec<16> = decode(&[0x01, 0x01]);
    assert!(bv.get(0));
    assert!(bv.get(8));
    assert!(!bv.get(1));
    assert!(!bv.get(9));
}

#[test]
fn bitvec_rejects_nonzero_padding_bits() {
    // BitVec<3> uses only 3 bits of one byte; bits 3–7 must be zero.
    // 0b0001_0001 has bit 4 set — invalid.
    let err = BitVec::<3>::deserialize(&[0b0001_0001]).unwrap_err();
    assert!(matches!(err, DeserializationError::InvalidByte(_)));
}

#[test]
fn bitvec_rejects_too_few_bytes() {
    // BitVec<16> needs 2 bytes; only 1 supplied.
    let err = BitVec::<16>::deserialize(&[0x01]).unwrap_err();
    assert!(matches!(
        err,
        DeserializationError::NotEnoughInput { expected: 2, actual: 1 }
    ));
}

#[test]
fn bitvec_rejects_too_many_bytes() {
    // BitVec<8> needs exactly 1 byte; 2 supplied.
    let err = BitVec::<8>::deserialize(&[0x00, 0x00]).unwrap_err();
    assert!(matches!(
        err,
        DeserializationError::TooMuchInput { expected: 1, actual: 2 }
    ));
}

// ─── Deserializer (Composite Helper) ─────────────────────────────────────────

#[test]
fn deserializer_fixed_composite_splits_into_elements() {
    // 8 bytes → two u32 values.
    let input = [0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00];
    let result = Deserializer::deserialize_fixed_composite::<u32>(&input).unwrap();
    assert_eq!(result, [1u32, 2u32]);
}

#[test]
fn deserializer_fixed_composite_rejects_unaligned_input() {
    // 5 bytes is not divisible by sizeof(u32)=4.
    let err = Deserializer::deserialize_fixed_composite::<u32>(&[0; 5]).unwrap_err();
    assert!(matches!(
        err,
        DeserializationError::OffsetNotMultipleOfLength(_)
    ));
}

#[test]
fn deserializer_variable_composite_decodes_offset_table() {
    // Same encoding as the Vec<Vec<u8>> test above.
    let bytes = [0x08, 0x00, 0x00, 0x00, 0x0A, 0x00, 0x00, 0x00, 0xAA, 0xBB, 0xCC];
    let result = Deserializer::deserialize_variable_composite::<Vec<u8>>(&bytes).unwrap();
    assert_eq!(result, [vec![0xAAu8, 0xBB], vec![0xCC]]);
}
