//! Tests focused on the **encoding** (serialization) side of SSZ.
//!
//! Each test asserts the exact byte layout produced by `Serialize::serialize`
//! to confirm compliance with the SSZ specification. Round-trip checks are
//! included where useful but the primary concern here is the output bytes.

use super::common::{encode, round_trip};
use crate::bitvec::BitVec;

// ─── Unsigned Integers ────────────────────────────────────────────────────────

#[test]
fn u8_encodes_as_single_byte() {
    assert_eq!(encode(&0u8), [0x00]);
    assert_eq!(encode(&1u8), [0x01]);
    assert_eq!(encode(&255u8), [0xFF]);
    round_trip(42u8);
}

#[test]
fn u16_encodes_little_endian() {
    // 0x0102 → low byte first → [0x02, 0x01]
    assert_eq!(encode(&0x0102u16), [0x02, 0x01]);
    // 300 = 0x012C → [0x2C, 0x01]
    assert_eq!(encode(&300u16), [0x2C, 0x01]);
    round_trip(u16::MAX);
}

#[test]
fn u32_encodes_little_endian() {
    // 0x01020304 → [0x04, 0x03, 0x02, 0x01]
    assert_eq!(encode(&0x01020304u32), [0x04, 0x03, 0x02, 0x01]);
    round_trip(0u32);
    round_trip(u32::MAX);
}

#[test]
fn u64_encodes_little_endian() {
    // 1u64 in 8-byte LE → only the first byte is 0x01
    assert_eq!(
        encode(&1u64),
        [0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]
    );
    round_trip(u64::MAX);
}

#[test]
fn u128_encodes_little_endian() {
    let bytes = encode(&1u128);
    assert_eq!(bytes.len(), 16);
    assert_eq!(bytes[0], 0x01);
    // All remaining bytes must be zero for the value 1.
    assert!(bytes[1..].iter().all(|&b| b == 0x00));
    round_trip(u128::MAX);
}

// ─── Boolean ─────────────────────────────────────────────────────────────────

#[test]
fn bool_encodes_as_single_byte() {
    // SSZ spec: true → 0x01, false → 0x00
    assert_eq!(encode(&true), [0x01]);
    assert_eq!(encode(&false), [0x00]);
    round_trip(true);
    round_trip(false);
}

// ─── Fixed-Size Vectors ([T; N]) ─────────────────────────────────────────────

#[test]
fn array_of_u8_concatenates_elements() {
    // Fixed-size elements are simply laid out consecutively — no offset table.
    let arr: [u8; 4] = [1, 2, 3, 4];
    assert_eq!(encode(&arr), [1, 2, 3, 4]);
    round_trip(arr);
}

#[test]
fn array_of_u32_concatenates_le_elements() {
    // [1u32, 2u32] → 4 bytes each in LE, back to back
    let arr: [u32; 2] = [1, 2];
    assert_eq!(
        encode(&arr),
        [0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00]
    );
    round_trip(arr);
}

#[test]
fn empty_array_produces_zero_bytes() {
    let arr: [u64; 0] = [];
    assert_eq!(encode(&arr), [] as [u8; 0]);
}

// ─── Variable-Size Lists (Vec<T>) ─────────────────────────────────────────────

#[test]
fn vec_of_fixed_size_elements_concatenates() {
    // Vec<u8>: T is fixed-size, so no offset table — just the bytes.
    let list: Vec<u8> = vec![10, 20, 30];
    assert_eq!(encode(&list), [10, 20, 30]);
    round_trip(list);
}

#[test]
fn vec_of_variable_size_elements_uses_offset_table() {
    // Vec<Vec<u8>>: inner lists are variable-size, so the outer list writes
    // a 4-byte offset per element before the element data.
    //
    // Input:  [ [0xAA, 0xBB], [0xCC] ]
    // Offset table size = 2 elements × 4 bytes = 8 bytes.
    // offset_0 = 8  (data_0 starts immediately after the table)
    // offset_1 = 10 (data_0 is 2 bytes long → 8 + 2 = 10)
    // Data:     AA BB CC
    //
    // Final: [08,00,00,00, 0A,00,00,00, AA,BB, CC]
    let list: Vec<Vec<u8>> = vec![vec![0xAA, 0xBB], vec![0xCC]];
    assert_eq!(
        encode(&list),
        [
            0x08, 0x00, 0x00, 0x00, 0x0A, 0x00, 0x00, 0x00, 0xAA, 0xBB, 0xCC
        ]
    );
    round_trip(list);
}

#[test]
fn empty_vec_produces_zero_bytes() {
    let list: Vec<u64> = vec![];
    assert_eq!(encode(&list), [] as [u8; 0]);
}

#[test]
fn vec_single_element_encodes_element_directly() {
    // A single-element list with fixed-size T has no offset table.
    let list: Vec<u32> = vec![0xDEAD_BEEF];
    assert_eq!(encode(&list), [0xEF, 0xBE, 0xAD, 0xDE]);
    round_trip(list);
}

// ─── Bit Vectors (BitVec<N>) ──────────────────────────────────────────────────

#[test]
fn bitvec_all_zeros_encodes_to_zero_bytes() {
    // A zero-initialized BitVec<8> is one byte of all zeros.
    let bv = BitVec::<8>::new();
    assert_eq!(encode(&bv), [0x00]);
}

#[test]
fn bitvec_bits_packed_lsb_first() {
    // Bit 0 → LSB of byte 0; bit 7 → MSB of byte 0.
    let mut bv = BitVec::<8>::new();
    bv.set(0, true); // 0b0000_0001
    bv.set(7, true); // 0b1000_0001
    assert_eq!(encode(&bv), [0b1000_0001]);
}

#[test]
fn bitvec_multi_byte_layout() {
    // BitVec<16>: bit 0 → LSB of byte 0, bit 8 → LSB of byte 1.
    let mut bv = BitVec::<16>::new();
    bv.set(0, true);
    bv.set(8, true);
    assert_eq!(encode(&bv), [0x01, 0x01]);
    round_trip(bv);
}

#[test]
fn bitvec_non_byte_aligned_size() {
    // BitVec<10> needs ceil(10/8) = 2 bytes.
    // Bit 9 lives at position 9 % 8 = 1 of byte 1 → byte 1 = 0b0000_0010.
    let mut bv = BitVec::<10>::new();
    bv.set(9, true);
    assert_eq!(encode(&bv), [0x00, 0x02]);
    round_trip(bv);
}

#[test]
fn bitvec_from_bools_round_trip() {
    let bits = [true, false, true, true, false, false, true, false];
    let bv = BitVec::<8>::from_bools(&bits);
    for (i, &expected) in bits.iter().enumerate() {
        assert_eq!(bv.get(i), expected, "bit {i} mismatch");
    }
    round_trip(bv);
}

// ─── Serializer (Composite Builder) ──────────────────────────────────────────

#[test]
fn serializer_all_fixed_fields() {
    use crate::serializer::Serializer;

    // Two fixed-size fields: u8(42) then u32(7).
    // Expected: [2A, 07,00,00,00]
    let mut s = Serializer::default();
    s.with_element(&42u8).unwrap();
    s.with_element(&7u32).unwrap();

    let mut buf = Vec::new();
    s.serialize(&mut buf).unwrap();

    assert_eq!(buf, [0x2A, 0x07, 0x00, 0x00, 0x00]);
}

#[test]
fn serializer_mixed_fixed_and_variable_fields() {
    use crate::serializer::Serializer;

    // u32(1) [fixed] + Vec<u8>[0x01, 0x02, 0x03] [variable].
    //
    // Fixed section: 4 bytes (u32) + 4 bytes (offset slot) = 8 bytes.
    // Offset value = 8 (variable data starts right after fixed section).
    // Variable section: [0x01, 0x02, 0x03].
    //
    // Expected: [01,00,00,00, 08,00,00,00, 01,02,03]
    let mut s = Serializer::default();
    s.with_element(&1u32).unwrap();
    s.with_element(&vec![0x01u8, 0x02, 0x03]).unwrap();

    let mut buf = Vec::new();
    s.serialize(&mut buf).unwrap();

    assert_eq!(
        buf,
        [
            0x01, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03
        ]
    );
}
