//! Fixed-length bit vector for SSZ encoding.
//!
//! A [`BitVec<N>`] stores exactly `N` bits in `ceil(N / 8)` bytes, packed
//! least-significant-bit first. This matches the SSZ `Bitvector[N]` type.
//!
//! ## Bit packing layout
//! ```text
//! Bit index:  0  1  2  3  4  5  6  7   8  9  10 …
//! Byte:       ────────── byte 0 ──────────   ─ byte 1 ─ …
//! Bit within byte (LSB=0):
//!             b0 b1 b2 b3 b4 b5 b6 b7  b8 b9 b10 …
//! ```
//! In other words, bit `i` lives at **bit position `i % 8`** (counting from
//! the LSB) of **byte `i / 8`**.
//!
//! ## Example
//! ```
//! use ssz_rs::BitVec;
//!
//! let mut bv = BitVec::<16>::new();
//! bv.set(0, true);   // byte 0 = 0b0000_0001
//! bv.set(9, true);   // byte 1 = 0b0000_0010
//! assert!(bv.get(0));
//! assert!(bv.get(9));
//! assert!(!bv.get(1));
//! ```

use crate::deserializer::{Deserialize, DeserializationError};
use crate::serializer::{Serialize, SerializationError};
use crate::Serializable;

// ─── Type Definition ──────────────────────────────────────────────────────────

/// A fixed-length bit vector of exactly `N` bits, following the SSZ
/// `Bitvector[N]` encoding.
///
/// - Bits are numbered `0 … N-1`.
/// - Internally stored as a `Vec<u8>` of exactly `ceil(N / 8)` bytes.
/// - Unused bits in the final byte are always kept as zero.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitVec<const N: usize> {
    /// Packed byte storage.
    /// Invariant: `data.len() == Self::BYTE_LEN` and all padding bits are 0.
    data: Vec<u8>,
}

impl<const N: usize> BitVec<N> {
    /// Number of bytes needed to hold `N` bits (ceiling division by 8).
    ///
    /// `BYTE_LEN = ceil(N / 8) = (N + 7) / 8`
    pub const BYTE_LEN: usize = (N + 7) / 8;

    /// Create a new `BitVec<N>` with all `N` bits set to `false` (zero).
    pub fn new() -> Self {
        Self {
            data: vec![0u8; Self::BYTE_LEN],
        }
    }

    /// Set the bit at position `index` to `value`.
    ///
    /// Bit `index` lives at bit position `index % 8` (from the LSB) of
    /// byte `index / 8`.
    ///
    /// # Panics
    /// Panics if `index >= N`.
    pub fn set(&mut self, index: usize, value: bool) {
        assert!(
            index < N,
            "bit index {index} is out of range for BitVec<{N}>"
        );

        let byte_idx = index / 8; // which byte holds this bit
        let bit_pos = index % 8; // which bit within that byte (0 = LSB)

        if value {
            // OR with a mask that has only the target bit set.
            self.data[byte_idx] |= 1 << bit_pos;
        } else {
            // AND with the bitwise-NOT of the mask to clear just that bit.
            self.data[byte_idx] &= !(1 << bit_pos);
        }
    }

    /// Read the bit at position `index`.
    ///
    /// Returns `true` if the bit is set, `false` if it is clear.
    ///
    /// # Panics
    /// Panics if `index >= N`.
    pub fn get(&self, index: usize) -> bool {
        assert!(
            index < N,
            "bit index {index} is out of range for BitVec<{N}>"
        );

        let byte_idx = index / 8;
        let bit_pos = index % 8;

        // Shift the target bit down to position 0 and mask away everything else.
        (self.data[byte_idx] >> bit_pos) & 1 == 1
    }

    /// Construct a `BitVec<N>` from a slice of booleans.
    ///
    /// The slice must contain exactly `N` elements, where `bits[i]` sets bit `i`.
    ///
    /// # Panics
    /// Panics if `bits.len() != N`.
    pub fn from_bools(bits: &[bool]) -> Self {
        assert_eq!(
            bits.len(),
            N,
            "expected exactly {N} booleans, got {}",
            bits.len()
        );

        let mut bv = Self::new();
        for (i, &bit) in bits.iter().enumerate() {
            bv.set(i, bit);
        }
        bv
    }

    /// Return an iterator over all `N` bits in index order (0 → N-1).
    pub fn iter(&self) -> impl Iterator<Item = bool> + '_ {
        (0..N).map(move |i| self.get(i))
    }

    /// Return the raw byte slice backing this bit vector.
    ///
    /// The length is always [`Self::BYTE_LEN`] bytes.
    pub fn as_bytes(&self) -> &[u8] {
        &self.data
    }
}

impl<const N: usize> Default for BitVec<N> {
    fn default() -> Self {
        Self::new()
    }
}

// ─── SSZ Serialize ────────────────────────────────────────────────────────────
//
// A Bitvector[N] serializes to exactly ceil(N/8) bytes. The bits are packed
// LSB-first within each byte, and any unused bits in the last byte are zero.

impl<const N: usize> Serialize for BitVec<N> {
    fn serialize(&self, buffer: &mut Vec<u8>) -> Result<usize, SerializationError> {
        // The internal `data` field already has the correct packed representation.
        buffer.extend_from_slice(&self.data);
        Ok(Self::BYTE_LEN)
    }
}

// ─── SSZ Deserialize ──────────────────────────────────────────────────────────
//
// Decoding validates that:
//   1. The input is exactly ceil(N/8) bytes long.
//   2. Any bits in the final byte beyond position (N-1) % 8 are zero.

impl<const N: usize> Deserialize for BitVec<N> {
    fn deserialize(encoded_input: &[u8]) -> Result<Self, DeserializationError> {
        // ── Length check ──────────────────────────────────────────────────────
        if encoded_input.len() < Self::BYTE_LEN {
            return Err(DeserializationError::NotEnoughInput {
                expected: Self::BYTE_LEN,
                actual: encoded_input.len(),
            });
        }
        if encoded_input.len() > Self::BYTE_LEN {
            return Err(DeserializationError::TooMuchInput {
                expected: Self::BYTE_LEN,
                actual: encoded_input.len(),
            });
        }

        // ── Padding-bits check ────────────────────────────────────────────────
        //
        // If N is not a multiple of 8, the last byte has `8 - (N % 8)` unused
        // high bits that must all be zero. A non-zero padding bit would mean
        // the sender was transmitting more information than the type allows.
        let remainder = N % 8;
        if remainder != 0 && Self::BYTE_LEN > 0 {
            let last_byte = encoded_input[Self::BYTE_LEN - 1];

            // Build a mask with 1s in every bit position that must be zero.
            // Example: N=10, remainder=2 → valid bits are [0,1], mask = 0b1111_1100
            let unused_mask: u8 = !((1u8 << remainder) - 1);

            if last_byte & unused_mask != 0 {
                return Err(DeserializationError::InvalidByte(last_byte));
            }
        }

        Ok(Self {
            data: encoded_input.to_vec(),
        })
    }
}

// ─── Serializable ─────────────────────────────────────────────────────────────

impl<const N: usize> Serializable for BitVec<N> {
    /// A `Bitvector[N]` is always fixed-size: it always encodes to exactly
    /// `ceil(N / 8)` bytes, regardless of which bits are set.
    fn is_variable_size() -> bool {
        false
    }

    /// The serialized byte length is always `ceil(N / 8)`.
    fn size_hint() -> usize {
        Self::BYTE_LEN
    }
}
