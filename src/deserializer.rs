//! SSZ deserialization primitives.
//!
//! This module provides the [`Deserialize`] trait and concrete implementations
//! for all SSZ-supported types, as well as the [`Deserializer`] helper for
//! decoding composite (multi-field) SSZ values.
//!
//! ## SSZ decoding rules implemented here
//! - **Unsigned integers** (u8–u128): little-endian, fixed-width.
//! - **Booleans**: single byte — `0x01` → `true`, `0x00` → `false`.
//! - **Fixed-size vectors** (`[T; N]`): reads N consecutive fixed-width elements,
//!   or parses an N-entry offset table for variable-size elements.
//! - **Variable-size lists** (`Vec<T>`): infers element count from input length
//!   (fixed-size T) or from the first offset (variable-size T).

use std::fmt::{Display, Formatter, Result as FmtResult};

use crate::serializer::OFFSET_BYTE_LENGTH;
use crate::Serializable;

// ─── Error Type ───────────────────────────────────────────────────────────────

/// Errors that can occur during SSZ deserialization.
#[derive(Debug)]
pub enum DeserializationError {
    /// The input slice is shorter than the type requires.
    NotEnoughInput { expected: usize, actual: usize },

    /// The input slice is longer than what the type consumes.
    TooMuchInput { expected: usize, actual: usize },

    /// A byte value was encountered that the type does not accept
    /// (e.g., a bool byte that is neither 0x00 nor 0x01).
    InvalidByte(u8),

    /// The data is structurally malformed.
    InvalidData(String),

    /// The type is not supported for deserialization.
    InvalidType(String),

    /// An offset value is not a multiple of the element size (for fixed-size
    /// element slices, the first offset must equal N * OFFSET_BYTE_LENGTH).
    OffsetNotMultipleOfLength(usize),

    /// Offsets in the offset table must be strictly increasing; this one was not.
    OffsetNotIncreasing { start: usize, end: usize },

    /// A required offset is absent from the input.
    MissingOffset,

    /// No matching variant was found (reserved for union types).
    NoMatchingVariant,
}

impl Display for DeserializationError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            DeserializationError::NotEnoughInput { expected, actual } => write!(
                f,
                "not enough input: expected at least {expected} bytes, got {actual}"
            ),
            DeserializationError::TooMuchInput { expected, actual } => write!(
                f,
                "too much input: expected at most {expected} bytes, got {actual}"
            ),
            DeserializationError::InvalidByte(byte) => {
                write!(f, "invalid byte: {byte:#04x}")
            }
            DeserializationError::InvalidData(msg) => write!(f, "invalid data: {msg}"),
            DeserializationError::InvalidType(msg) => write!(f, "unsupported type: {msg}"),
            DeserializationError::OffsetNotMultipleOfLength(offset) => write!(
                f,
                "offset {offset} is not a multiple of the element size"
            ),
            DeserializationError::OffsetNotIncreasing { start, end } => write!(
                f,
                "offsets must be strictly increasing, but {end} follows {start}"
            ),
            DeserializationError::MissingOffset => {
                write!(f, "missing offset for variable-length data")
            }
            DeserializationError::NoMatchingVariant => {
                write!(f, "no matching variant found for the given input")
            }
        }
    }
}

impl std::error::Error for DeserializationError {}

// ─── Core Trait ───────────────────────────────────────────────────────────────

/// The core SSZ deserialization trait.
///
/// Implementors read their SSZ encoding from `encoded_input` and return a
/// fully constructed value on success.
pub trait Deserialize {
    fn deserialize(encoded_input: &[u8]) -> Result<Self, DeserializationError>
    where
        Self: Sized;
}

// ─── Unsigned Integer Implementations ────────────────────────────────────────
//
// Each integer type has a fixed, known byte width. We verify the input is
// exactly that wide and then interpret it as a little-endian integer.

/// Deserialize a `u8` from a single byte.
impl Deserialize for u8 {
    fn deserialize(encoded_input: &[u8]) -> Result<Self, DeserializationError> {
        // u8 is exactly 1 byte.
        require_exact_len(encoded_input, 1)?;
        Ok(encoded_input[0])
    }
}

/// Deserialize a `u16` from 2 little-endian bytes.
impl Deserialize for u16 {
    fn deserialize(encoded_input: &[u8]) -> Result<Self, DeserializationError> {
        require_exact_len(encoded_input, 2)?;
        // from_le_bytes reads the bytes as [low, high] and reconstructs the value.
        Ok(u16::from_le_bytes(encoded_input.try_into().unwrap()))
    }
}

/// Deserialize a `u32` from 4 little-endian bytes.
impl Deserialize for u32 {
    fn deserialize(encoded_input: &[u8]) -> Result<Self, DeserializationError> {
        require_exact_len(encoded_input, 4)?;
        Ok(u32::from_le_bytes(encoded_input.try_into().unwrap()))
    }
}

/// Deserialize a `u64` from 8 little-endian bytes.
impl Deserialize for u64 {
    fn deserialize(encoded_input: &[u8]) -> Result<Self, DeserializationError> {
        require_exact_len(encoded_input, 8)?;
        Ok(u64::from_le_bytes(encoded_input.try_into().unwrap()))
    }
}

/// Deserialize a `u128` from 16 little-endian bytes.
impl Deserialize for u128 {
    fn deserialize(encoded_input: &[u8]) -> Result<Self, DeserializationError> {
        require_exact_len(encoded_input, 16)?;
        Ok(u128::from_le_bytes(encoded_input.try_into().unwrap()))
    }
}

// ─── Boolean Implementation ───────────────────────────────────────────────────
//
// The SSZ spec allows exactly two byte values for booleans:
//   0x00 → false
//   0x01 → true
// Any other value is considered invalid.

/// Deserialize a `bool` from a single byte (`0x00` or `0x01`).
impl Deserialize for bool {
    fn deserialize(encoded_input: &[u8]) -> Result<Self, DeserializationError> {
        require_exact_len(encoded_input, 1)?;
        match encoded_input[0] {
            0x00 => Ok(false),
            0x01 => Ok(true),
            // Any value other than 0x00 or 0x01 is a protocol violation.
            other => Err(DeserializationError::InvalidByte(other)),
        }
    }
}

// ─── Fixed-Size Vector (Array) Implementation ─────────────────────────────────
//
// A `[T; N]` must be decoded from exactly N serialized elements.
//
//   • Fixed-size T: input must be exactly N * T::size_hint() bytes; split into
//     N equal chunks and deserialize each.
//   • Variable-size T: parse an N-entry offset table, then slice the data
//     section for each element using consecutive offsets as boundaries.

/// Deserialize a fixed-size array `[T; N]`.
impl<T: Serializable, const N: usize> Deserialize for [T; N] {
    fn deserialize(encoded_input: &[u8]) -> Result<Self, DeserializationError> {
        let elements: Vec<T> = if T::is_variable_size() {
            // Variable-size elements: parse offset table, then decode each slice.
            deserialize_variable_slice(encoded_input, Some(N))?
        } else {
            // Fixed-size elements: input must be exactly N * element_size bytes.
            let element_size = T::size_hint();
            let expected_len = N * element_size;

            if encoded_input.len() < expected_len {
                return Err(DeserializationError::NotEnoughInput {
                    expected: expected_len,
                    actual: encoded_input.len(),
                });
            }
            if encoded_input.len() > expected_len {
                return Err(DeserializationError::TooMuchInput {
                    expected: expected_len,
                    actual: encoded_input.len(),
                });
            }

            // Decode each fixed-width chunk as one element.
            encoded_input
                .chunks(element_size)
                .map(T::deserialize)
                .collect::<Result<Vec<T>, _>>()?
        };

        // Convert the Vec<T> into a [T; N].
        // This can only fail if the count is wrong, which we've already validated.
        elements.try_into().map_err(|v: Vec<T>| {
            DeserializationError::InvalidData(format!(
                "expected {N} elements, got {}",
                v.len()
            ))
        })
    }
}

// ─── Variable-Size List (Vec) Implementation ──────────────────────────────────
//
// A `Vec<T>` can hold any number of elements.
//
//   • Fixed-size T: the element count is inferred from
//     `input.len() / T::size_hint()`.
//   • Variable-size T: the element count is inferred from the first offset
//     (first_offset / OFFSET_BYTE_LENGTH).

/// Deserialize a variable-length list `Vec<T>`.
impl<T: Serializable> Deserialize for Vec<T> {
    fn deserialize(encoded_input: &[u8]) -> Result<Self, DeserializationError> {
        if T::is_variable_size() {
            // Variable-size elements: delegate to the offset-table parser.
            deserialize_variable_slice(encoded_input, None)
        } else {
            // Fixed-size elements: divide the input into equal-width chunks.
            let element_size = T::size_hint();

            if element_size == 0 || encoded_input.is_empty() {
                return Ok(Vec::new());
            }

            // The input length must be an exact multiple of the element size.
            if encoded_input.len() % element_size != 0 {
                return Err(DeserializationError::InvalidData(format!(
                    "input length {} is not a multiple of element size {element_size}",
                    encoded_input.len()
                )));
            }

            // Decode each chunk as one element and collect.
            encoded_input
                .chunks(element_size)
                .map(T::deserialize)
                .collect()
        }
    }
}

// ─── Variable-Slice Deserialization Helper ────────────────────────────────────

/// Decode a sequence of variable-size elements from an SSZ offset-encoded slice.
///
/// # Layout expected
/// ```text
/// [ offset_0 (4B LE) | offset_1 (4B LE) | … | data_0 | data_1 | … ]
/// ```
/// The first offset implicitly gives the number of elements:
/// `num_elements = first_offset / OFFSET_BYTE_LENGTH`.
///
/// Each `data_i` occupies `offset_{i+1} - offset_i` bytes (or to end of input
/// for the last element).
///
/// # Parameters
/// - `encoded_input`: the full byte slice to decode from.
/// - `expected_count`: if `Some(n)`, validates that exactly `n` elements are
///   present in the offset table. If `None`, any count is accepted.
fn deserialize_variable_slice<T: Serializable>(
    encoded_input: &[u8],
    expected_count: Option<usize>,
) -> Result<Vec<T>, DeserializationError> {
    // ── Empty input ───────────────────────────────────────────────────────────
    if encoded_input.is_empty() {
        if let Some(n) = expected_count {
            if n != 0 {
                return Err(DeserializationError::NotEnoughInput {
                    expected: n * OFFSET_BYTE_LENGTH,
                    actual: 0,
                });
            }
        }
        return Ok(Vec::new());
    }

    // ── Read the first offset to determine the element count ─────────────────
    //
    // The first offset equals the total size of the offset table
    // (num_elements × OFFSET_BYTE_LENGTH), so:
    //   num_elements = first_offset / OFFSET_BYTE_LENGTH
    if encoded_input.len() < OFFSET_BYTE_LENGTH {
        return Err(DeserializationError::NotEnoughInput {
            expected: OFFSET_BYTE_LENGTH,
            actual: encoded_input.len(),
        });
    }

    let first_offset = u32::from_le_bytes(
        encoded_input[..OFFSET_BYTE_LENGTH]
            .try_into()
            .expect("slice has exactly 4 bytes"),
    ) as usize;

    // The first offset must be a multiple of the offset entry width.
    if first_offset % OFFSET_BYTE_LENGTH != 0 {
        return Err(DeserializationError::OffsetNotMultipleOfLength(first_offset));
    }

    let num_elements = first_offset / OFFSET_BYTE_LENGTH;

    // Validate against expected count if one was supplied.
    if let Some(expected) = expected_count {
        if num_elements != expected {
            return Err(DeserializationError::InvalidData(format!(
                "expected {expected} elements (offset table = {} bytes), \
                 but first_offset implies {num_elements}",
                expected * OFFSET_BYTE_LENGTH
            )));
        }
    }

    // ── Parse the full offset table ───────────────────────────────────────────
    if encoded_input.len() < first_offset {
        return Err(DeserializationError::NotEnoughInput {
            expected: first_offset,
            actual: encoded_input.len(),
        });
    }

    let mut offsets = Vec::with_capacity(num_elements);
    for i in 0..num_elements {
        let start = i * OFFSET_BYTE_LENGTH;
        let end = start + OFFSET_BYTE_LENGTH;

        // Safety: we already verified encoded_input.len() >= first_offset,
        // and all iterations stay within [0, first_offset).
        let offset = u32::from_le_bytes(
            encoded_input[start..end]
                .try_into()
                .expect("slice has exactly 4 bytes"),
        ) as usize;

        // Offsets must be strictly increasing (each element has non-zero size).
        if i > 0 && offset <= offsets[i - 1] {
            return Err(DeserializationError::OffsetNotIncreasing {
                start: offsets[i - 1],
                end: offset,
            });
        }

        // Each offset must be a valid position within the input.
        if offset > encoded_input.len() {
            return Err(DeserializationError::InvalidData(format!(
                "offset {offset} exceeds input length {}",
                encoded_input.len()
            )));
        }

        offsets.push(offset);
    }

    // ── Decode each element using its offset-bounded slice ───────────────────
    let mut elements = Vec::with_capacity(num_elements);
    for i in 0..num_elements {
        // The element's data spans [offset_i, offset_{i+1}).
        // For the last element it spans [offset_{N-1}, end_of_input).
        let start = offsets[i];
        let end = if i + 1 < num_elements {
            offsets[i + 1]
        } else {
            encoded_input.len()
        };

        elements.push(T::deserialize(&encoded_input[start..end])?);
    }

    Ok(elements)
}

// ─── Deserializer (Composite Helper) ─────────────────────────────────────────
//
// The `Deserializer` struct provides utility methods for decoding sequences
// that appear as part of larger composite SSZ types (e.g., struct fields).

/// Utility for decoding sequences inside composite SSZ values.
pub struct Deserializer;

impl Deserializer {
    /// Decode a fixed-size homogeneous sequence where T is a fixed-width type.
    ///
    /// The input must be an exact multiple of `T::size_hint()` bytes.
    /// Each `T::size_hint()`-byte chunk is decoded as one element.
    pub fn deserialize_fixed_composite<T: Serializable>(
        encoded_input: &[u8],
    ) -> Result<Vec<T>, DeserializationError> {
        // Element size must be known ahead of time for this method.
        let element_size = T::size_hint();
        if element_size == 0 {
            return Err(DeserializationError::InvalidType(
                "element type reports size_hint() == 0; use deserialize_variable_composite instead"
                    .into(),
            ));
        }

        // The input must align perfectly to element boundaries.
        if encoded_input.len() % element_size != 0 {
            return Err(DeserializationError::OffsetNotMultipleOfLength(
                encoded_input.len(),
            ));
        }

        // Decode each chunk.
        encoded_input
            .chunks(element_size)
            .map(T::deserialize)
            .collect()
    }

    /// Decode a variable-size homogeneous sequence using an SSZ offset table.
    ///
    /// The first offset determines how many elements are present; subsequent
    /// offsets delimit each element's data.
    pub fn deserialize_variable_composite<T: Serializable>(
        encoded_input: &[u8],
    ) -> Result<Vec<T>, DeserializationError> {
        deserialize_variable_slice(encoded_input, None)
    }
}

// ─── Private Helpers ──────────────────────────────────────────────────────────

/// Verify that `slice` is exactly `expected` bytes long.
///
/// Returns `NotEnoughInput` if shorter and `TooMuchInput` if longer.
fn require_exact_len(slice: &[u8], expected: usize) -> Result<(), DeserializationError> {
    let actual = slice.len();
    if actual < expected {
        Err(DeserializationError::NotEnoughInput { expected, actual })
    } else if actual > expected {
        Err(DeserializationError::TooMuchInput { expected, actual })
    } else {
        Ok(())
    }
}
