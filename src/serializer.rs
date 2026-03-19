//! SSZ serialization primitives.
//!
//! This module provides the [`Serialize`] trait and concrete implementations
//! for all SSZ-supported types, as well as the [`Serializer`] helper for
//! building composite (multi-field) SSZ values.
//!
//! ## SSZ encoding rules implemented here
//! - **Unsigned integers** (u8–u128): little-endian, fixed-width.
//! - **Booleans**: single byte — `0x01` for `true`, `0x00` for `false`.
//! - **Fixed-size vectors** (`[T; N]`): elements concatenated if T is fixed-size;
//!   offset table + data if T is variable-size.
//! - **Variable-size lists** (`Vec<T>`): same layout rules as fixed vectors,
//!   but the element count itself varies.
//! - **Composite types** (structs): use [`Serializer`] to drive field-by-field
//!   encoding.

use crate::Serializable;
use std::fmt::{Display, Formatter, Result as FmtResult};

// ─── Constants ────────────────────────────────────────────────────────────────

/// Every SSZ offset is encoded as a 4-byte (u32) little-endian integer.
/// This is the number of bytes that a single offset occupies in the output.
pub(crate) const OFFSET_BYTE_LENGTH: usize = 4;

/// Maximum total serialized payload length permitted by SSZ.
/// Offsets are u32, so the largest addressable position is 2^32 − 1 bytes.
const MAXIMUM_TOTAL_LENGTH: u64 = 2u64.pow((8 * OFFSET_BYTE_LENGTH) as u32);

// ─── Error Type ───────────────────────────────────────────────────────────────

/// Errors that can occur during SSZ serialization.
#[derive(Debug)]
pub enum SerializationError {
    /// The combined serialized output would exceed the 2^32-byte SSZ limit.
    MaximumLengthExceeded(usize),
    /// The data to be serialized is structurally malformed or inconsistent.
    InvalidData(String),
    /// The type to be serialized is not supported.
    InvalidType(String),
}

impl Display for SerializationError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            SerializationError::MaximumLengthExceeded(len) => write!(
                f,
                "serialized output of {len} bytes exceeds the 2^32-byte SSZ maximum"
            ),
            SerializationError::InvalidData(msg) => write!(f, "invalid data: {msg}"),
            SerializationError::InvalidType(msg) => write!(f, "unsupported type: {msg}"),
        }
    }
}

// ─── Core Trait ───────────────────────────────────────────────────────────────

/// The core SSZ serialization trait.
///
/// Implementors write their SSZ encoding into the provided `buffer` and
/// return the number of bytes written on success.
pub(crate) trait Serialize {
    fn serialize(&self, buffer: &mut Vec<u8>) -> Result<usize, SerializationError>;
}

// ─── Unsigned Integer Implementations ────────────────────────────────────────
//
// All unsigned integers are encoded as little-endian fixed-width bytes.
// "Little-endian" means the least significant byte is written first.
//
//   Example: 0x0102_u16  →  [0x02, 0x01]
//            0x01020304_u32  →  [0x04, 0x03, 0x02, 0x01]

/// Serialize a `u8` as a single byte.
/// u8 is its own little-endian representation — no byte-order transformation needed.
impl Serialize for u8 {
    fn serialize(&self, buffer: &mut Vec<u8>) -> Result<usize, SerializationError> {
        buffer.push(*self);
        Ok(1)
    }
}

/// Serialize a `u16` as 2 bytes in little-endian order.
impl Serialize for u16 {
    fn serialize(&self, buffer: &mut Vec<u8>) -> Result<usize, SerializationError> {
        // to_le_bytes() returns [low_byte, high_byte]
        buffer.extend_from_slice(&self.to_le_bytes());
        Ok(2)
    }
}

/// Serialize a `u32` as 4 bytes in little-endian order.
impl Serialize for u32 {
    fn serialize(&self, buffer: &mut Vec<u8>) -> Result<usize, SerializationError> {
        buffer.extend_from_slice(&self.to_le_bytes());
        Ok(4)
    }
}

/// Serialize a `u64` as 8 bytes in little-endian order.
impl Serialize for u64 {
    fn serialize(&self, buffer: &mut Vec<u8>) -> Result<usize, SerializationError> {
        buffer.extend_from_slice(&self.to_le_bytes());
        Ok(8)
    }
}

/// Serialize a `u128` as 16 bytes in little-endian order.
impl Serialize for u128 {
    fn serialize(&self, buffer: &mut Vec<u8>) -> Result<usize, SerializationError> {
        buffer.extend_from_slice(&self.to_le_bytes());
        Ok(16)
    }
}

// ─── Boolean Implementation ───────────────────────────────────────────────────
//
// Per the SSZ specification:
//   true  → 0x01
//   false → 0x00
//
// Any other byte value is invalid and will be rejected at deserialization time.

/// Serialize a `bool` as a single byte: `0x01` for `true`, `0x00` for `false`.
impl Serialize for bool {
    fn serialize(&self, buffer: &mut Vec<u8>) -> Result<usize, SerializationError> {
        buffer.push(if *self { 0x01 } else { 0x00 });
        Ok(1)
    }
}

// ─── Fixed-Size Vector (Array) Implementation ─────────────────────────────────
//
// A Rust array `[T; N]` maps to the SSZ concept of `Vector[T, N]`.
//
// Encoding rules:
//   • If T is fixed-size: concatenate the N serialized elements.
//   • If T is variable-size: write an N-entry offset table (4 bytes each),
//     then append the serialized data for every element.

/// Serialize a fixed-size array `[T; N]` following SSZ `Vector[T, N]` rules.
impl<T: Serializable, const N: usize> Serialize for [T; N] {
    fn serialize(&self, buffer: &mut Vec<u8>) -> Result<usize, SerializationError> {
        // Delegate to the shared helper that handles both element kinds.
        serialize_slice(self.as_slice(), buffer)
    }
}

// ─── Variable-Size List (Vec) Implementation ──────────────────────────────────
//
// A Rust `Vec<T>` maps to the SSZ concept of `List[T, N]`.
//
// The encoding is identical to the fixed-vector rule above; the distinction
// is that the element count is not fixed at the type level.

/// Serialize a variable-length list `Vec<T>` following SSZ `List[T, N]` rules.
impl<T: Serializable> Serialize for Vec<T> {
    fn serialize(&self, buffer: &mut Vec<u8>) -> Result<usize, SerializationError> {
        serialize_slice(self.as_slice(), buffer)
    }
}

// ─── Shared Slice Serialization Helper ────────────────────────────────────────

/// Serialize a slice of [`Serializable`] elements into `buffer`.
///
/// This helper is shared by both the array and Vec implementations.
///
/// # Layout for variable-size elements
/// ```text
/// [ offset_0 (4B) | offset_1 (4B) | … | offset_{N-1} (4B) | data_0 | data_1 | … ]
///   ^                                                         ^
///   absolute byte position where data_0 starts               starts right after the table
/// ```
/// Each `offset_i` is a u32 encoded as 4 little-endian bytes. It gives the
/// absolute byte position of `data_i` within this encoding.
///
/// # Layout for fixed-size elements
/// ```text
/// [ data_0 | data_1 | … | data_{N-1} ]
/// ```
/// The receiver infers element boundaries using the statically-known element size.
pub(crate) fn serialize_slice<T: Serializable>(
    elements: &[T],
    buffer: &mut Vec<u8>,
) -> Result<usize, SerializationError> {
    if T::is_variable_size() {
        // ── Variable-size path ─────────────────────────────────────────────

        // The offset table is N entries × 4 bytes each.
        let offset_table_size = elements.len() * OFFSET_BYTE_LENGTH;

        // We need to serialize each element to know its size before writing
        // the offsets. Serialize into a scratch buffer first.
        let mut variable_data: Vec<u8> = Vec::new();

        // `running_offset` is the absolute byte position of the next element's
        // data. It starts immediately after the offset table.
        let mut running_offset = offset_table_size as u32;

        for element in elements {
            // Write this element's starting offset into the main buffer
            // as a 4-byte little-endian u32.
            buffer.extend_from_slice(&running_offset.to_le_bytes());

            // Serialize the element into the scratch area so we know its size.
            let before = variable_data.len();
            element.serialize(&mut variable_data)?;
            let element_size = (variable_data.len() - before) as u32;

            // Advance past this element for the next offset.
            running_offset += element_size;
        }

        // Append all the element data after the offset table.
        let variable_len = variable_data.len();
        buffer.extend(variable_data);

        Ok(offset_table_size + variable_len)
    } else {
        // ── Fixed-size path ────────────────────────────────────────────────
        //
        // Simply concatenate each element's serialization.
        // No offset table is needed because element boundaries are computable
        // from the statically-known `T::size_hint()`.

        let mut total = 0;
        for element in elements {
            total += element.serialize(buffer)?;
        }
        Ok(total)
    }
}

// ─── Composite Serializer ─────────────────────────────────────────────────────
//
// `Serializer` is useful when you need to build a composite SSZ type
// (e.g., a Rust struct) field by field. It accumulates fields and, when
// `serialize()` is called, produces the correct interleaved
// fixed / offset / variable layout required by SSZ.
//
// Usage example:
//
//   let mut s = Serializer::default();
//   s.with_element(&42u64)?;           // fixed-size field → fixed section
//   s.with_element(&vec![1u8, 2])?;    // variable-size field → offset + data
//   let total = s.serialize(&mut buffer)?;

/// One segment in a composite SSZ value's serialized representation.
pub enum Part {
    /// Raw bytes belonging to the fixed section (a fixed-size field's
    /// serialized form).
    Fixed(Vec<u8>),

    /// A placeholder for a 4-byte offset pointing into the variable-size
    /// section. The stored `usize` is the byte length of the corresponding
    /// variable element; used to compute the absolute offset on finalization.
    Offset(usize),
}

/// Builder that accumulates fields of a composite SSZ value, then emits
/// the correctly structured output when [`Serializer::serialize`] is called.
#[derive(Default)]
pub struct Serializer {
    /// Ordered record of fixed segments and offset placeholders.
    parts: Vec<Part>,

    /// Collected serialized data for all variable-size fields, in insertion order.
    variable_length_data: Vec<u8>,

    /// Total byte count of the fixed section
    /// (fixed fields + 4-byte offset slots for variable fields).
    fixed_lengths_sum: usize,

    /// Total byte count of all variable-size fields' serialized data.
    variable_lengths_sum: usize,
}

impl Serializer {
    /// Finalize the composite and write the complete SSZ encoding into `buffer`.
    ///
    /// The fixed section is written first (fixed fields and offset integers),
    /// then the variable section (all variable-size fields' data in order).
    pub fn serialize(mut self, buffer: &mut Vec<u8>) -> Result<usize, SerializationError> {
        let total_length = self.fixed_lengths_sum + self.variable_lengths_sum;

        // Guard: SSZ offsets are u32, so payloads larger than 2^32 bytes are illegal.
        if total_length as u64 > MAXIMUM_TOTAL_LENGTH {
            return Err(SerializationError::MaximumLengthExceeded(total_length));
        }

        // `running_offset` is the absolute byte position of the *next*
        // variable-size element, starting right after the entire fixed section.
        let mut running_offset = self.fixed_lengths_sum as u32;

        for part in self.parts {
            match part {
                // Fixed-size data: copy directly to the output.
                Part::Fixed(mut data) => buffer.append(&mut data),

                // Variable-size offset: emit the current position as 4 bytes
                // (little-endian), then advance by this element's size.
                Part::Offset(element_size) => {
                    buffer.extend_from_slice(&running_offset.to_le_bytes());
                    running_offset += element_size as u32;
                }
            }
        }

        // Append all variable-size data after the fixed section.
        buffer.append(&mut self.variable_length_data);
        Ok(total_length)
    }

    /// Add a single field to the composite.
    ///
    /// - **Fixed-size** (`T::is_variable_size() == false`): the element is
    ///   serialized and stored inline in the fixed section.
    /// - **Variable-size** (`T::is_variable_size() == true`): the element is
    ///   serialized into the variable-data buffer; a 4-byte offset placeholder
    ///   is recorded in the fixed section.
    pub fn with_element<T: Serializable>(
        &mut self,
        element: &T,
    ) -> Result<(), SerializationError> {
        let mut element_buffer = Vec::with_capacity(T::size_hint());
        element.serialize(&mut element_buffer)?;
        let element_len = element_buffer.len();

        if T::is_variable_size() {
            // Stash variable data for later; record placeholder offset.
            self.parts.push(Part::Offset(element_len));
            self.variable_length_data.append(&mut element_buffer);
            // The offset slot itself is OFFSET_BYTE_LENGTH bytes in the fixed section.
            self.fixed_lengths_sum += OFFSET_BYTE_LENGTH;
            self.variable_lengths_sum += element_len;
        } else {
            // Inline the fixed-size bytes directly.
            self.parts.push(Part::Fixed(element_buffer));
            self.fixed_lengths_sum += element_len;
        }
        Ok(())
    }

    /// Add multiple fields to the composite in sequence.
    ///
    /// Equivalent to calling [`with_element`](Self::with_element) for each item.
    pub fn with_elements<T: Serializable>(
        &mut self,
        elements: &[T],
    ) -> Result<(), SerializationError> {
        for element in elements {
            self.with_element(element)?;
        }
        Ok(())
    }
}
