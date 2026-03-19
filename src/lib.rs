//! # ssz-rs
//!
//! A pure-Rust implementation of [SSZ (Simple Serialize)][ssz], the binary
//! encoding scheme used by Ethereum's consensus layer.
//!
//! ## Supported types
//! | Rust type      | SSZ type            | Fixed-size? |
//! |--------------- |---------------------|-------------|
//! | `u8`           | `uint8`             | yes         |
//! | `u16`          | `uint16`            | yes         |
//! | `u32`          | `uint32`            | yes         |
//! | `u64`          | `uint64`            | yes         |
//! | `u128`         | `uint128`           | yes         |
//! | `bool`         | `boolean`           | yes         |
//! | `[T; N]`       | `Vector[T, N]`      | if T is     |
//! | `Vec<T>`       | `List[T, N]`        | no          |
//! | `BitVec<N>`    | `Bitvector[N]`      | yes         |
//!
//! [ssz]: https://github.com/ethereum/consensus-specs/blob/dev/ssz/simple-serialize.md

pub mod bitvec;
pub(crate) mod deserializer;
pub(crate) mod serializer;

pub use bitvec::BitVec;
pub use deserializer::{Deserialize, DeserializationError, Deserializer};
pub use serializer::{SerializationError, Serializer};

// ─── Core Trait ───────────────────────────────────────────────────────────────

/// Marker trait for types that can be both serialized and deserialized with SSZ.
///
/// Implementing this trait (plus the crate-internal [`Serialize`] and
/// [`Deserialize`] traits) is sufficient to use a type with [`Serializer`],
/// inside vectors, and as array elements.
///
/// # What you must report
/// - [`is_variable_size`](Serializable::is_variable_size): `true` if the
///   serialized byte length depends on the value (e.g., `Vec<T>`), `false` if
///   it is always the same (e.g., `u64`, `bool`, `[u8; 32]`).
/// - [`size_hint`](Serializable::size_hint): for fixed-size types, the exact
///   byte length. For variable-size types, return `0` (length is unknown ahead
///   of time).
#[allow(private_bounds)] // Serialize and Deserialize are intentionally crate-internal
pub trait Serializable: serializer::Serialize + deserializer::Deserialize {
    /// Returns `true` if the serialized byte length varies across values.
    ///
    /// This affects how a type is embedded in a composite: fixed-size types
    /// are written inline in the fixed section, while variable-size types get
    /// a 4-byte offset placeholder in the fixed section and their data in the
    /// variable section.
    fn is_variable_size() -> bool;

    /// The expected serialized byte length for fixed-size types, or `0` for
    /// variable-size types.
    ///
    /// Used by [`Serializer`] and [`Deserializer`] to pre-allocate buffers and
    /// validate input lengths.
    fn size_hint() -> usize;
}

// ─── Serializable: Unsigned Integers ─────────────────────────────────────────
//
// All unsigned integer types are fixed-size: their byte width is determined
// solely by the type, not the value.

impl Serializable for u8 {
    fn is_variable_size() -> bool {
        false
    }
    /// A `u8` always serializes to exactly 1 byte.
    fn size_hint() -> usize {
        1
    }
}

impl Serializable for u16 {
    fn is_variable_size() -> bool {
        false
    }
    /// A `u16` always serializes to exactly 2 bytes.
    fn size_hint() -> usize {
        2
    }
}

impl Serializable for u32 {
    fn is_variable_size() -> bool {
        false
    }
    /// A `u32` always serializes to exactly 4 bytes.
    fn size_hint() -> usize {
        4
    }
}

impl Serializable for u64 {
    fn is_variable_size() -> bool {
        false
    }
    /// A `u64` always serializes to exactly 8 bytes.
    fn size_hint() -> usize {
        8
    }
}

impl Serializable for u128 {
    fn is_variable_size() -> bool {
        false
    }
    /// A `u128` always serializes to exactly 16 bytes.
    fn size_hint() -> usize {
        16
    }
}

// ─── Serializable: Boolean ────────────────────────────────────────────────────

impl Serializable for bool {
    fn is_variable_size() -> bool {
        false
    }
    /// A `bool` always serializes to exactly 1 byte.
    fn size_hint() -> usize {
        1
    }
}

// ─── Serializable: Fixed-Size Vector ([T; N]) ─────────────────────────────────
//
// A fixed-size array `[T; N]` (SSZ `Vector[T, N]`) is fixed-size if and only
// if T is fixed-size. When T is fixed-size, the array always takes exactly
// N * T::size_hint() bytes.

impl<T: Serializable, const N: usize> Serializable for [T; N] {
    /// An array is variable-size iff its element type is variable-size.
    ///
    /// `[u64; 4]` → fixed-size (always 32 bytes).
    /// `[Vec<u8>; 4]` → variable-size (depends on list lengths).
    fn is_variable_size() -> bool {
        T::is_variable_size()
    }

    /// For fixed-size element types, the total byte length is `N * T::size_hint()`.
    /// Returns `0` when T is variable-size (length cannot be predetermined).
    fn size_hint() -> usize {
        if T::is_variable_size() {
            // Variable-size elements mean we cannot pre-compute the length.
            0
        } else {
            N * T::size_hint()
        }
    }
}

// ─── Serializable: Variable-Size List (Vec<T>) ────────────────────────────────
//
// A `Vec<T>` (SSZ `List[T, N]`) is always variable-size because the number
// of elements can change at runtime, so the total byte length varies.

impl<T: Serializable> Serializable for Vec<T> {
    /// `Vec<T>` is always variable-size: the element count can differ per value.
    fn is_variable_size() -> bool {
        true
    }

    /// Returns `0` because the list length — and therefore byte length — is
    /// not known until the value is inspected.
    fn size_hint() -> usize {
        0
    }
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests;
