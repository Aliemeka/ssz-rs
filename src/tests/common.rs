//! Shared test utilities used by both the serializer and deserializer test modules.

use crate::deserializer::Deserialize;
use crate::serializer::Serialize;

/// Serialize `value` into a fresh `Vec<u8>` and return it.
pub fn encode<T: Serialize>(value: &T) -> Vec<u8> {
    let mut buf = Vec::new();
    value.serialize(&mut buf).expect("serialization failed");
    buf
}

/// Decode a value of type `T` from `bytes`, panicking on error.
pub fn decode<T: Deserialize>(bytes: &[u8]) -> T {
    T::deserialize(bytes).expect("deserialization failed")
}

/// Encode `value` and then decode it back; assert the result equals the original.
pub fn round_trip<T>(value: T)
where
    T: Serialize + Deserialize + PartialEq + std::fmt::Debug + Clone,
{
    let encoded = encode(&value);
    let decoded: T = decode(&encoded);
    assert_eq!(decoded, value, "round-trip mismatch for {value:?}");
}
