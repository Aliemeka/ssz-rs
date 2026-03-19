# ssz-rs

A learning project for understanding [Simple Serialize (SSZ)](https://github.com/ethereum/consensus-specs/blob/dev/ssz/simple-serialize.md), the binary encoding scheme used by Ethereum's consensus layer.

## What is SSZ?

SSZ encodes data as compact byte sequences. Types are either **fixed-size** (always the same number of bytes) or **variable-size** (length depends on the value). Composite types with variable-size fields use an **offset table** — a list of 4-byte pointers that tell the decoder where each variable field's data begins.

## Supported types

| Rust type   | SSZ type       | Encoded size       |
|-------------|----------------|--------------------|
| `u8`        | `uint8`        | 1 byte             |
| `u16`       | `uint16`       | 2 bytes (LE)       |
| `u32`       | `uint32`       | 4 bytes (LE)       |
| `u64`       | `uint64`       | 8 bytes (LE)       |
| `u128`      | `uint128`      | 16 bytes (LE)      |
| `bool`      | `boolean`      | 1 byte (0x00/0x01) |
| `[T; N]`    | `Vector[T, N]` | fixed if T is      |
| `Vec<T>`    | `List[T, N]`   | variable           |
| `BitVec<N>` | `Bitvector[N]` | ceil(N/8) bytes    |

## Quick examples

```rust
// Integers — little-endian
let mut buf = vec![];
300u16.serialize(&mut buf).unwrap();
assert_eq!(buf, [0x2C, 0x01]);

// Booleans
let mut buf = vec![];
true.serialize(&mut buf).unwrap();
assert_eq!(buf, [0x01]);

// Fixed vector — elements concatenated
let mut buf = vec![];
[1u32, 2u32].serialize(&mut buf).unwrap();
assert_eq!(buf, [0x01,0x00,0x00,0x00, 0x02,0x00,0x00,0x00]);

// Variable list with variable elements — offset table first
let list: Vec<Vec<u8>> = vec![vec![0xAA, 0xBB], vec![0xCC]];
let mut buf = vec![];
list.serialize(&mut buf).unwrap();
// [08,00,00,00, 0A,00,00,00, AA,BB, CC]
//  ^offset_0=8  ^offset_1=10 ^data

// BitVec — bits packed LSB-first into bytes
let mut bv = BitVec::<8>::new();
bv.set(0, true);  // byte = 0b0000_0001
bv.set(7, true);  // byte = 0b1000_0001
let mut buf = vec![];
bv.serialize(&mut buf).unwrap();
assert_eq!(buf, [0b1000_0001]);
```

## Project structure

```
src/
  lib.rs            — Serializable trait + impls for all types
  serializer.rs     — Serialize trait, integer/bool/collection impls, Serializer builder
  deserializer.rs   — Deserialize trait, impls, Deserializer helper
  bitvec.rs         — BitVec<N> fixed-length bit vector
  tests/
    serializer.rs   — encoding output tests
    deserializer.rs — decoding and error-path tests
```
