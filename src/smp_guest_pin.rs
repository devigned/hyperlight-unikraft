// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

// The SMP guest ELF a `smp-embedded-guest` build embeds: the stripped unified
// CPL0 elfloader (`5ae14490…`, 1,003,224 bytes).  Shared by build.rs, which
// verifies the build input, and the library, which names its stopped-move
// profile.
pub const SMP_CPL0_ELF_SHA256: &str =
    "5ae14490a5d0b29dc60f34fd72197abf2b06f749ae1273d407003084586bba26";
pub const SMP_CPL0_ELF_SIZE: usize = 1_003_224;

#[allow(dead_code)]
const fn parse_sha256_hex(hex_str: &str) -> [u8; 32] {
    const fn hex_nibble(b: u8) -> u8 {
        match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            _ => panic!("SHA-256 constant must be lowercase hex"),
        }
    }
    let hex = hex_str.as_bytes();
    assert!(hex.len() == 64);
    let mut out = [0u8; 32];
    let mut i = 0;
    while i < 32 {
        out[i] = (hex_nibble(hex[2 * i]) << 4) | hex_nibble(hex[2 * i + 1]);
        i += 1;
    }
    out
}

#[allow(dead_code)]
pub const SMP_CPL0_ELF_SHA256_BYTES: [u8; 32] = parse_sha256_hex(SMP_CPL0_ELF_SHA256);
