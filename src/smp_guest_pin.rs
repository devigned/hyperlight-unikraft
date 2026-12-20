// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

// The SMP guest ELFs a `smp-embedded-guest` build embeds:
// - Linux and Windows x86-64: the stripped unified CPL0 elfloader
//   (`8ab82ae8…`, 1,126,360 bytes).
// - macOS aarch64: the debug-stripped arm64 SMP elfloader (`052cd1b3…`, 1,286,368 bytes).
// Shared by build.rs, which verifies the build input, and the library, which
// names the stopped-move guest profiles.
pub const SMP_CPL0_ELF_SHA256: &str =
    "8ab82ae822d515238367d8fc083a8f465128c5ea7deed29e325cc83eef60b745";
pub const SMP_CPL0_ELF_SIZE: usize = 1_126_360;

pub const SMP_ARM64_ELF_SHA256: &str =
    "052cd1b3ed6b5bd372648e9a0e3f07ee65e9b51f451aefb150db9d4e8ecc4ea8";
pub const SMP_ARM64_ELF_SIZE: usize = 1_286_368;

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
#[allow(dead_code)]
pub const SMP_ARM64_ELF_SHA256_BYTES: [u8; 32] = parse_sha256_hex(SMP_ARM64_ELF_SHA256);
