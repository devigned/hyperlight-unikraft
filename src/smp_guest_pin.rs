// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

// The SMP guest ELFs a `smp-embedded-guest` build embeds:
// - Linux and Windows x86-64: the stripped unified CPL0 elfloader
//   (`a949bd75…`, 1,114,072 bytes).
// - macOS aarch64: the debug-stripped arm64 SMP elfloader (`7c37786b…`, 1,273,176 bytes).
// Shared by build.rs, which verifies the build input, and the library, which
// names the stopped-move guest profiles.
pub const SMP_CPL0_ELF_SHA256: &str =
    "a949bd75d6e12d20dd05d5eba88d96b1533fdc3cde22c4670aec04756e937d3f";
pub const SMP_CPL0_ELF_SIZE: usize = 1_114_072;

pub const SMP_ARM64_ELF_SHA256: &str =
    "7c37786b7a361282fdb10910b41c5baf5909c58830b63ba4b26810d7a9b89fa8";
pub const SMP_ARM64_ELF_SIZE: usize = 1_273_176;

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
