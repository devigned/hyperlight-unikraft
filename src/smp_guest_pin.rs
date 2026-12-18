// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

// The SMP guest ELFs a `smp-embedded-guest` build embeds:
// - Linux and Windows x86-64: the stripped unified CPL0 elfloader
//   (`2c2e2fba…`, 1,052,632 bytes).
// - macOS aarch64: the debug-stripped arm64 SMP elfloader (`f03aeefa…`, 1,229,448 bytes).
// Shared by build.rs, which verifies the build input, and the library, which
// names the Linux x86-64 KVM stopped-move profile.
pub const SMP_CPL0_ELF_SHA256: &str =
    "2c2e2fba7d57e4c3e9fa3c019f8fd689eee08bd93069201f16d7aa2dd6fb026a";
pub const SMP_CPL0_ELF_SIZE: usize = 1_052_632;

pub const SMP_ARM64_ELF_SHA256: &str =
    "f03aeefa5fad48723497775e752bf1f1d158324bbba692d2c65812957da13c20";
pub const SMP_ARM64_ELF_SIZE: usize = 1_229_448;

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
