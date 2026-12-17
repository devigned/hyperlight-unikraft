// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

// The SMP guest ELFs a `smp-embedded-guest` build embeds:
// - Linux and Windows x86-64: the stripped unified CPL0 elfloader
//   (`0d12f4be…`, 1,019,672 bytes).
// - macOS aarch64: the debug-stripped arm64 SMP elfloader (`615087ed…`, 1,202,136 bytes).
// Shared by build.rs, which verifies the build input, and the library, which
// names the Linux x86-64 KVM stopped-move profile.
pub const SMP_CPL0_ELF_SHA256: &str =
    "0d12f4beb48fe42cd65bdebf558f9ece9b825915bc56a5ecbcf37400c5bf24d4";
pub const SMP_CPL0_ELF_SIZE: usize = 1_019_672;

pub const SMP_ARM64_ELF_SHA256: &str =
    "615087eda79a0e52b83723c2b3111b501f5911b969f38786cddbcda0ca12ef8b";
pub const SMP_ARM64_ELF_SIZE: usize = 1_202_136;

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
