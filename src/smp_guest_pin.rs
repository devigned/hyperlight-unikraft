// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

// The SMP guest ELFs a `smp-embedded-guest` build embeds:
// - Linux and Windows x86-64: the stripped unified CPL0 elfloader
//   (`0787ee72…`, 1,032,024 bytes).
// - macOS aarch64: the debug-stripped arm64 SMP elfloader (`3309f1c5…`, 1,210,968 bytes).
// Shared by build.rs, which verifies the build input, and the library, which
// names the Linux x86-64 KVM stopped-move profile.
pub const SMP_CPL0_ELF_SHA256: &str =
    "0787ee72ce532896dde1049926fec8d459a07b47f14e73e90ae45d396e50f773";
pub const SMP_CPL0_ELF_SIZE: usize = 1_032_024;

pub const SMP_ARM64_ELF_SHA256: &str =
    "3309f1c5256a40cc43a7fc8b9c3bc1611c4c0dea92f8731745ebf66296b638cf";
pub const SMP_ARM64_ELF_SIZE: usize = 1_210_968;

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
