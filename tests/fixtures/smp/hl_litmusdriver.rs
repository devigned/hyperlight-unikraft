// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! GIL-free static-PIE Linux x86-64 `/dev/hlcall` guest driver for SMP Litmus #1–#3, #5, #6.
//!
//! Compiled offline via `rustc` (zero external crates, zero dynamic relocations) and
//! packed into an in-memory `newc` CPIO archive at `usr/local/bin/hl_litmusdriver`.
//! Also serves as its own `execve` target (`--exec-probe`, `--fence-probe`,
//! `--stage-a`, `--stage-b`, `--stage-c`) for multi-vCPU `CLONE_THREAD` +
//! `vfork` + `execve` litmus and cross-owner VMA fence tests.
//!
//! Unikraft's `uk_sched_cpu_next` (`sched_cpu_rr`) starts at 0, so spawning `vcpus`
//! `CLONE_THREAD` workers (`tid = 1..=vcpus`) places exactly one worker on each
//! cooperative `schedcoop` vCPU `0..vcpus - 1` while the `/dev/hlcall` controller
//! thread (`tid = 0` on CPU 0) parks on `FUTEX_WAIT`.

#![no_std]
#![no_main]

use core::arch::asm;
use core::arch::global_asm;
use core::hint::spin_loop;
use core::panic::PanicInfo;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};

const PAGE_SIZE: usize = 4096;
const LIVE_PAGES: usize = 8;
const LIVE_LEN: usize = LIVE_PAGES * PAGE_SIZE;
const STORM_LEN: usize = 4 * PAGE_SIZE;
const STACK_PAGES: usize = 16;
const STACK_BYTES: usize = STACK_PAGES * PAGE_SIZE;
const MAX_WORKERS: usize = 8;

#[cfg(target_arch = "x86_64")]
const SYS_READ: usize = 0;
#[cfg(target_arch = "x86_64")]
const SYS_WRITE: usize = 1;
#[cfg(target_arch = "x86_64")]
const SYS_CLOSE: usize = 3;
#[cfg(target_arch = "x86_64")]
const SYS_STAT: usize = 4;
#[cfg(target_arch = "x86_64")]
const SYS_MMAP: usize = 9;
#[cfg(target_arch = "x86_64")]
const SYS_MPROTECT: usize = 10;
#[cfg(target_arch = "x86_64")]
const SYS_MUNMAP: usize = 11;
#[cfg(target_arch = "x86_64")]
const SYS_IOCTL: usize = 16;
#[cfg(target_arch = "x86_64")]
const SYS_SCHED_YIELD: usize = 24;
#[cfg(target_arch = "x86_64")]
const SYS_MREMAP: usize = 25;
#[cfg(target_arch = "x86_64")]
const SYS_MADVISE: usize = 28;
#[cfg(target_arch = "x86_64")]
const SYS_DUP2: usize = 33;
#[cfg(target_arch = "x86_64")]
const SYS_NANOSLEEP: usize = 35;
#[cfg(target_arch = "x86_64")]
const SYS_CLONE: usize = 56;
#[cfg(target_arch = "x86_64")]
const SYS_EXECVE: usize = 59;
#[cfg(target_arch = "x86_64")]
const SYS_EXIT: usize = 60;
#[cfg(target_arch = "x86_64")]
const SYS_WAIT4: usize = 61;
#[cfg(target_arch = "x86_64")]
const SYS_ARCH_PRCTL: usize = 158;
#[cfg(target_arch = "x86_64")]
const SYS_FUTEX: usize = 202;
#[cfg(target_arch = "x86_64")]
const SYS_SCHED_GETAFFINITY: usize = 204;
#[cfg(target_arch = "x86_64")]
const SYS_EXIT_GROUP: usize = 231;
#[cfg(target_arch = "x86_64")]
const SYS_OPENAT: usize = 257;
#[cfg(target_arch = "x86_64")]
const SYS_TIMERFD_CREATE: usize = 283;
#[cfg(target_arch = "x86_64")]
const SYS_TIMERFD_SETTIME: usize = 286;
#[cfg(target_arch = "x86_64")]
const SYS_PIPE2: usize = 293;

#[cfg(target_arch = "aarch64")]
const SYS_DUP3: usize = 24;
#[cfg(target_arch = "aarch64")]
const SYS_IOCTL: usize = 29;
#[cfg(target_arch = "aarch64")]
const SYS_OPENAT: usize = 56;
#[cfg(target_arch = "aarch64")]
const SYS_CLOSE: usize = 57;
#[cfg(target_arch = "aarch64")]
const SYS_PIPE2: usize = 59;
#[cfg(target_arch = "aarch64")]
const SYS_READ: usize = 63;
#[cfg(target_arch = "aarch64")]
const SYS_WRITE: usize = 64;
#[cfg(target_arch = "aarch64")]
const SYS_NEWFSTATAT: usize = 79;
#[cfg(target_arch = "aarch64")]
const SYS_TIMERFD_CREATE: usize = 85;
#[cfg(target_arch = "aarch64")]
const SYS_TIMERFD_SETTIME: usize = 86;
#[cfg(target_arch = "aarch64")]
const SYS_EXIT: usize = 93;
#[cfg(target_arch = "aarch64")]
const SYS_EXIT_GROUP: usize = 94;
#[cfg(target_arch = "aarch64")]
const SYS_FUTEX: usize = 98;
#[cfg(target_arch = "aarch64")]
const SYS_NANOSLEEP: usize = 101;
#[cfg(target_arch = "aarch64")]
const SYS_SCHED_GETAFFINITY: usize = 123;
#[cfg(target_arch = "aarch64")]
const SYS_SCHED_YIELD: usize = 124;
#[cfg(target_arch = "aarch64")]
const SYS_MUNMAP: usize = 215;
#[cfg(target_arch = "aarch64")]
const SYS_MREMAP: usize = 216;
#[cfg(target_arch = "aarch64")]
const SYS_CLONE: usize = 220;
#[cfg(target_arch = "aarch64")]
const SYS_EXECVE: usize = 221;
#[cfg(target_arch = "aarch64")]
const SYS_MMAP: usize = 222;
#[cfg(target_arch = "aarch64")]
const SYS_MPROTECT: usize = 226;
#[cfg(target_arch = "aarch64")]
const SYS_MADVISE: usize = 233;
#[cfg(target_arch = "aarch64")]
const SYS_WAIT4: usize = 260;

const AT_FDCWD: isize = -100;
const O_RDONLY: usize = 0;
const O_RDWR: usize = 2;
const O_CLOEXEC: usize = 0o2000000;
const EPERM: isize = -1;
const EINTR: isize = -4;
const EIO: isize = -5;
const EAGAIN: isize = -11;
const ENOMEM: isize = -12;
const SIGCHLD: usize = 17;

const CLOCK_MONOTONIC: usize = 1;
const TFD_CLOEXEC: usize = 0o2000000;

const PROT_READ: usize = 1;
const PROT_WRITE: usize = 2;
const MAP_PRIVATE: usize = 0x02;
const MAP_FIXED: usize = 0x10;
const MAP_ANONYMOUS: usize = 0x20;
const MREMAP_MAYMOVE: usize = 1;
const MADV_DONTNEED: usize = 4;
#[cfg(target_arch = "x86_64")]
const ARCH_SET_FS: usize = 0x1002;
const FENCE_PAGES: usize = 2;
const FENCE_LEN: usize = FENCE_PAGES * PAGE_SIZE;

const FUTEX_WAIT: usize = 0;
const FUTEX_WAKE: usize = 1;
const FUTEX_REQUEUE: usize = 3;
const FUTEX_CMP_REQUEUE: usize = 4;

const CLONE_VM: usize = 0x0000_0100;
const CLONE_FS: usize = 0x0000_0200;
const CLONE_FILES: usize = 0x0000_0400;
const CLONE_SIGHAND: usize = 0x0000_0800;
const CLONE_VFORK: usize = 0x0000_4000;
const CLONE_THREAD: usize = 0x0001_0000;
const CLONE_SYSVSEM: usize = 0x0004_0000;
const CLONE_SETTLS: usize = 0x0008_0000;
const CLONE_PARENT_SETTID: usize = 0x0010_0000;
const CLONE_CHILD_CLEARTID: usize = 0x0020_0000;
const VFORK_CLONE_FLAGS: usize = CLONE_VM | CLONE_VFORK | SIGCHLD;
const THREAD_CLONE_FLAGS: usize = CLONE_VM
    | CLONE_FS
    | CLONE_FILES
    | CLONE_SIGHAND
    | CLONE_THREAD
    | CLONE_SYSVSEM
    | CLONE_SETTLS
    | CLONE_PARENT_SETTID
    | CLONE_CHILD_CLEARTID;

const HLCALL_IOC_MAXLEN: usize = 0x8008_4801;
const HLCALL_IOC_HOSTCALL: usize = 0xc038_4803;
const HL_HOST_CALL_OK: u8 = 0;

const PIPELINE_BYTES: u64 = 16_384;
const L5_MAX_PIPES: usize = 4;
const L5_MAX_SLOTS: usize = L5_MAX_PIPES * 3;
const SELF_EXE: &[u8] = b"/usr/local/bin/hl_litmusdriver\0";
const PROBE_PATH: &[u8] = b"/mnt/litmus6/probe.txt\0";

const MODE_INIT_LIVE: u32 = 1;
const MODE_LITMUS1_EPOCH: u32 = 2;
const MODE_CHECK_EPOCH: u32 = 3;
const MODE_STORM_COMPUTE: u32 = 4;
const MODE_STORM_IPI: u32 = 5;
const MODE_STORM_HOST_CALLS: u32 = 6;
const MODE_EXIT: u32 = 7;
const MODE_LITMUS2_RING: u32 = 8;
const MODE_LITMUS2_REQUEUE: u32 = 9;
const MODE_LITMUS2_MOVE_WAIT: u32 = 10;
const MODE_PROBE_AP_HOSTFS: u32 = 11;

#[repr(C)]
struct Timespec {
    tv_sec: i64,
    tv_nsec: i64,
}

#[repr(C)]
struct Itimerspec {
    it_interval: Timespec,
    it_value: Timespec,
}

#[repr(C)]
struct VforkExecArgs {
    stdin_fd: i32,
    stdout_fd: i32,
    path: *const u8,
    argv: *const *const u8,
    envp: *const *const u8,
}

#[repr(C)]
struct VforkFrame {
    args: VforkExecArgs,
    argv: [*const u8; 6],
    envp: [*const u8; 1],
    arg_s0: [u8; 24],
    arg_s1: [u8; 24],
}

#[repr(C)]
struct HlcallHostcall {
    name: *const u8,
    name_len: u64,
    args: *const u8,
    args_len: u64,
    out: *mut u8,
    out_cap: u64,
    out_len: u64,
}

static WORKER_COUNT: AtomicUsize = AtomicUsize::new(0);
static CMD_SEQ: AtomicI32 = AtomicI32::new(0);
static WORK_MODE: AtomicU32 = AtomicU32::new(0);
static CUR_EPOCH: AtomicU64 = AtomicU64::new(0);
static ARRIVED: AtomicUsize = AtomicUsize::new(0);
static FINISHED: AtomicI32 = AtomicI32::new(0);
static ERROR_CODE: AtomicU64 = AtomicU64::new(0);
static EPOCH_CPU_MASK: AtomicU32 = AtomicU32::new(0);
static BOOT_CPU_MASK: AtomicU32 = AtomicU32::new(0);
static CKPT_ROUND: AtomicU64 = AtomicU64::new(u64::MAX);
static COMPUTE_SINK: AtomicU64 = AtomicU64::new(0);

static PING_SLOTS: [AtomicI32; MAX_WORKERS + 1] = [const { AtomicI32::new(0) }; MAX_WORKERS + 1];

static L2_SRC: AtomicI32 = AtomicI32::new(0);
static L2_DST: AtomicI32 = AtomicI32::new(0);
static L2_READY: AtomicUsize = AtomicUsize::new(0);
static L2_WOKE: AtomicUsize = AtomicUsize::new(0);
static L2_MOVE_SRC: AtomicI32 = AtomicI32::new(0);
static L2_MOVE_DST: AtomicI32 = AtomicI32::new(0);

static AP_HOSTFS_OK: AtomicUsize = AtomicUsize::new(0);
static AP_HOSTFS_EIO: AtomicUsize = AtomicUsize::new(0);

static WORKER_STACKS: [AtomicUsize; MAX_WORKERS + 1] =
    [const { AtomicUsize::new(0) }; MAX_WORKERS + 1];
static EPHEM_STACKS: [AtomicUsize; MAX_WORKERS + 1] =
    [const { AtomicUsize::new(0) }; MAX_WORKERS + 1];
static EPHEM_PARENT_TIDS: [AtomicI32; MAX_WORKERS + 1] =
    [const { AtomicI32::new(0) }; MAX_WORKERS + 1];
static EPHEM_CHILD_TIDS: [AtomicI32; MAX_WORKERS + 1] =
    [const { AtomicI32::new(0) }; MAX_WORKERS + 1];
static CANCEL_FLAGS: [AtomicU32; MAX_WORKERS + 1] = [const { AtomicU32::new(0) }; MAX_WORKERS + 1];
static L3_ACTIVE_SLOTS: AtomicUsize = AtomicUsize::new(0);
static L3_TFD_EXPIRATIONS: AtomicU64 = AtomicU64::new(0);
static L3_CPU_MASK: AtomicU32 = AtomicU32::new(0);
static L3_ERROR: AtomicU64 = AtomicU64::new(0);

static L5_STACKS: [AtomicUsize; L5_MAX_SLOTS + 1] =
    [const { AtomicUsize::new(0) }; L5_MAX_SLOTS + 1];
static VFORK_STACKS: [AtomicUsize; L5_MAX_SLOTS + 1] =
    [const { AtomicUsize::new(0) }; L5_MAX_SLOTS + 1];
static L5_PARENT_TIDS: [AtomicI32; L5_MAX_SLOTS + 1] =
    [const { AtomicI32::new(0) }; L5_MAX_SLOTS + 1];
static L5_CHILD_TIDS: [AtomicI32; L5_MAX_SLOTS + 1] =
    [const { AtomicI32::new(0) }; L5_MAX_SLOTS + 1];
static L5_STAGE_KIND: [AtomicU32; L5_MAX_SLOTS + 1] =
    [const { AtomicU32::new(0) }; L5_MAX_SLOTS + 1];
static L5_STDIN_FDS: [AtomicI32; L5_MAX_SLOTS + 1] =
    [const { AtomicI32::new(-1) }; L5_MAX_SLOTS + 1];
static L5_STDOUT_FDS: [AtomicI32; L5_MAX_SLOTS + 1] =
    [const { AtomicI32::new(-1) }; L5_MAX_SLOTS + 1];
static L5_SEEDS: [AtomicU64; L5_MAX_SLOTS + 1] = [const { AtomicU64::new(0) }; L5_MAX_SLOTS + 1];
static L5_LAUNCHER_CPUS: AtomicU32 = AtomicU32::new(0);
static L5_ERROR: AtomicU64 = AtomicU64::new(0);
static L5_CHURN_STACK: AtomicUsize = AtomicUsize::new(0);
static L5_CHURN_PARENT_TID: AtomicI32 = AtomicI32::new(0);
static L5_CHURN_CHILD_TID: AtomicI32 = AtomicI32::new(0);
static L5_CHURN_STOP: AtomicU32 = AtomicU32::new(0);
static L5_CHURN_ITERS: AtomicU64 = AtomicU64::new(0);
static L5_CHURN_ERROR: AtomicU64 = AtomicU64::new(0);
static FENCE_ROUNDS: AtomicU64 = AtomicU64::new(0);
static FENCE_CPUS: AtomicU32 = AtomicU32::new(0);
static FENCE_ERROR: AtomicU64 = AtomicU64::new(0);

static LIVE_PTRS: [AtomicUsize; MAX_WORKERS + 1] = [const { AtomicUsize::new(0) }; MAX_WORKERS + 1];
static PARENT_TIDS: [AtomicI32; MAX_WORKERS + 1] = [const { AtomicI32::new(0) }; MAX_WORKERS + 1];
static CHILD_TIDS: [AtomicI32; MAX_WORKERS + 1] = [const { AtomicI32::new(0) }; MAX_WORKERS + 1];

#[cfg(target_arch = "x86_64")]
global_asm!(
    ".global _start",
    ".weak _DYNAMIC",
    ".hidden _DYNAMIC",
    "_start:",
    "xor ebp, ebp",
    "mov rdx, rsp",
    "and rsp, -16",
    "lea rdi, [rip + __ehdr_start]",
    "lea rsi, [rip + _DYNAMIC]",
    "call {entry}",
    "ud2",
    entry = sym driver_entry,
);

#[cfg(target_arch = "aarch64")]
global_asm!(
    ".global _start",
    ".weak _DYNAMIC",
    ".hidden _DYNAMIC",
    "_start:",
    "mov x29, xzr",
    "mov x30, xzr",
    "mov x2, sp",
    "and sp, x2, #~15",
    "adrp x0, __ehdr_start",
    "add x0, x0, :lo12:__ehdr_start",
    "adrp x1, _DYNAMIC",
    "add x1, x1, :lo12:_DYNAMIC",
    "bl {entry}",
    "brk #1",
    entry = sym driver_entry,
);

const DT_NULL: i64 = 0;
const DT_RELA: i64 = 7;
const DT_RELASZ: i64 = 8;
const DT_RELAENT: i64 = 9;
#[cfg(target_arch = "x86_64")]
const R_RELATIVE: u64 = 8;
#[cfg(target_arch = "aarch64")]
const R_RELATIVE: u64 = 1027;

#[repr(C)]
struct Elf64Dyn {
    d_tag: i64,
    d_val: u64,
}

#[repr(C)]
struct Elf64Rela {
    r_offset: u64,
    r_info: u64,
    r_addend: i64,
}

#[inline(never)]
unsafe fn relocate_pie(base: usize, mut dyn_ptr: *const Elf64Dyn) {
    if dyn_ptr.is_null() {
        return;
    }
    let mut rela_off = 0usize;
    let mut rela_sz = 0usize;
    let mut rela_ent = core::mem::size_of::<Elf64Rela>();
    loop {
        let d = unsafe { read_volatile(dyn_ptr) };
        if d.d_tag == DT_NULL {
            break;
        }
        if d.d_tag == DT_RELA {
            rela_off = d.d_val as usize;
        } else if d.d_tag == DT_RELASZ {
            rela_sz = d.d_val as usize;
        } else if d.d_tag == DT_RELAENT && d.d_val != 0 {
            rela_ent = d.d_val as usize;
        }
        dyn_ptr = unsafe { dyn_ptr.add(1) };
    }
    if rela_sz == 0 || rela_ent < core::mem::size_of::<Elf64Rela>() {
        return;
    }
    let mut cur = base.wrapping_add(rela_off);
    let end = cur.wrapping_add(rela_sz);
    while cur < end {
        let r = unsafe { read_volatile(cur as *const Elf64Rela) };
        if (r.r_info & 0xffff_ffff) == R_RELATIVE {
            let slot = base.wrapping_add(r.r_offset as usize) as *mut usize;
            let val = (base as isize).wrapping_add(r.r_addend as isize) as usize;
            unsafe { write_volatile(slot, val) };
        }
        cur = cur.wrapping_add(rela_ent);
    }
}

#[panic_handler]
fn on_panic(_info: &PanicInfo<'_>) -> ! {
    sys_exit_group(99)
}

#[unsafe(no_mangle)]
pub extern "C" fn rust_eh_personality() {}

#[cfg(target_arch = "aarch64")]
#[unsafe(no_mangle)]
pub extern "C" fn getauxval(_: usize) -> usize {
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn memcpy(
    dst: *mut core::ffi::c_void,
    src: *const core::ffi::c_void,
    n: usize,
) -> *mut core::ffi::c_void {
    let d = dst.cast::<u8>();
    let s = src.cast::<u8>();
    let mut i = 0;
    while i < n {
        unsafe { *d.add(i) = *s.add(i) };
        i += 1;
    }
    dst
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn memmove(
    dst: *mut core::ffi::c_void,
    src: *const core::ffi::c_void,
    n: usize,
) -> *mut core::ffi::c_void {
    if (dst as usize) <= (src as usize) {
        unsafe { memcpy(dst, src, n) }
    } else {
        let d = dst.cast::<u8>();
        let s = src.cast::<u8>();
        let mut i = n;
        while i > 0 {
            i -= 1;
            unsafe { *d.add(i) = *s.add(i) };
        }
        dst
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn memset(
    dst: *mut core::ffi::c_void,
    val: i32,
    n: usize,
) -> *mut core::ffi::c_void {
    let d = dst.cast::<u8>();
    let byte = val as u8;
    let mut i = 0;
    while i < n {
        unsafe { *d.add(i) = byte };
        i += 1;
    }
    dst
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn memcmp(
    a: *const core::ffi::c_void,
    b: *const core::ffi::c_void,
    n: usize,
) -> i32 {
    let pa = a.cast::<u8>();
    let pb = b.cast::<u8>();
    let mut i = 0;
    while i < n {
        let x = unsafe { *pa.add(i) };
        let y = unsafe { *pb.add(i) };
        if x != y {
            return i32::from(x) - i32::from(y);
        }
        i += 1;
    }
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bcmp(
    a: *const core::ffi::c_void,
    b: *const core::ffi::c_void,
    n: usize,
) -> i32 {
    unsafe { memcmp(a, b, n) }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn rdtscp_cpu() -> u32 {
    let aux: u32;
    unsafe {
        asm!(
            "rdtscp",
            out("eax") _,
            out("edx") _,
            out("ecx") aux,
            options(nomem, nostack, preserves_flags),
        );
    }
    aux & 0xff
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn rdtscp_cpu() -> u32 {
    let aux: u64;
    unsafe {
        asm!(
            "mrs {aux}, tpidrro_el0",
            aux = out(reg) aux,
            options(nomem, nostack, preserves_flags),
        );
    }
    (aux as u32) & 0xff
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn syscall0(nr: usize) -> isize {
    let ret: isize;
    unsafe {
        asm!(
            "syscall",
            inlateout("rax") nr => ret,
            out("rcx") _,
            out("r11") _,
            options(nostack),
        );
    }
    ret
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn syscall1(nr: usize, a0: usize) -> isize {
    let ret: isize;
    unsafe {
        asm!(
            "syscall",
            inlateout("rax") nr => ret,
            in("rdi") a0,
            out("rcx") _,
            out("r11") _,
            options(nostack),
        );
    }
    ret
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn syscall2(nr: usize, a0: usize, a1: usize) -> isize {
    let ret: isize;
    unsafe {
        asm!(
            "syscall",
            inlateout("rax") nr => ret,
            in("rdi") a0,
            in("rsi") a1,
            out("rcx") _,
            out("r11") _,
            options(nostack),
        );
    }
    ret
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn syscall3(nr: usize, a0: usize, a1: usize, a2: usize) -> isize {
    let ret: isize;
    unsafe {
        asm!(
            "syscall",
            inlateout("rax") nr => ret,
            in("rdi") a0,
            in("rsi") a1,
            in("rdx") a2,
            out("rcx") _,
            out("r11") _,
            options(nostack),
        );
    }
    ret
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn syscall4(nr: usize, a0: usize, a1: usize, a2: usize, a3: usize) -> isize {
    let ret: isize;
    unsafe {
        asm!(
            "syscall",
            inlateout("rax") nr => ret,
            in("rdi") a0,
            in("rsi") a1,
            in("rdx") a2,
            in("r10") a3,
            out("rcx") _,
            out("r11") _,
            options(nostack),
        );
    }
    ret
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn syscall5(nr: usize, a0: usize, a1: usize, a2: usize, a3: usize, a4: usize) -> isize {
    let ret: isize;
    unsafe {
        asm!(
            "syscall",
            inlateout("rax") nr => ret,
            in("rdi") a0,
            in("rsi") a1,
            in("rdx") a2,
            in("r10") a3,
            in("r8") a4,
            out("rcx") _,
            out("r11") _,
            options(nostack),
        );
    }
    ret
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn syscall6(
    nr: usize,
    a0: usize,
    a1: usize,
    a2: usize,
    a3: usize,
    a4: usize,
    a5: usize,
) -> isize {
    let ret: isize;
    unsafe {
        asm!(
            "syscall",
            inlateout("rax") nr => ret,
            in("rdi") a0,
            in("rsi") a1,
            in("rdx") a2,
            in("r10") a3,
            in("r8") a4,
            in("r9") a5,
            out("rcx") _,
            out("r11") _,
            options(nostack),
        );
    }
    ret
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn syscall0(nr: usize) -> isize {
    let ret: isize;
    unsafe {
        asm!(
            "svc #0",
            in("x8") nr,
            lateout("x0") ret,
            options(nostack),
        );
    }
    ret
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn syscall1(nr: usize, a0: usize) -> isize {
    let ret: isize;
    unsafe {
        asm!(
            "svc #0",
            in("x8") nr,
            inlateout("x0") a0 => ret,
            options(nostack),
        );
    }
    ret
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn syscall2(nr: usize, a0: usize, a1: usize) -> isize {
    let ret: isize;
    unsafe {
        asm!(
            "svc #0",
            in("x8") nr,
            inlateout("x0") a0 => ret,
            in("x1") a1,
            options(nostack),
        );
    }
    ret
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn syscall3(nr: usize, a0: usize, a1: usize, a2: usize) -> isize {
    let ret: isize;
    unsafe {
        asm!(
            "svc #0",
            in("x8") nr,
            inlateout("x0") a0 => ret,
            in("x1") a1,
            in("x2") a2,
            options(nostack),
        );
    }
    ret
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn syscall4(nr: usize, a0: usize, a1: usize, a2: usize, a3: usize) -> isize {
    let ret: isize;
    unsafe {
        asm!(
            "svc #0",
            in("x8") nr,
            inlateout("x0") a0 => ret,
            in("x1") a1,
            in("x2") a2,
            in("x3") a3,
            options(nostack),
        );
    }
    ret
}

#[cfg(target_arch = "aarch64")]
#[allow(dead_code)]
#[inline(always)]
unsafe fn syscall5(nr: usize, a0: usize, a1: usize, a2: usize, a3: usize, a4: usize) -> isize {
    let ret: isize;
    unsafe {
        asm!(
            "svc #0",
            in("x8") nr,
            inlateout("x0") a0 => ret,
            in("x1") a1,
            in("x2") a2,
            in("x3") a3,
            in("x4") a4,
            options(nostack),
        );
    }
    ret
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn syscall6(
    nr: usize,
    a0: usize,
    a1: usize,
    a2: usize,
    a3: usize,
    a4: usize,
    a5: usize,
) -> isize {
    let ret: isize;
    unsafe {
        asm!(
            "svc #0",
            in("x8") nr,
            inlateout("x0") a0 => ret,
            in("x1") a1,
            in("x2") a2,
            in("x3") a3,
            in("x4") a4,
            in("x5") a5,
            options(nostack),
        );
    }
    ret
}

#[repr(align(8))]
struct StatBuf([u8; 256]);

#[inline(always)]
unsafe fn sys_stat_path(path: *const u8, buf: &mut StatBuf) -> isize {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        syscall2(SYS_STAT, path as usize, buf.0.as_mut_ptr() as usize)
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        syscall4(
            SYS_NEWFSTATAT,
            AT_FDCWD as usize,
            path as usize,
            buf.0.as_mut_ptr() as usize,
            0,
        )
    }
}

#[inline(always)]
unsafe fn sys_dup2_fd(oldfd: usize, newfd: usize) -> isize {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        syscall2(SYS_DUP2, oldfd, newfd)
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        syscall3(SYS_DUP3, oldfd, newfd, 0)
    }
}

fn sys_exit(code: i32) -> ! {
    unsafe {
        let _ = syscall1(SYS_EXIT, code as usize);
    }
    loop {
        spin_loop();
    }
}

fn sys_exit_group(code: i32) -> ! {
    unsafe {
        let _ = syscall1(SYS_EXIT_GROUP, code as usize);
    }
    loop {
        spin_loop();
    }
}

#[inline(always)]
fn sys_sched_yield() {
    unsafe {
        let _ = syscall0(SYS_SCHED_YIELD);
    }
}

fn online_vcpu_count() -> u32 {
    let mut mask = 0u64;
    let rc = unsafe {
        syscall3(
            SYS_SCHED_GETAFFINITY,
            0,
            core::mem::size_of::<u64>(),
            (&raw mut mask) as usize,
        )
    };
    if rc >= core::mem::size_of::<u64>() as isize {
        let n = mask.count_ones();
        if (2..=MAX_WORKERS as u32).contains(&n) {
            return n;
        }
    }
    let workers = WORKER_COUNT.load(Ordering::Acquire);
    if (2..=MAX_WORKERS).contains(&workers) {
        workers as u32
    } else {
        MAX_WORKERS as u32
    }
}

fn sys_mmap_anon(len: usize) -> Result<*mut u8, u64> {
    let rc = unsafe {
        syscall6(
            SYS_MMAP,
            0,
            len,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS,
            usize::MAX,
            0,
        )
    };
    if rc < 0 && rc >= -4095 {
        Err((-rc) as u64)
    } else {
        Ok(rc as usize as *mut u8)
    }
}

fn sys_munmap(addr: *mut u8, len: usize) -> Result<(), u64> {
    let rc = unsafe { syscall2(SYS_MUNMAP, addr as usize, len) };
    if rc < 0 {
        Err((-rc) as u64)
    } else {
        Ok(())
    }
}

fn sys_madvise_dontneed(addr: *mut u8, len: usize) -> Result<(), u64> {
    let rc = unsafe { syscall3(SYS_MADVISE, addr as usize, len, MADV_DONTNEED) };
    if rc < 0 {
        Err((-rc) as u64)
    } else {
        Ok(())
    }
}

fn sys_nanosleep_ns(ns: i64) {
    let req = Timespec {
        tv_sec: ns / 1_000_000_000,
        tv_nsec: ns % 1_000_000_000,
    };
    unsafe {
        let _ = syscall2(SYS_NANOSLEEP, (&raw const req) as usize, 0);
    }
}

fn sys_futex_wait(word: &AtomicI32, expected: i32) {
    loop {
        let cur = word.load(Ordering::Acquire);
        if cur != expected {
            return;
        }
        let rc = unsafe {
            syscall4(
                SYS_FUTEX,
                (word as *const AtomicI32) as usize,
                FUTEX_WAIT,
                expected as u32 as usize,
                0,
            )
        };
        if rc == 0 || rc == EAGAIN {
            return;
        }
        if rc != EINTR {
            return;
        }
    }
}

fn sys_futex_wake(word: &AtomicI32, count: i32) {
    unsafe {
        let _ = syscall3(
            SYS_FUTEX,
            (word as *const AtomicI32) as usize,
            FUTEX_WAKE,
            count as usize,
        );
    }
}

fn sys_futex_wake_count(word: &AtomicI32, count: i32) -> isize {
    unsafe {
        syscall3(
            SYS_FUTEX,
            (word as *const AtomicI32) as usize,
            FUTEX_WAKE,
            count as usize,
        )
    }
}

fn sys_futex_wait_once(word: &AtomicI32, expected: i32, timeout_ns: i64) -> isize {
    let ts = Timespec {
        tv_sec: timeout_ns / 1_000_000_000,
        tv_nsec: timeout_ns % 1_000_000_000,
    };
    loop {
        let rc = unsafe {
            syscall4(
                SYS_FUTEX,
                (word as *const AtomicI32) as usize,
                FUTEX_WAIT,
                expected as u32 as usize,
                (&raw const ts) as usize,
            )
        };
        if rc != EINTR {
            return rc;
        }
    }
}

fn sys_futex_requeue(
    src: &AtomicI32,
    cmp: bool,
    nwake: i32,
    nrequeue: i32,
    dst: &AtomicI32,
    expected_val: i32,
) -> isize {
    unsafe {
        syscall6(
            SYS_FUTEX,
            (src as *const AtomicI32) as usize,
            if cmp {
                FUTEX_CMP_REQUEUE
            } else {
                FUTEX_REQUEUE
            },
            nwake as u32 as usize,
            nrequeue as u32 as usize,
            (dst as *const AtomicI32) as usize,
            expected_val as u32 as usize,
        )
    }
}

fn sys_close(fd: usize) -> isize {
    unsafe { syscall1(SYS_CLOSE, fd) }
}

fn sys_pipe2_cloexec(fds: &mut [i32; 2]) -> isize {
    unsafe { syscall2(SYS_PIPE2, fds.as_mut_ptr() as usize, O_CLOEXEC) }
}

fn sys_timerfd_create() -> isize {
    unsafe { syscall2(SYS_TIMERFD_CREATE, CLOCK_MONOTONIC, TFD_CLOEXEC) }
}

fn sys_timerfd_settime(fd: usize, initial_ns: i64, interval_ns: i64) -> isize {
    let its = Itimerspec {
        it_interval: Timespec {
            tv_sec: interval_ns / 1_000_000_000,
            tv_nsec: interval_ns % 1_000_000_000,
        },
        it_value: Timespec {
            tv_sec: initial_ns / 1_000_000_000,
            tv_nsec: initial_ns % 1_000_000_000,
        },
    };
    unsafe { syscall4(SYS_TIMERFD_SETTIME, fd, 0, (&raw const its) as usize, 0) }
}

fn sys_waitpid_exact(pid: i32) -> Result<i32, i32> {
    let mut status = 0i32;
    loop {
        let rc = unsafe { syscall4(SYS_WAIT4, pid as usize, (&raw mut status) as usize, 0, 0) };
        if rc == EINTR {
            continue;
        }
        if rc < 0 {
            return Err((-rc) as i32);
        }
        if (status & 0x7f) != 0 {
            return Err(200 + (status & 0x7f));
        }
        return Ok((status >> 8) & 0xff);
    }
}

fn read_some(fd: usize, buf: &mut [u8]) -> isize {
    loop {
        let rc = unsafe { syscall3(SYS_READ, fd, buf.as_mut_ptr() as usize, buf.len()) };
        if rc == EINTR {
            continue;
        }
        return rc;
    }
}

fn read_to_end(fd: usize, out: &mut [u8]) -> Result<usize, i32> {
    let mut total = 0usize;
    while total < out.len() {
        let rc = read_some(fd, &mut out[total..]);
        if rc < 0 {
            return Err((-rc) as i32);
        }
        if rc == 0 {
            break;
        }
        total += rc as usize;
    }
    Ok(total)
}

extern "C" fn vfork_child_entry(args: *const VforkExecArgs) -> ! {
    let a = unsafe { &*args };
    if a.stdin_fd >= 0 && a.stdin_fd != 0 {
        let rc = unsafe { sys_dup2_fd(a.stdin_fd as usize, 0) };
        if rc < 0 {
            sys_exit(121);
        }
    }
    if a.stdout_fd >= 0 && a.stdout_fd != 1 {
        let rc = unsafe { sys_dup2_fd(a.stdout_fd as usize, 1) };
        if rc < 0 {
            sys_exit(122);
        }
    }
    // `CLONE_VFORK` creates a fresh single-threaded `child_process`; any
    // `SYS_EXECVE` failure is fatal and surfaced directly via exit status.
    let rc = unsafe {
        syscall3(
            SYS_EXECVE,
            a.path as usize,
            a.argv as usize,
            a.envp as usize,
        )
    };
    let err = if rc < 0 {
        ((-rc) as i32).clamp(1, 120)
    } else {
        127
    };
    sys_exit(err)
}

fn ensure_vfork_stack_top(slot: usize) -> Result<usize, i32> {
    let stack_len = 4 * PAGE_SIZE;
    let mut base = VFORK_STACKS[slot].load(Ordering::Acquire);
    if base == 0 {
        let Ok(ptr) = sys_mmap_anon(stack_len) else {
            return Err(12);
        };
        base = ptr as usize;
        VFORK_STACKS[slot].store(base, Ordering::Release);
    }
    Ok(base + stack_len)
}

fn spawn_vfork_execve(
    vfork_slot: usize,
    stdin_fd: i32,
    stdout_fd: i32,
    arg0: &'static [u8],
    flag: &'static [u8],
    num0: Option<u64>,
    num1: Option<u64>,
) -> Result<i32, i32> {
    let stack_top = ensure_vfork_stack_top(vfork_slot)?;
    let frame_addr = (stack_top - 256) & !15;
    let child_sp = frame_addr - 16;
    let frame_ptr = frame_addr as *mut VforkFrame;
    unsafe {
        let mut s0 = [0u8; 24];
        let mut s1 = [0u8; 24];
        if let Some(v0) = num0 {
            let _ = format_u64_cstr(v0, &mut s0);
        }
        if let Some(v1) = num1 {
            let _ = format_u64_cstr(v1, &mut s1);
        }
        write_volatile(&raw mut (*frame_ptr).arg_s0, s0);
        write_volatile(&raw mut (*frame_ptr).arg_s1, s1);
        write_volatile(&raw mut (*frame_ptr).envp, [core::ptr::null()]);

        let mut argv_arr: [*const u8; 6] = [core::ptr::null(); 6];
        argv_arr[0] = arg0.as_ptr();
        argv_arr[1] = flag.as_ptr();
        let mut idx = 2usize;
        if num0.is_some() {
            argv_arr[idx] = (&raw const (*frame_ptr).arg_s0).cast::<u8>();
            idx += 1;
        }
        if num1.is_some() {
            argv_arr[idx] = (&raw const (*frame_ptr).arg_s1).cast::<u8>();
        }
        write_volatile(&raw mut (*frame_ptr).argv, argv_arr);
        write_volatile(
            &raw mut (*frame_ptr).args,
            VforkExecArgs {
                stdin_fd,
                stdout_fd,
                path: SELF_EXE.as_ptr(),
                argv: (&raw const (*frame_ptr).argv).cast::<*const u8>(),
                envp: (&raw const (*frame_ptr).envp).cast::<*const u8>(),
            },
        );
        #[cfg(target_arch = "x86_64")]
        write_volatile(
            (child_sp + 8) as *mut usize,
            (&raw const (*frame_ptr).args) as usize,
        );
        #[cfg(target_arch = "aarch64")]
        {
            write_volatile(
                child_sp as *mut usize,
                (&raw const (*frame_ptr).args) as usize,
            );
            write_volatile((child_sp + 8) as *mut usize, 0);
        }
    }

    // Sibling launchers across `0..vcpus - 1` invoke `CLONE_VFORK` + `execve`
    // concurrently with zero userspace locks: `do_elf_load_vfs` holds a
    // `PROT_NONE` reservation across `[vabase, vabase + valen)` (`mmap_exec_owner`)
    // while mapping segments, and `pprocess_begin_create` returns `-EAGAIN` only
    // during the brief `vfork` creation step on the parent `pprocess`.
    let mut retries = 0u32;
    let ret = loop {
        let r: isize;
        #[cfg(target_arch = "x86_64")]
        unsafe {
            asm!(
                "syscall",
                "test rax, rax",
                "jnz 2f",
                "xor ebp, ebp",
                "pop rdi",
                "call {child}",
                "ud2",
                "2:",
                child = sym vfork_child_entry,
                inlateout("rax") SYS_CLONE => r,
                in("rdi") VFORK_CLONE_FLAGS,
                in("rsi") child_sp + 8,
                in("rdx") 0usize,
                in("r10") 0usize,
                in("r8") 0usize,
                out("rcx") _,
                out("r11") _,
                options(nostack),
            );
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            asm!(
                "svc #0",
                "cbnz x0, 2f",
                "mov x29, xzr",
                "ldr x0, [sp], #16",
                "bl {child}",
                "brk #1",
                "2:",
                child = sym vfork_child_entry,
                inlateout("x0") VFORK_CLONE_FLAGS => r,
                in("x1") child_sp,
                in("x2") 0usize,
                in("x3") 0usize,
                in("x4") 0usize,
                in("x8") SYS_CLONE,
                options(nostack),
            );
        }
        if r == EAGAIN && retries < 20_000 {
            retries += 1;
            unsafe {
                let _ = syscall0(SYS_SCHED_YIELD);
            }
            continue;
        }
        break r;
    };
    if ret <= 0 {
        Err((-ret) as i32)
    } else {
        Ok(ret as i32)
    }
}

fn write_all(fd: usize, mut buf: &[u8]) -> bool {
    while !buf.is_empty() {
        let rc = unsafe { syscall3(SYS_WRITE, fd, buf.as_ptr() as usize, buf.len()) };
        if rc == EINTR {
            continue;
        }
        if rc <= 0 {
            return false;
        }
        buf = &buf[rc as usize..];
    }
    true
}

#[inline(always)]
fn stamp_tag(epoch: u64, tid: usize, pg: usize) -> u64 {
    ((epoch & 0xffff_ffff) << 32) | (((tid as u64) & 0xffff) << 16) | ((pg as u64) & 0xffff)
}

fn record_error(code: u64) {
    let _ = ERROR_CODE.compare_exchange(0, code, Ordering::AcqRel, Ordering::Acquire);
}

fn init_live_mapping(tid: usize) {
    match sys_mmap_anon(LIVE_LEN) {
        Ok(ptr) => {
            let mut pg = 0;
            while pg < LIVE_PAGES {
                unsafe {
                    let slot = ptr.add(pg * PAGE_SIZE).cast::<u64>();
                    if read_volatile(slot) != 0 {
                        record_error(0x1000 | (tid as u64));
                        return;
                    }
                    write_volatile(slot, stamp_tag(0, tid, pg));
                }
                pg += 1;
            }
            LIVE_PTRS[tid].store(ptr as usize, Ordering::Release);
            BOOT_CPU_MASK.fetch_or(1u32 << rdtscp_cpu(), Ordering::AcqRel);
        }
        Err(e) => record_error(0x1100 | e),
    }
}

fn barrier_arrive(workers: usize) {
    ARRIVED.fetch_add(1, Ordering::AcqRel);
    let mut spins = 0u32;
    while ARRIVED.load(Ordering::Acquire) < workers {
        spin_loop();
        spins += 1;
        if spins > 4_000_000 {
            unsafe {
                let _ = syscall0(SYS_SCHED_YIELD);
            }
            spins = 0;
        }
    }
    EPOCH_CPU_MASK.fetch_or(1u32 << rdtscp_cpu(), Ordering::AcqRel);
}

fn run_mmap_dontneed_epoch(tid: usize, epoch: u64) {
    let prev = LIVE_PTRS[tid].load(Ordering::Acquire) as *mut u8;
    if prev.is_null() {
        record_error(0x2000 | (tid as u64));
        return;
    }

    // 1. Verify all 8 pages carried across the preceding stopped-machine live move.
    let mut pg = 0;
    while pg < LIVE_PAGES {
        let got = unsafe { read_volatile(prev.add(pg * PAGE_SIZE).cast::<u64>()) };
        let want = stamp_tag(epoch - 1, tid, pg);
        if got != want {
            record_error(0x2100 | (pg as u64));
            return;
        }
        pg += 1;
    }

    // 2. MADV_DONTNEED even pages concurrently across all online vCPUs (`0xf2` IPI shootdowns).
    pg = 0;
    while pg < LIVE_PAGES {
        if let Err(e) = sys_madvise_dontneed(unsafe { prev.add(pg * PAGE_SIZE) }, PAGE_SIZE) {
            record_error(0x2200 | e);
            return;
        }
        pg += 2;
    }

    // 3. Verify DONTNEED pages read 0 and odd pages retain pre-move contents.
    pg = 0;
    while pg < LIVE_PAGES {
        let got = unsafe { read_volatile(prev.add(pg * PAGE_SIZE).cast::<u64>()) };
        let want = if pg % 2 == 0 {
            0
        } else {
            stamp_tag(epoch - 1, tid, pg)
        };
        if got != want {
            record_error(0x2300 | (pg as u64));
            return;
        }
        pg += 1;
    }

    if let Err(e) = sys_munmap(prev, LIVE_LEN) {
        record_error(0x2400 | e);
        return;
    }
    LIVE_PTRS[tid].store(0, Ordering::Release);

    // 4. Allocate two fresh mappings to stress concurrent bbuddy DONTNEED frame reuse.
    let scratch_a = match sys_mmap_anon(LIVE_LEN) {
        Ok(p) => p,
        Err(e) => {
            record_error(0x2500 | e);
            return;
        }
    };
    let scratch_b = match sys_mmap_anon(LIVE_LEN) {
        Ok(p) => p,
        Err(e) => {
            let _ = sys_munmap(scratch_a, LIVE_LEN);
            record_error(0x2600 | e);
            return;
        }
    };

    pg = 0;
    while pg < LIVE_PAGES {
        unsafe {
            let a_slot = scratch_a.add(pg * PAGE_SIZE).cast::<u64>();
            let b_slot = scratch_b.add(pg * PAGE_SIZE).cast::<u64>();
            if read_volatile(a_slot) != 0 || read_volatile(b_slot) != 0 {
                record_error(0x2700 | (pg as u64));
                let _ = sys_munmap(scratch_a, LIVE_LEN);
                let _ = sys_munmap(scratch_b, LIVE_LEN);
                return;
            }
            write_volatile(a_slot, stamp_tag(epoch.wrapping_add(0x7000_0000), tid, pg));
            write_volatile(b_slot, stamp_tag(epoch, tid, pg));
        }
        pg += 1;
    }

    if let Err(e) = sys_madvise_dontneed(scratch_a, LIVE_LEN) {
        record_error(0x2800 | e);
        let _ = sys_munmap(scratch_a, LIVE_LEN);
        let _ = sys_munmap(scratch_b, LIVE_LEN);
        return;
    }
    if let Err(e) = sys_munmap(scratch_a, LIVE_LEN) {
        record_error(0x2900 | e);
        let _ = sys_munmap(scratch_b, LIVE_LEN);
        return;
    }
    LIVE_PTRS[tid].store(scratch_b as usize, Ordering::Release);
}

fn run_one_check_round(tid: usize, round: u64) {
    let ptr = match sys_mmap_anon(STORM_LEN) {
        Ok(p) => p,
        Err(e) => {
            record_error(0x3000 | e);
            return;
        }
    };
    unsafe {
        let s0 = ptr.cast::<u64>();
        let s2 = ptr.add(2 * PAGE_SIZE).cast::<u64>();
        if read_volatile(s0) != 0 || read_volatile(s2) != 0 {
            record_error(0x3100 | (tid as u64));
            let _ = sys_munmap(ptr, STORM_LEN);
            return;
        }
        let tag = stamp_tag(round.wrapping_add(1), tid, 2);
        write_volatile(s0, tag);
        write_volatile(s2, tag ^ 0x55aa_55aa_55aa_55aa);
        if sys_madvise_dontneed(ptr, STORM_LEN).is_err() || read_volatile(s0) != 0 {
            record_error(0x3200 | (tid as u64));
            let _ = sys_munmap(ptr, STORM_LEN);
            return;
        }
    }
    if let Err(e) = sys_munmap(ptr, STORM_LEN) {
        record_error(0x3300 | e);
    }
}

fn run_litmus2_ring(tid: usize, workers: usize, rounds: u64) {
    let mut hop = 0u64;
    while hop < rounds {
        let want = ((hop as i32).wrapping_mul(workers as i32)).wrapping_add(tid as i32);
        loop {
            let cur = PING_SLOTS[tid].load(Ordering::Acquire);
            if cur == want {
                break;
            }
            let rc = sys_futex_wait_once(&PING_SLOTS[tid], cur, 3_000_000_000);
            if rc < 0 && rc != EAGAIN {
                record_error(0x5000 | (tid as u64));
                return;
            }
        }
        EPOCH_CPU_MASK.fetch_or(1u32 << rdtscp_cpu(), Ordering::AcqRel);
        let next_tid = if tid == workers { 1 } else { tid + 1 };
        if !(tid == workers && hop + 1 == rounds) {
            PING_SLOTS[next_tid].store(want.wrapping_add(1), Ordering::Release);
            sys_futex_wake(&PING_SLOTS[next_tid], 1);
        }
        hop += 1;
    }
}

fn run_litmus2_requeue_worker(tid: usize, workers: usize, round: u64) {
    let coordinator = ((round as usize - 1) % workers) + 1;
    let tag = round as i32;
    if tid != coordinator {
        L2_READY.fetch_add(1, Ordering::AcqRel);
        let rc = sys_futex_wait_once(&L2_SRC, tag, 3_000_000_000);
        if rc != 0 && rc != EAGAIN {
            record_error(0x5100 | (tid as u64));
            return;
        }
        EPOCH_CPU_MASK.fetch_or(1u32 << rdtscp_cpu(), Ordering::AcqRel);
        L2_WOKE.fetch_add(1, Ordering::AcqRel);
        return;
    }

    let need_waiters = workers - 1;
    let mut spins = 0u32;
    while L2_READY.load(Ordering::Acquire) < need_waiters {
        spin_loop();
        spins += 1;
        if spins > 2_000_000 {
            unsafe {
                let _ = syscall0(SYS_SCHED_YIELD);
            }
            spins = 0;
        }
    }
    // Give non-coordinator vCPUs time to enter `pfutex` wait queue on `L2_SRC`.
    sys_nanosleep_ns(300_000);

    // Wrong `val3` on `FUTEX_CMP_REQUEUE` must fail with `-EAGAIN`.
    let bad = sys_futex_requeue(&L2_SRC, true, 1, 1, &L2_DST, tag ^ 0x7fff);
    if bad != EAGAIN {
        record_error(0x5200 | ((bad.unsigned_abs() as u64) & 0xff));
        L2_SRC.store(0, Ordering::Release);
        sys_futex_wake(&L2_SRC, i32::MAX);
        return;
    }

    let nmove = (need_waiters - 1) as i32;
    let use_cmp = round.is_multiple_of(2);
    let rc = sys_futex_requeue(&L2_SRC, use_cmp, 1, nmove, &L2_DST, tag);
    if rc < 0 {
        record_error(0x5300 | ((-rc) as u64));
        L2_SRC.store(0, Ordering::Release);
        sys_futex_wake(&L2_SRC, i32::MAX);
        return;
    }
    let moved_or_woke = rc as usize;
    // Any waiter that had not yet entered `FUTEX_WAIT` saw `L2_SRC` once cleared below.
    L2_SRC.store(0, Ordering::Release);
    let leftover_src = sys_futex_wake_count(&L2_SRC, i32::MAX);
    if moved_or_woke == need_waiters && leftover_src != 0 {
        record_error(0x5400 | (leftover_src as u64));
        sys_futex_wake(&L2_DST, i32::MAX);
        return;
    }
    if nmove > 0 {
        let woke_dst = sys_futex_wake_count(&L2_DST, nmove);
        if moved_or_woke == need_waiters && woke_dst != nmove as isize {
            record_error(0x5500 | (woke_dst as u64));
            return;
        }
    }

    spins = 0;
    while L2_WOKE.load(Ordering::Acquire) < need_waiters {
        spin_loop();
        spins += 1;
        if spins > 2_000_000 {
            sys_futex_wake(&L2_DST, i32::MAX);
            sys_futex_wake(&L2_SRC, i32::MAX);
            unsafe {
                let _ = syscall0(SYS_SCHED_YIELD);
            }
            spins = 0;
        }
    }
    EPOCH_CPU_MASK.fetch_or(1u32 << rdtscp_cpu(), Ordering::AcqRel);
}

fn probe_ap_hostfs_once() {
    let cpu = rdtscp_cpu();
    EPOCH_CPU_MASK.fetch_or(1u32 << cpu, Ordering::AcqRel);
    if cpu == 0 {
        return;
    }
    let mut stat_buf = StatBuf([0u8; 256]);
    let rc = unsafe { sys_stat_path(PROBE_PATH.as_ptr(), &mut stat_buf) };
    if rc == EIO {
        AP_HOSTFS_EIO.fetch_add(1, Ordering::AcqRel);
        return;
    }
    if rc < 0 {
        record_error(0x6000 | ((-rc) as u64));
        return;
    }
    let fd = unsafe {
        syscall4(
            SYS_OPENAT,
            AT_FDCWD as usize,
            PROBE_PATH.as_ptr() as usize,
            O_RDONLY | O_CLOEXEC,
            0,
        )
    };
    if fd == EIO {
        AP_HOSTFS_EIO.fetch_add(1, Ordering::AcqRel);
        return;
    }
    if fd < 0 {
        record_error(0x6100 | ((-fd) as u64));
        return;
    }
    let mut data = [0u8; 16];
    let n = read_some(fd as usize, &mut data);
    let close_rc = sys_close(fd as usize);
    if n != 6 || &data[..6] != b"probe\n" || close_rc != 0 {
        record_error(0x6200 | (cpu as u64));
        return;
    }
    AP_HOSTFS_OK.fetch_add(1, Ordering::AcqRel);
}

extern "C" fn worker_entry(tid: usize) -> ! {
    let mut seen_seq = 0i32;
    loop {
        loop {
            let cur = CMD_SEQ.load(Ordering::Acquire);
            if cur != seen_seq {
                seen_seq = cur;
                break;
            }
            sys_futex_wait(&CMD_SEQ, seen_seq);
        }

        let workers = WORKER_COUNT.load(Ordering::Acquire);
        let mode = WORK_MODE.load(Ordering::Acquire);
        match mode {
            MODE_INIT_LIVE => {
                barrier_arrive(workers);
                init_live_mapping(tid);
            }
            MODE_LITMUS1_EPOCH => {
                barrier_arrive(workers);
                let epoch = CUR_EPOCH.load(Ordering::Acquire);
                run_mmap_dontneed_epoch(tid, epoch);
            }
            MODE_CHECK_EPOCH => {
                barrier_arrive(workers);
                let round = CUR_EPOCH.load(Ordering::Acquire);
                run_one_check_round(tid, round);
            }
            MODE_LITMUS2_RING => {
                barrier_arrive(workers);
                let rounds = CUR_EPOCH.load(Ordering::Acquire);
                run_litmus2_ring(tid, workers, rounds);
            }
            MODE_LITMUS2_REQUEUE => {
                barrier_arrive(workers);
                let round = CUR_EPOCH.load(Ordering::Acquire);
                run_litmus2_requeue_worker(tid, workers, round);
            }
            MODE_LITMUS2_MOVE_WAIT => {
                let tag = CUR_EPOCH.load(Ordering::Acquire) as i32;
                L2_READY.fetch_add(1, Ordering::AcqRel);
                let rc = sys_futex_wait_once(&L2_MOVE_SRC, tag, 15_000_000_000);
                if rc != 0 && rc != EAGAIN {
                    record_error(0x5600 | (tid as u64));
                }
                EPOCH_CPU_MASK.fetch_or(1u32 << rdtscp_cpu(), Ordering::AcqRel);
                L2_WOKE.fetch_add(1, Ordering::AcqRel);
            }
            MODE_PROBE_AP_HOSTFS => {
                barrier_arrive(workers);
                probe_ap_hostfs_once();
            }
            MODE_STORM_COMPUTE => {
                barrier_arrive(workers);
                let mut acc = (tid as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
                loop {
                    acc = acc
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    if (acc & 0xffff) == 0 {
                        COMPUTE_SINK.store(acc ^ u64::from(rdtscp_cpu()), Ordering::Relaxed);
                    }
                    spin_loop();
                }
            }
            MODE_STORM_IPI => {
                barrier_arrive(workers);
                let mut iter = 0u64;
                loop {
                    if let Ok(ptr) = sys_mmap_anon(STORM_LEN) {
                        unsafe {
                            write_volatile(ptr.cast::<u64>(), stamp_tag(iter, tid, 0));
                            write_volatile(
                                ptr.add(2 * PAGE_SIZE).cast::<u64>(),
                                stamp_tag(iter, tid, 2),
                            );
                        }
                        let _ = sys_madvise_dontneed(ptr, STORM_LEN);
                        let _ = sys_munmap(ptr, STORM_LEN);
                    }
                    iter = iter.wrapping_add(1);
                }
            }
            MODE_STORM_HOST_CALLS => {
                // Leave CPU 0 to the BSP controller (`tid = 0`), while every AP worker
                // (`cpu >= 1`) drives synchronous AP `hostfs` (`fs_stat` + `open/read/close`
                // on `G2H[cpu]`) alongside `HostWrite`, pacing with a 100 us sleep every
                // 32 iterations so CPU 0 also halts and flushes batched `HaltReport`s
                // before `kill()`.
                if rdtscp_cpu() != 0 {
                    let dot = [b'.'];
                    let mut stat_buf = StatBuf([0u8; 256]);
                    let mut read_buf = [0u8; 16];
                    let mut iter = 0u32;
                    loop {
                        let st = unsafe { sys_stat_path(PROBE_PATH.as_ptr(), &mut stat_buf) };
                        if st == 0 && (iter & 3) == 0 {
                            let fd = unsafe {
                                syscall4(
                                    SYS_OPENAT,
                                    AT_FDCWD as usize,
                                    PROBE_PATH.as_ptr() as usize,
                                    O_RDONLY | O_CLOEXEC,
                                    0,
                                )
                            };
                            if fd >= 0 {
                                let _ = read_some(fd as usize, &mut read_buf);
                                let _ = sys_close(fd as usize);
                            }
                        }
                        let _ = write_all(1, &dot);
                        iter = iter.wrapping_add(1);
                        if (iter & 31) == 0 {
                            sys_nanosleep_ns(100_000);
                        }
                    }
                }
            }
            MODE_EXIT => {
                let prev = LIVE_PTRS[tid].swap(0, Ordering::AcqRel) as *mut u8;
                if !prev.is_null() {
                    let _ = sys_munmap(prev, LIVE_LEN);
                }
                sys_exit(0);
            }
            _ => {}
        }

        let done = FINISHED.fetch_add(1, Ordering::AcqRel) + 1;
        if done as usize == workers {
            sys_futex_wake(&FINISHED, 1);
        }
    }
}

fn dispatch_workers(mode: u32, epoch: u64, workers: usize) -> Result<u32, u64> {
    WORK_MODE.store(mode, Ordering::Release);
    CUR_EPOCH.store(epoch, Ordering::Release);
    ARRIVED.store(0, Ordering::Release);
    FINISHED.store(0, Ordering::Release);
    ERROR_CODE.store(0, Ordering::Release);
    EPOCH_CPU_MASK.store(0, Ordering::Release);

    let seq = CMD_SEQ.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
    let _ = seq;
    sys_futex_wake(&CMD_SEQ, i32::MAX);

    loop {
        let done = FINISHED.load(Ordering::Acquire);
        if done as usize >= workers {
            break;
        }
        sys_futex_wait(&FINISHED, done);
    }

    let err = ERROR_CODE.load(Ordering::Acquire);
    if err != 0 {
        Err(err)
    } else {
        Ok(EPOCH_CPU_MASK.load(Ordering::Acquire))
    }
}

fn ensure_thread_stack(slot: &AtomicUsize) -> usize {
    let mut base = slot.load(Ordering::Acquire);
    if base == 0 {
        let Ok(ptr) = sys_mmap_anon(STACK_BYTES + PAGE_SIZE) else {
            return 0;
        };
        base = ptr as usize;
        slot.store(base, Ordering::Release);
    }
    base
}

fn spawn_clone_thread(
    stack_slot: &AtomicUsize,
    parent_tid: &AtomicI32,
    child_tid: &AtomicI32,
    entry: extern "C" fn(usize) -> !,
    arg: usize,
) -> bool {
    let base_addr = ensure_thread_stack(stack_slot);
    if base_addr == 0 {
        return false;
    }
    let stack_top = base_addr + STACK_BYTES;
    let tcb_addr = stack_top;
    unsafe {
        // x86-64 TLS self-pointer at %fs:0x0 (`*(u64 *)tp == tp`), with
        // `[arg, entry]` pushed at `[stack_top - 16, stack_top - 8]`.
        write_volatile(tcb_addr as *mut usize, tcb_addr);
        write_volatile((stack_top - 16) as *mut usize, arg);
        write_volatile((stack_top - 8) as *mut usize, entry as usize);
    }
    child_tid.store(1, Ordering::Release);

    let parent_tid_ptr = (parent_tid as *const AtomicI32) as usize;
    let child_tid_ptr = (child_tid as *const AtomicI32) as usize;
    let ret: isize;
    #[cfg(target_arch = "x86_64")]
    unsafe {
        asm!(
            "syscall",
            "test rax, rax",
            "jnz 2f",
            "xor ebp, ebp",
            "pop rdi",
            "pop rax",
            "call rax",
            "ud2",
            "2:",
            inlateout("rax") SYS_CLONE => ret,
            in("rdi") THREAD_CLONE_FLAGS,
            in("rsi") stack_top - 16,
            in("rdx") parent_tid_ptr,
            in("r10") child_tid_ptr,
            in("r8") tcb_addr,
            out("rcx") _,
            out("r11") _,
            options(nostack),
        );
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        asm!(
            "svc #0",
            "cbnz x0, 2f",
            "mov x29, xzr",
            "ldp x0, x9, [sp], #16",
            "blr x9",
            "brk #1",
            "2:",
            inlateout("x0") THREAD_CLONE_FLAGS => ret,
            in("x1") stack_top - 16,
            in("x2") parent_tid_ptr,
            in("x3") tcb_addr,
            in("x4") child_tid_ptr,
            in("x8") SYS_CLONE,
            options(nostack),
        );
    }
    ret > 0
}

fn join_cleartid(child_tid: &AtomicI32, timeout_ns: Option<i64>) {
    loop {
        let alive = child_tid.load(Ordering::Acquire);
        if alive == 0 {
            break;
        }
        match timeout_ns {
            Some(ns) => {
                let _ = sys_futex_wait_once(child_tid, alive, ns);
            }
            None => sys_futex_wait(child_tid, alive),
        }
    }
}

fn spawn_worker(tid: usize) -> bool {
    spawn_clone_thread(
        &WORKER_STACKS[tid],
        &PARENT_TIDS[tid],
        &CHILD_TIDS[tid],
        worker_entry,
        tid,
    )
}

fn rebaseline_live_mappings(workers: usize, final_epoch: u64) -> Result<(), u64> {
    let mut tid = 1;
    while tid <= workers {
        let ptr = LIVE_PTRS[tid].load(Ordering::Acquire) as *mut u8;
        if ptr.is_null() {
            return Err(0x4000 | (tid as u64));
        }
        let mut pg = 0;
        while pg < LIVE_PAGES {
            unsafe {
                let slot = ptr.add(pg * PAGE_SIZE).cast::<u64>();
                if read_volatile(slot) != stamp_tag(final_epoch, tid, pg) {
                    return Err(0x4100 | (pg as u64));
                }
                write_volatile(slot, stamp_tag(0, tid, pg));
            }
            pg += 1;
        }
        tid += 1;
    }
    Ok(())
}

// ── Postcard FunctionCall parser (matches drivers/hl_fc.h) ──────────────

struct FcReader<'a> {
    buf: &'a [u8],
    pos: usize,
    failed: bool,
}

impl<'a> FcReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self {
            buf,
            pos: 0,
            failed: false,
        }
    }

    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        if self.failed || n > self.buf.len().saturating_sub(self.pos) {
            self.failed = true;
            return None;
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Some(s)
    }

    fn uint(&mut self, bits: u32) -> u64 {
        let mut value = 0u64;
        let mut shift = 0u32;
        while shift < bits {
            let Some(b) = self.take(1) else {
                return 0;
            };
            let byte = b[0];
            if bits - shift < 7 && byte >= (1u8 << (bits - shift)) {
                break;
            }
            value |= u64::from(byte & 0x7f) << shift;
            if (byte & 0x80) == 0 {
                return value;
            }
            shift += 7;
        }
        self.failed = true;
        0
    }

    fn string(&mut self) -> Option<&'a [u8]> {
        let n = usize::try_from(self.uint(64)).ok()?;
        self.take(n)
    }
}

fn fc_extract(fc: &[u8], index: usize) -> Option<&[u8]> {
    let mut r = FcReader::new(fc);
    let mut found = None;
    let mut external = 0usize;

    let name = r.string()?;
    if index == usize::MAX {
        found = Some(name);
    }
    let kind = r.take(1)?;
    if kind[0] != 0 {
        return None;
    }
    let ret_count = r.uint(32);
    if r.failed || ret_count > 32 {
        return None;
    }
    let mut ri = 0u64;
    while ri < ret_count {
        if r.uint(32) >= 10 || r.failed {
            return None;
        }
        ri += 1;
    }
    let count = usize::try_from(r.uint(64)).ok()?;
    if r.failed || count > fc.len().saturating_sub(r.pos) {
        return None;
    }
    let mut i = 0;
    while i < count {
        let tag = r.uint(32);
        match tag {
            0 | 1 => {
                let _ = r.uint(32);
            }
            2 | 3 => {
                let _ = r.uint(64);
            }
            4 => {
                let _ = r.take(4);
            }
            5 => {
                let _ = r.take(8);
            }
            6 => {
                let s = r.string()?;
                if i == index {
                    found = Some(s);
                }
            }
            7 => {
                let b = r.take(1)?;
                if b[0] > 1 {
                    return None;
                }
            }
            8 => {
                let bytes = usize::try_from(r.uint(64)).ok()?;
                let flag = r.take(1)?;
                if flag[0] > 1 || bytes > fc.len().saturating_sub(external) {
                    return None;
                }
                external += bytes;
            }
            _ => return None,
        }
        if r.failed {
            return None;
        }
        i += 1;
    }
    if r.failed || external != fc.len().saturating_sub(r.pos) {
        return None;
    }
    found
}

// ── Small formatting helpers ────────────────────────────────────────────

struct BufWriter<'a> {
    buf: &'a mut [u8],
    len: usize,
}

impl<'a> BufWriter<'a> {
    fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, len: 0 }
    }

    fn push_bytes(&mut self, s: &[u8]) {
        let room = self.buf.len().saturating_sub(self.len);
        let n = s.len().min(room);
        self.buf[self.len..self.len + n].copy_from_slice(&s[..n]);
        self.len += n;
    }

    fn push_u64(&mut self, mut n: u64) {
        let mut tmp = [0u8; 20];
        let mut i = tmp.len();
        if n == 0 {
            self.push_bytes(b"0");
            return;
        }
        while n > 0 {
            i -= 1;
            tmp[i] = b'0' + (n % 10) as u8;
            n /= 10;
        }
        self.push_bytes(&tmp[i..]);
    }

    fn push_hex32(&mut self, n: u32) {
        self.push_hex64(u64::from(n));
    }

    fn push_hex64(&mut self, mut n: u64) {
        let hex = b"0123456789abcdef";
        let mut tmp = [0u8; 16];
        let mut i = tmp.len();
        if n == 0 {
            self.push_bytes(b"0");
            return;
        }
        while n > 0 {
            i -= 1;
            tmp[i] = hex[(n & 0xf) as usize];
            n >>= 4;
        }
        self.push_bytes(&tmp[i..]);
    }

    fn as_slice(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

fn parse_u64(s: &[u8]) -> Option<u64> {
    if s.is_empty() {
        return None;
    }
    let mut out = 0u64;
    let mut i = 0;
    while i < s.len() {
        let b = s[i];
        if !b.is_ascii_digit() {
            return None;
        }
        out = out.checked_mul(10)?.checked_add(u64::from(b - b'0'))?;
        i += 1;
    }
    Some(out)
}

fn parse_hex64(mut s: &[u8]) -> Option<u64> {
    if let Some(rest) = s.strip_prefix(b"0x") {
        s = rest;
    }
    if s.is_empty() {
        return None;
    }
    let mut out = 0u64;
    let mut i = 0;
    while i < s.len() {
        let digit = match s[i] {
            b'0'..=b'9' => s[i] - b'0',
            b'a'..=b'f' => s[i] - b'a' + 10,
            b'A'..=b'F' => s[i] - b'A' + 10,
            _ => return None,
        };
        out = out.checked_mul(16)?.checked_add(u64::from(digit))?;
        i += 1;
    }
    Some(out)
}

fn format_u64_cstr(n: u64, buf: &mut [u8; 24]) -> &[u8] {
    let mut w = BufWriter::new(&mut buf[..23]);
    w.push_u64(n);
    let len = w.as_slice().len();
    buf[len] = 0;
    &buf[..len + 1]
}

unsafe fn cstr_bytes<'a>(p: *const u8) -> &'a [u8] {
    if p.is_null() {
        return &[];
    }
    let mut len = 0usize;
    while unsafe { read_volatile(p.add(len)) } != 0 {
        len += 1;
    }
    unsafe { core::slice::from_raw_parts(p, len) }
}

// ── Litmus #3: cross-CPU remote thread termination + timerfd + vfork/execve ─

extern "C" fn ephem_worker_entry(slot: usize) -> ! {
    L3_CPU_MASK.fetch_or(1u32 << rdtscp_cpu(), Ordering::AcqRel);
    let tfd = sys_timerfd_create();
    if tfd < 0 {
        let _ = L3_ERROR.compare_exchange(
            0,
            0x7000 | ((-tfd) as u64),
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        sys_exit(0);
    }
    let tfd = tfd as usize;
    if sys_timerfd_settime(tfd, 800_000, 800_000) < 0 {
        let _ = sys_close(tfd);
        let _ = L3_ERROR.compare_exchange(
            0,
            0x7100 | (slot as u64),
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        sys_exit(0);
    }

    let slots = L3_ACTIVE_SLOTS.load(Ordering::Acquire);
    let mut reads = 0u32;
    let mut exp_bytes = [0u8; 8];
    loop {
        let n = read_some(tfd, &mut exp_bytes);
        if n != 8 {
            let _ = sys_close(tfd);
            let _ = L3_ERROR.compare_exchange(
                0,
                0x7200 | (slot as u64),
                Ordering::AcqRel,
                Ordering::Acquire,
            );
            sys_exit(0);
        }
        let exp = u64::from_ne_bytes(exp_bytes);
        if exp == 0 {
            let _ = sys_close(tfd);
            let _ = L3_ERROR.compare_exchange(
                0,
                0x7300 | (slot as u64),
                Ordering::AcqRel,
                Ordering::Acquire,
            );
            sys_exit(0);
        }
        L3_TFD_EXPIRATIONS.fetch_add(exp, Ordering::AcqRel);
        reads += 1;
        if reads >= 2 {
            // Slot 1 remotely requests termination of sibling threads `2..=slots`.
            if slot == 1 {
                let mut other = 2;
                while other <= slots {
                    CANCEL_FLAGS[other].store(1, Ordering::Release);
                    other += 1;
                }
            }
            if CANCEL_FLAGS[slot].load(Ordering::Acquire) != 0 {
                break;
            }
        }
        if reads > 5_000 {
            break;
        }
    }

    if sys_close(tfd) != 0 {
        let _ = L3_ERROR.compare_exchange(
            0,
            0x7400 | (slot as u64),
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }
    L3_CPU_MASK.fetch_or(1u32 << rdtscp_cpu(), Ordering::AcqRel);
    sys_exit(0)
}

fn spawn_ephem_worker(slot: usize) -> bool {
    spawn_clone_thread(
        &EPHEM_STACKS[slot],
        &EPHEM_PARENT_TIDS[slot],
        &EPHEM_CHILD_TIDS[slot],
        ephem_worker_entry,
        slot,
    )
}

fn run_litmus3(slots: usize, rounds: u64, result_buf: &mut [u8]) -> (i32, usize) {
    if !(2..=MAX_WORKERS).contains(&slots) || rounds == 0 {
        return (30, 0);
    }
    L3_TFD_EXPIRATIONS.store(0, Ordering::Release);
    L3_CPU_MASK.store(0, Ordering::Release);
    L3_ERROR.store(0, Ordering::Release);
    L3_ACTIVE_SLOTS.store(slots, Ordering::Release);

    let mut round = 1u64;
    while round <= rounds {
        let mut s = 1;
        while s <= slots {
            CANCEL_FLAGS[s].store(0, Ordering::Release);
            s += 1;
        }
        s = 1;
        while s <= slots {
            if !spawn_ephem_worker(s) {
                return (31, 0);
            }
            s += 1;
        }

        // Concurrently spawn a `vfork` + `execve` probe process while the `slots`
        // `timerfd` threads execute and cross-cancel across vCPUs.
        let mut pipe_fds = [-1i32; 2];
        if sys_pipe2_cloexec(&mut pipe_fds) < 0 {
            return (32, 0);
        }
        let pid = match spawn_vfork_execve(
            0,
            -1,
            pipe_fds[1],
            SELF_EXE,
            b"--exec-probe\0",
            Some(round),
            None,
        ) {
            Ok(p) => p,
            Err(_) => {
                let _ = sys_close(pipe_fds[0] as usize);
                let _ = sys_close(pipe_fds[1] as usize);
                return (33, 0);
            }
        };
        let _ = sys_close(pipe_fds[1] as usize);

        let mut probe_out = [0u8; 96];
        let Ok(probe_len) = read_to_end(pipe_fds[0] as usize, &mut probe_out) else {
            let _ = sys_close(pipe_fds[0] as usize);
            return (34, 0);
        };
        let _ = sys_close(pipe_fds[0] as usize);
        let Ok(exit_code) = sys_waitpid_exact(pid) else {
            return (35, 0);
        };
        if exit_code != 0 {
            return (36, 0);
        }

        let mut want_prefix_buf = [0u8; 48];
        let mut pw = BufWriter::new(&mut want_prefix_buf);
        pw.push_bytes(b"probe:");
        pw.push_u64(round);
        pw.push_bytes(b":cpu=");
        let want_prefix = pw.as_slice();
        if probe_len < want_prefix.len() || &probe_out[..want_prefix.len()] != want_prefix {
            return (37, 0);
        }

        // Remotely cancel slot 1 (and any stragglers) from CPU 0, then join via CLEARTID.
        s = 1;
        while s <= slots {
            CANCEL_FLAGS[s].store(1, Ordering::Release);
            s += 1;
        }
        s = 1;
        while s <= slots {
            join_cleartid(&EPHEM_CHILD_TIDS[s], Some(5_000_000_000));
            s += 1;
        }
        if L3_ERROR.load(Ordering::Acquire) != 0 {
            return (38, 0);
        }
        round += 1;
    }

    let total_exp = L3_TFD_EXPIRATIONS.load(Ordering::Acquire);
    let cpus = L3_CPU_MASK.load(Ordering::Acquire) | (1u32 << rdtscp_cpu());
    let mut msg = [0u8; 160];
    let mut w = BufWriter::new(&mut msg);
    w.push_bytes(b"litmus3-ok:rounds=");
    w.push_u64(rounds);
    w.push_bytes(b":tfd_exp=");
    w.push_u64(total_exp);
    w.push_bytes(b":cpus=0x");
    w.push_hex32(cpus);
    w.push_bytes(b"\n");
    let _ = write_all(1, w.as_slice());
    let res_len = set_result(result_buf, w.as_slice());
    (0, res_len)
}

// ── Litmus #5: concurrent vfork + execve 3-stage pipelines (a | b | c) ──

#[inline(always)]
fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    if x == 0 {
        x = 0x9e37_79b9_7f4a_7c15;
    }
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[inline(always)]
fn transform_pipeline_byte(b: u8, seed: u64, idx: u64) -> u8 {
    b.rotate_left(3) ^ ((seed as u8).wrapping_add((idx & 0xff) as u8))
}

fn expected_pipeline_fnv(seed: u64, nbytes: u64) -> u64 {
    let mut rng = seed;
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut idx = 0u64;
    while idx < nbytes {
        let word = xorshift64(&mut rng).to_le_bytes();
        let mut k = 0usize;
        while k < 8 && idx < nbytes {
            let b = transform_pipeline_byte(word[k], seed, idx);
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            idx += 1;
            k += 1;
        }
    }
    hash
}

fn run_exec_probe_child(round_bytes: &[u8]) -> ! {
    let tfd = sys_timerfd_create();
    if tfd < 0 {
        sys_exit_group(41);
    }
    let tfd = tfd as usize;
    if sys_timerfd_settime(tfd, 500_000, 0) < 0 {
        let _ = sys_close(tfd);
        sys_exit_group(42);
    }
    let mut exp_bytes = [0u8; 8];
    if read_some(tfd, &mut exp_bytes) != 8 || u64::from_ne_bytes(exp_bytes) == 0 {
        let _ = sys_close(tfd);
        sys_exit_group(43);
    }
    if sys_close(tfd) != 0 {
        sys_exit_group(44);
    }
    let mut msg = [0u8; 96];
    let mut w = BufWriter::new(&mut msg);
    w.push_bytes(b"probe:");
    w.push_bytes(round_bytes);
    w.push_bytes(b":cpu=");
    w.push_u64(u64::from(rdtscp_cpu()));
    w.push_bytes(b"\n");
    if !write_all(1, w.as_slice()) {
        sys_exit_group(45);
    }
    sys_exit_group(0)
}

fn read_exact(fd: usize, mut buf: &mut [u8]) -> bool {
    while !buf.is_empty() {
        let rc = read_some(fd, buf);
        if rc <= 0 {
            return false;
        }
        buf = &mut buf[rc as usize..];
    }
    true
}

fn run_stage_a_child(seed: u64, nbytes: u64) -> ! {
    let mut cpu_a = 1u32 << rdtscp_cpu();
    if !write_all(1, &cpu_a.to_le_bytes()) {
        sys_exit_group(50);
    }
    let mut rng = seed;
    let mut chunk = [0u8; 512];
    let mut sent = 0u64;
    let mut yielded = false;
    while sent < nbytes {
        cpu_a |= 1u32 << rdtscp_cpu();
        let want = ((nbytes - sent) as usize).min(chunk.len());
        let mut pos = 0usize;
        while pos < want {
            let word = xorshift64(&mut rng).to_le_bytes();
            let take = (want - pos).min(8);
            chunk[pos..pos + take].copy_from_slice(&word[..take]);
            pos += take;
        }
        if !write_all(1, &chunk[..want]) {
            sys_exit_group(51);
        }
        sent += want as u64;
        if !yielded && sent >= nbytes / 2 {
            yielded = true;
            sys_sched_yield();
            cpu_a |= 1u32 << rdtscp_cpu();
        }
    }
    if cpu_a == 0 {
        sys_exit_group(50);
    }
    sys_exit_group(0)
}

fn run_stage_b_child(seed: u64) -> ! {
    let mut hdr = [0u8; 4];
    if !read_exact(0, &mut hdr) {
        sys_exit_group(52);
    }
    let mut cpu_ab = u32::from_le_bytes(hdr) | (1u32 << rdtscp_cpu());
    if !write_all(1, &cpu_ab.to_le_bytes()) {
        sys_exit_group(53);
    }
    let mut chunk = [0u8; 512];
    let mut idx = 0u64;
    let mut yielded = false;
    loop {
        let n = read_some(0, &mut chunk);
        if n < 0 {
            sys_exit_group(52);
        }
        if n == 0 {
            break;
        }
        cpu_ab |= 1u32 << rdtscp_cpu();
        let n = n as usize;
        let mut i = 0usize;
        while i < n {
            chunk[i] = transform_pipeline_byte(chunk[i], seed, idx);
            idx += 1;
            i += 1;
        }
        if !write_all(1, &chunk[..n]) {
            sys_exit_group(53);
        }
        if !yielded && idx >= PIPELINE_BYTES / 2 {
            yielded = true;
            sys_sched_yield();
            cpu_ab |= 1u32 << rdtscp_cpu();
        }
    }
    if cpu_ab == 0 {
        sys_exit_group(52);
    }
    sys_exit_group(0)
}

fn run_stage_c_child() -> ! {
    let mut hdr = [0u8; 4];
    if !read_exact(0, &mut hdr) {
        sys_exit_group(54);
    }
    let mut cpu_abc = u32::from_le_bytes(hdr) | (1u32 << rdtscp_cpu());
    let mut chunk = [0u8; 512];
    let mut total_bytes = 0u64;
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    loop {
        let n = read_some(0, &mut chunk);
        if n < 0 {
            sys_exit_group(54);
        }
        if n == 0 {
            break;
        }
        cpu_abc |= 1u32 << rdtscp_cpu();
        let n = n as usize;
        let mut i = 0usize;
        while i < n {
            hash ^= u64::from(chunk[i]);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            i += 1;
        }
        total_bytes += n as u64;
    }
    cpu_abc |= 1u32 << rdtscp_cpu();
    let mut msg = [0u8; 128];
    let mut w = BufWriter::new(&mut msg);
    w.push_bytes(b"stagec:bytes=");
    w.push_u64(total_bytes);
    w.push_bytes(b":fnv=0x");
    w.push_hex64(hash);
    w.push_bytes(b":cpus=0x");
    w.push_hex32(cpu_abc);
    w.push_bytes(b"\n");
    if !write_all(1, w.as_slice()) {
        sys_exit_group(55);
    }
    sys_exit_group(0)
}

extern "C" fn l5_launcher_entry(slot: usize) -> ! {
    L5_LAUNCHER_CPUS.fetch_or(1u32 << rdtscp_cpu(), Ordering::AcqRel);
    let kind = L5_STAGE_KIND[slot].load(Ordering::Acquire);
    let stdin_fd = L5_STDIN_FDS[slot].swap(-1, Ordering::AcqRel);
    let stdout_fd = L5_STDOUT_FDS[slot].swap(-1, Ordering::AcqRel);
    let seed = L5_SEEDS[slot].load(Ordering::Acquire);

    let res = match kind {
        0 => spawn_vfork_execve(
            slot,
            stdin_fd,
            stdout_fd,
            b"stage_a\0",
            b"--stage-a\0",
            Some(seed),
            Some(PIPELINE_BYTES),
        ),
        1 => spawn_vfork_execve(
            slot,
            stdin_fd,
            stdout_fd,
            b"stage_b\0",
            b"--stage-b\0",
            Some(seed),
            None,
        ),
        _ => spawn_vfork_execve(
            slot,
            stdin_fd,
            stdout_fd,
            b"stage_c\0",
            b"--stage-c\0",
            None,
            None,
        ),
    };

    // Release PID 1's exclusively owned pipe ends as soon as `CLONE_VFORK` returns
    // (after the child has duplicated `fdtab` and switched into its `execve` image).
    if stdin_fd >= 0 {
        let _ = sys_close(stdin_fd as usize);
    }
    if stdout_fd >= 0 {
        let _ = sys_close(stdout_fd as usize);
    }

    match res {
        Ok(pid) => match sys_waitpid_exact(pid) {
            Ok(0) => {}
            Ok(code) => {
                let _ = L5_ERROR.compare_exchange(
                    0,
                    0x8100 | (code as u64),
                    Ordering::AcqRel,
                    Ordering::Acquire,
                );
            }
            Err(err) => {
                let _ = L5_ERROR.compare_exchange(
                    0,
                    0x8200 | (err as u64),
                    Ordering::AcqRel,
                    Ordering::Acquire,
                );
            }
        },
        Err(err) => {
            let _ = L5_ERROR.compare_exchange(
                0,
                0x8000 | (err as u64),
                Ordering::AcqRel,
                Ordering::Acquire,
            );
        }
    }

    L5_LAUNCHER_CPUS.fetch_or(1u32 << rdtscp_cpu(), Ordering::AcqRel);
    sys_exit(0)
}

fn ensure_l5_launcher_stack(slot: usize) -> bool {
    ensure_thread_stack(&L5_STACKS[slot]) != 0
}

fn spawn_l5_launcher(slot: usize) -> bool {
    spawn_clone_thread(
        &L5_STACKS[slot],
        &L5_PARENT_TIDS[slot],
        &L5_CHILD_TIDS[slot],
        l5_launcher_entry,
        slot,
    )
}

fn close_unclaimed_l5_slot_fds(from_slot: usize, to_slot: usize) {
    let mut s = from_slot;
    while s <= to_slot {
        let in_fd = L5_STDIN_FDS[s].swap(-1, Ordering::AcqRel);
        if in_fd >= 0 {
            let _ = sys_close(in_fd as usize);
        }
        let out_fd = L5_STDOUT_FDS[s].swap(-1, Ordering::AcqRel);
        if out_fd >= 0 {
            let _ = sys_close(out_fd as usize);
        }
        s += 1;
    }
}

fn join_l5_launchers(count: usize) {
    let mut s = 1;
    while s <= count {
        join_cleartid(&L5_CHILD_TIDS[s], Some(10_000_000_000));
        s += 1;
    }
}

extern "C" fn l5_churn_entry(_arg: usize) -> ! {
    let mut iter = 0u64;
    loop {
        if L5_CHURN_STOP.load(Ordering::Acquire) != 0 && iter > 0 {
            break;
        }
        // Cycle through 4, 8, 12, and 16 pages (`16..=64 KiB`) via `mmap(NULL, ...)`.
        let pages = 4 + (((iter as usize) & 3) * 4);
        let len = pages * PAGE_SIZE;
        let ptr = match sys_mmap_anon(len) {
            Ok(p) => p,
            Err(e) => {
                let _ = L5_CHURN_ERROR.compare_exchange(
                    0,
                    0x9000 | (e & 0xff),
                    Ordering::AcqRel,
                    Ordering::Acquire,
                );
                break;
            }
        };

        let mut bad = false;
        let mut pg = 0usize;
        while pg < pages {
            let head = unsafe { ptr.add(pg * PAGE_SIZE).cast::<u64>() };
            let tail = unsafe { ptr.add((pg + 1) * PAGE_SIZE - 8).cast::<u64>() };
            let h0 = unsafe { read_volatile(head) };
            let t0 = unsafe { read_volatile(tail) };
            if h0 != 0 || t0 != 0 {
                let _ = L5_CHURN_ERROR.compare_exchange(
                    0,
                    0x9100 | (pg as u64),
                    Ordering::AcqRel,
                    Ordering::Acquire,
                );
                bad = true;
                break;
            }
            let tag = 0xc5a5_5a5c_0000_0000u64
                ^ iter.wrapping_mul(0x9e37_79b9_7f4a_7c15)
                ^ ((pg as u64) << 8);
            unsafe {
                write_volatile(head, tag);
                write_volatile(tail, tag.rotate_left(17) ^ 0xa55a_5aa5_a55a_5aa5);
            }
            pg += 1;
        }
        if bad {
            let _ = sys_munmap(ptr, len);
            break;
        }

        // Keep `[ptr, ptr + len)` mapped across a cooperative yield so concurrent
        // `do_elf_load_vfs` PIE loads overlap the live `mmap(NULL)` buffer while
        // preserving `schedcoop` fairness on the churner's vCPU.
        unsafe {
            let _ = syscall0(SYS_SCHED_YIELD);
        }

        pg = 0;
        while pg < pages {
            let head = unsafe { ptr.add(pg * PAGE_SIZE).cast::<u64>() };
            let tail = unsafe { ptr.add((pg + 1) * PAGE_SIZE - 8).cast::<u64>() };
            let tag = 0xc5a5_5a5c_0000_0000u64
                ^ iter.wrapping_mul(0x9e37_79b9_7f4a_7c15)
                ^ ((pg as u64) << 8);
            let want_tail = tag.rotate_left(17) ^ 0xa55a_5aa5_a55a_5aa5;
            let got_h = unsafe { read_volatile(head) };
            let got_t = unsafe { read_volatile(tail) };
            if got_h != tag || got_t != want_tail {
                let _ = L5_CHURN_ERROR.compare_exchange(
                    0,
                    0x9200 | (pg as u64),
                    Ordering::AcqRel,
                    Ordering::Acquire,
                );
                bad = true;
                break;
            }
            pg += 1;
        }
        if let Err(e) = sys_munmap(ptr, len) {
            let _ = L5_CHURN_ERROR.compare_exchange(
                0,
                0x9300 | (e & 0xff),
                Ordering::AcqRel,
                Ordering::Acquire,
            );
            break;
        }
        if bad {
            break;
        }
        iter += 1;
        L5_CHURN_ITERS.store(iter, Ordering::Release);
    }
    sys_exit(0)
}

fn ensure_l5_churn_stack() -> bool {
    ensure_thread_stack(&L5_CHURN_STACK) != 0
}

fn spawn_l5_churner() -> bool {
    L5_CHURN_STOP.store(0, Ordering::Release);
    L5_CHURN_ITERS.store(0, Ordering::Release);
    L5_CHURN_ERROR.store(0, Ordering::Release);
    spawn_clone_thread(
        &L5_CHURN_STACK,
        &L5_CHURN_PARENT_TID,
        &L5_CHURN_CHILD_TID,
        l5_churn_entry,
        0,
    )
}

fn stop_and_join_l5_churner(require_iter: bool) {
    if require_iter {
        let mut yields = 0u32;
        while L5_CHURN_ITERS.load(Ordering::Acquire) == 0
            && L5_CHURN_ERROR.load(Ordering::Acquire) == 0
            && L5_CHURN_CHILD_TID.load(Ordering::Acquire) != 0
            && yields < 10_000
        {
            unsafe {
                let _ = syscall0(SYS_SCHED_YIELD);
            }
            yields += 1;
        }
    }
    L5_CHURN_STOP.store(1, Ordering::Release);
    join_cleartid(&L5_CHURN_CHILD_TID, Some(10_000_000_000));
}

#[inline(always)]
fn fence_sentinel(seed: u64, word_idx: usize) -> u64 {
    0xf3ce_5afe_0000_0000u64
        ^ seed.wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (word_idx as u64).wrapping_mul(0x517c_c1b7_2722_0a95)
}

fn run_fence_probe_child(parent_addr: usize, len: usize) -> ! {
    if parent_addr == 0 || (parent_addr & (PAGE_SIZE - 1)) != 0 || len != FENCE_LEN {
        sys_exit_group(61);
    }
    let self_fd = unsafe {
        syscall4(
            SYS_OPENAT,
            AT_FDCWD as usize,
            SELF_EXE.as_ptr() as usize,
            O_RDONLY | O_CLOEXEC,
            0,
        )
    };
    if self_fd < 0 {
        sys_exit_group(62);
    }

    // 1. Cross-owner `munmap(parent_addr, PAGE_SIZE)` -> `-EPERM` (`-1`).
    let rc_munmap = unsafe { syscall2(SYS_MUNMAP, parent_addr, PAGE_SIZE) };
    if rc_munmap != EPERM {
        let _ = sys_close(self_fd as usize);
        sys_exit_group(63);
    }

    // 2. Cross-owner anonymous `MAP_FIXED` overwrite -> `-EPERM` (`-1`).
    let rc_mmap_anon = unsafe {
        syscall6(
            SYS_MMAP,
            parent_addr,
            PAGE_SIZE,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED,
            usize::MAX,
            0,
        )
    };
    if rc_mmap_anon != EPERM {
        let _ = sys_close(self_fd as usize);
        sys_exit_group(64);
    }

    // 3. Cross-owner file-backed `MAP_PRIVATE | MAP_FIXED` (`do_mmap_private_copy`) -> `-EPERM` (`-1`).
    let rc_mmap_file = unsafe {
        syscall6(
            SYS_MMAP,
            parent_addr,
            PAGE_SIZE,
            PROT_READ,
            MAP_PRIVATE | MAP_FIXED,
            self_fd as usize,
            0,
        )
    };
    if rc_mmap_file != EPERM {
        let _ = sys_close(self_fd as usize);
        sys_exit_group(65);
    }
    if sys_close(self_fd as usize) != 0 {
        sys_exit_group(66);
    }

    // 4. Cross-owner `mprotect(parent_addr, PAGE_SIZE, PROT_READ)` -> `-EPERM` (`-1`).
    let rc_mprotect = unsafe { syscall3(SYS_MPROTECT, parent_addr, PAGE_SIZE, PROT_READ) };
    if rc_mprotect != EPERM {
        sys_exit_group(67);
    }

    // 5. Cross-owner `madvise(parent_addr, PAGE_SIZE, MADV_DONTNEED)` -> `-EPERM` (`-1`).
    let rc_madvise = unsafe { syscall3(SYS_MADVISE, parent_addr, PAGE_SIZE, MADV_DONTNEED) };
    if rc_madvise != EPERM {
        sys_exit_group(68);
    }

    // 6a. Cross-owner `mremap` shrink (`2 * PAGE_SIZE -> PAGE_SIZE`) -> `-EPERM` (`-1`).
    let rc_mremap_shrink =
        unsafe { syscall5(SYS_MREMAP, parent_addr, 2 * PAGE_SIZE, PAGE_SIZE, 0, 0) };
    if rc_mremap_shrink != EPERM {
        sys_exit_group(69);
    }

    // 6b. Cross-owner `mremap` grow (`2 * PAGE_SIZE -> 3 * PAGE_SIZE, MREMAP_MAYMOVE`) -> `-ENOMEM` (`-12`).
    let rc_mremap_grow = unsafe {
        syscall5(
            SYS_MREMAP,
            parent_addr,
            2 * PAGE_SIZE,
            3 * PAGE_SIZE,
            MREMAP_MAYMOVE,
            0,
        )
    };
    if rc_mremap_grow != ENOMEM {
        sys_exit_group(70);
    }

    // Sanity check: child's own `mmap_owner` VMA operations still succeed.
    let Ok(own_ptr) = sys_mmap_anon(PAGE_SIZE) else {
        sys_exit_group(71);
    };
    unsafe {
        write_volatile(own_ptr.cast::<u64>(), 0xfeed_face_cafe_beef);
        if read_volatile(own_ptr.cast::<u64>()) != 0xfeed_face_cafe_beef {
            let _ = sys_munmap(own_ptr, PAGE_SIZE);
            sys_exit_group(72);
        }
    }
    if sys_munmap(own_ptr, PAGE_SIZE).is_err() {
        sys_exit_group(73);
    }

    let mut msg = [0u8; 64];
    let mut w = BufWriter::new(&mut msg);
    w.push_bytes(b"fence-probe-ok:cpu=");
    w.push_u64(u64::from(rdtscp_cpu()));
    w.push_bytes(b"\n");
    if !write_all(1, w.as_slice()) {
        sys_exit_group(74);
    }
    sys_exit_group(0)
}

fn parse_fence_probe_cpu(line: &[u8]) -> Option<u32> {
    let line = trim_ascii(line);
    let rest = line.strip_prefix(b"fence-probe-ok:cpu=")?;
    u32::try_from(parse_u64(rest)?).ok()
}

struct AnonMap {
    ptr: *mut u8,
    len: usize,
}

impl Drop for AnonMap {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let _ = sys_munmap(self.ptr, self.len);
        }
    }
}

fn run_fence_once(vfork_slot: usize, seed: u64) -> Result<u32, i32> {
    let mut map = AnonMap {
        ptr: sys_mmap_anon(FENCE_LEN).map_err(|_| 61)?,
        len: FENCE_LEN,
    };
    let words = FENCE_LEN / 8;
    let base = map.ptr.cast::<u64>();
    let mut i = 0usize;
    while i < words {
        unsafe {
            if read_volatile(base.add(i)) != 0 {
                return Err(62);
            }
            write_volatile(base.add(i), fence_sentinel(seed, i));
        }
        i += 1;
    }

    let mut pipe_fds = [-1i32; 2];
    if sys_pipe2_cloexec(&mut pipe_fds) < 0 {
        return Err(63);
    }

    let pid = match spawn_vfork_execve(
        vfork_slot,
        -1,
        pipe_fds[1],
        b"fence_probe\0",
        b"--fence-probe\0",
        Some(map.ptr as usize as u64),
        Some(FENCE_LEN as u64),
    ) {
        Ok(p) => p,
        Err(_) => {
            let _ = sys_close(pipe_fds[0] as usize);
            let _ = sys_close(pipe_fds[1] as usize);
            return Err(64);
        }
    };
    let _ = sys_close(pipe_fds[1] as usize);

    let mut out_buf = [0u8; 96];
    let read_res = read_to_end(pipe_fds[0] as usize, &mut out_buf);
    let _ = sys_close(pipe_fds[0] as usize);

    let exit_code = sys_waitpid_exact(pid).map_err(|_| 65)?;
    if exit_code != 0 {
        return Err(exit_code);
    }
    let out_len = read_res.map_err(|_| 66)?;
    let child_cpu = parse_fence_probe_cpu(&out_buf[..out_len]).ok_or(67)?;

    // Verify every 64-bit sentinel word in `[ptr, ptr + 2 * PAGE_SIZE)` survived
    // untouched and remains writable (`mprotect(PROT_READ)` was refused).
    i = 0;
    while i < words {
        let want = fence_sentinel(seed, i);
        let got = unsafe { read_volatile(base.add(i)) };
        if got != want {
            return Err(75);
        }
        let flipped = !want;
        unsafe {
            write_volatile(base.add(i), flipped);
            if read_volatile(base.add(i)) != flipped {
                return Err(76);
            }
        }
        i += 1;
    }

    let ptr = core::mem::replace(&mut map.ptr, core::ptr::null_mut());
    sys_munmap(ptr, FENCE_LEN).map_err(|_| 77)?;
    Ok((1u32 << rdtscp_cpu()) | (1u32 << child_cpu))
}

extern "C" fn fence_worker_entry(slot: usize) -> ! {
    FENCE_CPUS.fetch_or(1u32 << rdtscp_cpu(), Ordering::AcqRel);
    let rounds = FENCE_ROUNDS.load(Ordering::Acquire);
    let mut r = 1u64;
    while r <= rounds {
        let seed = ((slot as u64) << 32) ^ r.wrapping_mul(0x9e37_79b9);
        match run_fence_once(slot, seed) {
            Ok(mask) => {
                FENCE_CPUS.fetch_or(mask, Ordering::AcqRel);
            }
            Err(code) => {
                let _ = FENCE_ERROR.compare_exchange(
                    0,
                    0xa000 | (code as u64),
                    Ordering::AcqRel,
                    Ordering::Acquire,
                );
                break;
            }
        }
        r += 1;
    }
    FENCE_CPUS.fetch_or(1u32 << rdtscp_cpu(), Ordering::AcqRel);
    sys_exit(0)
}

fn spawn_fence_worker(slot: usize) -> bool {
    spawn_clone_thread(
        &L5_STACKS[slot],
        &L5_PARENT_TIDS[slot],
        &L5_CHILD_TIDS[slot],
        fence_worker_entry,
        slot,
    )
}

fn run_fence(workers: usize, rounds: u64, result_buf: &mut [u8]) -> (i32, usize) {
    if !(2..=MAX_WORKERS).contains(&workers) || rounds == 0 {
        return (60, 0);
    }
    if ensure_vfork_stack_top(0).is_err() {
        return (60, 0);
    }
    let mut s = 1usize;
    while s <= workers {
        if !ensure_l5_launcher_stack(s) || ensure_vfork_stack_top(s).is_err() {
            return (60, 0);
        }
        s += 1;
    }

    // Direct PID 1 main-thread cross-owner VMA fence check first.
    let pid1_cpus = match run_fence_once(0, 0x1111_2222) {
        Ok(m) => m,
        Err(code) => return (code, 0),
    };

    FENCE_ROUNDS.store(rounds, Ordering::Release);
    FENCE_CPUS.store(pid1_cpus, Ordering::Release);
    FENCE_ERROR.store(0, Ordering::Release);

    s = 1;
    while s <= workers {
        if !spawn_fence_worker(s) {
            join_l5_launchers(s - 1);
            return (61, 0);
        }
        s += 1;
    }
    join_l5_launchers(workers);

    let err = FENCE_ERROR.load(Ordering::Acquire);
    if err != 0 {
        return ((err & 0xff) as i32, 0);
    }
    let cpus = FENCE_CPUS.load(Ordering::Acquire);
    if cpus.count_ones() < 2 {
        return (78, 0);
    }

    let probes = 1 + (workers as u64) * rounds;
    let mut msg = [0u8; 160];
    let mut w = BufWriter::new(&mut msg);
    w.push_bytes(b"fence-ok:workers=");
    w.push_u64(workers as u64);
    w.push_bytes(b":rounds=");
    w.push_u64(rounds);
    w.push_bytes(b":probes=");
    w.push_u64(probes);
    w.push_bytes(b":cpus=0x");
    w.push_hex32(cpus);
    w.push_bytes(b"\n");
    let _ = write_all(1, w.as_slice());
    let res_len = set_result(result_buf, w.as_slice());
    (0, res_len)
}

fn parse_stagec_line(line: &[u8]) -> Option<(u64, u64, u32)> {
    let line = trim_ascii(line);
    let rest = line.strip_prefix(b"stagec:bytes=")?;
    let colon1 = rest.iter().position(|&b| b == b':')?;
    let bytes = parse_u64(&rest[..colon1])?;
    let rest2 = rest[colon1 + 1..].strip_prefix(b"fnv=")?;
    let colon2 = rest2.iter().position(|&b| b == b':')?;
    let fnv = parse_hex64(&rest2[..colon2])?;
    let rest3 = rest2[colon2 + 1..].strip_prefix(b"cpus=")?;
    let cpus = u32::try_from(parse_hex64(rest3)?).ok()?;
    Some((bytes, fnv, cpus))
}

fn run_litmus5(waves: u64, pipes: usize, result_buf: &mut [u8]) -> (i32, usize) {
    if waves == 0 || !(1..=L5_MAX_PIPES).contains(&pipes) {
        return (50, 0);
    }
    let vcpus = online_vcpu_count();
    let valid_cpus = ((1u64 << vcpus) - 1) as u32;
    let total_slots = pipes * 3;
    if ensure_vfork_stack_top(0).is_err() || !ensure_l5_churn_stack() {
        return (50, 0);
    }
    let mut pre_slot = 1usize;
    while pre_slot <= total_slots {
        if !ensure_l5_launcher_stack(pre_slot) || ensure_vfork_stack_top(pre_slot).is_err() {
            return (50, 0);
        }
        pre_slot += 1;
    }
    let mut total_bytes = 0u64;
    let mut xor_fnv = 0u64;
    let mut stage_cpus = 0u32;
    L5_LAUNCHER_CPUS.store(0, Ordering::Release);
    L5_ERROR.store(0, Ordering::Release);
    if !spawn_l5_churner() {
        return (50, 0);
    }

    let mut wave = 1u64;
    while wave <= waves {
        let mut read_fds = [-1i32; L5_MAX_PIPES];
        let mut seeds = [0u64; L5_MAX_PIPES];

        let mut p = 0usize;
        while p < pipes {
            let mut raw = [[-1i32; 2]; 3];
            let mut opened = 0usize;
            while opened < 3 {
                if sys_pipe2_cloexec(&mut raw[opened]) < 0 {
                    let mut c = 0usize;
                    while c < opened {
                        let _ = sys_close(raw[c][0] as usize);
                        let _ = sys_close(raw[c][1] as usize);
                        c += 1;
                    }
                    close_unclaimed_l5_slot_fds(1, p * 3);
                    let mut k = 0;
                    while k < p {
                        let _ = sys_close(read_fds[k] as usize);
                        k += 1;
                    }
                    stop_and_join_l5_churner(false);
                    return (51, 0);
                }
                opened += 1;
            }
            let [p_ab, p_bc, p_out] = raw;

            let seed = wave
                .wrapping_mul(1_009)
                .wrapping_add((p as u64).wrapping_mul(9_176))
                .wrapping_add(0x5eed);
            seeds[p] = seed;
            read_fds[p] = p_out[0];

            let slot_a = p * 3 + 1;
            L5_STAGE_KIND[slot_a].store(0, Ordering::Release);
            L5_STDIN_FDS[slot_a].store(-1, Ordering::Release);
            L5_STDOUT_FDS[slot_a].store(p_ab[1], Ordering::Release);
            L5_SEEDS[slot_a].store(seed, Ordering::Release);

            let slot_b = p * 3 + 2;
            L5_STAGE_KIND[slot_b].store(1, Ordering::Release);
            L5_STDIN_FDS[slot_b].store(p_ab[0], Ordering::Release);
            L5_STDOUT_FDS[slot_b].store(p_bc[1], Ordering::Release);
            L5_SEEDS[slot_b].store(seed, Ordering::Release);

            let slot_c = p * 3 + 3;
            L5_STAGE_KIND[slot_c].store(2, Ordering::Release);
            L5_STDIN_FDS[slot_c].store(p_bc[0], Ordering::Release);
            L5_STDOUT_FDS[slot_c].store(p_out[1], Ordering::Release);
            L5_SEEDS[slot_c].store(0, Ordering::Release);

            p += 1;
        }

        // Deal `3 * pipes` `CLONE_THREAD` stage launchers across `0..vcpus - 1` via
        // `uk_sched_cpu_next()` so `stage_a`, `stage_b`, and `stage_c` `vfork` + `execve`
        // + `wait4` execute concurrently across distinct vCPUs with zero userspace locks
        // while `l5_churn_entry` concurrently churns `mmap(NULL, 16..64 KiB)`/`munmap`.
        let mut s = 1usize;
        while s <= total_slots {
            if !spawn_l5_launcher(s) {
                close_unclaimed_l5_slot_fds(s, total_slots);
                let mut k = 0;
                while k < pipes {
                    let _ = sys_close(read_fds[k] as usize);
                    k += 1;
                }
                join_l5_launchers(s - 1);
                stop_and_join_l5_churner(false);
                return (52, 0);
            }
            s += 1;
        }

        let mut wave_err = 0i32;
        p = 0;
        while p < pipes {
            let mut out_buf = [0u8; 160];
            let read_res = read_to_end(read_fds[p] as usize, &mut out_buf);
            let _ = sys_close(read_fds[p] as usize);
            match read_res {
                Ok(n) => {
                    if let Some((got_bytes, got_fnv, pipe_cpus)) = parse_stagec_line(&out_buf[..n])
                    {
                        let want_fnv = expected_pipeline_fnv(seeds[p], PIPELINE_BYTES);
                        if got_bytes != PIPELINE_BYTES || got_fnv != want_fnv {
                            wave_err = 57;
                        } else if pipe_cpus == 0 || (pipe_cpus & !valid_cpus) != 0 {
                            // One 16 KiB pipe fits in a single 64 KiB pipe buffer and can
                            // run on one stolen vCPU while sibling pipes run on peers;
                            // require valid online CPU bits per pipe and >= 2 vCPUs overall.
                            wave_err = 58;
                        } else {
                            total_bytes += got_bytes;
                            xor_fnv ^= got_fnv;
                            stage_cpus |= pipe_cpus;
                        }
                    } else if wave_err == 0 {
                        wave_err = 56;
                    }
                }
                Err(_) => {
                    if wave_err == 0 {
                        wave_err = 53;
                    }
                }
            }
            p += 1;
        }

        join_l5_launchers(total_slots);
        if wave_err != 0 {
            stop_and_join_l5_churner(false);
            return (wave_err, 0);
        }
        if L5_ERROR.load(Ordering::Acquire) != 0 {
            stop_and_join_l5_churner(false);
            return (55, 0);
        }
        wave += 1;
    }

    stop_and_join_l5_churner(true);
    let churn_iters = L5_CHURN_ITERS.load(Ordering::Acquire);
    if L5_CHURN_ERROR.load(Ordering::Acquire) != 0 || churn_iters == 0 {
        return (54, 0);
    }

    // Verify PID 1 -> `--fence-probe` cross-owner VMA isolation inside Litmus #5 as well.
    if let Err(code) = run_fence_once(0, waves ^ 0x55aa) {
        return (code, 0);
    }

    let launcher_cpus = L5_LAUNCHER_CPUS.load(Ordering::Acquire);
    if stage_cpus.count_ones() < 2
        || (stage_cpus & !valid_cpus) != 0
        || launcher_cpus == 0
        || (launcher_cpus & !valid_cpus) != 0
    {
        return (59, 0);
    }

    let mut msg = [0u8; 224];
    let mut w = BufWriter::new(&mut msg);
    w.push_bytes(b"litmus5-ok:waves=");
    w.push_u64(waves);
    w.push_bytes(b":pipes=");
    w.push_u64(pipes as u64);
    w.push_bytes(b":bytes=");
    w.push_u64(total_bytes);
    w.push_bytes(b":xor_fnv=0x");
    w.push_hex64(xor_fnv);
    w.push_bytes(b":churn=");
    w.push_u64(churn_iters);
    w.push_bytes(b":cpus=0x");
    w.push_hex32(stage_cpus);
    w.push_bytes(b"\n");
    let _ = write_all(1, w.as_slice());
    let res_len = set_result(result_buf, w.as_slice());
    (0, res_len)
}

fn trim_ascii(mut s: &[u8]) -> &[u8] {
    while let [first, rest @ ..] = s {
        if first.is_ascii_whitespace() {
            s = rest;
        } else {
            break;
        }
    }
    while let [rest @ .., last] = s {
        if last.is_ascii_whitespace() {
            s = rest;
        } else {
            break;
        }
    }
    s
}

fn split_cmd(s: &[u8]) -> (&[u8], &[u8]) {
    let s = trim_ascii(s);
    let mut i = 0;
    while i < s.len() && !s[i].is_ascii_whitespace() {
        i += 1;
    }
    (&s[..i], trim_ascii(&s[i..]))
}

fn hl_host_call<'a>(
    hlcall_fd: usize,
    name: &[u8],
    args: &[u8],
    reply_buf: &'a mut [u8],
) -> Result<&'a [u8], i32> {
    let mut hc = HlcallHostcall {
        name: name.as_ptr(),
        name_len: name.len() as u64,
        args: args.as_ptr(),
        args_len: args.len() as u64,
        out: reply_buf.as_mut_ptr(),
        out_cap: reply_buf.len() as u64,
        out_len: 0,
    };
    let rc = unsafe {
        syscall3(
            SYS_IOCTL,
            hlcall_fd,
            HLCALL_IOC_HOSTCALL,
            (&raw mut hc) as usize,
        )
    };
    if rc < 0 {
        return Err((-rc) as i32);
    }
    let n = hc.out_len as usize;
    if n < 1 || n > reply_buf.len() {
        return Err(71);
    }
    if reply_buf[0] == HL_HOST_CALL_OK {
        Ok(&reply_buf[1..n])
    } else {
        Err(1)
    }
}

fn set_result(result_buf: &mut [u8], payload: &[u8]) -> usize {
    let max_payload = result_buf.len().saturating_sub(4);
    let len = payload.len().min(max_payload);
    result_buf[0..4].copy_from_slice(&0i32.to_le_bytes());
    result_buf[4..4 + len].copy_from_slice(&payload[..len]);
    4 + len
}

fn handle_exec(
    hlcall_fd: usize,
    cmd_line: &[u8],
    result_buf: &mut [u8],
    reply_buf: &mut [u8],
) -> (i32, usize) {
    let (verb, rest) = split_cmd(cmd_line);
    if verb == b"spawn" {
        let Some(n) = parse_u64(rest) else {
            return (2, 0);
        };
        let workers = n as usize;
        if !(2..=MAX_WORKERS).contains(&workers) {
            return (2, 0);
        }
        if WORKER_COUNT.load(Ordering::Acquire) != 0 {
            return (3, 0);
        }
        WORKER_COUNT.store(workers, Ordering::Release);
        let mut tid = 1;
        while tid <= workers {
            if !spawn_worker(tid) {
                return (4, 0);
            }
            tid += 1;
        }
        if dispatch_workers(MODE_INIT_LIVE, 0, workers).is_err() {
            return (5, 0);
        }
        let mask = BOOT_CPU_MASK.load(Ordering::Acquire);
        let mut msg = [0u8; 96];
        let mut w = BufWriter::new(&mut msg);
        w.push_bytes(b"spawned:");
        w.push_u64(workers as u64);
        w.push_bytes(b":cpus=0x");
        w.push_hex32(mask);
        w.push_bytes(b"\n");
        let _ = write_all(1, w.as_slice());
        let res_len = set_result(result_buf, w.as_slice());
        return (0, res_len);
    }

    if verb == b"litmus3" {
        let (a0, a1) = split_cmd(rest);
        let (Some(slots), Some(rounds)) = (parse_u64(a0), parse_u64(a1)) else {
            return (30, 0);
        };
        return run_litmus3(slots as usize, rounds, result_buf);
    }

    if verb == b"litmus5" {
        let (a0, a1) = split_cmd(rest);
        let (Some(waves), Some(pipes)) = (parse_u64(a0), parse_u64(a1)) else {
            return (50, 0);
        };
        return run_litmus5(waves, pipes as usize, result_buf);
    }

    if verb == b"fence" {
        let (a0, a1) = split_cmd(rest);
        let (Some(workers), Some(rounds)) = (parse_u64(a0), parse_u64(a1)) else {
            return (60, 0);
        };
        return run_fence(workers as usize, rounds, result_buf);
    }

    let workers = WORKER_COUNT.load(Ordering::Acquire);
    if workers < 2 {
        return (6, 0);
    }

    if verb == b"litmus2" {
        let (a0, a1) = split_cmd(rest);
        let (Some(rounds), Some(moves)) = (parse_u64(a0), parse_u64(a1)) else {
            return (20, 0);
        };
        if rounds == 0 {
            return (20, 0);
        }
        let mut cumulative_cpus = 0u32;

        // Phase 1: tight cross-vCPU FUTEX_WAIT / FUTEX_WAKE ring ping-pong.
        let mut s = 1;
        while s <= workers {
            PING_SLOTS[s].store(if s == 1 { 1 } else { 0 }, Ordering::Release);
            s += 1;
        }
        match dispatch_workers(MODE_LITMUS2_RING, rounds, workers) {
            Ok(mask) => cumulative_cpus |= mask,
            Err(_) => return (21, 0),
        }

        // Phase 2: rotating-coordinator FUTEX_REQUEUE / FUTEX_CMP_REQUEUE handoff.
        let mut r = 1u64;
        while r <= rounds {
            L2_SRC.store(r as i32, Ordering::Release);
            L2_DST.store(0, Ordering::Release);
            L2_READY.store(0, Ordering::Release);
            L2_WOKE.store(0, Ordering::Release);
            match dispatch_workers(MODE_LITMUS2_REQUEUE, r, workers) {
                Ok(mask) => cumulative_cpus |= mask,
                Err(_) => return (22, 0),
            }
            r += 1;
        }

        // Phase 3: FUTEX_WAIT -> FUTEX_CMP_REQUEUE -> stopped-machine move -> FUTEX_WAKE(&dst).
        let mut m = 1u64;
        while m <= moves {
            let tag = m as i32;
            L2_MOVE_SRC.store(tag, Ordering::Release);
            L2_MOVE_DST.store(0, Ordering::Release);
            L2_READY.store(0, Ordering::Release);
            L2_WOKE.store(0, Ordering::Release);
            WORK_MODE.store(MODE_LITMUS2_MOVE_WAIT, Ordering::Release);
            CUR_EPOCH.store(m, Ordering::Release);
            FINISHED.store(0, Ordering::Release);
            ERROR_CODE.store(0, Ordering::Release);
            EPOCH_CPU_MASK.store(0, Ordering::Release);

            CMD_SEQ.fetch_add(1, Ordering::AcqRel);
            sys_futex_wake(&CMD_SEQ, i32::MAX);

            let mut spins = 0u32;
            while L2_READY.load(Ordering::Acquire) < workers {
                spin_loop();
                spins += 1;
                if spins > 2_000_000 {
                    unsafe {
                        let _ = syscall0(SYS_SCHED_YIELD);
                    }
                    spins = 0;
                }
            }
            // Ensure all `workers` threads have entered `pfutex` wait queue on `L2_MOVE_SRC`
            // before requeuing onto `L2_MOVE_DST` and yielding for a stopped-machine move.
            let mut total_rq = 0usize;
            let mut attempts = 0u32;
            while total_rq < workers && attempts < 200 {
                let rem = (workers - total_rq) as i32;
                let rq = sys_futex_requeue(&L2_MOVE_SRC, true, 0, rem, &L2_MOVE_DST, tag);
                if rq < 0 {
                    L2_MOVE_SRC.store(0, Ordering::Release);
                    sys_futex_wake(&L2_MOVE_SRC, i32::MAX);
                    sys_futex_wake(&L2_MOVE_DST, i32::MAX);
                    return (23, 0);
                }
                total_rq += rq as usize;
                if total_rq < workers {
                    sys_nanosleep_ns(100_000);
                }
                attempts += 1;
            }
            if total_rq != workers {
                L2_MOVE_SRC.store(0, Ordering::Release);
                sys_futex_wake(&L2_MOVE_SRC, i32::MAX);
                sys_futex_wake(&L2_MOVE_DST, i32::MAX);
                return (23, 0);
            }
            // Yield with all `workers` threads requeued onto `L2_MOVE_DST` so the
            // host executes a 1-to-1 stopped-machine move across live futex queues.
            sys_nanosleep_ns(500_000);

            if L2_WOKE.load(Ordering::Acquire) != 0 {
                sys_futex_wake(&L2_MOVE_DST, i32::MAX);
                return (24, 0);
            }
            L2_MOVE_SRC.store(0, Ordering::Release);
            let leftover = sys_futex_wake_count(&L2_MOVE_SRC, i32::MAX);
            if leftover != 0 {
                sys_futex_wake(&L2_MOVE_DST, i32::MAX);
                return (24, 0);
            }
            let woke_dst = sys_futex_wake_count(&L2_MOVE_DST, i32::MAX);
            if woke_dst != workers as isize {
                return (25, 0);
            }
            loop {
                let done = FINISHED.load(Ordering::Acquire);
                if done as usize >= workers {
                    break;
                }
                sys_futex_wait(&FINISHED, done);
            }
            if ERROR_CODE.load(Ordering::Acquire) != 0 {
                return (26, 0);
            }
            cumulative_cpus |= EPOCH_CPU_MASK.load(Ordering::Acquire);
            m += 1;
        }

        let mut msg = [0u8; 160];
        let mut w = BufWriter::new(&mut msg);
        w.push_bytes(b"litmus2-ok:rounds=");
        w.push_u64(rounds);
        w.push_bytes(b":moves=");
        w.push_u64(moves);
        w.push_bytes(b":cpus=0x");
        w.push_hex32(cumulative_cpus);
        w.push_bytes(b"\n");
        let _ = write_all(1, w.as_slice());
        let res_len = set_result(result_buf, w.as_slice());
        return (0, res_len);
    }

    if verb == b"probe_ap_hostfs" {
        AP_HOSTFS_OK.store(0, Ordering::Release);
        AP_HOSTFS_EIO.store(0, Ordering::Release);
        let Ok(mask) = dispatch_workers(MODE_PROBE_AP_HOSTFS, 0, workers) else {
            return (27, 0);
        };
        let ok = AP_HOSTFS_OK.load(Ordering::Acquire);
        let eio = AP_HOSTFS_EIO.load(Ordering::Acquire);
        let mut msg = [0u8; 128];
        let mut w = BufWriter::new(&mut msg);
        w.push_bytes(b"ap-hostfs:ok=");
        w.push_u64(ok as u64);
        w.push_bytes(b":eio=");
        w.push_u64(eio as u64);
        w.push_bytes(b":cpus=0x");
        w.push_hex32(mask);
        w.push_bytes(b"\n");
        let _ = write_all(1, w.as_slice());
        let res_len = set_result(result_buf, w.as_slice());
        return (0, res_len);
    }

    if verb == b"litmus1" {
        let Some(iters) = parse_u64(rest) else {
            return (7, 0);
        };
        let mut cumulative_cpus = 0u32;
        let mut epoch = 1u64;
        while epoch <= iters + 1 {
            match dispatch_workers(MODE_LITMUS1_EPOCH, epoch, workers) {
                Ok(mask) => cumulative_cpus |= mask,
                Err(code) => {
                    let mut msg = [0u8; 96];
                    let mut w = BufWriter::new(&mut msg);
                    w.push_bytes(b"litmus1-err:epoch=");
                    w.push_u64(epoch);
                    w.push_bytes(b":code=0x");
                    w.push_hex32(code as u32);
                    w.push_bytes(b"\n");
                    let _ = write_all(2, w.as_slice());
                    return (8, 0);
                }
            }
            if epoch <= iters {
                // Yield with all `workers` OS threads and `LIVE[1..=workers]` VMAs alive
                // so the host performs a 1-to-1 stopped-machine move between epochs.
                sys_nanosleep_ns(5_000_000);
            }
            epoch += 1;
        }
        if rebaseline_live_mappings(workers, iters + 1).is_err() {
            return (9, 0);
        }
        let mut msg = [0u8; 128];
        let mut w = BufWriter::new(&mut msg);
        w.push_bytes(b"litmus1-ok:");
        w.push_u64(iters);
        w.push_bytes(b":cpus=0x");
        w.push_hex32(cumulative_cpus);
        w.push_bytes(b"\n");
        let _ = write_all(1, w.as_slice());
        let res_len = set_result(result_buf, w.as_slice());
        return (0, res_len);
    }

    if verb == b"ckpt" {
        let Some(round) = parse_u64(rest) else {
            return (10, 0);
        };
        CKPT_ROUND.store(round, Ordering::Release);
        let Ok(mask) = dispatch_workers(MODE_CHECK_EPOCH, round, workers) else {
            return (11, 0);
        };
        let mut msg = [0u8; 96];
        let mut w = BufWriter::new(&mut msg);
        w.push_bytes(b"ckpt-ok:");
        w.push_u64(round);
        w.push_bytes(b":cpus=0x");
        w.push_hex32(mask);
        w.push_bytes(b"\n");
        let _ = write_all(1, w.as_slice());
        let res_len = set_result(result_buf, w.as_slice());
        return (0, res_len);
    }

    if verb == b"verify_ckpt" {
        let Some(want_round) = parse_u64(rest) else {
            return (12, 0);
        };
        if CKPT_ROUND.load(Ordering::Acquire) != want_round {
            return (13, 0);
        }
        let Ok(mask) = dispatch_workers(MODE_CHECK_EPOCH, want_round.wrapping_add(100), workers)
        else {
            return (14, 0);
        };
        let mut arg_buf = [0u8; 24];
        let mut aw = BufWriter::new(&mut arg_buf);
        aw.push_u64(want_round);
        let Ok(reply) = hl_host_call(hlcall_fd, b"litmus_ping", aw.as_slice(), reply_buf) else {
            return (15, 0);
        };
        let mut msg = [0u8; 160];
        let mut w = BufWriter::new(&mut msg);
        w.push_bytes(b"recovered=");
        w.push_u64(want_round);
        w.push_bytes(b":");
        w.push_bytes(reply);
        w.push_bytes(b":cpus=0x");
        w.push_hex32(mask);
        w.push_bytes(b"\n");
        let _ = write_all(1, w.as_slice());
        let res_len = set_result(result_buf, w.as_slice());
        return (0, res_len);
    }

    if verb == b"storm_compute" {
        let _ = dispatch_workers(MODE_STORM_COMPUTE, 0, workers);
        return (0, 0);
    }

    if verb == b"storm_ipi_isr" {
        let _ = dispatch_workers(MODE_STORM_IPI, 0, workers);
        return (0, 0);
    }

    if verb == b"storm_host_calls" {
        // Wake AP workers (`cpu >= 1`) to hammer per-vCPU `HostWrite` while BSP
        // (`tid = 0`, `cpu == 0`) drives `SYS_STAT` (`fs_stat`) + `HLCALL_IOC_HOSTCALL`.
        WORK_MODE.store(MODE_STORM_HOST_CALLS, Ordering::Release);
        FINISHED.store(0, Ordering::Release);
        CMD_SEQ.fetch_add(1, Ordering::AcqRel);
        sys_futex_wake(&CMD_SEQ, i32::MAX);

        let mut stat_buf = StatBuf([0u8; 256]);
        let probe_path = b"/mnt/litmus6/probe.txt\0";
        loop {
            unsafe {
                let _ = sys_stat_path(probe_path.as_ptr(), &mut stat_buf);
            }
            let _ = hl_host_call(hlcall_fd, b"litmus_ping", b"tick", reply_buf);
        }
    }

    if verb == b"shutdown" {
        WORK_MODE.store(MODE_EXIT, Ordering::Release);
        CMD_SEQ.fetch_add(1, Ordering::AcqRel);
        sys_futex_wake(&CMD_SEQ, i32::MAX);
        let mut tid = 1;
        while tid <= workers {
            join_cleartid(&CHILD_TIDS[tid], None);
            tid += 1;
        }
        WORKER_COUNT.store(0, Ordering::Release);
        return (0, 0);
    }

    (16, 0)
}

#[repr(align(64))]
struct EntryTcb([usize; 64]);

extern "C" fn driver_entry(base: usize, dyn_ptr: *const Elf64Dyn, orig_sp: *const usize) -> ! {
    unsafe { relocate_pie(base, dyn_ptr) };

    // Establish a valid user-space TLS pointer (`%fs:0x0 == tp` on x86-64;
    // `tpidr_el0` on aarch64) on this diverging entry stack frame with zero
    // heap or `mmap` overhead.
    let mut local_tcb = EntryTcb([0usize; 64]);
    let tp = (&raw mut local_tcb.0[32]) as usize;
    unsafe {
        write_volatile(tp as *mut usize, tp);
        #[cfg(target_arch = "x86_64")]
        if syscall2(SYS_ARCH_PRCTL, ARCH_SET_FS, tp) < 0 {
            sys_exit_group(102);
        }
        #[cfg(target_arch = "aarch64")]
        asm!("msr tpidr_el0, {tp}", tp = in(reg) tp, options(nomem, nostack));
    }

    // Subprocess entrypoints invoked via `vfork` + `execve` during Litmus #3, #5, and fence checks.
    if !orig_sp.is_null() {
        let argc = unsafe { read_volatile(orig_sp) };
        if argc >= 2 {
            let argv = unsafe { orig_sp.add(1).cast::<*const u8>() };
            let arg1 = unsafe { cstr_bytes(*argv.add(1)) };
            if arg1 == b"--exec-probe" && argc >= 3 {
                let arg2 = unsafe { cstr_bytes(*argv.add(2)) };
                run_exec_probe_child(arg2);
            }
            if arg1 == b"--fence-probe" && argc >= 4 {
                let Some(addr) = parse_u64(unsafe { cstr_bytes(*argv.add(2)) }) else {
                    sys_exit_group(61);
                };
                let Some(len) = parse_u64(unsafe { cstr_bytes(*argv.add(3)) }) else {
                    sys_exit_group(61);
                };
                run_fence_probe_child(addr as usize, len as usize);
            }
            if arg1 == b"--stage-a" && argc >= 4 {
                let Some(seed) = parse_u64(unsafe { cstr_bytes(*argv.add(2)) }) else {
                    sys_exit_group(58);
                };
                let Some(nbytes) = parse_u64(unsafe { cstr_bytes(*argv.add(3)) }) else {
                    sys_exit_group(59);
                };
                run_stage_a_child(seed, nbytes);
            }
            if arg1 == b"--stage-b" && argc >= 3 {
                let Some(seed) = parse_u64(unsafe { cstr_bytes(*argv.add(2)) }) else {
                    sys_exit_group(60);
                };
                run_stage_b_child(seed);
            }
            if arg1 == b"--stage-c" {
                run_stage_c_child();
            }
        }
    }

    let hlcall_path = b"/dev/hlcall\0";
    let fd_rc = unsafe {
        syscall4(
            SYS_OPENAT,
            AT_FDCWD as usize,
            hlcall_path.as_ptr() as usize,
            O_RDWR | O_CLOEXEC,
            0,
        )
    };
    if fd_rc < 0 {
        sys_exit_group(103);
    }
    let hlcall_fd = fd_rc as usize;

    let mut cap = 0u64;
    let cap_rc = unsafe {
        syscall3(
            SYS_IOCTL,
            hlcall_fd,
            HLCALL_IOC_MAXLEN,
            (&raw mut cap) as usize,
        )
    };
    if cap_rc < 0 || cap == 0 {
        sys_exit_group(104);
    }
    let cap_len = cap as usize;

    let Ok(call_ptr) = sys_mmap_anon(cap_len) else {
        sys_exit_group(105);
    };
    let Ok(result_ptr) = sys_mmap_anon(cap_len + 16) else {
        sys_exit_group(106);
    };
    let Ok(reply_ptr) = sys_mmap_anon(cap_len + 16) else {
        sys_exit_group(107);
    };
    let call_buf = unsafe { core::slice::from_raw_parts_mut(call_ptr, cap_len) };
    let result_buf = unsafe { core::slice::from_raw_parts_mut(result_ptr, cap_len + 16) };
    let reply_buf = unsafe { core::slice::from_raw_parts_mut(reply_ptr, cap_len + 16) };

    loop {
        let n = unsafe {
            syscall3(
                SYS_READ,
                hlcall_fd,
                call_buf.as_mut_ptr() as usize,
                call_buf.len(),
            )
        };
        if n == EINTR || n == 0 {
            continue;
        }
        if n < 0 {
            sys_exit_group(108);
        }
        let fc = &call_buf[..n as usize];
        let Some(fn_name) = fc_extract(fc, usize::MAX) else {
            let status = -1i32;
            let _ = write_all(hlcall_fd, &status.to_le_bytes());
            continue;
        };

        let (status, result_bytes) = if fn_name == b"Exec" || fn_name == b"GuestExec" {
            match fc_extract(fc, 0) {
                Some(cmd) => handle_exec(hlcall_fd, cmd, result_buf, reply_buf),
                None => (-1, 0),
            }
        } else if fn_name == b"Call" {
            match (fc_extract(fc, 0), fc_extract(fc, 1)) {
                (Some(b"echo"), Some(input)) => {
                    let res_len = set_result(result_buf, input);
                    (0, res_len)
                }
                _ => (-1, 0),
            }
        } else {
            (-1, 0)
        };

        if status != 0 {
            let _ = write_all(hlcall_fd, &status.to_le_bytes());
        } else if result_bytes > 0 && !write_all(hlcall_fd, &result_buf[..result_bytes]) {
            let fail = -1i32;
            let _ = write_all(hlcall_fd, &fail.to_le_bytes());
        }
    }
}
