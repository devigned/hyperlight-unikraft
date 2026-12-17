// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! Dual-architecture (`x86_64` and `aarch64`) GIL-free `#![no_std]` static-PIE
//! stress binary for 2 MiB `mmap_roshare` block mappings, sub-2 MiB
//! break-before-make page splits (`mprotect(PROT_WRITE)`, `madvise(MADV_DONTNEED)`,
//! interior `munmap`), `roshare_privatize`, and cross-CPU TLB shootdowns.

#![no_std]
#![no_main]

use core::arch::{asm, global_asm};
use core::hint::spin_loop;
use core::panic::PanicInfo;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{AtomicI32, AtomicU32, AtomicUsize, Ordering};

const PAGE: usize = 4096;
const LARGE: usize = 2 * 1024 * 1024;
const FILE_LEN: usize = 6 * 1024 * 1024;
const NPAGES: usize = FILE_LEN / PAGE;
const NUM_THREADS: usize = 8;
const STACK_LEN: usize = 16 * PAGE;

const AT_FDCWD: isize = -100;
const O_RDONLY: usize = 0;
const PROT_READ: usize = 1;
const PROT_WRITE: usize = 2;
const MAP_PRIVATE: usize = 0x02;
const MAP_ANONYMOUS: usize = 0x20;
const MADV_DONTNEED: usize = 4;
const FUTEX_WAIT: usize = 0;
const EAGAIN: isize = -11;
const EINTR: isize = -4;

const CLONE_VM: usize = 0x0000_0100;
const CLONE_FS: usize = 0x0000_0200;
const CLONE_FILES: usize = 0x0000_0400;
const CLONE_SIGHAND: usize = 0x0000_0800;
const CLONE_THREAD: usize = 0x0001_0000;
const CLONE_SYSVSEM: usize = 0x0004_0000;
const CLONE_PARENT_SETTID: usize = 0x0010_0000;
const CLONE_CHILD_CLEARTID: usize = 0x0020_0000;
const THREAD_FLAGS: usize = CLONE_VM
    | CLONE_FS
    | CLONE_FILES
    | CLONE_SIGHAND
    | CLONE_THREAD
    | CLONE_SYSVSEM
    | CLONE_PARENT_SETTID
    | CLONE_CHILD_CLEARTID;

#[cfg(target_arch = "x86_64")]
const SYS_CLOSE: usize = 3;
#[cfg(target_arch = "x86_64")]
const SYS_MMAP: usize = 9;
#[cfg(target_arch = "x86_64")]
const SYS_MPROTECT: usize = 10;
#[cfg(target_arch = "x86_64")]
const SYS_MUNMAP: usize = 11;
#[cfg(target_arch = "x86_64")]
const SYS_SCHED_YIELD: usize = 24;
#[cfg(target_arch = "x86_64")]
const SYS_MADVISE: usize = 28;
#[cfg(target_arch = "x86_64")]
const SYS_CLONE: usize = 56;
#[cfg(target_arch = "x86_64")]
const SYS_EXIT: usize = 60;
#[cfg(target_arch = "x86_64")]
const SYS_FUTEX: usize = 202;
#[cfg(target_arch = "x86_64")]
const SYS_EXIT_GROUP: usize = 231;
#[cfg(target_arch = "x86_64")]
const SYS_OPENAT: usize = 257;
#[cfg(target_arch = "x86_64")]
const R_RELATIVE: u64 = 8;

#[cfg(target_arch = "aarch64")]
const SYS_OPENAT: usize = 56;
#[cfg(target_arch = "aarch64")]
const SYS_CLOSE: usize = 57;
#[cfg(target_arch = "aarch64")]
const SYS_EXIT: usize = 93;
#[cfg(target_arch = "aarch64")]
const SYS_EXIT_GROUP: usize = 94;
#[cfg(target_arch = "aarch64")]
const SYS_FUTEX: usize = 98;
#[cfg(target_arch = "aarch64")]
const SYS_SCHED_YIELD: usize = 124;
#[cfg(target_arch = "aarch64")]
const SYS_MUNMAP: usize = 215;
#[cfg(target_arch = "aarch64")]
const SYS_CLONE: usize = 220;
#[cfg(target_arch = "aarch64")]
const SYS_MMAP: usize = 222;
#[cfg(target_arch = "aarch64")]
const SYS_MPROTECT: usize = 226;
#[cfg(target_arch = "aarch64")]
const SYS_MADVISE: usize = 233;
#[cfg(target_arch = "aarch64")]
const R_RELATIVE: u64 = 1027;

static SHARED_FD: AtomicI32 = AtomicI32::new(-1);
static ROUNDS: AtomicUsize = AtomicUsize::new(24);
static READY: AtomicUsize = AtomicUsize::new(0);
static GO: AtomicU32 = AtomicU32::new(0);
static FAILED: AtomicU32 = AtomicU32::new(0);
static CHILD_TIDS: [AtomicI32; NUM_THREADS] = [const { AtomicI32::new(0) }; NUM_THREADS];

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
    entry = sym bbm_main,
);

#[cfg(target_arch = "aarch64")]
global_asm!(
    ".global _start",
    ".weak _DYNAMIC",
    ".hidden _DYNAMIC",
    "_start:",
    "mov x29, #0",
    "mov x2, sp",
    "adrp x0, __ehdr_start",
    "add x0, x0, :lo12:__ehdr_start",
    "adrp x1, _DYNAMIC",
    "add x1, x1, :lo12:_DYNAMIC",
    "bl {entry}",
    "brk #1",
    entry = sym bbm_main,
);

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
        if d.d_tag == 0 {
            break;
        }
        if d.d_tag == 7 {
            rela_off = d.d_val as usize;
        } else if d.d_tag == 8 {
            rela_sz = d.d_val as usize;
        } else if d.d_tag == 9 && d.d_val != 0 {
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
fn on_panic(_: &PanicInfo<'_>) -> ! {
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
pub unsafe extern "C" fn memset(
    dst: *mut core::ffi::c_void,
    val: i32,
    n: usize,
) -> *mut core::ffi::c_void {
    let d = dst.cast::<u8>();
    let b = val as u8;
    let mut i = 0;
    while i < n {
        unsafe { *d.add(i) = b };
        i += 1;
    }
    dst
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
            inlateout("x0") a0 => ret,
            in("x1") a1,
            in("x2") a2,
            in("x3") a3,
            in("x4") a4,
            in("x5") a5,
            in("x8") nr,
            options(nostack),
        );
    }
    ret
}

fn sys_exit(code: i32) -> ! {
    unsafe {
        let _ = syscall6(SYS_EXIT, code as usize, 0, 0, 0, 0, 0);
    }
    loop {
        spin_loop();
    }
}

fn sys_exit_group(code: i32) -> ! {
    unsafe {
        let _ = syscall6(SYS_EXIT_GROUP, code as usize, 0, 0, 0, 0, 0);
    }
    loop {
        spin_loop();
    }
}

fn page_tag(pg: usize) -> u64 {
    ((pg as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ 0xD1B5_4A32_D192_ED03
}

fn check_orig_page(base: usize, pg: usize) -> bool {
    let p = base + pg * PAGE;
    let w0 = unsafe { read_volatile(p as *const u64) };
    let w1 = unsafe { read_volatile((p + 8) as *const u64) };
    let wt = unsafe { read_volatile((p + PAGE - 8) as *const u64) };
    let exp = page_tag(pg);
    w0 == exp && w1 == (pg as u64) && wt == (exp ^ 0x55AA_55AA_55AA_55AA)
}

fn run_bbm_rounds(tid: usize, fd: i32, rounds: usize) -> u32 {
    for r in 0..rounds {
        let rc = unsafe {
            syscall6(
                SYS_MMAP,
                0,
                FILE_LEN,
                PROT_READ,
                MAP_PRIVATE,
                fd as usize,
                0,
            )
        };
        if rc < 0 || (rc as usize) == 0 {
            return 10;
        }
        let addr = rc as usize;
        if (addr & (LARGE - 1)) != 0 {
            return 11;
        }

        let wp = 1 + ((tid * 37 + r * 13) % 508);
        let dp = 512 + 1 + ((tid * 53 + r * 19) % 507);
        let up = 1024 + 1 + ((tid * 29 + r * 11) % 506);

        for pg in [
            0,
            wp - 1,
            wp,
            wp + 2,
            511,
            512,
            dp - 1,
            dp,
            dp + 3,
            1024,
            up - 1,
            up + 4,
            NPAGES - 1,
        ] {
            if !check_orig_page(addr, pg) {
                return 12;
            }
        }

        // 1. Sub-2 MiB mprotect(PROT_WRITE) inside chunk 0 -> BBM split + privatize.
        if unsafe {
            syscall6(
                SYS_MPROTECT,
                addr + wp * PAGE,
                2 * PAGE,
                PROT_READ | PROT_WRITE,
                0,
                0,
                0,
            )
        } != 0
        {
            return 13;
        }
        let sentinel = 0xCAFE_0000_0000_0000u64 | ((tid as u64) << 16) | (r as u64);
        unsafe {
            write_volatile((addr + wp * PAGE) as *mut u64, sentinel);
            write_volatile(
                (addr + (wp + 1) * PAGE + PAGE - 8) as *mut u64,
                sentinel ^ 0x1111,
            );
        }
        if unsafe { read_volatile((addr + wp * PAGE) as *const u64) } != sentinel {
            return 14;
        }
        if !check_orig_page(addr, wp - 1) || !check_orig_page(addr, wp + 2) {
            return 15;
        }

        // 2. Sub-2 MiB MADV_DONTNEED inside chunk 1 -> BBM split + zeroed pages.
        if unsafe {
            syscall6(
                SYS_MADVISE,
                addr + dp * PAGE,
                3 * PAGE,
                MADV_DONTNEED,
                0,
                0,
                0,
            )
        } != 0
        {
            return 16;
        }
        for zpg in [dp, dp + 1, dp + 2] {
            let z0 = unsafe { read_volatile((addr + zpg * PAGE) as *const u64) };
            let zt = unsafe { read_volatile((addr + zpg * PAGE + PAGE - 8) as *const u64) };
            if z0 != 0 || zt != 0 {
                return 17;
            }
        }
        if !check_orig_page(addr, dp - 1) || !check_orig_page(addr, dp + 3) {
            return 18;
        }

        // 3. Sub-2 MiB interior munmap inside chunk 2 -> BBM split + hole unmap.
        if unsafe { syscall6(SYS_MUNMAP, addr + up * PAGE, 4 * PAGE, 0, 0, 0, 0) } != 0 {
            return 19;
        }
        if !check_orig_page(addr, up - 1) || !check_orig_page(addr, up + 4) {
            return 20;
        }

        if unsafe { syscall6(SYS_MUNMAP, addr, FILE_LEN, 0, 0, 0, 0) } != 0 {
            return 21;
        }

        if (r & 3) == 3 {
            unsafe {
                let _ = syscall6(SYS_SCHED_YIELD, 0, 0, 0, 0, 0, 0);
            }
        }
    }
    0
}

extern "C" fn worker_entry(tid: usize) -> ! {
    READY.fetch_add(1, Ordering::AcqRel);
    while GO.load(Ordering::Acquire) == 0 {
        unsafe {
            let _ = syscall6(SYS_SCHED_YIELD, 0, 0, 0, 0, 0, 0);
        }
    }
    let fd = SHARED_FD.load(Ordering::Acquire);
    let rounds = ROUNDS.load(Ordering::Acquire);
    let err = run_bbm_rounds(tid, fd, rounds);
    if err != 0 {
        let _ = FAILED.compare_exchange(0, err, Ordering::AcqRel, Ordering::Acquire);
    }
    sys_exit(0)
}

fn spawn_thread(slot: usize) -> bool {
    let st = unsafe {
        syscall6(
            SYS_MMAP,
            0,
            STACK_LEN,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS,
            usize::MAX,
            0,
        )
    };
    if st <= 0 {
        return false;
    }
    let sp = ((st as usize) + STACK_LEN - 16) & !15;
    unsafe {
        write_volatile(sp as *mut usize, slot);
    }
    CHILD_TIDS[slot].store(-1, Ordering::Release);
    let tid_ptr = (&raw const CHILD_TIDS[slot]) as usize;

    let rc: isize;
    #[cfg(target_arch = "x86_64")]
    unsafe {
        asm!(
            "syscall",
            "test rax, rax",
            "jnz 2f",
            "xor ebp, ebp",
            "pop rdi",
            "and rsp, -16",
            "call {worker}",
            "ud2",
            "2:",
            worker = sym worker_entry,
            inlateout("rax") SYS_CLONE => rc,
            in("rdi") THREAD_FLAGS,
            in("rsi") sp,
            in("rdx") tid_ptr,
            in("r10") tid_ptr,
            in("r8") 0usize,
            out("rcx") _,
            out("r11") _,
        );
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        asm!(
            "svc #0",
            "cbnz x0, 2f",
            "mov x29, #0",
            "ldr x0, [sp], #16",
            "bl {worker}",
            "brk #1",
            "2:",
            worker = sym worker_entry,
            inlateout("x0") THREAD_FLAGS => rc,
            in("x1") sp,
            in("x2") tid_ptr,
            in("x3") 0usize,
            in("x4") tid_ptr,
            in("x8") SYS_CLONE,
        );
    }
    rc > 0
}

fn join_thread(slot: usize) {
    loop {
        let cur = CHILD_TIDS[slot].load(Ordering::Acquire);
        if cur == 0 {
            return;
        }
        let rc = unsafe {
            syscall6(
                SYS_FUTEX,
                (&raw const CHILD_TIDS[slot]) as usize,
                FUTEX_WAIT,
                cur as u32 as usize,
                0,
                0,
                0,
            )
        };
        if rc != 0 && rc != EAGAIN && rc != EINTR {
            unsafe {
                let _ = syscall6(SYS_SCHED_YIELD, 0, 0, 0, 0, 0, 0);
            }
        }
    }
}

extern "C" fn bbm_main(base: usize, dyn_ptr: *const Elf64Dyn, sp: *const usize) -> ! {
    unsafe { relocate_pie(base, dyn_ptr) };

    let argc = unsafe { read_volatile(sp) };
    let single_proc = argc >= 2;
    let path = b"/tmp/roshare_6m.bin\0";
    let fd = unsafe {
        syscall6(
            SYS_OPENAT,
            AT_FDCWD as usize,
            path.as_ptr() as usize,
            O_RDONLY,
            0,
            0,
            0,
        )
    };
    if fd < 0 {
        sys_exit_group(2);
    }
    SHARED_FD.store(fd as i32, Ordering::Release);

    if single_proc {
        // Child-process mode: single-CPU owner -> BBM split + process exit teardown.
        let err = run_bbm_rounds(argc, fd as i32, 10);
        unsafe {
            let _ = syscall6(SYS_CLOSE, fd as usize, 0, 0, 0, 0, 0);
        }
        sys_exit_group(err as i32);
    }

    // Multi-thread mode: 8 CLONE_THREAD workers sharing one VAS (`MMAP_OWNER_MULTI`).
    ROUNDS.store(28, Ordering::Release);
    for slot in 0..NUM_THREADS {
        if !spawn_thread(slot) {
            sys_exit_group(3);
        }
    }
    while READY.load(Ordering::Acquire) < NUM_THREADS {
        unsafe {
            let _ = syscall6(SYS_SCHED_YIELD, 0, 0, 0, 0, 0, 0);
        }
    }
    GO.store(1, Ordering::Release);
    for slot in 0..NUM_THREADS {
        join_thread(slot);
    }
    unsafe {
        let _ = syscall6(SYS_CLOSE, fd as usize, 0, 0, 0, 0, 0);
    }
    let failed = FAILED.load(Ordering::Acquire);
    sys_exit_group(failed as i32)
}
