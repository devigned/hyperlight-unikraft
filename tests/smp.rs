// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! Multi-vCPU boot and runtime tests on Linux x86-64 (KVM and MSHV), Windows
//! x86-64 WHP, and macOS Apple Silicon HVF.
//!
//! Needs the `smp` feature, a Hyperlight carrying the SMP host API and a
//! matching SMP-capable native kernel (`HLUK_SMP_KERNEL`, optionally pinned by
//! `HLUK_SMP_KERNEL_SHA256`).  Without the kernel the tests fail rather than
//! silently skip: a missing paired artifact is not a pass.

#![cfg(all(
    feature = "smp",
    any(
        all(target_os = "linux", target_arch = "x86_64"),
        all(target_os = "windows", target_arch = "x86_64"),
        all(target_os = "macos", target_arch = "aarch64")
    )
))]

use hyperlight_unikraft::{NetworkPolicy, SandboxBuilder, Yield};

fn kernel() -> std::path::PathBuf {
    let p = std::env::var_os("HLUK_SMP_KERNEL")
        .expect("HLUK_SMP_KERNEL must name the paired SMP native kernel");
    let p = std::path::PathBuf::from(p);
    if let Ok(want) = std::env::var("HLUK_SMP_KERNEL_SHA256") {
        use sha2::{Digest, Sha256};
        let bytes = std::fs::read(&p).unwrap();
        let got: String = Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let want = want.trim().to_ascii_lowercase();
        assert!(
            got.starts_with(&want),
            "kernel digest mismatch: got {got}, want {want}"
        );
    }
    p
}

#[test]
fn single_vcpu_is_rejected_by_smp_path_only_when_asked_for_zero() {
    assert!(
        SandboxBuilder::from_kernel(kernel())
            .vcpus(0)
            .boot()
            .is_err()
    );
}

#[tokio::test]
async fn smp_kernel_boots_at_each_supported_count() {
    let n: u32 = std::env::var("HLUK_SMP_VCPUS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2);
    let mut b = SandboxBuilder::from_kernel(kernel())
        .scratch_mb(64)
        .vcpus(n);
    // HLUK_SMP_NET=1 for kernels that exercise host sockets.
    if std::env::var_os("HLUK_SMP_NET").is_some() {
        b = b.network(NetworkPolicy::AllowAll);
    }
    let mut sb = b.boot().unwrap();
    let out = sb.drain_output();
    let err = sb.drain_stderr();
    let code = sb.join().await.unwrap();
    eprintln!("vcpus={n} exit={code}\nstdout={out}\nstderr={err}");
    assert_eq!(code, 0);
}

/// A devfs kernel (real `AsyncHostCallInit` v1, batch and `step_async`) whose
/// guest drives sockets through hostnet on `n` vCPUs.  Returns the output and
/// the number of VM entries the run took.
async fn hostnet_run(n: u32, policy: NetworkPolicy) -> (i32, String, u32) {
    hostnet_run_with("HLUK_SMP_HOSTNET_KERNEL", n, policy).await
}

async fn hostnet_run_with(var: &str, n: u32, policy: NetworkPolicy) -> (i32, String, u32) {
    let path = std::env::var_os(var).unwrap_or_else(|| panic!("{var} must name the paired kernel"));
    let mut sb = SandboxBuilder::from_kernel(path)
        .scratch_mb(64)
        .vcpus(n)
        .network(policy)
        .boot()
        .unwrap();
    let mut steps = 0;
    let status = loop {
        steps += 1;
        assert!(steps < 5000, "the guest is spinning the host");
        if let Yield::Exited { status } = sb.step().await.unwrap() {
            break status;
        }
    };
    (status, sb.drain_output(), steps)
}

#[tokio::test]
async fn hostnet_wake_deadline_pollout_and_options_over_smp() {
    for n in [2, 4, 8] {
        let (status, out, steps) = hostnet_run(n, NetworkPolicy::AllowAll).await;
        eprintln!("vcpus={n} steps={steps}\n{out}");
        assert_eq!(status, 0, "{out}");
        for line in [
            "options ok",
            "deadline ok",
            "wake ok",
            "connect errno=111",
            "PASS",
        ] {
            assert!(out.contains(line), "missing {line:?} in {out:?}");
        }
        // 300 ms idle wait plus 16 paced wakes: a handful of entries each.
        assert!(steps < 400, "{steps} entries");
    }
}

#[tokio::test]
async fn hostnet_policy_refuses_over_smp() {
    let list = hyperlight_unikraft::BlockList::from_hosts(&["127.0.0.2"]).unwrap();
    let (status, out, _) = hostnet_run(2, NetworkPolicy::BlockList(list)).await;
    assert_eq!(status, 0, "{out}");
    // Host-local destinations are refused under a block list.
    assert!(out.contains("sendto errno=13"), "{out:?}");
}

/// The fixture parks a thread in a ReadStdin that stays pending, so socket
/// waits run while an unrelated call is outstanding.  Needs this process's
/// stdin held open and silent (`sleep 600 | cargo test ...`), which the
/// test cannot arrange itself: `HLUK_SMP_HOLD_STDIN=1` says it is so.
#[tokio::test]
async fn hostnet_waits_while_an_unrelated_call_is_pending() {
    assert!(
        std::env::var_os("HLUK_SMP_HOLD_STDIN").is_some(),
        "run with stdin held open and HLUK_SMP_HOLD_STDIN=1"
    );
    for n in [2, 4] {
        let (status, out, steps) = hostnet_run_with(
            "HLUK_SMP_HOSTNET_PENDING_KERNEL",
            n,
            NetworkPolicy::AllowAll,
        )
        .await;
        assert_eq!(status, 0, "{out}");
        for line in ["deadline ok", "wake ok", "PASS"] {
            assert!(out.contains(line), "missing {line:?} in {out:?}");
        }
        assert!(steps < 400, "{steps} entries");
    }
}

/// Drive the `!CONFIG_LIBDEVFS` `sockwait` SMP lifecycle fixture across `2, 4, 8`
/// vCPUs: FD 3 stays `POLLOUT` while an AP worker parks in `poll(rx, POLLIN, -1)`
/// across the first `step`, then receives bytes `1..=16` one datagram per `step`.
#[test]
fn sockwait_ap_udp_poll_and_recv_across_steps() {
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicI32, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    use hyperlight_unikraft::hyperlight_host::SandboxBuilder as VmBuilder;
    use hyperlight_unikraft::hyperlight_host::func::{HostFunction, Registerable};

    let kernel = std::env::var_os("HLUK_SMP_SOCKWAIT_KERNEL")
        .expect("HLUK_SMP_SOCKWAIT_KERNEL must name the paired sockwait fixture kernel");
    let counts: Vec<u32> = match std::env::var("HLUK_SMP_VCPUS") {
        Ok(raw) => vec![raw.parse().expect("HLUK_SMP_VCPUS")],
        Err(_) => vec![2, 4, 8],
    };

    const PAGE_SIZE: usize = 4096;
    const SCRATCH_SIZE: usize = 64 << 20;
    #[cfg(target_arch = "aarch64")]
    const EXN_STACK_TOP: u64 = 0x0000_FFFF_FFFF_DFFF - 0x70 + 1;
    #[cfg(target_arch = "x86_64")]
    const EXN_STACK_TOP: u64 = 0xFFFF_FFFF_FFFF_EFFF - 0x70 + 1;
    const PAGING_BUDGET: u64 = (SCRATCH_SIZE as u64 * 3) / 4;
    const G2H_HALF_PAGES: usize = (64usize * 1024 + 16 + 4096).div_ceil(PAGE_SIZE);
    const G2H_POOL_PAGES: usize = 2 * G2H_HALF_PAGES;
    const H2G_BUFFER_SIZE: usize = 32 * 1024;
    const H2G_POOL_PAGES: usize =
        VmBuilder::DEFAULT_HOST_TO_GUEST_QUEUE_SIZE * H2G_BUFFER_SIZE / PAGE_SIZE;

    for vcpus in counts {
        let out_buf = Arc::new(Mutex::new(Vec::<u8>::new()));
        let exited = Arc::new(Mutex::new(None::<i32>));
        let next_fd = Arc::new(AtomicI32::new(3));
        let rx_queue = Arc::new(Mutex::new(VecDeque::<u8>::new()));

        let mut funcs = hyperlight_unikraft::HostFunctions::default();
        {
            let out_buf = Arc::clone(&out_buf);
            funcs
                .register_host_function(
                    "HostWrite",
                    HostFunction::concurrent(move |b: Vec<u8>| {
                        let len = b.len() as i32;
                        out_buf.lock().unwrap().extend_from_slice(&b);
                        Ok(len)
                    }),
                )
                .unwrap();
        }
        {
            let out_buf = Arc::clone(&out_buf);
            funcs
                .register_host_function(
                    "HostWriteErr",
                    HostFunction::concurrent(move |b: Vec<u8>| {
                        let len = b.len() as i32;
                        out_buf.lock().unwrap().extend_from_slice(&b);
                        Ok(len)
                    }),
                )
                .unwrap();
        }
        {
            let out_buf = Arc::clone(&out_buf);
            funcs
                .register_host_function(
                    "HostPrint",
                    HostFunction::concurrent(move |msg: String| {
                        let b = msg.into_bytes();
                        let len = b.len() as i32;
                        out_buf.lock().unwrap().extend_from_slice(&b);
                        Ok(len)
                    }),
                )
                .unwrap();
        }
        funcs
            .register_host_function("GetCmdLine", || Ok("unikraft-hyperlight".to_string()))
            .unwrap();
        funcs
            .register_host_function("GetMounts", || Ok(String::new()))
            .unwrap();
        funcs
            .register_host_function("GetPagingBudget", || Ok(PAGING_BUDGET))
            .unwrap();
        funcs
            .register_host_function("GetInitrdBase", || Ok(0u64))
            .unwrap();
        funcs
            .register_host_function("GetInitrdSize", || Ok(0u64))
            .unwrap();
        funcs
            .register_host_function("GetExnStackTop", || Ok(EXN_STACK_TOP))
            .unwrap();
        funcs
            .register_host_function(
                "GetWallClockNs",
                HostFunction::concurrent(|| {
                    Ok(SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .unwrap()
                        .as_nanos() as u64)
                }),
            )
            .unwrap();
        funcs
            .register_host_function("GetTscHz", || Ok(0u64))
            .unwrap();
        funcs
            .register_host_function(
                "GetRandomBytes",
                HostFunction::concurrent(|len: u64| Ok(vec![0x5Au8; (len as usize).min(4096)])),
            )
            .unwrap();
        funcs
            .register_host_function("GetHostFsChunkSize", || Ok(65536u64))
            .unwrap();
        funcs
            .register_host_function("GetEnvVars", || Ok(String::new()))
            .unwrap();
        funcs
            .register_host_function("GetResumeState", || Ok(Vec::<u8>::new()))
            .unwrap();
        funcs
            .register_host_function("GetResolvConf", || Ok(String::new()))
            .unwrap();
        funcs
            .register_host_function(
                "ReadStdin",
                HostFunction::concurrent(|| Ok(Vec::<u8>::new())),
            )
            .unwrap();
        funcs
            .register_host_function(
                "ConsoleIsTerminal",
                HostFunction::concurrent(|_: i32| Ok(0)),
            )
            .unwrap();
        funcs
            .register_host_function(
                "Yield",
                HostFunction::concurrent(|_ns: u64, _flags: i32, _status: i32, _b: Vec<u8>| Ok(0)),
            )
            .unwrap();
        funcs
            .register_host_function("DriverReady", HostFunction::concurrent(|| Ok(0)))
            .unwrap();
        funcs
            .register_host_function("CallStarted", HostFunction::concurrent(|| Ok(0)))
            .unwrap();
        funcs
            .register_host_function(
                "CallDone",
                HostFunction::concurrent(|_status: i32, _bytes: Vec<u8>| Ok(0)),
            )
            .unwrap();
        funcs
            .register_host_function(
                "HostCall",
                HostFunction::concurrent(|_name: String, _args: Vec<u8>| Ok(Vec::<u8>::new())),
            )
            .unwrap();
        funcs
            .register_host_function("AsyncHostCallInit", |_version: u64| Ok(0u64))
            .unwrap();
        funcs
            .register_host_function(
                "AsyncHostCallBatch",
                HostFunction::concurrent(|_bytes: Vec<u8>| Ok(Vec::<u8>::new())),
            )
            .unwrap();
        funcs
            .register_host_function("CallRejected", HostFunction::concurrent(|| Ok(0)))
            .unwrap();
        {
            let exited = Arc::clone(&exited);
            funcs
                .register_host_function(
                    "Exited",
                    HostFunction::concurrent(move |status: i32| {
                        *exited.lock().unwrap() = Some(status);
                        Ok(0)
                    }),
                )
                .unwrap();
        }
        {
            let next_fd = Arc::clone(&next_fd);
            funcs
                .register_host_function(
                    "net_socket",
                    HostFunction::concurrent(move |_af: i32, _ty: i32, _proto: i32| {
                        Ok(next_fd.fetch_add(1, Ordering::Relaxed))
                    }),
                )
                .unwrap();
        }
        {
            let rx_queue = Arc::clone(&rx_queue);
            funcs
                .register_host_function(
                    "net_poll",
                    HostFunction::concurrent(move |reqs: Vec<u8>, _timeout_ms: i32| {
                        let has_rx = !rx_queue.lock().unwrap().is_empty();
                        let mut ready = 0i32;
                        let mut revents = Vec::with_capacity(reqs.len() / 8);
                        for entry in reqs.as_chunks::<8>().0 {
                            let fd = i32::from_le_bytes(entry[..4].try_into().unwrap());
                            let ev = i16::from_le_bytes(entry[4..6].try_into().unwrap());
                            let mut rev = 0i16;
                            if (ev & 0x0004) != 0 && (fd == 3 || fd == 4) {
                                rev |= 0x0004;
                            }
                            if (ev & 0x0001) != 0 && fd == 4 && has_rx {
                                rev |= 0x0001;
                            }
                            if rev != 0 {
                                ready += 1;
                            }
                            revents.push(rev);
                        }
                        let mut out = Vec::with_capacity(4 + revents.len() * 2);
                        out.extend_from_slice(&ready.to_le_bytes());
                        for r in revents {
                            out.extend_from_slice(&r.to_le_bytes());
                        }
                        Ok(out)
                    }),
                )
                .unwrap();
        }
        {
            let rx_queue = Arc::clone(&rx_queue);
            funcs
                .register_host_function(
                    "net_recvfrom",
                    HostFunction::concurrent(move |fd: i32, _len: i32| {
                        if fd != 4 {
                            return Ok((-9i32).to_le_bytes().to_vec());
                        }
                        let Some(byte) = rx_queue.lock().unwrap().pop_front() else {
                            return Ok((-11i32).to_le_bytes().to_vec());
                        };
                        let mut out = Vec::with_capacity(12);
                        out.extend_from_slice(&1i32.to_le_bytes());
                        out.extend_from_slice(&0i32.to_le_bytes());
                        out.extend_from_slice(&0u16.to_le_bytes());
                        out.push(0u8);
                        out.push(byte);
                        Ok(out)
                    }),
                )
                .unwrap();
        }
        funcs
            .register_host_function("net_close", HostFunction::concurrent(|_fd: i32| Ok(0)))
            .unwrap();

        let builder = VmBuilder::from_file(&kernel)
            .scratch_size(SCRATCH_SIZE)
            .guest_to_host_pool_pages(G2H_POOL_PAGES)
            .host_to_guest_buffer_size(H2G_BUFFER_SIZE)
            .host_to_guest_pool_pages(H2G_POOL_PAGES)
            .host_functions(funcs)
            .num_vcpus(vcpus)
            .unwrap();
        let timeout = Duration::from_secs(15);
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        let mut sb = {
            #[cfg(feature = "mshv")]
            {
                if std::path::Path::new("/dev/mshv").exists() {
                    builder.build_mshv_smp(timeout).unwrap()
                } else {
                    builder.build_kvm_smp(timeout).unwrap()
                }
            }
            #[cfg(not(feature = "mshv"))]
            {
                builder.build_kvm_smp(timeout).unwrap()
            }
        };
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        let mut sb = builder.build_whp_smp(timeout).unwrap();
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let mut sb = builder.build_hvf_smp(timeout).unwrap();

        // First step: no datagram queued yet, so the AP receiver must stay parked.
        assert_eq!(*exited.lock().unwrap(), None, "sockwait exited during boot");
        let t_first = Instant::now();
        let _: Vec<u8> = sb.call("step", ()).unwrap();
        assert!(t_first.elapsed() < Duration::from_millis(150));
        assert_eq!(
            *exited.lock().unwrap(),
            None,
            "sockwait exited before receiving datagrams"
        );

        // Deliver bytes 1..=16 one datagram per step.
        for b in 1u8..=16 {
            rx_queue.lock().unwrap().push_back(b);
            let t_step = Instant::now();
            let _: Vec<u8> = sb.call("step", ()).unwrap();
            assert!(
                t_step.elapsed() < Duration::from_millis(150),
                "sockwait step {b} took {:?}",
                t_step.elapsed()
            );
        }

        // Allow up to 4 drain steps for join + exit if needed.
        for _ in 0..4 {
            if exited.lock().unwrap().is_some() {
                break;
            }
            let _: Vec<u8> = sb.call("step", ()).unwrap();
        }

        let text = String::from_utf8_lossy(&out_buf.lock().unwrap()).into_owned();
        assert_eq!(*exited.lock().unwrap(), Some(0), "vcpus={vcpus}: {text:?}");
        assert!(text.contains("smptest: PASS"), "vcpus={vcpus}: {text:?}");
    }
}

pub(crate) fn push_cpio_entry(
    out: &mut Vec<u8>,
    ino: u32,
    mode: u32,
    nlink: u32,
    name: &str,
    data: &[u8],
) {
    let fields = [
        ino,
        mode,
        0,
        0,
        nlink,
        0,
        data.len() as u32,
        0,
        0,
        0,
        0,
        name.len() as u32 + 1,
        0,
    ];
    out.extend_from_slice(b"070701");
    for f in fields {
        out.extend_from_slice(format!("{f:08X}").as_bytes());
    }
    out.extend_from_slice(name.as_bytes());
    out.push(0);
    while !out.len().is_multiple_of(4) {
        out.push(0);
    }
    out.extend_from_slice(data);
    while !out.len().is_multiple_of(4) {
        out.push(0);
    }
}

/// A deterministic newc archive of one small file, `hello` = "hello\n".
fn tiny_cpio() -> Vec<u8> {
    let mut out = Vec::new();
    push_cpio_entry(&mut out, 1, 0o100644, 1, "hello", b"hello\n");
    push_cpio_entry(&mut out, 0, 0, 1, "TRAILER!!!", b"");
    out
}

/// Boot `path` as the initrd of a 2-vCPU guest and check what the guest
/// reports: the window for the length, the exact length and a clean exit.
async fn boot_initrd(path: &std::path::Path, len: u64) {
    let kernel = std::env::var_os("HLUK_SMP_INITRD_KERNEL")
        .expect("HLUK_SMP_INITRD_KERNEL must name the paired initrd-reading kernel");
    let mut sb = SandboxBuilder::from_kernel(kernel)
        .initrd(path)
        .scratch_mb(64)
        .vcpus(2)
        .boot()
        .unwrap();
    let out = sb.drain_output();
    let code = sb.join().await.unwrap();
    let base = if len <= 17_547_264 {
        0xfef00000u64
    } else {
        1 << 32
    };
    eprintln!("len={len}\n{out}");
    assert!(out.contains(&format!("base={base:x} len={len}\n")), "{out}");
    assert_eq!(code, 0);
}

/// Fresh SMP boot with an initrd across both fixed windows' bounds, including
/// zero-copy `SealedKvmSmpInitrd` reuse across low and high windows.
#[tokio::test]
async fn smp_fresh_boot_maps_small_and_large_initrds() {
    let kernel = std::env::var_os("HLUK_SMP_INITRD_KERNEL")
        .expect("HLUK_SMP_INITRD_KERNEL must name the paired initrd-reading kernel");
    for len in [248u64, 17_547_264, 17_547_265, 42_512_384, 71_413_760] {
        let path =
            std::env::temp_dir().join(format!("hluk-tiny-{}-{len}.cpio", std::process::id()));
        let mut bytes = tiny_cpio();
        bytes.resize(len as usize, 0);
        std::fs::write(&path, bytes).unwrap();
        boot_initrd(&path, len).await;
        if matches!(len, 248 | 17_547_265) {
            let sealed = hyperlight_unikraft::SealedSmpInitrd::from_file(&path).unwrap();
            let base = if len <= 17_547_264 {
                0xfef00000u64
            } else {
                1 << 32
            };
            for _ in 0..2 {
                let mut sb = SandboxBuilder::from_kernel(&kernel)
                    .sealed_smp_initrd(sealed.clone())
                    .scratch_mb(64)
                    .vcpus(2)
                    .boot()
                    .unwrap();
                let out = sb.drain_output();
                let code = sb.join().await.unwrap();
                assert!(out.contains(&format!("base={base:x} len={len}\n")), "{out}");
                assert_eq!(code, 0);
            }
        }
        let _ = std::fs::remove_file(&path);
    }
}

/// A stock rootfs archive (`HLUK_SMP_STOCK_ROOTFS`), mapped and inspected by
/// a native guest only; this runs no Linux ELF.
#[tokio::test]
async fn smp_fresh_boot_maps_a_stock_rootfs_archive() {
    let path = std::path::PathBuf::from(
        std::env::var_os("HLUK_SMP_STOCK_ROOTFS").expect("HLUK_SMP_STOCK_ROOTFS"),
    );
    let len = std::fs::metadata(&path).unwrap().len();
    boot_initrd(&path, len).await;
}

/// An archive that does not fit either fixed window, or is empty, is refused
/// before boot; it is never truncated or mapped elsewhere.
#[test]
fn smp_initrd_oversize_and_empty_are_refused() {
    let dir = std::env::temp_dir().join(format!("hluk-initrd-edge-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (name, len) in [("empty", 0u64), ("over", 0x1000_0000 + 1)] {
        let path = dir.join(name);
        let f = std::fs::File::create(&path).unwrap();
        f.set_len(len).unwrap();
        let err = SandboxBuilder::from_kernel(kernel())
            .initrd(&path)
            .scratch_mb(64)
            .vcpus(2)
            .boot()
            .err()
            .expect("must be refused");
        eprintln!("{name}: {err}");
        assert!(err.to_string().contains("never truncated"), "{err}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The CPL0 syscall boot is refused, never downgraded, on one vCPU.
#[test]
fn cpl0_syscall_boot_refuses_one_vcpu() {
    let err = SandboxBuilder::from_kernel("/nonexistent/kernel")
        .smp_cpl0_syscalls(true)
        .boot()
        .err()
        .expect("one vCPU must be refused");
    assert!(err.to_string().contains("at least 2 vCPUs"), "{err}");
}

/// Paired Linux ELF smoke on 2 vCPUs (`HLUK_SMP_SYSCALL_KERNEL` + `HLUK_SMP_SYSCALL_ROOTFS`).
#[tokio::test]
async fn smp_linux_elf_python_smoke() {
    let kernel = std::env::var_os("HLUK_SMP_SYSCALL_KERNEL").expect("HLUK_SMP_SYSCALL_KERNEL");
    let rootfs = std::env::var_os("HLUK_SMP_SYSCALL_ROOTFS").expect("HLUK_SMP_SYSCALL_ROOTFS");
    let mut sb = SandboxBuilder::from_kernel(kernel)
        .initrd(rootfs)
        .scratch_mb(256)
        .vcpus(2)
        .smp_cpl0_syscalls(true)
        .boot()
        .unwrap();
    let stats_before = sb.smp_exit_stats().unwrap();
    sb.run("import sys; print('hluk-smp-' + str(6 * 7), sys.version.split()[0])")
        .await
        .unwrap();
    let delta = sb.smp_exit_stats().unwrap() - stats_before;
    assert!(
        delta.virtq_notify_exits >= 1 && delta.vm_exits >= 1 && delta.halt_exits >= 1,
        "unexpected SMP exit delta: {delta:?}"
    );
    #[cfg(target_arch = "x86_64")]
    assert!(
        delta.host_calls >= 1,
        "unexpected x86-64 SMP host_calls delta: {delta:?}"
    );
    let out = sb.drain_output();
    assert!(out.contains("hluk-smp-42 3."), "{out}");
}

async fn assert_successive_python_calls(
    sb: &mut hyperlight_unikraft::AppSandbox,
    mut between: impl FnMut(&mut hyperlight_unikraft::AppSandbox, u32),
) {
    for i in 1..=4u32 {
        let code = if i == 1 {
            "acc = 0".to_string()
        } else {
            format!("acc += {i} * {i}; print('r{i}=' + str(acc))")
        };
        sb.run(code).await.unwrap();
        let out = sb.drain_output();
        if i > 1 {
            let want = [0, 0, 4, 13, 29][i as usize];
            assert!(out.contains(&format!("r{i}={want}")), "{out}");
        }
        between(sb, i);
    }
    sb.run("import threading; r=[]; ts=[threading.Thread(target=lambda k=k: r.append(k*k)) for k in range(4)]; [t.start() for t in ts]; [t.join() for t in ts]; print('t=' + str(sum(r)))")
        .await
        .unwrap();
    assert!(sb.drain_output().contains("t=14"));
}

/// Successive retained calls on one instance at `HLUK_SMP_VCPUS` (2, 4 or 8).
#[tokio::test]
async fn smp_linux_elf_python_successive_calls() {
    let kernel = std::env::var_os("HLUK_SMP_SYSCALL_KERNEL").expect("HLUK_SMP_SYSCALL_KERNEL");
    let rootfs = std::env::var_os("HLUK_SMP_SYSCALL_ROOTFS").expect("HLUK_SMP_SYSCALL_ROOTFS");
    let vcpus: u32 = std::env::var("HLUK_SMP_VCPUS")
        .ok()
        .and_then(|v| v.parse().ok())
        .expect("HLUK_SMP_VCPUS");
    let mut sb = SandboxBuilder::from_kernel(kernel)
        .initrd(rootfs)
        .scratch_mb(256)
        .vcpus(vcpus)
        .smp_cpl0_syscalls(true)
        .boot()
        .unwrap();
    assert_successive_python_calls(&mut sb, |_, _| {}).await;
}

/// The embedded guest refuses 1-to-N snapshot entry points with `Error::Vcpus`,
/// writes nothing, and keeps serving successive calls.
#[cfg(feature = "smp-embedded-guest")]
#[tokio::test]
async fn smp_embedded_guest_refuses_snapshots_and_keeps_serving() {
    fn refused<T>(r: hyperlight_unikraft::Result<T>, n: u32) {
        match r {
            Err(hyperlight_unikraft::Error::Vcpus { requested, .. }) => assert_eq!(requested, n),
            Err(e) => panic!("wrong error: {e}"),
            Ok(_) => panic!("expected a refusal for {n} vCPUs"),
        }
    }
    let rootfs = std::env::var_os("HLUK_SMP_SYSCALL_ROOTFS").expect("HLUK_SMP_SYSCALL_ROOTFS");
    let n: u32 = std::env::var("HLUK_SMP_VCPUS")
        .ok()
        .and_then(|v| v.parse().ok())
        .expect("HLUK_SMP_VCPUS");
    let tmp = tempfile::tempdir().unwrap();
    let absent = tmp.path().join("absent");
    let mut sb = SandboxBuilder::from_embedded_smp_cpl0()
        .initrd(rootfs)
        .scratch_mb(256)
        .vcpus(n)
        .boot()
        .unwrap();
    let handle = sb.interrupt_handle();
    assert!(!handle.dropped());
    assert_successive_python_calls(&mut sb, |sb, i| {
        match i {
            1 => refused(sb.snapshot(), n),
            2 => refused(sb.snapshot_with_scratch_mb(64), n),
            3 => refused(sb.snapshot_to(&absent), n),
            _ => refused(sb.restore_from(&absent), n),
        }
        assert!(!absent.exists());
    })
    .await;
    assert!(!handle.dropped());
    drop(sb);
    assert!(handle.dropped());
    assert_eq!(std::fs::read_dir(tmp.path()).unwrap().count(), 0);
}

// ── Synchronous hostfs from application processors ─────────────────────
//
// Needs `HLUK_SMP_HOSTFS_KERNEL`: a devfs+hostfs native fixture on a guest
// whose hostfs admits APs. The fixture mounts index 0 at /mnt/ap (rw) and
// index 1 at /mnt/ro (ro). Seed files: bsp.bin "bsp-data", ap-a.bin "AAAA",
// ap-b.bin "BBBB". It prints one line per check, exactly:
//   `bsp cpu=0 read ok`        BSP reads /mnt/ap/bsp.bin
//   `ap read cpu=<n> ok`       an AP reads /mnt/ap/bsp.bin (n >= 1)
//   `ap write cpu=<n> ok`      an AP writes /mnt/ap/ap-out.txt = "from-ap"
//   `ap enoent errno=2`, `ap erofs errno=30`, then `PASS`.
// Only with 4 or more vCPUs, a separate phase has two threads pinned to two
// different APs read /mnt/ap/ap-a.bin and /mnt/ap/ap-b.bin from offset 0 at
// once and print `overlap file=ap-a.bin cpu=<n>` and `overlap file=ap-b.bin
// cpu=<m>`. No other read is held up by the host.

use hyperlight_unikraft::{DirEntry, FileStat, FsBackend, FsFuture, Mount};
use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

fn hostfs_dir() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    for (name, bytes) in [
        ("ap-a.bin", "AAAA"),
        ("ap-b.bin", "BBBB"),
        ("bsp.bin", "bsp-data"),
    ] {
        std::fs::write(dir.path().join(name), bytes).unwrap();
    }
    dir
}

/// A directory backend (flat names only) that gates only the first chunk
/// (offset 0) of `ap-a.bin` and `ap-b.bin`: each records its arrival in a
/// latched mask and waits, at most 5 s, until both have arrived, else EIO.
/// The latch is never cleared, so no sleep is needed to keep the overlap
/// visible, and every other read is served at once. `released` counts the
/// reads that saw both arrivals, which only happens if the host ran the two
/// calls at the same time.
struct Rendezvous {
    root: std::path::PathBuf,
    arrived: AtomicU32,
    released: AtomicU32,
}

impl Rendezvous {
    fn path(&self, path: &str) -> io::Result<std::path::PathBuf> {
        if path.contains("..") || path.contains('/') {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        Ok(self.root.join(path))
    }

    fn meet(&self, path: &str, offset: u64) -> io::Result<()> {
        let bit = match (path, offset) {
            ("ap-a.bin", 0) => 1,
            ("ap-b.bin", 0) => 2,
            _ => return Ok(()),
        };
        self.arrived.fetch_or(bit, Ordering::SeqCst);
        let start = Instant::now();
        while self.arrived.load(Ordering::SeqCst) != 3 {
            if start.elapsed() > Duration::from_secs(5) {
                return Err(io::Error::other("no concurrent reader"));
            }
            std::thread::yield_now();
        }
        self.released.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

impl FsBackend for Rendezvous {
    fn stat<'a>(&'a self, path: &'a str) -> FsFuture<'a, FileStat> {
        Box::pin(async move {
            let m = std::fs::metadata(self.path(path)?)?;
            Ok(if m.is_dir() {
                FileStat::dir(0o755)
            } else {
                FileStat::file(m.len(), 0o644)
            })
        })
    }
    fn read<'a>(&'a self, path: &'a str, offset: u64, buf: &'a mut [u8]) -> FsFuture<'a, usize> {
        Box::pin(async move {
            let full = self.path(path)?;
            self.meet(path, offset)?;
            let data = std::fs::read(&full)?;
            let from = (offset as usize).min(data.len());
            let n = (data.len() - from).min(buf.len());
            buf[..n].copy_from_slice(&data[from..from + n]);
            Ok(n)
        })
    }
    fn write<'a>(&'a self, path: &'a str, offset: Option<u64>, data: &'a [u8]) -> FsFuture<'a, ()> {
        Box::pin(async move {
            use std::io::{Seek, SeekFrom, Write};
            let mut f = std::fs::OpenOptions::new()
                .write(true)
                .create(true)
                .append(offset.is_none())
                .open(self.path(path)?)?;
            if let Some(o) = offset {
                f.seek(SeekFrom::Start(o))?;
            }
            f.write_all(data)
        })
    }
    fn create_dir<'a>(&'a self, _: &'a str) -> FsFuture<'a, ()> {
        Box::pin(async { Err(io::ErrorKind::PermissionDenied.into()) })
    }
    fn remove<'a>(&'a self, path: &'a str) -> FsFuture<'a, ()> {
        Box::pin(async move { std::fs::remove_file(self.path(path)?) })
    }
    fn truncate<'a>(&'a self, path: &'a str, len: u64) -> FsFuture<'a, ()> {
        Box::pin(async move {
            std::fs::OpenOptions::new()
                .write(true)
                .open(self.path(path)?)?
                .set_len(len)
        })
    }
    fn list<'a>(&'a self, _: &'a str) -> FsFuture<'a, Vec<DirEntry>> {
        Box::pin(async move {
            let mut out = Vec::new();
            for e in std::fs::read_dir(&self.root)? {
                let e = e?;
                out.push(DirEntry::new(
                    e.file_name().to_string_lossy().into_owned(),
                    e.file_type()?.is_dir(),
                ));
            }
            Ok(out)
        })
    }
    fn rename<'a>(&'a self, _: &'a str, _: &'a str) -> FsFuture<'a, ()> {
        Box::pin(async { Err(io::ErrorKind::PermissionDenied.into()) })
    }
}

/// The CPU of every line of the exact form `<head> cpu=<n> <tail>` (`tail`
/// may be empty). A line that starts with `head` but does not parse is a
/// failure, not a skip.
fn cpu_lines(out: &str, head: &str, tail: &str) -> Vec<u32> {
    let want = format!("{head} cpu=");
    out.lines()
        .filter(|l| l.starts_with(&want))
        .map(|l| {
            let rest = &l[want.len()..];
            let (n, after) = rest.split_once(' ').unwrap_or((rest, ""));
            assert_eq!(after, tail, "malformed line {l:?} in {out:?}");
            n.parse().unwrap_or_else(|_| panic!("bad cpu in {l:?}"))
        })
        .collect()
}

async fn hostfs_run(n: u32, rw: Mount, ro: &std::path::Path) -> (i32, String) {
    let path = std::env::var_os("HLUK_SMP_HOSTFS_KERNEL")
        .expect("HLUK_SMP_HOSTFS_KERNEL must name the paired hostfs fixture kernel");
    let mut sb = SandboxBuilder::from_kernel(path)
        .scratch_mb(64)
        .vcpus(n)
        .mount(rw)
        .mount(Mount::ro(ro, "/mnt/ro"))
        .boot()
        .unwrap();
    let mut steps = 0;
    let status = loop {
        steps += 1;
        assert!(steps < 5000, "the guest is spinning the host");
        if let Yield::Exited { status } = sb.step().await.unwrap() {
            break status;
        }
    };
    (status, sb.drain_output() + &sb.drain_stderr())
}

#[tokio::test]
async fn ap_hostfs_reads_writes_and_reports_errors_beside_the_bsp() {
    for n in [2, 4, 8] {
        let dir = hostfs_dir();
        let ro = tempfile::tempdir().unwrap();
        std::fs::write(ro.path().join("x"), "ro").unwrap();
        let (status, out) = hostfs_run(n, Mount::rw(dir.path(), "/mnt/ap"), ro.path()).await;
        eprintln!("vcpus={n}\n{out}");
        assert_eq!(status, 0, "{out}");
        assert!(out.lines().any(|l| l == "PASS"), "{out}");
        for line in ["ap enoent errno=2", "ap erofs errno=30"] {
            assert!(
                out.lines().any(|l| l == line),
                "missing {line:?} in {out:?}"
            );
        }
        // Exactly one BSP success line, on CPU 0.
        assert_eq!(cpu_lines(&out, "bsp", "read ok"), [0], "{out}");
        for (head, tail) in [("ap read", "ok"), ("ap write", "ok")] {
            let c = cpu_lines(&out, head, tail);
            assert!(!c.is_empty(), "no {head} line in {out:?}");
            assert!(c.iter().all(|&c| (1..n).contains(&c)), "{head}: {out}");
        }
        // Host-observed effects, not the guest's say-so.
        assert_eq!(
            std::fs::read(dir.path().join("ap-out.txt")).unwrap(),
            b"from-ap"
        );
        assert_eq!(std::fs::read(ro.path().join("x")).unwrap(), b"ro");
        assert!(!ro.path().join("ap-out.txt").exists());
    }
}

#[tokio::test]
async fn ap_hostfs_reads_overlap_in_the_host() {
    // Two readers on different APs need at least two APs.
    for n in [4, 8] {
        let dir = hostfs_dir();
        let ro = tempfile::tempdir().unwrap();
        let backend = Arc::new(Rendezvous {
            root: dir.path().to_owned(),
            arrived: AtomicU32::new(0),
            released: AtomicU32::new(0),
        });
        let mount = Mount::backend(backend.clone(), "/mnt/ap", false);
        let (status, out) = hostfs_run(n, mount, ro.path()).await;
        let released = backend.released.load(Ordering::SeqCst);
        eprintln!("vcpus={n} released={released}\n{out}");
        assert_eq!(status, 0, "{out}");
        assert!(out.lines().any(|l| l == "PASS"), "{out}");
        let a = cpu_lines_after(&out, "overlap file=ap-a.bin");
        let b = cpu_lines_after(&out, "overlap file=ap-b.bin");
        assert_eq!((a.len(), b.len()), (1, 1), "{out}");
        for c in [a[0], b[0]] {
            assert!((1..n).contains(&c), "not an AP: {out}");
        }
        assert_ne!(a[0], b[0], "same AP twice: {out}");
        // Both gated reads left the latch having seen the other one.
        assert_eq!(
            released, 2,
            "the host did not serve the reads at once: {out}"
        );
    }
}

fn cpu_lines_after(out: &str, head: &str) -> Vec<u32> {
    cpu_lines(out, head, "")
}

// ── 1-to-1 PausedMachine live move, external quiescence & SMP litmus (#1–#3, #5, #6) ──

#[cfg(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(target_os = "macos", target_arch = "aarch64")
))]
mod stopped_machine_litmus {
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, OnceLock, mpsc};
    use std::thread;
    use std::time::{Duration, Instant};

    use hyperlight_unikraft::hyperlight_host::HyperlightError;
    use hyperlight_unikraft::{
        AppSandbox, Error, Exec, Mount, NetworkPolicy, PAUSED_MACHINE_FORMAT_VERSION,
        PausedBackendKind, SandboxBuilder, Yield,
    };

    const DEFAULT_NATIVE_SCRATCH_MB: usize = 24;

    fn syscall_rootfs() -> PathBuf {
        if let Some(p) = std::env::var_os("HLUK_SMP_SYSCALL_ROOTFS") {
            return PathBuf::from(p);
        }
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        for rel in [
            "build-elfloader/python-rootfs.cpio",
            "build-elfloader/python.cpio",
        ] {
            let candidate = root.join(rel);
            if candidate.exists() {
                return candidate;
            }
        }
        panic!("HLUK_SMP_SYSCALL_ROOTFS must point to python-rootfs.cpio");
    }

    fn expected_backend_kind() -> PausedBackendKind {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            PausedBackendKind::HvfAarch64
        }
        #[cfg(all(feature = "mshv", target_os = "linux", target_arch = "x86_64"))]
        {
            if Path::new("/dev/mshv").exists() {
                PausedBackendKind::MshvX86_64
            } else {
                PausedBackendKind::KvmX86_64
            }
        }
        #[cfg(all(not(feature = "mshv"), target_os = "linux", target_arch = "x86_64"))]
        {
            PausedBackendKind::KvmX86_64
        }
    }

    fn litmus_vcpus() -> u32 {
        let n: u32 = std::env::var("HLUK_SMP_VCPUS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2);
        assert!(n >= 2, "SMP litmus requires at least 2 vCPUs, got {n}");
        n
    }

    fn litmus_vcpu_sweep() -> Vec<u32> {
        if std::env::var_os("HLUK_SMP_VCPUS").is_some() {
            vec![litmus_vcpus()]
        } else {
            vec![2, 4, 8]
        }
    }

    fn native_scratch_mb() -> usize {
        std::env::var("HLUK_SMP_LITMUS1_SCRATCH_MB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(DEFAULT_NATIVE_SCRATCH_MB)
    }

    fn syscall_kernel_base() -> SandboxBuilder {
        match std::env::var_os("HLUK_SMP_SYSCALL_KERNEL") {
            Some(kernel) => SandboxBuilder::from_kernel(&kernel).smp_cpl0_syscalls(true),
            #[cfg(feature = "smp-embedded-guest")]
            None => SandboxBuilder::from_embedded_smp_elf(),
            #[cfg(not(feature = "smp-embedded-guest"))]
            None => {
                let rel = if cfg!(target_arch = "aarch64") {
                    "kernel/.build/elfloader_hyperlight-smp-arm64"
                } else {
                    "kernel/.build/elfloader_hyperlight-smp-x86_64"
                };
                let fallback = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
                assert!(
                    fallback.exists(),
                    "run `just build-smp-kernel`, set HLUK_SMP_SYSCALL_KERNEL, \
                     or enable `smp-embedded-guest`"
                );
                SandboxBuilder::from_kernel(fallback).smp_cpl0_syscalls(true)
            }
        }
    }

    fn syscall_python_builder(rootfs: &Path, vcpus: u32) -> SandboxBuilder {
        syscall_kernel_base()
            .initrd(rootfs)
            .scratch_mb(256)
            .vcpus(vcpus)
            .echo_output(false)
    }

    fn native_litmus_builder(cpio: &Path, vcpus: u32, scratch_mb: usize) -> SandboxBuilder {
        syscall_kernel_base()
            .initrd(cpio)
            .scratch_mb(scratch_mb)
            .vcpus(vcpus)
            .echo_output(false)
    }

    fn step_live_move(
        sb: &mut AppSandbox,
        handle: &mut Arc<dyn hyperlight_unikraft::hyperlight_host::hypervisor::InterruptHandle>,
        (step_idx, total_steps): (usize, usize),
        (restore_period, resume_period): (usize, usize),
        vcpus: u32,
        make_builder: impl FnOnce() -> SandboxBuilder,
    ) {
        if step_idx.is_multiple_of(restore_period) || step_idx == total_steps {
            let paused = sb.pause_smp().unwrap();
            assert_eq!(paused.num_vcpus(), vcpus);
            assert_eq!(paused.backend_kind(), Some(expected_backend_kind()));
            *sb = make_builder().restore_paused_smp(paused).unwrap();
            *handle = sb.interrupt_handle();
        } else if step_idx.is_multiple_of(resume_period) {
            let paused = sb.pause_smp().unwrap();
            assert_eq!(paused.num_vcpus(), vcpus);
            assert_eq!(paused.backend_kind(), Some(expected_backend_kind()));
            sb.resume_paused_smp(paused).unwrap();
            assert!(!handle.dropped());
        } else {
            sb.move_smp().unwrap();
            assert!(!handle.dropped());
        }
    }

    fn parse_multi_vcpu_mask(hex: &str, vcpus: u32, context: &str) -> u32 {
        let cpus = u32::from_str_radix(hex, 16)
            .unwrap_or_else(|e| panic!("bad cpus hex {hex:?} in {context:?}: {e}"));
        let valid_mask = (1u32 << vcpus) - 1;
        assert_eq!(
            cpus & !valid_mask,
            0,
            "CPU mask 0x{cpus:x} exceeds {vcpus}-vCPU mask 0x{valid_mask:x}: {context:?}"
        );
        assert!(
            cpus.count_ones() >= 2,
            "expected >= 2 vCPUs at vcpus={vcpus}, got 0x{cpus:x}: {context:?}"
        );
        cpus
    }

    fn pack_driver_cpio(elf_bytes: &[u8]) -> Vec<u8> {
        use super::push_cpio_entry;
        let mut out = Vec::with_capacity(elf_bytes.len() + 2048);
        push_cpio_entry(&mut out, 1, 0o040755, 2, ".", b"");
        push_cpio_entry(&mut out, 2, 0o041777, 2, "tmp", b"");
        push_cpio_entry(&mut out, 3, 0o040755, 2, "usr", b"");
        push_cpio_entry(&mut out, 4, 0o040755, 2, "usr/local", b"");
        push_cpio_entry(&mut out, 5, 0o040755, 2, "usr/local/bin", b"");
        push_cpio_entry(
            &mut out,
            6,
            0o100755,
            1,
            "usr/local/bin/hl_litmusdriver",
            elf_bytes,
        );
        push_cpio_entry(&mut out, 0, 0, 1, "TRAILER!!!", b"");
        out
    }

    /// Compile `tests/fixtures/smp/hl_litmusdriver.rs` once offline into a static-PIE
    /// Linux ELF (`x86_64` or `aarch64`) and wrap it in a `newc` CPIO archive
    /// (`HLUK_SMP_LITMUS_CPIO` overrides).
    fn litmus_driver_cpio() -> &'static Path {
        static CPIO_PATH: OnceLock<PathBuf> = OnceLock::new();
        CPIO_PATH
            .get_or_init(|| {
                if let Some(existing) = std::env::var_os("HLUK_SMP_LITMUS_CPIO") {
                    return PathBuf::from(existing);
                }
                let src = Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("tests/fixtures/smp/hl_litmusdriver.rs");
                let out_dir =
                    std::env::temp_dir().join(format!("hluk-litmusdriver-{}", std::process::id()));
                std::fs::create_dir_all(&out_dir).unwrap();
                let elf_path = out_dir.join("hl_litmusdriver.elf");
                let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());

                #[cfg(target_arch = "x86_64")]
                let (musl_target, gnu_target) =
                    ("x86_64-unknown-linux-musl", "x86_64-unknown-linux-gnu");
                #[cfg(target_arch = "aarch64")]
                let (musl_target, gnu_target) =
                    ("aarch64-unknown-linux-musl", "aarch64-unknown-linux-gnu");

                let musl_status = Command::new(&rustc)
                    .args([
                        "--edition=2024",
                        "-O",
                        "-D",
                        "warnings",
                        "--target",
                        musl_target,
                        "-C",
                        "linker=rust-lld",
                        "-C",
                        "link-self-contained=no",
                        "-C",
                        "panic=abort",
                        "-C",
                        "relocation-model=pie",
                        "-C",
                        "link-arg=-pie",
                        "-C",
                        "link-arg=--no-dynamic-linker",
                        "-C",
                        "link-arg=-z",
                        "-C",
                        "link-arg=norelro",
                        "-C",
                        "link-arg=-e_start",
                        "-C",
                        "strip=symbols",
                    ])
                    .arg(&src)
                    .arg("-o")
                    .arg(&elf_path)
                    .status();

                if !musl_status.is_ok_and(|s| s.success()) {
                    let host_out = Command::new(&rustc)
                        .args([
                            "--edition=2024",
                            "-O",
                            "-D",
                            "warnings",
                            "--target",
                            gnu_target,
                            "-C",
                            "panic=abort",
                            "-C",
                            "relocation-model=pie",
                            "-C",
                            "link-arg=-nostdlib",
                            "-C",
                            "link-arg=-static-pie",
                            "-C",
                            "link-arg=-Wl,--no-dynamic-linker,-z,norelro,-e,_start",
                            "-C",
                            "strip=symbols",
                        ])
                        .arg(&src)
                        .arg("-o")
                        .arg(&elf_path)
                        .output()
                        .expect("invoke rustc for hl_litmusdriver.rs");
                    assert!(
                        host_out.status.success(),
                        "failed to compile hl_litmusdriver.rs:\n{}",
                        String::from_utf8_lossy(&host_out.stderr)
                    );
                }

                let elf_bytes = std::fs::read(&elf_path).unwrap();
                let cpio_bytes = pack_driver_cpio(&elf_bytes);
                let cpio_path = out_dir.join("litmusdriver.cpio");
                std::fs::write(&cpio_path, cpio_bytes).unwrap();
                cpio_path
            })
            .as_path()
    }

    /// External-resource quiescence check: an SMP sandbox with `fs_*` and `net_*`
    /// registered permits `move_smp`, `pause_smp`, and `restore_paused_smp` when
    /// all guest handles are closed, refuses deterministically while a guest
    /// socket or `HostSockRing` is open without poisoning the source sandbox,
    /// and releases all `8` vCPU slots on `pause_smp` while the revoked source
    /// `AppSandbox` remains in scope.
    #[tokio::test]
    async fn smp_live_move_refuses_open_socket_until_closed() {
        assert_eq!(PAUSED_MACHINE_FORMAT_VERSION, 3);
        let rootfs = syscall_rootfs();
        let vcpus = litmus_vcpus();
        let mnt = tempfile::tempdir().unwrap();
        std::fs::write(mnt.path().join("seed.txt"), b"ok\n").unwrap();

        let make = || {
            syscall_python_builder(&rootfs, vcpus)
                .mount(Mount::rw(mnt.path(), "/mnt/work"))
                .network(NetworkPolicy::AllowAll)
        };
        let mut sb = make().boot().unwrap();
        sb.run("import socket; state = 100").await.unwrap();

        // All handles closed: 1-to-1 in-place move succeeds.
        sb.move_smp().unwrap();

        // Open a guest socket and leave it open across the boundary.
        sb.run("sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); state += 1")
            .await
            .unwrap();

        for err in [sb.move_smp().unwrap_err(), sb.pause_smp().unwrap_err()] {
            assert!(
                matches!(
                    err,
                    Error::Hyperlight(HyperlightError::InvalidPausedMachine { .. })
                ),
                "expected quiescence InvalidPausedMachine refusal, got: {err:?}"
            );
        }

        // Source remains healthy after preflight refusal. If Unikraft's
        // `hostsock_wait_loop` still holds a transient `hs_snapshot` reference
        // when `run(...)` yields, the quiescence guard keeps refusing until
        // bounded idle `step()` turns retire `net_poll`, `net_close`, and the
        // waiter's final `net_wait` park; if `hl-smp-reactor` already retired
        // them during `run(...)`, the sandbox is immediately quiesced.
        sb.run("sock.close(); state += 1").await.unwrap();
        let mut drain_steps = 0usize;
        while !sb.is_external_resources_quiesced() {
            assert!(matches!(
                sb.move_smp().unwrap_err(),
                Error::Hyperlight(HyperlightError::InvalidPausedMachine { .. })
            ));
            assert!(
                drain_steps < 6,
                "hostsock waiter did not quiesce after {drain_steps} steps"
            );
            assert_eq!(sb.step().await.unwrap(), Yield::Blocked { until: None });
            drain_steps += 1;
        }
        sb.move_smp().unwrap();

        // Also verify a bound TCP `HostSockRing` blocks `move_smp` and
        // `pause_smp` while open, then permits both once closed.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let accept_thr = std::thread::spawn(move || {
            use std::io::{Read, Write};
            let (mut peer, _) = listener.accept().unwrap();
            let mut ping = [0u8; 4];
            peer.read_exact(&mut ping).unwrap();
            assert_eq!(&ping, b"ping");
            peer.write_all(b"pong").unwrap();
            peer
        });
        sb.run(format!(
            "tcp_s = socket.create_connection(('127.0.0.1', {port}))\n\
             tcp_s.sendall(b'ping')\n\
             assert tcp_s.recv(4) == b'pong'\n\
             state += 1"
        ))
        .await
        .unwrap();
        let peer = accept_thr.join().unwrap();
        assert!(!sb.is_external_resources_quiesced());
        for err in [sb.move_smp().unwrap_err(), sb.pause_smp().unwrap_err()] {
            assert!(
                matches!(
                    err,
                    Error::Hyperlight(HyperlightError::InvalidPausedMachine { .. })
                ),
                "expected HostSockRing quiescence refusal, got: {err:?}"
            );
        }
        drop(peer);
        sb.run("tcp_s.close(); state += 1").await.unwrap();
        let mut ring_drain_steps = 0usize;
        while !sb.is_external_resources_quiesced() {
            assert!(matches!(
                sb.move_smp().unwrap_err(),
                Error::Hyperlight(HyperlightError::InvalidPausedMachine { .. })
            ));
            assert!(
                ring_drain_steps < 6,
                "HostSockRing socket did not quiesce after {ring_drain_steps} steps"
            );
            assert_eq!(sb.step().await.unwrap(), Yield::Blocked { until: None });
            ring_drain_steps += 1;
        }
        sb.move_smp().unwrap();

        let paused = sb.pause_smp().unwrap();
        assert_eq!(paused.num_vcpus(), vcpus);
        assert_eq!(paused.backend_kind(), Some(expected_backend_kind()));
        let (cfg_len, rw_len, scratch_len) = paused.serialized_byte_sizes().unwrap();
        assert!(cfg_len > 0 && rw_len > 0 && scratch_len > 0);
        let mut sb = make().restore_paused_smp(paused).unwrap();
        sb.run("with open('/mnt/work/seed.txt') as f: tag = f.read().strip()\nprint(f'state={state}:{tag}')")
            .await
            .unwrap();
        let out = sb.drain_output();
        assert!(out.contains("state=104:ok"), "{out:?}");
        drop(sb);

        // Verify an 8-vCPU `pause_smp` -> `restore_paused_smp` succeeds while
        // the revoked 8-vCPU source `AppSandbox` remains in scope (exercising
        // Stage-2 `MAX_CPUS == 8` vCPU reservation release on HVF).
        let cpio = litmus_driver_cpio();
        let scratch_mb = native_scratch_mb();
        let mut src_8v = native_litmus_builder(cpio, 8, scratch_mb).boot().unwrap();
        src_8v.run("spawn 8").await.unwrap();
        assert!(src_8v.drain_output().contains("spawned:8:cpus=0xff"));
        let paused_8v = src_8v.pause_smp().unwrap();
        assert_eq!(paused_8v.num_vcpus(), 8);
        assert_eq!(paused_8v.backend_kind(), Some(expected_backend_kind()));
        let mut dst_8v = native_litmus_builder(cpio, 8, scratch_mb)
            .restore_paused_smp(paused_8v)
            .unwrap();
        assert!(src_8v.move_smp().is_err());
        dst_8v.run("ckpt 88").await.unwrap();
        assert!(dst_8v.drain_output().contains("ckpt-ok:88:cpus=0xff"));
        dst_8v.run("shutdown").await.unwrap();
        drop(src_8v);
    }

    async fn run_native_litmus_1_mmap_dontneed_moves(iters: usize) {
        let cpio = litmus_driver_cpio();
        let vcpus = litmus_vcpus();
        let scratch_mb = native_scratch_mb();
        let want_mask = format!("cpus=0x{:x}", (1u32 << vcpus) - 1);

        let mut sb = native_litmus_builder(cpio, vcpus, scratch_mb)
            .boot()
            .unwrap();
        sb.run(format!("spawn {vcpus}")).await.unwrap();
        let spawn_out = sb.drain_output();
        assert!(
            spawn_out.contains(&format!("spawned:{vcpus}:{want_mask}")),
            "expected all {vcpus} vCPUs populated, got {spawn_out:?}"
        );

        // Verify `GuestConfig.result` survives `pause_smp` -> `restore_paused_smp`.
        sb.submit(Exec::Call {
            function: "echo".into(),
            input: "paused-call-result".into(),
        })
        .unwrap();
        let paused_call = sb.pause_smp().unwrap();
        sb = native_litmus_builder(cpio, vcpus, scratch_mb)
            .restore_paused_smp(paused_call)
            .unwrap();
        assert_eq!(sb.step().await.unwrap(), Yield::CallDone);
        assert_eq!(
            sb.take_result().as_deref(),
            Some(&b"paused-call-result"[..])
        );

        let mut handle = sb.interrupt_handle();
        let loop_start = Instant::now();
        sb.submit(format!("litmus1 {iters}")).unwrap();

        let mut move_us = Vec::with_capacity(iters);
        let mut retained_out = String::new();
        let mut finished = false;
        for move_idx in 1..=iters {
            if move_idx == 1 {
                assert!(matches!(
                    sb.snapshot(),
                    Err(Error::Vcpus { requested, .. }) if requested == vcpus
                ));
            }

            let t_move = Instant::now();
            step_live_move(
                &mut sb,
                &mut handle,
                (move_idx, iters),
                (64, 4),
                vcpus,
                || native_litmus_builder(cpio, vcpus, scratch_mb),
            );
            move_us.push(t_move.elapsed().as_micros() as u64);

            match sb.step().await.unwrap() {
                Yield::Blocked { .. } => {}
                Yield::CallDone => {
                    finished = true;
                    // Host OS vCPU preemption >= 5 ms inside guest `nanosleep`
                    // can coalesce two guest epochs into one `step()`; require
                    // >= 99% of epochs to cross distinct `step_live_move` cuts,
                    // retain output before any cold `restore_paused_smp`, and
                    // complete any remaining moves so total moves == `iters`.
                    assert!(
                        move_idx * 100 >= iters * 99,
                        "litmus1 finished too early at move {move_idx}/{iters}"
                    );
                    retained_out.push_str(&sb.drain_output());
                    for rem_idx in (move_idx + 1)..=iters {
                        let t_rem = Instant::now();
                        step_live_move(
                            &mut sb,
                            &mut handle,
                            (rem_idx, iters),
                            (64, 4),
                            vcpus,
                            || native_litmus_builder(cpio, vcpus, scratch_mb),
                        );
                        move_us.push(t_rem.elapsed().as_micros() as u64);
                    }
                    break;
                }
                other => panic!("unexpected litmus1 yield at move {move_idx}: {other:?}"),
            }
        }

        while !finished {
            match sb.step().await.unwrap() {
                Yield::Blocked { .. } => {}
                Yield::CallDone => finished = true,
                other => panic!("unexpected terminal litmus1 yield: {other:?}"),
            }
        }
        let loop_s = loop_start.elapsed().as_secs_f64();

        retained_out.push_str(&sb.drain_output());
        let out = retained_out;
        let want = format!("litmus1-ok:{iters}:{want_mask}");
        assert!(out.contains(&want), "want {want:?}, got {out:?}");
        let res = String::from_utf8(sb.take_result().unwrap_or_default()).unwrap();
        assert!(res.contains(&want), "want result {want:?}, got {res:?}");
        assert_eq!(move_us.len(), iters);

        move_us.sort_unstable();
        let sum_us: u128 = move_us.iter().map(|&x| u128::from(x)).sum();
        let mean_ms = (sum_us as f64 / move_us.len() as f64) / 1_000.0;
        let min_ms = move_us[0] as f64 / 1_000.0;
        let p50_ms = move_us[move_us.len() / 2] as f64 / 1_000.0;
        let p95_ms = move_us[(move_us.len() * 95) / 100] as f64 / 1_000.0;
        let p99_ms = move_us[(move_us.len() * 99) / 100] as f64 / 1_000.0;
        let max_ms = *move_us.last().unwrap() as f64 / 1_000.0;
        let move_only_s = sum_us as f64 / 1_000_000.0;
        let moves_per_s = iters as f64 / move_only_s.max(1e-9);
        println!(
            "LITMUS1_SUMMARY vcpus={vcpus} scratch_mb={scratch_mb} iters={iters} loop_s={loop_s:.3} move_only_s={move_only_s:.3} moves_per_s={moves_per_s:.2} mean_ms={mean_ms:.3} min_ms={min_ms:.3} p50_ms={p50_ms:.3} p95_ms={p95_ms:.3} p99_ms={p99_ms:.3} max_ms={max_ms:.3} spawn={:?} guest={:?}",
            spawn_out.trim(),
            out.trim()
        );

        sb.run("shutdown").await.unwrap();
    }

    /// Litmus #1, fast native smoke selector.
    #[tokio::test]
    async fn smp_litmus_1_mmap_munmap_dontneed_smoke() {
        run_native_litmus_1_mmap_dontneed_moves(32).await;
    }

    /// Litmus #1, full default (10,000 moves on compact 24 MiB scratch with
    /// GIL-free persistent OS threads across all vCPUs; override via
    /// `HLUK_SMP_LITMUS1_ITERS`).
    #[tokio::test]
    async fn smp_litmus_1_mmap_munmap_dontneed_across_live_moves() {
        let iters: usize = std::env::var("HLUK_SMP_LITMUS1_ITERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(10_000);
        assert!(iters >= 1, "HLUK_SMP_LITMUS1_ITERS must be >= 1");
        run_native_litmus_1_mmap_dontneed_moves(iters).await;
    }

    fn next_u64(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    fn kill_running_call(mut sb: AppSandbox, code: String, delay: Duration) -> AppSandbox {
        let handle = sb.interrupt_handle();
        let done = Arc::new(AtomicBool::new(false));
        let killer = {
            let done = done.clone();
            thread::spawn(move || {
                thread::sleep(delay);
                while !done.load(Ordering::Acquire) && !handle.kill() {
                    thread::sleep(Duration::from_millis(2));
                }
            })
        };

        let (tx, rx) = mpsc::channel();
        let runner = thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            let res = rt.block_on(sb.run(code));
            let _ = tx.send((sb, res));
        });

        let (sb, res) = match rx.recv_timeout(Duration::from_secs(60)) {
            Ok(pair) => pair,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                done.store(true, Ordering::Release);
                let _ = killer.join();
                panic!("killed SMP call did not return within 60s");
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                done.store(true, Ordering::Release);
                let _ = killer.join();
                std::panic::resume_unwind(runner.join().unwrap_err());
            }
        };
        done.store(true, Ordering::Release);
        killer.join().unwrap();
        runner.join().unwrap();

        let err = res.expect_err("spinning workload returned without cancellation");
        assert!(
            matches!(
                err,
                Error::Hyperlight(HyperlightError::ExecutionCanceledByHost())
            ),
            "expected ExecutionCanceledByHost, got: {err:?}"
        );
        sb
    }

    fn parse_ap_hostfs_probe(out: &str) -> (usize, usize) {
        let line = out
            .lines()
            .find(|l| l.starts_with("ap-hostfs:"))
            .unwrap_or_else(|| panic!("missing ap-hostfs line in {out:?}"));
        let mut ok = None;
        let mut eio = None;
        for part in line.split(':') {
            if let Some(v) = part.strip_prefix("ok=") {
                ok = v.parse().ok();
            } else if let Some(v) = part.strip_prefix("eio=") {
                eio = v.parse().ok();
            }
        }
        (
            ok.unwrap_or_else(|| panic!("bad ok count in {line:?}")),
            eio.unwrap_or_else(|| panic!("bad eio count in {line:?}")),
        )
    }

    fn expected_pipeline_xor_fnv(waves: u64, pipes: usize) -> u64 {
        const PIPELINE_BYTES: u64 = 16_384;
        fn xorshift(state: &mut u64) -> u64 {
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
        fn one_fnv(seed: u64, nbytes: u64) -> u64 {
            let mut rng = seed;
            let mut hash = 0xcbf2_9ce4_8422_2325u64;
            let mut idx = 0u64;
            while idx < nbytes {
                let word = xorshift(&mut rng).to_le_bytes();
                let mut k = 0usize;
                while k < 8 && idx < nbytes {
                    let b =
                        word[k].rotate_left(3) ^ ((seed as u8).wrapping_add((idx & 0xff) as u8));
                    hash ^= u64::from(b);
                    hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
                    idx += 1;
                    k += 1;
                }
            }
            hash
        }

        let mut xor_fnv = 0u64;
        for wave in 1..=waves {
            for p in 0..pipes {
                let seed = wave
                    .wrapping_mul(1_009)
                    .wrapping_add((p as u64).wrapping_mul(9_176))
                    .wrapping_add(0x5eed);
                xor_fnv ^= one_fnv(seed, PIPELINE_BYTES);
            }
        }
        xor_fnv
    }

    /// Litmus #2: tight `FUTEX_WAIT`, `FUTEX_WAKE`, `FUTEX_REQUEUE`, and
    /// `FUTEX_CMP_REQUEUE` ping-pong across 2, 4, and 8 vCPUs, including 1-to-1
    /// `PausedMachine` moves while all worker threads are requeued onto a
    /// destination futex queue.
    #[tokio::test]
    async fn smp_litmus_2_futex_wait_wake_requeue_ping_pong() {
        let cpio = litmus_driver_cpio();
        let scratch_mb = native_scratch_mb();
        let rounds: usize = std::env::var("HLUK_SMP_LITMUS2_ROUNDS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(64);
        let moves: usize = std::env::var("HLUK_SMP_LITMUS2_MOVES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16);
        assert!(rounds >= 1 && moves >= 1);

        for vcpus in litmus_vcpu_sweep() {
            let t0 = Instant::now();
            let want_mask = format!("cpus=0x{:x}", (1u32 << vcpus) - 1);
            let mut sb = native_litmus_builder(cpio, vcpus, scratch_mb)
                .boot()
                .unwrap();
            sb.run(format!("spawn {vcpus}")).await.unwrap();
            let spawn_out = sb.drain_output();
            assert!(
                spawn_out.contains(&format!("spawned:{vcpus}:{want_mask}")),
                "vcpus={vcpus}: {spawn_out:?}"
            );

            let mut handle = sb.interrupt_handle();
            sb.submit(format!("litmus2 {rounds} {moves}")).unwrap();

            let mut finished = false;
            for move_idx in 1..=moves {
                step_live_move(
                    &mut sb,
                    &mut handle,
                    (move_idx, moves),
                    (8, 2),
                    vcpus,
                    || native_litmus_builder(cpio, vcpus, scratch_mb),
                );

                match sb.step().await.unwrap() {
                    Yield::Blocked { .. } => {}
                    Yield::CallDone => {
                        finished = true;
                        assert_eq!(
                            move_idx, moves,
                            "litmus2 finished early at move {move_idx}/{moves}"
                        );
                        break;
                    }
                    other => panic!("unexpected litmus2 yield at move {move_idx}: {other:?}"),
                }
            }
            while !finished {
                match sb.step().await.unwrap() {
                    Yield::Blocked { .. } => {}
                    Yield::CallDone => finished = true,
                    other => panic!("unexpected terminal litmus2 yield: {other:?}"),
                }
            }

            let out = sb.drain_output();
            let want = format!("litmus2-ok:rounds={rounds}:moves={moves}:{want_mask}");
            assert!(out.contains(&want), "want {want:?}, got {out:?}");
            sb.run("shutdown").await.unwrap();
            println!(
                "LITMUS2_SUMMARY vcpus={vcpus} rounds={rounds} moves={moves} wall_s={:.3} guest={:?}",
                t0.elapsed().as_secs_f64(),
                out.trim()
            );
        }
    }

    /// Litmus #3: concurrent `timerfd_create` / `timerfd_settime` / `read`,
    /// cross-vCPU thread cancellation + `CLONE_CHILD_CLEARTID` join, and
    /// `vfork` + `execve` across 2, 4, and 8 vCPUs, verified across `move_kvm_smp`
    /// and `pause_kvm_smp` -> `restore_paused_kvm_smp`.
    #[tokio::test]
    async fn smp_litmus_3_remote_thread_termination_timerfd_and_execve() {
        let cpio = litmus_driver_cpio();
        let rounds: u64 = std::env::var("HLUK_SMP_LITMUS3_ROUNDS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(6);
        assert!(rounds >= 2);
        let scratch_mb = 64usize;

        for vcpus in litmus_vcpu_sweep() {
            let t0 = Instant::now();
            let want_mask = format!("cpus=0x{:x}", (1u32 << vcpus) - 1);
            let mut sb = native_litmus_builder(cpio, vcpus, scratch_mb)
                .boot()
                .unwrap();

            sb.run(format!("litmus3 {vcpus} {rounds}")).await.unwrap();
            let out1 = sb.drain_output();
            assert!(
                out1.contains(&format!("litmus3-ok:rounds={rounds}:")) && out1.contains(&want_mask),
                "vcpus={vcpus} batch1: {out1:?}"
            );
            assert!(sb.is_external_resources_quiesced());
            sb.move_smp().unwrap();

            sb.run(format!("litmus3 {vcpus} {rounds}")).await.unwrap();
            let out2 = sb.drain_output();
            assert!(
                out2.contains(&format!("litmus3-ok:rounds={rounds}:")) && out2.contains(&want_mask),
                "vcpus={vcpus} batch2: {out2:?}"
            );
            assert!(sb.is_external_resources_quiesced());

            let paused = sb.pause_smp().unwrap();
            let mut sb = native_litmus_builder(cpio, vcpus, scratch_mb)
                .restore_paused_smp(paused)
                .unwrap();
            sb.run(format!("litmus3 {vcpus} 2")).await.unwrap();
            let out3 = sb.drain_output();
            assert!(
                out3.contains("litmus3-ok:rounds=2:") && out3.contains(&want_mask),
                "vcpus={vcpus} batch3: {out3:?}"
            );
            println!(
                "LITMUS3_SUMMARY vcpus={vcpus} rounds_per_batch={rounds} wall_s={:.3} batch1={:?} batch2={:?}",
                t0.elapsed().as_secs_f64(),
                out1.trim(),
                out2.trim()
            );
        }
    }

    /// Litmus #5: lock-free concurrent multi-stage `pipe2` + `CLONE_THREAD` +
    /// `vfork` + `execve` `stage_a | stage_b | stage_c` pipelines placed across
    /// `0..vcpus - 1` (`2`, `4`, and `8` vCPUs) alongside background
    /// `mmap(NULL, 16..64 KiB)`/`munmap` churn and cross-owner VMA fence
    /// verification, checking byte count, FNV-1a checksum, churn progress, and
    /// multi-vCPU stage bitmasks (`cpus.count_ones() >= 2`) across fresh boot,
    /// `move_kvm_smp`, and `pause_kvm_smp` -> `restore_paused_kvm_smp`.
    #[tokio::test]
    async fn smp_litmus_5_vfork_execve_parallel_pipelines() {
        fn assert_litmus5_multi_vcpu(out: &str, want_prefix: &str, vcpus: u32) -> (u64, u32) {
            let line = out
                .lines()
                .find(|l| l.starts_with(want_prefix))
                .unwrap_or_else(|| panic!("want prefix {want_prefix:?}, got {out:?}"));
            let tail = line
                .strip_prefix(want_prefix)
                .unwrap_or_else(|| panic!("bad litmus5 line {line:?}"));
            let (churn_str, hex) = tail
                .split_once(":cpus=0x")
                .unwrap_or_else(|| panic!("missing :cpus=0x in {line:?}"));
            let churn: u64 = churn_str
                .parse()
                .unwrap_or_else(|e| panic!("bad churn count {churn_str:?} in {line:?}: {e}"));
            assert!(
                churn >= 1,
                "expected >= 1 concurrent mmap(NULL)/munmap churn cycle: {line:?}"
            );
            (churn, parse_multi_vcpu_mask(hex, vcpus, line))
        }

        let cpio = litmus_driver_cpio();
        let waves: u64 = std::env::var("HLUK_SMP_LITMUS5_WAVES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(3);
        assert!(waves >= 1);
        // Each concurrent `execve` allocates `8 MiB + header` (`16 MiB` order-12 block
        // in `ukallocbbuddy`); 9 stages + PID 1 = `160 MiB`, fitting inside `256 MiB`
        // scratch (`75%` `GetPagingBudget` = `192 MiB`) while `SparsePageBlob` elides
        // untouched zero pages during `PausedMachine` moves.
        let scratch_mb = 256usize;

        for vcpus in litmus_vcpu_sweep() {
            let t0 = Instant::now();
            let pipes: usize = std::env::var("HLUK_SMP_LITMUS5_PIPES")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or_else(|| (vcpus as usize).clamp(2, 3));
            let want_bytes = waves * (pipes as u64) * 16_384;
            let want_fnv = expected_pipeline_xor_fnv(waves, pipes);
            let want_prefix = format!(
                "litmus5-ok:waves={waves}:pipes={pipes}:bytes={want_bytes}:xor_fnv=0x{want_fnv:x}:churn="
            );

            let mut sb = native_litmus_builder(cpio, vcpus, scratch_mb)
                .boot()
                .unwrap();
            sb.run(format!("litmus5 {waves} {pipes}")).await.unwrap();
            let out1 = sb.drain_output();
            let (churn1, cpus1) = assert_litmus5_multi_vcpu(&out1, &want_prefix, vcpus);
            assert!(sb.is_external_resources_quiesced());

            sb.move_smp().unwrap();
            sb.run(format!("litmus5 {waves} {pipes}")).await.unwrap();
            let out2 = sb.drain_output();
            let (churn2, cpus2) = assert_litmus5_multi_vcpu(&out2, &want_prefix, vcpus);
            assert!(sb.is_external_resources_quiesced());

            let paused = sb.pause_smp().unwrap();
            let mut sb = native_litmus_builder(cpio, vcpus, scratch_mb)
                .restore_paused_smp(paused)
                .unwrap();
            let post_want_fnv = expected_pipeline_xor_fnv(1, pipes);
            let post_want_prefix = format!(
                "litmus5-ok:waves=1:pipes={pipes}:bytes={}:xor_fnv=0x{post_want_fnv:x}:churn=",
                (pipes as u64) * 16_384
            );
            sb.run(format!("litmus5 1 {pipes}")).await.unwrap();
            let out3 = sb.drain_output();
            let (churn3, cpus3) = assert_litmus5_multi_vcpu(&out3, &post_want_prefix, vcpus);
            assert!(sb.is_external_resources_quiesced());
            println!(
                "LITMUS5_SUMMARY vcpus={vcpus} waves={waves} pipes={pipes} churn_total={} cpus=0x{:x} wall_s={:.3} guest={:?}",
                churn1 + churn2 + churn3,
                cpus1 | cpus2 | cpus3,
                t0.elapsed().as_secs_f64(),
                out2.trim()
            );
        }
    }

    /// Cross-owner single-VAS VMA fence: across `2`, `4`, and `8` vCPUs
    /// (and across `move_kvm_smp` and `pause_kvm_smp` -> `restore_paused_kvm_smp`),
    /// PID 1 maps 2-page `PROT_READ | PROT_WRITE` sentinel regions and spawns
    /// `vfork` + `execve("--fence-probe", addr, len)` child processes (each with its
    /// own `mmap_owner`) that verify `-EPERM` (`-1`) on cross-owner `munmap`,
    /// anonymous `MAP_FIXED`, file-backed `MAP_PRIVATE | MAP_FIXED`
    /// (`do_mmap_private_copy`), `mprotect`, `madvise(MADV_DONTNEED)`, and `mremap`
    /// shrink, plus `-ENOMEM` (`-12`) on `mremap(..., MREMAP_MAYMOVE)` grow, while
    /// PID 1 verifies every sentinel word remains intact, writable, and unmappable.
    #[tokio::test]
    async fn smp_cross_owner_vma_fence() {
        fn assert_fence_multi_vcpu(out: &str, want_prefix: &str, vcpus: u32) -> u32 {
            let line = out
                .lines()
                .find(|l| l.starts_with(want_prefix))
                .unwrap_or_else(|| panic!("want prefix {want_prefix:?}, got {out:?}"));
            let hex = line
                .strip_prefix(want_prefix)
                .unwrap_or_else(|| panic!("bad fence line {line:?}"));
            parse_multi_vcpu_mask(hex, vcpus, line)
        }

        let cpio = litmus_driver_cpio();
        let rounds: u64 = std::env::var("HLUK_SMP_FENCE_ROUNDS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(3);
        assert!(rounds >= 1);
        let scratch_mb = 256usize;

        for vcpus in litmus_vcpu_sweep() {
            let t0 = Instant::now();
            let probes = 1 + u64::from(vcpus) * rounds;
            let want_prefix =
                format!("fence-ok:workers={vcpus}:rounds={rounds}:probes={probes}:cpus=0x");

            let mut sb = native_litmus_builder(cpio, vcpus, scratch_mb)
                .boot()
                .unwrap();
            sb.run(format!("fence {vcpus} {rounds}")).await.unwrap();
            let out1 = sb.drain_output();
            let cpus1 = assert_fence_multi_vcpu(&out1, &want_prefix, vcpus);
            assert!(sb.is_external_resources_quiesced());

            sb.move_smp().unwrap();
            sb.run(format!("fence {vcpus} {rounds}")).await.unwrap();
            let out2 = sb.drain_output();
            let cpus2 = assert_fence_multi_vcpu(&out2, &want_prefix, vcpus);
            assert!(sb.is_external_resources_quiesced());

            let paused = sb.pause_smp().unwrap();
            let mut sb = native_litmus_builder(cpio, vcpus, scratch_mb)
                .restore_paused_smp(paused)
                .unwrap();
            let post_probes = 1 + u64::from(vcpus);
            let post_prefix =
                format!("fence-ok:workers={vcpus}:rounds=1:probes={post_probes}:cpus=0x");
            sb.run(format!("fence {vcpus} 1")).await.unwrap();
            let out3 = sb.drain_output();
            let cpus3 = assert_fence_multi_vcpu(&out3, &post_prefix, vcpus);
            assert!(sb.is_external_resources_quiesced());

            println!(
                "FENCE_SUMMARY vcpus={vcpus} rounds={rounds} cpus=0x{:x} wall_s={:.3} guest={:?}",
                cpus1 | cpus2 | cpus3,
                t0.elapsed().as_secs_f64(),
                out2.trim()
            );
        }
    }

    async fn run_native_litmus_6_random_kill_recovery(rounds: usize, mut rng: u64) {
        let cpio = litmus_driver_cpio();
        let vcpus = litmus_vcpus();
        let scratch_mb = native_scratch_mb();
        let want_mask = format!("cpus=0x{:x}", (1u32 << vcpus) - 1);
        let mnt = tempfile::tempdir().unwrap();
        std::fs::write(mnt.path().join("probe.txt"), b"probe\n").unwrap();

        let builder = || {
            native_litmus_builder(cpio, vcpus, scratch_mb)
                .mount(Mount::ro(mnt.path(), "/mnt/litmus6"))
                .async_host_function("litmus_ping", |arg| async move {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                    Ok(format!("pong:{arg}"))
                })
        };

        let mut victim = builder().boot().unwrap();
        victim.run(format!("spawn {vcpus}")).await.unwrap();
        let _ = victim.drain_output();
        victim.run("probe_ap_hostfs").await.unwrap();
        let probe_out = victim.drain_output();
        let (ap_ok, ap_eio) = parse_ap_hostfs_probe(&probe_out);
        assert_eq!(
            (ap_ok, ap_eio),
            ((vcpus - 1) as usize, 0),
            "every AP must succeed on hostfs with zero -EIO: {probe_out:?}"
        );
        // Persistent InterruptHandle cloned once across all kill/resume cycles.
        let persistent_handle = victim.interrupt_handle();
        assert!(!persistent_handle.dropped());

        for round in 0..rounds {
            // Produce one fresh linear PausedMachine token for this recovery epoch.
            let mut ckpt_sb = builder().boot().unwrap();
            ckpt_sb.run(format!("spawn {vcpus}")).await.unwrap();
            ckpt_sb.run(format!("ckpt {round}")).await.unwrap();
            let ckpt_out = ckpt_sb.drain_output();
            assert!(
                ckpt_out.contains(&format!("ckpt-ok:{round}:{want_mask}")),
                "round {round}: {ckpt_out:?}"
            );
            let fresh_paused = if round % 2 == 1 {
                // Exercise `pause_smp` -> `restore_paused_smp` chaining without token reuse.
                let hop = ckpt_sb.pause_smp().unwrap();
                let mut chained = builder().restore_paused_smp(hop).unwrap();
                chained.run(format!("ckpt {round}")).await.unwrap();
                let _ = chained.drain_output();
                chained.pause_smp().unwrap()
            } else {
                ckpt_sb.pause_smp().unwrap()
            };

            let workload = match round % 3 {
                0 => "storm_compute",
                1 => "storm_ipi_isr",
                _ => "storm_host_calls",
            };
            let delay_us = 500 + (next_u64(&mut rng) % 14_500);
            victim = kill_running_call(
                victim,
                workload.to_string(),
                Duration::from_micros(delay_us),
            );
            assert!(!persistent_handle.dropped());

            // Recover `victim` in place onto the fresh PausedMachine under the same InterruptHandle.
            victim.resume_paused_smp(fresh_paused).unwrap();
            assert!(Arc::ptr_eq(&persistent_handle, &victim.interrupt_handle()));
            assert!(!persistent_handle.dropped());

            victim.run(format!("verify_ckpt {round}")).await.unwrap();
            let out = victim.drain_output();
            let want = format!("recovered={round}:pong:{round}:{want_mask}");
            assert!(out.contains(&want), "round {round}: {out:?}");
            victim.move_smp().unwrap();
        }

        victim.run("shutdown").await.unwrap();
        drop(victim);
        assert!(persistent_handle.dropped());
        println!(
            "LITMUS6_SUMMARY vcpus={vcpus} scratch_mb={scratch_mb} rounds={rounds} mask={want_mask} ap_hostfs=ok:{ap_ok}/eio:{ap_eio}"
        );
    }

    /// Litmus #6, fast native smoke selector (6 rounds: 2 each across
    /// simultaneous guest compute, IPI shootdown ISR, and AP `HostWrite` + BSP
    /// `fs_stat`/`HostCall` storms).
    #[tokio::test]
    async fn smp_litmus_6_random_kill_and_paused_machine_recovery_smoke() {
        run_native_litmus_6_random_kill_recovery(6, 0x6eed_cafe_d10a_0006).await;
    }

    /// Litmus #6, configurable rounds/seed (`HLUK_SMP_LITMUS6_ROUNDS`, default
    /// 30; `HLUK_SMP_LITMUS6_SEED`).
    #[tokio::test]
    async fn smp_litmus_6_random_kill_and_paused_machine_recovery() {
        let rounds: usize = std::env::var("HLUK_SMP_LITMUS6_ROUNDS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(30);
        let seed: u64 = std::env::var("HLUK_SMP_LITMUS6_SEED")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0x6eed_cafe_d10a_0006);
        assert!(rounds >= 3, "HLUK_SMP_LITMUS6_ROUNDS must be >= 3");
        assert_ne!(seed, 0, "xorshift64 seed must be nonzero");
        run_native_litmus_6_random_kill_recovery(rounds, seed).await;
    }

    /// Bounded 256 MiB Python rootfs multi-move + AP-safe host-call `kill()` recovery
    /// check alongside the compact native Litmus #1 and #6 suites.
    #[tokio::test]
    async fn smp_python_256mb_stopped_move_and_kill_smoke() {
        let rootfs = syscall_rootfs();
        let vcpus = litmus_vcpus();
        let workers = vcpus.max(2);
        let mnt = tempfile::tempdir().unwrap();
        std::fs::write(mnt.path().join("probe.txt"), b"probe\n").unwrap();

        let builder = || {
            syscall_python_builder(&rootfs, vcpus)
                .mount(Mount::ro(mnt.path(), "/mnt/litmus6"))
                .async_host_function("litmus_ping", |arg| async move {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                    let parsed: Vec<String> = serde_json::from_str(&arg).unwrap_or_default();
                    let item = parsed.first().map_or(arg.as_str(), String::as_str);
                    Ok(serde_json::to_string(&format!("pong:{item}")).unwrap())
                })
        };

        let t_boot = Instant::now();
        let mut sb = builder().boot().unwrap();
        let boot_ms = t_boot.elapsed().as_secs_f64() * 1_000.0;
        let mut handle = sb.interrupt_handle();
        sb.run("import mmap; buf = mmap.mmap(-1, 8192); buf[0:4] = b'PY00'")
            .await
            .unwrap();
        let mut inplace_ms = Vec::new();
        let mut capture_ms = Vec::new();
        let mut cold_restore_ms = Vec::new();
        let mut resume_ms = Vec::new();
        let mut last_sizes = (0usize, 0usize, 0usize);
        for step in 1..=8usize {
            sb.run(format!("buf[4:8] = b'{step:04}'")).await.unwrap();
            let prev = handle.clone();
            if step.is_multiple_of(4) || step == 8 {
                let t_cap = Instant::now();
                let paused = sb.pause_smp().unwrap();
                capture_ms.push(t_cap.elapsed().as_secs_f64() * 1_000.0);
                assert_eq!(paused.num_vcpus(), vcpus);
                assert_eq!(paused.backend_kind(), Some(expected_backend_kind()));
                last_sizes = paused.serialized_byte_sizes().unwrap();
                let t_res = Instant::now();
                sb = builder().restore_paused_smp(paused).unwrap();
                cold_restore_ms.push(t_res.elapsed().as_secs_f64() * 1_000.0);
                handle = sb.interrupt_handle();
                assert!(prev.dropped());
            } else if step.is_multiple_of(2) {
                let t_cap = Instant::now();
                let paused = sb.pause_smp().unwrap();
                capture_ms.push(t_cap.elapsed().as_secs_f64() * 1_000.0);
                assert_eq!(paused.num_vcpus(), vcpus);
                assert_eq!(paused.backend_kind(), Some(expected_backend_kind()));
                last_sizes = paused.serialized_byte_sizes().unwrap();
                let t_res = Instant::now();
                sb.resume_paused_smp(paused).unwrap();
                resume_ms.push(t_res.elapsed().as_secs_f64() * 1_000.0);
                assert!(!handle.dropped());
            } else {
                let t_mv = Instant::now();
                sb.move_smp().unwrap();
                inplace_ms.push(t_mv.elapsed().as_secs_f64() * 1_000.0);
                assert!(!handle.dropped());
            }
        }
        let mean = |xs: &[f64]| xs.iter().sum::<f64>() / xs.len().max(1) as f64;
        println!(
            "PY256_SUMMARY vcpus={vcpus} boot_ms={boot_ms:.3} capture_ms={:.3} cold_restore_ms={:.3} \
             resume_ms={:.3} inplace_move_ms={:.3} meta_bytes={} image_bytes={} scratch_bytes={}",
            mean(&capture_ms),
            mean(&cold_restore_ms),
            mean(&resume_ms),
            mean(&inplace_ms),
            last_sizes.0,
            last_sizes.1,
            last_sizes.2,
        );
        sb.run("print('py-moves=' + bytes(buf[0:8]).decode()); buf.close()")
            .await
            .unwrap();
        assert!(sb.drain_output().contains("py-moves=PY000008"));

        // AP workers emit GIL-releasing `os.write(1, b'.')` + `hostfs` reads
        // while BSP drives `os.stat` + `hyperlight.call` (`HostCall`).
        let mut ckpt = builder().boot().unwrap();
        ckpt.run("import hyperlight\nckpt_tag = 'py-recovered'")
            .await
            .unwrap();
        let _ = ckpt.drain_output();
        let fresh_paused = ckpt.pause_smp().unwrap();

        let persistent_handle = sb.interrupt_handle();
        sb = kill_running_call(
            sb,
            format!(
                r#"
import hyperlight, os, threading, time

def ap_writer():
    n = 0
    while True:
        os.stat('/mnt/litmus6/probe.txt')
        if (n & 3) == 0:
            with open('/mnt/litmus6/probe.txt', 'rb') as f:
                assert f.read() == b'probe\n'
        os.write(1, b'.')
        n += 1
        if (n & 31) == 0:
            time.sleep(0.0001)

ts = [threading.Thread(target=ap_writer, daemon=True) for _ in range({workers} - 1)]
for t in ts:
    t.start()
while True:
    os.stat('/mnt/litmus6/probe.txt')
    hyperlight.call('litmus_ping', 'tick')
"#
            ),
            Duration::from_millis(5),
        );
        sb.resume_paused_smp(fresh_paused).unwrap();
        assert!(Arc::ptr_eq(&persistent_handle, &sb.interrupt_handle()));
        sb.run("print(ckpt_tag, hyperlight.call('litmus_ping', 'ok'))")
            .await
            .unwrap();
        let out = sb.drain_output();
        assert!(out.contains("py-recovered pong:ok"), "{out:?}");
    }
}

// ── Cross-platform fresh-boot SMP runtimes, SealedSmpInitrd, execve & kill() ──

mod multi_vcpu_runtimes {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::thread;
    use std::time::{Duration, Instant};

    use hyperlight_unikraft::{
        Mount, NetworkPolicy, SandboxBuilder, SealedSmpInitrd, default_scratch_mb,
    };

    fn smp_kernel_base() -> SandboxBuilder {
        match std::env::var_os("HLUK_SMP_SYSCALL_KERNEL") {
            Some(kernel) => SandboxBuilder::from_kernel(kernel).smp_cpl0_syscalls(true),
            #[cfg(feature = "smp-embedded-guest")]
            None => SandboxBuilder::from_embedded_smp_elf(),
            #[cfg(not(feature = "smp-embedded-guest"))]
            None => {
                let rel = if cfg!(target_arch = "aarch64") {
                    "kernel/.build/elfloader_hyperlight-smp-arm64"
                } else {
                    "kernel/.build/elfloader_hyperlight-smp-x86_64"
                };
                let fallback = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
                assert!(
                    fallback.exists(),
                    "run `just build-smp-kernel`, set HLUK_SMP_SYSCALL_KERNEL, \
                     or enable `smp-embedded-guest`"
                );
                SandboxBuilder::from_kernel(fallback).smp_cpl0_syscalls(true)
            }
        }
    }

    fn vcpu_sweep() -> Vec<u32> {
        if let Some(raw) = std::env::var_os("HLUK_SMP_VCPUS") {
            let n: u32 = raw.to_string_lossy().parse().expect("HLUK_SMP_VCPUS");
            assert!(n >= 2, "HLUK_SMP_VCPUS must be >= 2");
            vec![n]
        } else {
            vec![2, 4, 8]
        }
    }

    fn env_path(name: &str, fallback_rels: &[&str]) -> PathBuf {
        if let Some(p) = std::env::var_os(name) {
            return PathBuf::from(p);
        }
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        for rel in fallback_rels {
            let candidate = root.join(rel);
            if candidate.exists() {
                return candidate;
            }
        }
        root.join(fallback_rels[0])
    }

    /// Fresh-boot SMP execution for Bash (`bash-rootfs.cpio`) and C (`c-rootfs.cpio`
    /// + PIE guest executables via `vfork` + `execve`) across 2, 4, and 8 vCPUs.
    #[tokio::test]
    async fn smp_c_and_bash_fresh_boot_and_execve() {
        let bash_rootfs = env_path(
            "HLUK_SMP_BASH_ROOTFS",
            &[
                "build-elfloader/bash-rootfs.cpio",
                "build-elfloader/bash.cpio",
            ],
        );
        let c_rootfs = env_path(
            "HLUK_SMP_C_ROOTFS",
            &["build-elfloader/c-rootfs.cpio", "build-elfloader/c.cpio"],
        );
        let c_bins = env_path("HLUK_SMP_C_BINS", &["build-elfloader/bins/c"]);

        for vcpus in vcpu_sweep() {
            let work = tempfile::tempdir().unwrap();
            std::fs::write(work.path().join("in.txt"), b"alpha\nbeta\ngamma\n").unwrap();

            // Bash runtime: subshells + external `execve` commands + hostfs writes.
            let mut bash = smp_kernel_base()
                .initrd(&bash_rootfs)
                .scratch_mb(256)
                .vcpus(vcpus)
                .mount(Mount::rw(work.path(), "/mnt/work"))
                .echo_output(false)
                .boot()
                .unwrap();
            bash.run(format!(
                "lines=$(wc -l < /mnt/work/in.txt | tr -d ' '); \
                 printf 'bash-v{vcpus}-lines=%s\\n' \"$lines\" | tee /mnt/work/out.txt"
            ))
            .await
            .unwrap();
            let out = bash.drain_output();
            assert!(
                out.contains(&format!("bash-v{vcpus}-lines=3")),
                "vcpus={vcpus}: {out:?}"
            );
            assert_eq!(
                std::fs::read_to_string(work.path().join("out.txt")).unwrap(),
                format!("bash-v{vcpus}-lines=3\n")
            );
            drop(bash);

            // C runtime: `hl_cdriver` spawns PIE ELF binaries from `/mnt/bin` via `execve`.
            let mut c_sb = smp_kernel_base()
                .initrd(&c_rootfs)
                .scratch_mb(64)
                .vcpus(vcpus)
                .mount(Mount::rw(&c_bins, "/mnt/bin"))
                .env("MY_VAR", "smp_ok")
                .env("DEBUG", "1")
                .env("GREETING", format!("vcpus_{vcpus}"))
                .echo_output(false)
                .boot()
                .unwrap();
            c_sb.run("/mnt/bin/hello").await.unwrap();
            c_sb.run("/mnt/bin/env_vars").await.unwrap();
            let c_out = c_sb.drain_output();
            assert!(c_out.contains("Hello"), "vcpus={vcpus}: {c_out:?}");
            assert!(
                c_out.contains("MY_VAR=smp_ok")
                    && c_out.contains(&format!("GREETING=vcpus_{vcpus}")),
                "vcpus={vcpus}: {c_out:?}"
            );
            drop(c_sb);
        }
    }

    /// `SealedSmpInitrd` zero-copy reuse across both fixed initrd windows:
    /// `c.cpio` (`<= 17.5 MiB` low window at `0xFEF0_0000`) and `python.cpio`
    /// (`> 17.5 MiB` high window at `0x1_0000_0000`) across 2, 4, and 8 vCPUs.
    #[tokio::test]
    async fn smp_sealed_initrd_reuse_across_low_and_high_windows() {
        let c_rootfs = env_path(
            "HLUK_SMP_C_ROOTFS",
            &["build-elfloader/c-rootfs.cpio", "build-elfloader/c.cpio"],
        );
        let py_rootfs = env_path(
            "HLUK_SMP_SYSCALL_ROOTFS",
            &[
                "build-elfloader/python-rootfs.cpio",
                "build-elfloader/python.cpio",
            ],
        );
        let c_bins = env_path("HLUK_SMP_C_BINS", &["build-elfloader/bins/c"]);

        let c_sealed = SealedSmpInitrd::from_file(&c_rootfs).unwrap();
        let py_sealed = SealedSmpInitrd::from_file(&py_rootfs).unwrap();
        assert!(
            c_sealed.orig_len() <= 0x10B_C000,
            "expected c.cpio in low initrd window, got {} bytes",
            c_sealed.orig_len()
        );
        assert!(
            py_sealed.orig_len() > 0x10B_C000,
            "expected python.cpio in high initrd window, got {} bytes",
            py_sealed.orig_len()
        );
        let c_scratch = default_scratch_mb(&c_rootfs);
        let py_scratch = default_scratch_mb(&py_rootfs);

        for vcpus in vcpu_sweep() {
            let mut c_sb = smp_kernel_base()
                .sealed_smp_initrd(c_sealed.clone())
                .entry("/usr/local/bin/hl_cdriver")
                .scratch_mb(c_scratch)
                .vcpus(vcpus)
                .mount(Mount::ro(&c_bins, "/mnt/bin"))
                .echo_output(false)
                .boot()
                .unwrap();
            c_sb.run("/mnt/bin/hello").await.unwrap();
            assert!(c_sb.drain_output().contains("Hello"));
            drop(c_sb);

            let mut py_sb = smp_kernel_base()
                .sealed_smp_initrd(py_sealed.clone())
                .entry("/usr/local/bin/hl_pydriver")
                .scratch_mb(py_scratch)
                .vcpus(vcpus)
                .echo_output(false)
                .boot()
                .unwrap();
            py_sb
                .run(format!("print('sealed-py-v{vcpus}=' + str(7 * {vcpus}))"))
                .await
                .unwrap();
            let out = py_sb.drain_output();
            assert!(
                out.contains(&format!("sealed-py-v{vcpus}={}", 7 * vcpus)),
                "{out:?}"
            );
            drop(py_sb);
        }
    }

    /// Combined multi-vCPU Linux ELF workload (`4` and `8` vCPUs): concurrent
    /// Python threads driving compute, `HostFs` reads/writes, `SocketTable` TCP
    /// loopback to a host listener, and child-process `execve` (`subprocess.run`).
    #[tokio::test]
    async fn smp_combined_elf_execve_hostfs_and_hostsock() {
        let py_rootfs = env_path(
            "HLUK_SMP_SYSCALL_ROOTFS",
            &[
                "build-elfloader/python-rootfs.cpio",
                "build-elfloader/python.cpio",
            ],
        );
        let c_bins = env_path("HLUK_SMP_C_BINS", &["build-elfloader/bins/c"]);
        let counts = if std::env::var_os("HLUK_SMP_VCPUS").is_some() {
            vcpu_sweep()
        } else {
            vec![4, 8]
        };

        for vcpus in counts {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            let server = thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let mut req = [0u8; 64];
                let n = stream.read(&mut req).unwrap();
                let mut reply = b"echo:".to_vec();
                reply.extend_from_slice(&req[..n]);
                stream.write_all(&reply).unwrap();
            });

            let work = tempfile::tempdir().unwrap();
            std::fs::write(work.path().join("seed.txt"), b"seed-payload\n").unwrap();

            let mut sb = smp_kernel_base()
                .initrd(&py_rootfs)
                .scratch_mb(256)
                .vcpus(vcpus)
                .mount(Mount::rw(work.path(), "/mnt/work"))
                .mount(Mount::ro(&c_bins, "/mnt/bin"))
                .network(NetworkPolicy::AllowAll)
                .echo_output(false)
                .boot()
                .unwrap();

            let code = format!(
                r#"
import hashlib, socket, subprocess, threading

results = {{}}
lock = threading.Lock()

def role_compute():
    h = hashlib.sha256(b'hluk-smp' * 4096).hexdigest()[:16]
    with lock:
        results['compute'] = h

def role_fs():
    with open('/mnt/work/seed.txt', 'rb') as f:
        data = f.read()
    with open('/mnt/work/written.txt', 'wb') as out:
        out.write(data.upper())
    with lock:
        results['fs'] = len(data)

def role_net():
    with socket.create_connection(('127.0.0.1', {port}), timeout=10.0) as s:
        s.sendall(b'ping-{vcpus}')
        got = s.recv(64).decode()
    with lock:
        results['net'] = got

def role_exec():
    proc = subprocess.run(['/mnt/bin/hello'], capture_output=True, text=True, check=True)
    with lock:
        results['exec'] = 'Hello' in proc.stdout

threads = [threading.Thread(target=fn) for fn in (role_compute, role_fs, role_net)]
for t in threads:
    t.start()
for t in threads:
    t.join()
role_exec()
print('COMBINED_OK', results['fs'], results['net'], results['exec'], len(results['compute']))
"#
            );
            sb.run(code).await.unwrap();
            server.join().unwrap();
            let out = sb.drain_output();
            assert!(
                out.contains(&format!("COMBINED_OK 13 echo:ping-{vcpus} True 16")),
                "vcpus={vcpus}: {out:?}"
            );
            assert_eq!(
                std::fs::read(work.path().join("written.txt")).unwrap(),
                b"SEED-PAYLOAD\n"
            );
            drop(sb);
        }
    }

    /// `InterruptHandle::kill()` cancels an active multi-vCPU guest entry promptly
    /// and releases its vCPU slots cleanly on drop so the next SMP sandbox boots.
    #[tokio::test]
    async fn smp_interrupt_handle_kills_guest_and_next_sandbox_boots_cleanly() {
        let py_rootfs = env_path(
            "HLUK_SMP_SYSCALL_ROOTFS",
            &[
                "build-elfloader/python-rootfs.cpio",
                "build-elfloader/python.cpio",
            ],
        );
        let py_sealed = SealedSmpInitrd::from_file(&py_rootfs).unwrap();

        for vcpus in [2u32, 4] {
            let mut sb = smp_kernel_base()
                .sealed_smp_initrd(py_sealed.clone())
                .entry("/usr/local/bin/hl_pydriver")
                .scratch_mb(256)
                .vcpus(vcpus)
                .echo_output(false)
                .boot()
                .unwrap();
            let handle = sb.interrupt_handle();
            assert!(!handle.dropped());

            let killer_handle = Arc::clone(&handle);
            let killer = thread::spawn(move || {
                thread::sleep(Duration::from_millis(50));
                assert!(killer_handle.kill(), "expected live SMP entry to be killed");
            });

            let t0 = Instant::now();
            let err = sb
                .run(format!(
                    r#"
import threading
def spin():
    x = 0
    while True:
        x = (x + 1) & 0xffffffff
ts = [threading.Thread(target=spin, daemon=True) for _ in range({vcpus} - 1)]
for t in ts:
    t.start()
spin()
"#
                ))
                .await
                .expect_err("expected InterruptHandle::kill() to abort running call");
            killer.join().unwrap();
            assert!(
                t0.elapsed() < Duration::from_secs(10),
                "kill() cancellation took too long ({:?}): {err:?}",
                t0.elapsed()
            );
            drop(sb);
            assert!(handle.dropped());
        }

        // Verify vCPU slots were cleanly returned by booting a fresh 8-vCPU sandbox.
        let mut fresh = smp_kernel_base()
            .sealed_smp_initrd(py_sealed)
            .entry("/usr/local/bin/hl_pydriver")
            .scratch_mb(256)
            .vcpus(8)
            .echo_output(false)
            .boot()
            .unwrap();
        fresh.run("print('post-kill-8v=ok')").await.unwrap();
        assert!(fresh.drain_output().contains("post-kill-8v=ok"));
    }

    /// Non-KVM SMP backends (Linux MSHV, Windows WHP, and macOS Apple Silicon
    /// HVF) refuse the KVM-only `*_kvm_smp` wrappers with
    /// `HyperlightError::NotSupported` without poisoning the sandbox, while
    /// `move_smp` succeeds on MSHV and HVF (and returns `NotSupported` on WHP).
    #[tokio::test]
    async fn non_kvm_smp_refuses_stopped_machine_live_move() {
        use hyperlight_unikraft::Error;
        use hyperlight_unikraft::hyperlight_host::HyperlightError;

        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if !Path::new("/dev/mshv").exists() && Path::new("/dev/kvm").exists() {
            // Active backend is Linux x86-64 KVM, where `*_kvm_smp` is supported.
            return;
        }

        let c_rootfs = env_path(
            "HLUK_SMP_C_ROOTFS",
            &["build-elfloader/c-rootfs.cpio", "build-elfloader/c.cpio"],
        );
        let c_bins = env_path("HLUK_SMP_C_BINS", &["build-elfloader/bins/c"]);

        let mut sb = smp_kernel_base()
            .initrd(&c_rootfs)
            .scratch_mb(64)
            .vcpus(2)
            .mount(Mount::ro(&c_bins, "/mnt/bin"))
            .echo_output(false)
            .boot()
            .unwrap();
        for err in [
            sb.pause_kvm_smp().unwrap_err(),
            sb.move_kvm_smp().unwrap_err(),
        ] {
            assert!(
                matches!(err, Error::Hyperlight(HyperlightError::NotSupported { .. })),
                "expected NotSupported on non-KVM SMP backend, got: {err:?}"
            );
        }
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        assert!(matches!(
            sb.move_smp().unwrap_err(),
            Error::Hyperlight(HyperlightError::NotSupported { .. })
        ));
        #[cfg(any(
            all(feature = "mshv", target_os = "linux", target_arch = "x86_64"),
            all(target_os = "macos", target_arch = "aarch64")
        ))]
        sb.move_smp().unwrap();
        sb.run("/mnt/bin/hello").await.unwrap();
        assert!(sb.drain_output().contains("Hello"));
    }

    /// End-to-end verification of BSP `ParkVcpu` + concurrent `"hl-smp-reactor"`
    /// `0xf4` (`ASYNC_COMPLETE_VECTOR`) + `"AsyncHostCallPoll"` across both
    /// `async_host_function` timers and `net_wait_async` socket readiness while
    /// AP 1 remains continuously runnable in C so the guest never halts.
    #[tokio::test]
    async fn smp_bsp_parks_and_drains_0xf4_async_host_call_poll_while_ap_runs() {
        use std::net::UdpSocket;

        let py_rootfs = env_path(
            "HLUK_SMP_SYSCALL_ROOTFS",
            &[
                "build-elfloader/python-rootfs.cpio",
                "build-elfloader/python.cpio",
            ],
        );
        let py_sealed = SealedSmpInitrd::from_file(&py_rootfs).unwrap();

        let host_udp = UdpSocket::bind("127.0.0.1:0").unwrap();
        let host_port = host_udp.local_addr().unwrap().port();
        let udp_peer = thread::spawn(move || {
            let mut buf = [0u8; 32];
            let (n, guest_addr) = host_udp.recv_from(&mut buf).unwrap();
            assert_eq!(&buf[..n], b"arm-poll");
            thread::sleep(Duration::from_millis(25));
            host_udp.send_to(b"udp-via-0xf4", guest_addr).unwrap();
        });

        let mut sb = smp_kernel_base()
            .sealed_smp_initrd(py_sealed)
            .entry("/usr/local/bin/hl_pydriver")
            .scratch_mb(256)
            .vcpus(2)
            .network(NetworkPolicy::AllowAll)
            .profile(true)
            .echo_output(false)
            .async_host_function("delayed_echo", |arg| async move {
                tokio::time::sleep(Duration::from_millis(25)).await;
                Ok(format!("ok:{arg}"))
            })
            .boot()
            .unwrap();

        sb.run("import array, fcntl, os, select, socket, struct, threading, zlib")
            .await
            .unwrap();
        sb.profile().reset();
        let before = sb.smp_exit_stats().unwrap();

        sb.run(format!(
            r#"
import array, fcntl, os, select, socket, struct, threading, zlib
fd = os.open("/dev/hlcall", os.O_RDWR)
def raw_call(name, payload):
    nb = array.array("B", name.encode())
    ab = array.array("B", payload.encode())
    out = array.array("B", b"\0" * 256)
    req = bytearray(struct.pack("=7Q", nb.buffer_info()[0], len(nb),
                    ab.buffer_info()[0], len(ab), out.buffer_info()[0], len(out), 0))
    fcntl.ioctl(fd, 0xc0384803, req)
    n = struct.unpack("=7Q", req)[6]
    res = out.tobytes()[:n]
    assert res[0] == 0, res
    return res[1:].decode()

done = threading.Event()
ap_started = threading.Event()
ap_rounds = [0]
payload_buf = (b"0123456789abcdef" * 4096)
def ap_spinner():
    ap_started.set()
    while not done.is_set():
        zlib.compress(payload_buf, 6)
        ap_rounds[0] += 1

spinner = threading.Thread(target=ap_spinner)
spinner.start()
ap_started.wait()

r1 = raw_call("delayed_echo", "alpha")
r2 = raw_call("delayed_echo", "beta")

s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.bind(("127.0.0.1", 0))
p = select.poll()
p.register(s, select.POLLIN)
s.sendto(b"arm-poll", ("127.0.0.1", {host_port}))
ev = p.poll(5000)
assert ev, "expected POLLIN wake via 0xf4"
pkt = s.recv(64).decode()
s.close()

done.set()
spinner.join()
os.close(fd)
assert (r1, r2, pkt) == ("ok:alpha", "ok:beta", "udp-via-0xf4"), (r1, r2, pkt)
assert ap_rounds[0] > 0
print(f"BSP_PARK_0XF4_OK r1={{r1}} r2={{r2}} pkt={{pkt}} ap_rounds={{ap_rounds[0]}}", flush=True)
"#
        ))
        .await
        .unwrap_or_else(|e| panic!("{e}: {}", sb.drain_output()));

        udp_peer.join().unwrap();
        let after = sb.smp_exit_stats().unwrap();
        let delta = after - before;
        let out = sb.drain_output();
        let report = sb.profile().report();
        assert!(
            out.contains("BSP_PARK_0XF4_OK r1=ok:alpha r2=ok:beta pkt=udp-via-0xf4"),
            "out={out:?}"
        );
        assert_eq!(
            delta.halt_exits, 1,
            "async HostCall + UDP poll must resolve inside 1 Exec VM entry while AP 1 spins; delta={delta:?}\n{report}"
        );
        assert!(
            delta.park_vcpu_exits >= 2,
            "idle BSP 0 must park via ParkVcpu while AP 1 computes; delta={delta:?}\n{report}"
        );
        assert!(
            report.contains("host AsyncHostCallPoll "),
            "expected AsyncHostCallPoll drains in profile report:\n{report}"
        );
        assert!(
            !report.contains("entry step ") && !report.contains("entry step_async "),
            "no inter-step step/step_async entry should occur when 0xf4 drains mid-epoch:\n{report}"
        );
        assert!(sb.is_external_resources_quiesced());
    }

    /// End-to-end 8-vCPU `HostSockRing` qualification: 8 concurrent TCP client
    /// threads performing synchronous echo roundtrips, pipelined bursts,
    /// `> 32 KiB` (`96 KiB`) full-ring backpressure (`host_rx_parked` re-arm),
    /// and `shutdown(SHUT_WR)` half-closes, verifying `HostSockRing` binds on
    /// every connection, eliminates `net_send`/`net_recvfrom`, slashes
    /// `VirtqNotify` exits by `> 80%`, and quiesces cleanly on close.
    fn profile_host_count(report: &str, func: &str) -> u64 {
        let prefix = format!("host {func}");
        report
            .lines()
            .find_map(|line| {
                let rest = line.strip_prefix(&prefix)?;
                if !rest.starts_with(' ') {
                    return None;
                }
                rest.split_whitespace().next()?.parse::<u64>().ok()
            })
            .unwrap_or(0)
    }

    #[tokio::test]
    async fn smp_8vcpu_hostsock_stream_ring_concurrent_pipeline_and_backpressure() {
        use std::io::{Read, Write};
        use std::net::{Shutdown, TcpListener};

        let py_rootfs = env_path(
            "HLUK_SMP_SYSCALL_ROOTFS",
            &[
                "build-elfloader/python-rootfs.cpio",
                "build-elfloader/python.cpio",
            ],
        );
        let py_sealed = SealedSmpInitrd::from_file(&py_rootfs).unwrap();

        let workers = 8usize;
        let sync_rounds = 24usize;
        let pipe_frames = 450usize;
        let bulk_len = 96 * 1024usize;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let host_port = listener.local_addr().unwrap().port();
        let server = thread::spawn(move || {
            let mut conn_threads = Vec::with_capacity(workers);
            for _ in 0..workers {
                let (mut conn, _) = listener.accept().unwrap();
                conn.set_nodelay(true).unwrap();
                conn.set_read_timeout(Some(Duration::from_secs(20)))
                    .unwrap();
                conn.set_write_timeout(Some(Duration::from_secs(20)))
                    .unwrap();
                conn_threads.push(thread::spawn(move || {
                    let mut frame = [0u8; 16];
                    for i in 0..sync_rounds {
                        conn.read_exact(&mut frame).unwrap();
                        assert_eq!(&frame[..4], &(i as u32).to_le_bytes());
                        conn.write_all(&frame).unwrap();
                    }

                    let mut burst = vec![0u8; pipe_frames * 64];
                    conn.read_exact(&mut burst).unwrap();
                    conn.write_all(&burst).unwrap();

                    let server_bulk: Vec<u8> =
                        (0..bulk_len).map(|i| ((i * 19 + 3) % 251) as u8).collect();
                    let write_bulk = server_bulk.clone();
                    let mut reader = conn.try_clone().unwrap();
                    let writer = thread::spawn(move || {
                        conn.write_all(&write_bulk).unwrap();
                        conn
                    });
                    let mut echoed = vec![0u8; bulk_len];
                    reader.read_exact(&mut echoed).unwrap();
                    assert_eq!(echoed, server_bulk);
                    let mut conn = writer.join().unwrap();

                    let mut fin_tag = Vec::new();
                    conn.read_to_end(&mut fin_tag).unwrap();
                    assert_eq!(fin_tag, b"SMP-GUEST-FIN");
                    conn.write_all(b"SMP-HOST-ACK").unwrap();
                    conn.shutdown(Shutdown::Write).unwrap();
                }));
            }
            for h in conn_threads {
                h.join().unwrap();
            }
        });

        let mut sb = smp_kernel_base()
            .sealed_smp_initrd(py_sealed)
            .entry("/usr/local/bin/hl_pydriver")
            .scratch_mb(384)
            .vcpus(8)
            .network(NetworkPolicy::AllowAll)
            .profile(true)
            .echo_output(false)
            .boot()
            .unwrap();

        sb.run("import os, socket, struct, subprocess, sys")
            .await
            .unwrap();
        sb.profile().reset();
        let before = sb.smp_exit_stats().unwrap();

        sb.run(format!(
            r#"
import subprocess, sys

WORKER_CODE = r'''
import socket, struct, sys

tid = int(sys.argv[1])
SYNC_ROUNDS = {sync_rounds}
PIPE_FRAMES = {pipe_frames}
BULK_LEN = {bulk_len}

def recv_exact(s, n):
    chunks = []
    rem = n
    while rem > 0:
        b = s.recv(rem)
        if not b:
            raise AssertionError(f"early EOF ({{rem}} remaining)")
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)

s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
s.connect(("127.0.0.1", {host_port}))

tag = f"w{{tid:02d}}-echo-64b".encode()[:12].ljust(12, b"_")
for i in range(SYNC_ROUNDS):
    msg = struct.pack("<I12s", i, tag)
    s.sendall(msg)
    got = recv_exact(s, 16)
    assert got == msg, (tid, i, got)

frames = [struct.pack("<I60s", i, bytes([0x41 + (tid & 15)]) * 60) for i in range(PIPE_FRAMES)]
for f in frames:
    s.sendall(f)
for f in frames:
    assert recv_exact(s, 64) == f

rem = BULK_LEN
while rem > 0:
    chunk = s.recv(min(8192, rem))
    assert chunk
    s.sendall(chunk)
    rem -= len(chunk)

s.sendall(b"SMP-GUEST-FIN")
s.shutdown(socket.SHUT_WR)
tail = []
while True:
    b = s.recv(64)
    if not b:
        break
    tail.append(b)
assert b"".join(tail) == b"SMP-HOST-ACK"
s.close()
'''

procs = [subprocess.Popen([sys.executable, "-S", "-c", WORKER_CODE, str(t)]) for t in range({workers})]
for t, p in enumerate(procs):
    rc = p.wait(timeout=30)
    assert rc == 0, f"worker {{t}} failed with {{rc}}"
print("SMP_8V_HOSTSOCK_RING_OK", flush=True)
"#
        ))
        .await
        .unwrap_or_else(|e| panic!("8-vCPU HostSockRing failed ({e:?}): {}", sb.drain_output()));

        server.join().unwrap();
        let after = sb.smp_exit_stats().unwrap();
        let delta = after - before;
        let out = sb.drain_output();
        let report = sb.profile().report();
        assert!(
            out.contains("SMP_8V_HOSTSOCK_RING_OK"),
            "unexpected guest output: {out:?}\n{report}"
        );

        let binds = profile_host_count(&report, "net_stream_ring_bind");
        let unbinds = profile_host_count(&report, "net_stream_ring_unbind");
        let legacy_io =
            profile_host_count(&report, "net_send") + profile_host_count(&report, "net_recvfrom");
        assert_eq!(
            binds, workers as u64,
            "expected {workers} HostSockRing binds on 8-vCPU:\n{report}"
        );
        assert_eq!(
            unbinds, workers as u64,
            "expected {workers} HostSockRing unbinds on close:\n{report}"
        );
        assert_eq!(
            legacy_io, 0,
            "expected 0 legacy net_send/net_recvfrom calls:\n{report}"
        );

        // Baseline without HostSockRing: `8 * (150 + 128) * 2 = 4,448` send/recv
        // VirtqNotify exits + `8 * 96 KiB` bulk transfers (`>= 4,600` VirtqNotify exits).
        let baseline_virtq_exits = (workers * (sync_rounds + pipe_frames) * 2 + 160) as u64;
        let reduction_pct =
            100.0 * (1.0 - (delta.virtq_notify_exits as f64 / baseline_virtq_exits as f64));
        println!(
            "SMP_8V_HOSTSOCK_RING_STATS: virtq_notify_exits={} baseline>={baseline_virtq_exits} reduction={reduction_pct:.1}% kicks={}",
            delta.virtq_notify_exits,
            profile_host_count(&report, "net_stream_kick"),
        );
        assert!(
            delta.virtq_notify_exits * 5 < baseline_virtq_exits,
            "expected >80% VirtqNotify exit reduction via HostSockRing: \
             actual={} vs baseline>={baseline_virtq_exits} (delta={delta:?})\n{report}",
            delta.virtq_notify_exits
        );

        for _ in 0..8 {
            if sb.is_external_resources_quiesced() {
                break;
            }
            let _ = sb.step().await;
        }
        assert!(
            sb.is_external_resources_quiesced(),
            "all 8 sockets and StreamRings must be quiesced after close"
        );
    }

    /// 100-turn sequential `send -> epoll_wait -> recv` ping-pong across `2..8`
    /// vCPUs, verifying that `Net::stream_kick` immediate pumping, the `100 us`
    /// `hl-smp-reactor` `OFF_HOST_TX_ACTIVE` hot-poll window, and Unikraft's
    /// `15 us` `epoll_wait` ring spin collapse both `VirtqNotify` and `ParkVcpu`
    /// exits to near zero.
    #[tokio::test]
    async fn smp_hostsock_stream_ring_ping_pong_zero_exit() {
        let py_rootfs = env_path(
            "HLUK_SMP_SYSCALL_ROOTFS",
            &[
                "build-elfloader/python-rootfs.cpio",
                "build-elfloader/python.cpio",
            ],
        );
        let sealed = Arc::new(SealedSmpInitrd::from_file(&py_rootfs).unwrap());
        let turns: usize = 100;

        for vcpus in vcpu_sweep() {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let host_port = listener.local_addr().unwrap().port();

            let server = thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                stream.set_nodelay(true).unwrap();
                stream
                    .set_read_timeout(Some(Duration::from_secs(30)))
                    .unwrap();
                stream
                    .set_write_timeout(Some(Duration::from_secs(30)))
                    .unwrap();

                let mut buf = [0u8; 16];
                stream.read_exact(&mut buf).unwrap();
                assert_eq!(&buf, b"WARMUP--00000000");
                stream.write_all(&buf).unwrap();

                stream.read_exact(&mut buf).unwrap();
                assert_eq!(&buf, b"HOTWAKE-00000000");
                stream.set_nonblocking(true).unwrap();
                let deadline = Instant::now() + Duration::from_secs(30);
                let mut wpos = 0usize;
                while wpos < buf.len() {
                    match stream.write(&buf[wpos..]) {
                        Ok(n) => wpos += n,
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            assert!(Instant::now() < deadline, "server hotwake write timeout");
                            std::hint::spin_loop();
                        }
                        Err(e) => panic!("server hotwake write error: {e}"),
                    }
                }

                for turn in 0..turns {
                    let mut rpos = 0usize;
                    while rpos < buf.len() {
                        match stream.read(&mut buf[rpos..]) {
                            Ok(0) => return,
                            Ok(n) => rpos += n,
                            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                                assert!(Instant::now() < deadline, "server read timeout at {turn}");
                                std::hint::spin_loop();
                            }
                            Err(e) => panic!("server read error at turn {turn}: {e}"),
                        }
                    }
                    let seq = u32::from_le_bytes(buf[..4].try_into().unwrap()) as usize;
                    assert_eq!(seq, turn, "ping-pong sequence mismatch");
                    let mut wpos = 0usize;
                    while wpos < buf.len() {
                        match stream.write(&buf[wpos..]) {
                            Ok(n) => wpos += n,
                            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                                assert!(
                                    Instant::now() < deadline,
                                    "server write timeout at {turn}"
                                );
                                std::hint::spin_loop();
                            }
                            Err(e) => panic!("server write error at turn {turn}: {e}"),
                        }
                    }
                }
            });

            let mut sb = smp_kernel_base()
                .sealed_smp_initrd((*sealed).clone())
                .entry("/usr/local/bin/hl_pydriver")
                .scratch_mb(256)
                .vcpus(vcpus)
                .network(NetworkPolicy::AllowAll)
                .profile(true)
                .echo_output(false)
                .boot()
                .unwrap();

            sb.run(format!(
                r#"
import select, socket, struct, threading, time, zlib
warm_thr = threading.Thread(target=lambda: time.sleep(0.002))
warm_thr.start()
warm_thr.join()
ping_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
ping_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
ping_sock.connect(("127.0.0.1", {host_port}))
ping_ep = select.epoll()
ping_ep.register(ping_sock.fileno(), select.EPOLLIN)
ping_sock.sendall(b"WARMUP--00000000")
assert ping_ep.poll(5.0)
assert ping_sock.recv(16) == b"WARMUP--00000000"
msgs = [struct.pack("<I12s", i, b"pingpong-v7!") for i in range({turns})]
bg_buf = bytes((i * 131) & 0xff for i in range(65536))
"#
            ))
            .await
            .unwrap();
            let setup_report = sb.profile().report();
            assert_eq!(
                profile_host_count(&setup_report, "net_stream_ring_bind"),
                1,
                "expected 1 HostSockRing bind during warmup:\n{setup_report}"
            );

            sb.profile().reset();
            let before = sb.smp_exit_stats().unwrap();

            sb.run(
                r#"
stop_bg = False
ap_ready = False
def bg_spin():
    global ap_ready
    ap_ready = True
    while not stop_bg:
        zlib.compress(bg_buf, 6)
bg_thr = threading.Thread(target=bg_spin)
bg_thr.start()
try:
    while not ap_ready:
        pass
    ping_sock.sendall(b"HOTWAKE-00000000")
    assert ping_ep.poll(5.0)
    assert ping_sock.recv(16) == b"HOTWAKE-00000000"

    t0 = time.monotonic_ns()
    for i, msg in enumerate(msgs):
        ping_sock.sendall(msg)
        evs = ping_ep.poll(5.0)
        assert evs, f"epoll timeout at turn {i}"
        got = ping_sock.recv(16)
        while len(got) < 16:
            chunk = ping_sock.recv(16 - len(got))
            assert chunk, f"unexpected EOF at turn {i}"
            got += chunk
        assert got == msg, (i, got)
    dt_us = (time.monotonic_ns() - t0) // 1000
finally:
    stop_bg = True
    bg_thr.join()
print(f"SMP_PINGPONG_RING_OK loop_us={dt_us}", flush=True)
"#,
            )
            .await
            .unwrap_or_else(|e| {
                panic!(
                    "vcpus={vcpus} ping-pong HostSockRing failed ({e:?}): {}",
                    sb.drain_output()
                )
            });

            server.join().unwrap();
            let after = sb.smp_exit_stats().unwrap();
            let delta = after - before;
            let out = sb.drain_output();
            let report = sb.profile().report();
            assert!(
                out.contains("SMP_PINGPONG_RING_OK"),
                "vcpus={vcpus} unexpected guest output: {out:?}\n{report}"
            );

            let legacy_io = profile_host_count(&report, "net_send")
                + profile_host_count(&report, "net_recvfrom")
                + profile_host_count(&report, "net_poll")
                + profile_host_count(&report, "net_wait");
            assert_eq!(
                legacy_io, 0,
                "vcpus={vcpus} expected 0 legacy net_* calls during ping-pong:\n{report}"
            );

            let kicks = profile_host_count(&report, "net_stream_kick");
            let baseline_virtq_exits = (turns * 2) as u64;
            let reduction_pct =
                100.0 * (1.0 - (delta.virtq_notify_exits as f64 / baseline_virtq_exits as f64));
            println!(
                "SMP_PINGPONG_HOSTSOCK_RING_STATS: vcpus={vcpus} turns={turns} kicks={kicks} virtq_notify_exits={} reduction={reduction_pct:.1}% park_vcpu_exits={} halt_exits={} vm_exits={} out={:?}",
                delta.virtq_notify_exits,
                delta.park_vcpu_exits,
                delta.halt_exits,
                delta.vm_exits,
                out.trim(),
            );
            assert!(
                kicks <= 20 && delta.virtq_notify_exits <= 35 && delta.halt_exits <= 5,
                "vcpus={vcpus} expected near-zero kicks/VirtqNotify/Halt exits across {turns} ping-pong turns: \
                 kicks={kicks} virtq_notify_exits={} halt_exits={} (delta={delta:?})\n{report}",
                delta.virtq_notify_exits,
                delta.halt_exits,
            );
            // Each `0xf4` RX wakeup parks BSP 0 at most once per turn without
            // halting the epoch (`halt_exits <= 5`, vs 100 epoch halts + 200+
            // VirtqNotify exits without hot-polling).
            let max_park_exits = (turns as u64) + 25;
            assert!(
                delta.park_vcpu_exits <= max_park_exits,
                "vcpus={vcpus} unexpected ParkVcpu exits across {turns} ping-pong turns: \
                 park_vcpu_exits={} max={max_park_exits} (delta={delta:?})\n{report}",
                delta.park_vcpu_exits,
            );

            sb.run("ping_ep.close(); ping_sock.close()").await.unwrap();
            for _ in 0..8 {
                if sb.is_external_resources_quiesced() {
                    break;
                }
                let _ = sb.step().await;
            }
            assert!(
                sb.is_external_resources_quiesced(),
                "vcpus={vcpus} ping-pong socket and StreamRing must quiesce after close"
            );
        }
    }

    /// Bounded `AppSandbox::step_until` across `"hl-smp-reactor"` on 2 vCPUs:
    /// 1) Parked in `accept()` -> bounded `step_until` returns `Yield::Blocked`
    ///    at deadline without poisoning (`is_external_resources_quiesced() == false`),
    ///    then serves a `HostSockRing` echo once a client connects.
    /// 2) Parked in an async host call (`AsyncHostCallPoll`) -> bounded
    ///    `step_until` returns `Yield::Blocked` at deadline while pending, then
    ///    delivers the completion once notified.
    /// 3) Parked in a pure guest timer sleep (`time.sleep`) with zero open
    ///    resources -> bounded `step_until` returns `Yield::Blocked { until: Some(_) }`
    ///    with `is_external_resources_quiesced() == true`, supports an in-flight
    ///    `move_smp()` mid-sleep on KVM/MSHV/HVF, and completes the sleep cleanly.
    #[tokio::test]
    async fn smp_step_until_async_calls_sockets_and_paused_move() {
        use hyperlight_unikraft::Yield;

        let py_rootfs = env_path(
            "HLUK_SMP_SYSCALL_ROOTFS",
            &[
                "build-elfloader/python-rootfs.cpio",
                "build-elfloader/python.cpio",
            ],
        );
        let (gate_tx, gate_rx) = futures::channel::oneshot::channel::<()>();
        let gate_rx = std::sync::Mutex::new(Some(gate_rx));
        let mut sb = smp_kernel_base()
            .initrd(&py_rootfs)
            .scratch_mb(default_scratch_mb(&py_rootfs).max(256))
            .vcpus(2)
            .network(NetworkPolicy::AllowAll)
            .echo_output(false)
            .async_host_function("slow_gate", move |_arg: String| {
                let rx = gate_rx.lock().unwrap().take();
                async move {
                    if let Some(rx) = rx {
                        let _ = rx.await;
                    }
                    Ok("\"released\"".to_string())
                }
            })
            .boot()
            .unwrap();

        // 1. Socket `accept()` wait + `HostSockRing` stream echo.
        sb.run(
            "import socket\n\
             srv = socket.socket()\n\
             srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n\
             srv.bind(('127.0.0.1', 0))\n\
             srv.listen(1)\n\
             print('PORT=' + str(srv.getsockname()[1]), flush=True)",
        )
        .await
        .unwrap();
        let port: u16 = sb
            .drain_output()
            .lines()
            .find_map(|l| l.strip_prefix("PORT="))
            .expect("PORT line")
            .trim()
            .parse()
            .unwrap();
        sb.submit("conn, _ = srv.accept(); assert conn.recv(4) == b'ping'; conn.sendall(b'pong'); conn.close(); srv.close()")
            .unwrap();

        let mut settled = false;
        for _ in 0..4 {
            let t0 = Instant::now();
            let y = sb
                .step_until(Instant::now() + Duration::from_millis(45))
                .await
                .unwrap();
            assert_eq!(y, Yield::Blocked { until: None });
            if t0.elapsed() >= Duration::from_millis(40) {
                settled = true;
                break;
            }
        }
        assert!(settled, "guest did not settle into accept()");
        assert!(!sb.is_external_resources_quiesced());
        #[cfg(any(
            all(target_os = "linux", target_arch = "x86_64"),
            all(target_os = "macos", target_arch = "aarch64")
        ))]
        {
            let err = match sb.pause_smp() {
                Err(err) => err,
                Ok(_) => panic!("open listener must refuse pause_smp"),
            };
            assert!(
                err.to_string().contains("open external"),
                "unexpected pause_smp refusal: {err}"
            );
        }

        let mut client = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
        client.write_all(b"ping").unwrap();
        let t_connect = Instant::now();
        loop {
            match sb
                .step_until(Instant::now() + Duration::from_millis(100))
                .await
                .unwrap()
            {
                Yield::CallDone => break,
                Yield::Blocked { .. } => {}
                other => panic!("unexpected socket yield: {other:?}"),
            }
            assert!(t_connect.elapsed() < Duration::from_secs(10));
        }
        let mut reply = [0u8; 4];
        client.read_exact(&mut reply).unwrap();
        assert_eq!(&reply, b"pong");
        drop(client);
        for _ in 0..8 {
            if sb.is_external_resources_quiesced() {
                break;
            }
            let _ = sb
                .step_until(Instant::now() + Duration::from_millis(20))
                .await;
        }
        assert!(sb.is_external_resources_quiesced());

        // 2. Pending async host call (`AsyncHostCallPoll`) bounded wait.
        let _ = sb.drain_output();
        sb.submit(
            "import hyperlight; print('GATE=' + str(hyperlight.call('slow_gate', None)), flush=True)",
        )
        .unwrap();
        let mut async_settled = false;
        for _ in 0..4 {
            let t0 = Instant::now();
            let y = sb
                .step_until(Instant::now() + Duration::from_millis(45))
                .await
                .unwrap();
            assert_eq!(y, Yield::Blocked { until: None });
            if t0.elapsed() >= Duration::from_millis(40) {
                async_settled = true;
                break;
            }
        }
        assert!(async_settled, "guest did not settle on pending slow_gate");
        assert!(!sb.is_external_resources_quiesced());
        let _ = gate_tx.send(());
        let t_gate = Instant::now();
        loop {
            match sb
                .step_until(Instant::now() + Duration::from_millis(100))
                .await
                .unwrap()
            {
                Yield::CallDone => break,
                Yield::Blocked { .. } => {}
                other => panic!("unexpected slow_gate yield: {other:?}"),
            }
            assert!(t_gate.elapsed() < Duration::from_secs(10));
        }
        assert!(sb.drain_output().contains("GATE=released"));
        assert!(sb.is_external_resources_quiesced());

        // 3. Pure guest timer sleep + mid-sleep `move_smp()`.
        sb.submit("import time; time.sleep(0.25); print('SLEPT_OK', flush=True)")
            .unwrap();
        let t0 = Instant::now();
        let y = sb
            .step_until(Instant::now() + Duration::from_millis(40))
            .await
            .unwrap();
        assert!(
            matches!(y, Yield::Blocked { until: Some(_) }),
            "expected timer-backed Yield::Blocked, got {y:?}"
        );
        assert!(t0.elapsed() >= Duration::from_millis(35));
        assert!(sb.is_external_resources_quiesced());
        #[cfg(any(
            all(target_os = "linux", target_arch = "x86_64"),
            all(target_os = "macos", target_arch = "aarch64")
        ))]
        {
            sb.move_smp()
                .expect("move_smp mid-sleep between step_until calls");
        }
        let t_sleep = Instant::now();
        loop {
            match sb
                .step_until(Instant::now() + Duration::from_millis(100))
                .await
                .unwrap()
            {
                Yield::CallDone => break,
                Yield::Blocked { .. } => {}
                other => panic!("unexpected timer yield: {other:?}"),
            }
            assert!(t_sleep.elapsed() < Duration::from_secs(10));
        }
        assert!(sb.drain_output().contains("SLEPT_OK"));
    }
}

#[cfg(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(target_os = "windows", target_arch = "x86_64"),
    all(target_os = "macos", target_arch = "aarch64")
))]
mod large_page_and_ramfs_stress {
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::sync::OnceLock;

    use hyperlight_unikraft::{Mount, SandboxBuilder, SealedSmpInitrd};

    fn smp_kernel_base() -> SandboxBuilder {
        match std::env::var_os("HLUK_SMP_SYSCALL_KERNEL") {
            Some(kernel) => SandboxBuilder::from_kernel(kernel).smp_cpl0_syscalls(true),
            #[cfg(feature = "smp-embedded-guest")]
            None => SandboxBuilder::from_embedded_smp_elf(),
            #[cfg(not(feature = "smp-embedded-guest"))]
            None => {
                let rel = if cfg!(target_arch = "aarch64") {
                    "kernel/.build/elfloader_hyperlight-smp-arm64"
                } else {
                    "kernel/.build/elfloader_hyperlight-smp-x86_64"
                };
                let fallback = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
                assert!(
                    fallback.exists(),
                    "run `just build-smp-kernel`, set HLUK_SMP_SYSCALL_KERNEL, \
                     or enable `smp-embedded-guest`"
                );
                SandboxBuilder::from_kernel(fallback).smp_cpl0_syscalls(true)
            }
        }
    }

    fn py_rootfs() -> PathBuf {
        if let Some(p) = std::env::var_os("HLUK_SMP_SYSCALL_ROOTFS") {
            return PathBuf::from(p);
        }
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        for rel in [
            "build-elfloader/python-rootfs.cpio",
            "build-elfloader/python.cpio",
        ] {
            let candidate = root.join(rel);
            if candidate.exists() {
                return candidate;
            }
        }
        root.join("build-elfloader/python-rootfs.cpio")
    }

    fn roshare_bbm_bin_dir() -> &'static Path {
        static BIN_DIR: OnceLock<PathBuf> = OnceLock::new();
        BIN_DIR
            .get_or_init(|| {
                if let Some(existing) = std::env::var_os("HLUK_ROSHARE_BBM_BIN_DIR") {
                    return PathBuf::from(existing);
                }
                let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
                let src = manifest_dir.join("tests/fixtures/smp/hl_roshare_bbm.rs");
                let out_dir =
                    std::env::temp_dir().join(format!("hluk-roshare-bbm-{}", std::process::id()));
                std::fs::create_dir_all(&out_dir).unwrap();
                let elf_path = out_dir.join("hl_roshare_bbm");
                let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());

                #[cfg(target_arch = "x86_64")]
                let (musl_target, gnu_target) =
                    ("x86_64-unknown-linux-musl", "x86_64-unknown-linux-gnu");
                #[cfg(target_arch = "aarch64")]
                let (musl_target, gnu_target) =
                    ("aarch64-unknown-linux-musl", "aarch64-unknown-linux-gnu");

                let musl_out = Command::new(&rustc)
                    .current_dir(manifest_dir)
                    .args([
                        "--edition=2024",
                        "-O",
                        "-D",
                        "warnings",
                        "--target",
                        musl_target,
                        "-C",
                        "linker=rust-lld",
                        "-C",
                        "link-self-contained=no",
                        "-C",
                        "panic=abort",
                        "-C",
                        "relocation-model=pie",
                        "-C",
                        "link-arg=-pie",
                        "-C",
                        "link-arg=--no-dynamic-linker",
                        "-C",
                        "link-arg=-z",
                        "-C",
                        "link-arg=norelro",
                        "-C",
                        "link-arg=-e_start",
                        "-C",
                        "strip=symbols",
                    ])
                    .arg(&src)
                    .arg("-o")
                    .arg(&elf_path)
                    .output()
                    .expect("invoke rustc for hl_roshare_bbm.rs (musl)");

                if !musl_out.status.success() {
                    let gnu_out = Command::new(&rustc)
                        .current_dir(manifest_dir)
                        .args([
                            "--edition=2024",
                            "-O",
                            "-D",
                            "warnings",
                            "--target",
                            gnu_target,
                            "-C",
                            "linker=rust-lld",
                            "-C",
                            "panic=abort",
                            "-C",
                            "relocation-model=pie",
                            "-C",
                            "link-arg=-pie",
                            "-C",
                            "link-arg=--no-dynamic-linker",
                            "-C",
                            "link-arg=-z",
                            "-C",
                            "link-arg=norelro",
                            "-C",
                            "link-arg=-e_start",
                            "-C",
                            "strip=symbols",
                        ])
                        .arg(&src)
                        .arg("-o")
                        .arg(&elf_path)
                        .output()
                        .expect("invoke rustc for hl_roshare_bbm.rs (gnu)");

                    if !gnu_out.status.success() {
                        #[cfg(target_os = "linux")]
                        {
                            let host_out = Command::new(&rustc)
                                .current_dir(manifest_dir)
                                .args([
                                    "--edition=2024",
                                    "-O",
                                    "-D",
                                    "warnings",
                                    "-C",
                                    "panic=abort",
                                    "-C",
                                    "relocation-model=pie",
                                    "-C",
                                    "link-arg=-nostdlib",
                                    "-C",
                                    "link-arg=-static-pie",
                                    "-C",
                                    "link-arg=-Wl,--no-dynamic-linker,-z,norelro,-e,_start",
                                    "-C",
                                    "strip=symbols",
                                ])
                                .arg(&src)
                                .arg("-o")
                                .arg(&elf_path)
                                .output()
                                .expect("invoke rustc for hl_roshare_bbm.rs (host)");
                            assert!(
                                host_out.status.success(),
                                "failed to compile hl_roshare_bbm.rs ({musl_target}, {gnu_target}, and host):\nmusl:\n{}\ngnu:\n{}\nhost:\n{}",
                                String::from_utf8_lossy(&musl_out.stderr),
                                String::from_utf8_lossy(&gnu_out.stderr),
                                String::from_utf8_lossy(&host_out.stderr),
                            );
                        }
                        #[cfg(not(target_os = "linux"))]
                        panic!(
                            "failed to compile hl_roshare_bbm.rs: install rustup target \
                             `{musl_target}` or `{gnu_target}` (or set HLUK_ROSHARE_BBM_BIN_DIR):\n\
                             musl:\n{}\ngnu:\n{}",
                            String::from_utf8_lossy(&musl_out.stderr),
                            String::from_utf8_lossy(&gnu_out.stderr),
                        );
                    }
                }
                out_dir
            })
            .as_path()
    }

    /// Exercises 2 MiB `mmap_roshare` block mappings across `4` and `8` vCPUs
    /// under concurrent sub-2 MiB `mprotect(PROT_WRITE)`, `madvise(MADV_DONTNEED)`,
    /// and interior `munmap` splits (`pg_page_split` break-before-make +
    /// `roshare_privatize` + cross-CPU TLB shootdowns) across both `8`
    /// GIL-free `CLONE_THREAD` sibling threads (`MMAP_OWNER_MULTI`) and `4`
    /// concurrent child processes (`single-CPU` owner).
    #[tokio::test]
    async fn smp_roshare_2mib_bbm_split_privatize_and_partial_unmap_stress() {
        let rootfs = py_rootfs();
        let sealed = SealedSmpInitrd::from_file(&rootfs).unwrap();
        let bbm_dir = roshare_bbm_bin_dir();

        for vcpus in [4u32, 8] {
            let mut sb = smp_kernel_base()
                .sealed_smp_initrd(sealed.clone())
                .entry("/usr/local/bin/hl_pydriver")
                .scratch_mb(384)
                .vcpus(vcpus)
                .mount(Mount::ro(bbm_dir, "/mnt/bbm"))
                .echo_output(false)
                .boot()
                .unwrap();

            let script = r#"
import os, shutil, struct, subprocess

PAGE = 4096
NPAGES = (6 * 1024 * 1024) // PAGE

def page_tag(pg):
    return ((pg * 0x9E3779B97F4A7C15) ^ 0xD1B54A32D192ED03) & 0xFFFFFFFFFFFFFFFF

path = "/tmp/roshare_6m.bin"
with open(path, "wb") as f:
    chunk = bytearray(PAGE)
    for pg in range(NPAGES):
        struct.pack_into("<QQ", chunk, 0, page_tag(pg), pg)
        struct.pack_into("<Q", chunk, PAGE - 8, page_tag(pg) ^ 0x55AA55AA55AA55AA)
        f.write(chunk)

shutil.copyfile("/mnt/bbm/hl_roshare_bbm", "/tmp/hl_roshare_bbm")
os.chmod("/tmp/hl_roshare_bbm", 0o755)

# 1. Intra-process 8-thread CLONE_THREAD stress (`MMAP_OWNER_MULTI` cross-CPU shootdowns).
mt = subprocess.run(["/tmp/hl_roshare_bbm"], timeout=30)
assert mt.returncode == 0, f"multi-thread BBM exited with {mt.returncode}"

# 2. 4 concurrent child processes (`MAP_ALIGNED` PIE + single-CPU owner BBM + exit teardown).
procs = [subprocess.Popen(["/tmp/hl_roshare_bbm", str(i)]) for i in range(4)]
for i, p in enumerate(procs):
    rc = p.wait(timeout=30)
    assert rc == 0, f"child {i} BBM exited with {rc}"

# 3. Verify underlying shared ramfs file and cached roshare slice remain untouched.
with open(path, "rb") as f:
    for pg in (0, 17, 250, 512, 530, 1024, 1050, NPAGES - 1):
        f.seek(pg * PAGE)
        raw = f.read(PAGE)
        w0, w1 = struct.unpack_from("<QQ", raw, 0)
        wt = struct.unpack_from("<Q", raw, PAGE - 8)[0]
        exp = page_tag(pg)
        assert (w0, w1, wt) == (exp, pg, exp ^ 0x55AA55AA55AA55AA)

os.unlink("/tmp/hl_roshare_bbm")
os.unlink(path)
print("ROSHARE_2MIB_BBM_OK")
"#;

            if let Err(e) = sb.run(script).await {
                panic!(
                    "vcpus={vcpus} roshare BBM stress failed ({e:?}): {}",
                    sb.drain_output()
                );
            }
            let out = sb.drain_output();
            assert!(
                out.contains("ROSHARE_2MIB_BBM_OK"),
                "vcpus={vcpus} missing ROSHARE_2MIB_BBM_OK: {out:?}"
            );
        }
    }

    /// Exercises concurrent `ramfs` `pread` (`uk_ramfs_try_pread` / `rn_iolock`),
    /// `open(O_TRUNC)` slice invalidation, `rename`/`replace` (`ramfs_lock`),
    /// `unlink`, and `dentry_lookup`/`drele` (`dentry_hash_lock`) across `4`
    /// and `8` vCPUs.
    #[tokio::test]
    async fn smp_ramfs_concurrent_pread_trunc_rename_unlink_dentry_stress() {
        let rootfs = py_rootfs();
        let sealed = SealedSmpInitrd::from_file(&rootfs).unwrap();

        for vcpus in [4u32, 8] {
            let mut sb = smp_kernel_base()
                .sealed_smp_initrd(sealed.clone())
                .entry("/usr/local/bin/hl_pydriver")
                .scratch_mb(256)
                .vcpus(vcpus)
                .echo_output(false)
                .boot()
                .unwrap();

            let script = r#"
import mmap, os, shutil, threading

ROOT = "/tmp/ramfs_v4_stress"
os.makedirs(ROOT, exist_ok=True)
SLOTS = 6
BLOCK = 16384

def make_payload(slot, gen):
    byte = bytes([0x30 + ((slot * 7 + gen) % 64)])
    return byte * (BLOCK * (1 + (gen % 3)))

for s in range(SLOTS):
    with open(f"{ROOT}/slot_{s}.dat", "wb") as f:
        f.write(make_payload(s, 0))

stop = threading.Event()
errors = []
barrier = threading.Barrier(8)

def pread_and_mmap_reader(tid):
    try:
        barrier.wait()
        ops = 0
        while not stop.is_set() or ops < 300:
            s = (tid + ops) % SLOTS
            p = f"{ROOT}/slot_{s}.dat"
            try:
                fd = os.open(p, os.O_RDONLY)
            except FileNotFoundError:
                ops += 1
                continue
            try:
                for off in (0, 4096, 8192, 16384):
                    chunk = os.pread(fd, 4096, off)
                    if chunk:
                        b0 = chunk[0]
                        if chunk != bytes([b0]) * len(chunk):
                            if any(c < 0x30 or c >= 0x70 for c in chunk):
                                raise AssertionError(f"corrupt pread byte in {p}@{off}: {chunk[:32]!r}")
                st = os.fstat(fd)
                if st.st_size >= 4096 and (ops % 4) == 0:
                    try:
                        mm = mmap.mmap(fd, 4096, mmap.MAP_PRIVATE, mmap.PROT_READ)
                        sample = mm[:64]
                        mm.close()
                        # A concurrent O_TRUNC between fstat() and mmap() yields a zeroed
                        # page past EOF; every non-zero byte must belong to [0x30, 0x70).
                        if any(c != 0 and (c < 0x30 or c >= 0x70) for c in sample):
                            raise AssertionError(f"corrupt mmap sample: {sample!r}")
                    except ValueError:
                        pass
            finally:
                os.close(fd)
            ops += 1
    except BaseException as exc:
        errors.append(f"reader-{tid}: {exc!r}")

def trunc_and_rename_writer(wid):
    try:
        barrier.wait()
        for gen in range(1, 140):
            s = (wid * 2 + gen) % SLOTS
            target = f"{ROOT}/slot_{s}.dat"
            payload = make_payload(s, gen)
            if (gen % 2) == 0:
                stage = f"{ROOT}/stage_{wid}_{gen}.tmp"
                fd = os.open(stage, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
                try:
                    os.write(fd, payload)
                finally:
                    os.close(fd)
                os.replace(stage, target)
            else:
                fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
                try:
                    os.write(fd, payload)
                finally:
                    os.close(fd)

            eph = f"{ROOT}/eph_{wid}_{gen & 7}.tmp"
            efd = os.open(eph, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
            os.write(efd, b"ok")
            os.close(efd)
            os.stat(eph)
            try:
                os.unlink(eph)
            except FileNotFoundError:
                pass
    except BaseException as exc:
        errors.append(f"writer-{wid}: {exc!r}")

def dentry_lookup_churner(cid):
    try:
        barrier.wait()
        n = 0
        while not stop.is_set() or n < 400:
            for s in range(SLOTS):
                try:
                    os.stat(f"{ROOT}/slot_{s}.dat")
                except FileNotFoundError:
                    pass
            try:
                os.stat(f"{ROOT}/nonexistent_{cid}_{n & 15}")
            except FileNotFoundError:
                pass
            n += 1
    except BaseException as exc:
        errors.append(f"churner-{cid}: {exc!r}")

writers = [threading.Thread(target=trunc_and_rename_writer, args=(w,)) for w in range(3)]
readers = [threading.Thread(target=pread_and_mmap_reader, args=(r,)) for r in range(3)]
churners = [threading.Thread(target=dentry_lookup_churner, args=(c,)) for c in range(2)]

for t in writers + readers + churners:
    t.start()
for t in writers:
    t.join()
stop.set()
for t in readers + churners:
    t.join()

assert not errors, f"ramfs v4 stress errors: {errors}"
for s in range(SLOTS):
    raw = open(f"{ROOT}/slot_{s}.dat", "rb").read()
    assert len(raw) >= BLOCK and all(0x30 <= c < 0x70 for c in raw)
shutil.rmtree(ROOT)
print("RAMFS_V4_STRESS_OK")
"#;

            if let Err(e) = sb.run(script).await {
                panic!(
                    "vcpus={vcpus} ramfs v4 stress failed ({e:?}): {}",
                    sb.drain_output()
                );
            }
            let out = sb.drain_output();
            assert!(
                out.contains("RAMFS_V4_STRESS_OK"),
                "vcpus={vcpus} missing RAMFS_V4_STRESS_OK: {out:?}"
            );
        }
    }
}
