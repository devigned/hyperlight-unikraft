// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! Live integration tests for 1-vCPU and multi-vCPU ELF64 `ET_CORE` crash dumps
//! (`crashdump`) and multi-thread all-stop GDB Remote Serial Protocol debugging
//! (`gdb`) across Linux x86-64 (KVM and MSHV), Windows x86-64 WHP, and macOS
//! Apple Silicon HVF.

#[cfg(any(
    all(
        feature = "crashdump",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ),
    all(
        feature = "smp",
        feature = "gdb",
        debug_assertions,
        any(
            all(target_os = "linux", target_arch = "x86_64"),
            all(target_os = "windows", target_arch = "x86_64"),
            all(target_os = "macos", target_arch = "aarch64")
        )
    )
))]
mod support {
    use std::path::{Path, PathBuf};

    pub fn env_path(name: &str, fallback_rels: &[&str]) -> PathBuf {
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

    #[cfg(all(
        feature = "smp",
        any(
            all(target_os = "linux", target_arch = "x86_64"),
            all(target_os = "windows", target_arch = "x86_64"),
            all(target_os = "macos", target_arch = "aarch64")
        )
    ))]
    pub fn smp_kernel_base() -> hyperlight_unikraft::SandboxBuilder {
        use hyperlight_unikraft::SandboxBuilder;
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

    #[cfg(all(
        feature = "crashdump",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    pub struct PrStatusNote {
        pub pid: u32,
        pub sp: u64,
        pub pc: u64,
    }

    #[cfg(all(
        feature = "crashdump",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    pub struct CoreDumpSummary {
        pub bytes: Vec<u8>,
        pub prstatus: Vec<PrStatusNote>,
        pub fp_notes: usize,
        pub auxv_entry: Option<u64>,
        pub loads: Vec<(u64, u64, u64)>,
    }

    #[cfg(all(
        feature = "crashdump",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    impl CoreDumpSummary {
        pub fn contains_vaddr(&self, vaddr: u64, len: u64) -> bool {
            let Some(end) = vaddr.checked_add(len) else {
                return false;
            };
            self.loads.iter().any(|&(off, pvaddr, filesz)| {
                pvaddr <= vaddr
                    && end <= pvaddr.saturating_add(filesz)
                    && off.saturating_add(end - pvaddr) <= self.bytes.len() as u64
            })
        }
    }

    #[cfg(all(
        feature = "crashdump",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    pub fn parse_core_in_dir(dir: &Path) -> CoreDumpSummary {
        let mut core_files: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.starts_with("hl_core_") && n.ends_with(".elf"))
            })
            .collect();
        assert_eq!(
            core_files.len(),
            1,
            "expected exactly 1 hl_core_*.elf in {}, got {core_files:?}",
            dir.display()
        );
        let bytes = std::fs::read(core_files.pop().unwrap()).unwrap();
        assert!(bytes.len() >= 64, "truncated ELF64 header");
        assert_eq!(&bytes[0..4], b"\x7fELF");
        assert_eq!(bytes[4], 2, "expected ELFCLASS64");
        assert_eq!(bytes[5], 1, "expected little-endian ELF");

        let e_type = u16::from_le_bytes([bytes[16], bytes[17]]);
        let e_machine = u16::from_le_bytes([bytes[18], bytes[19]]);
        assert_eq!(e_type, 4, "expected ET_CORE (4), got {e_type}");
        #[cfg(target_arch = "x86_64")]
        assert_eq!(e_machine, 62, "expected EM_X86_64 (62), got {e_machine}");
        #[cfg(target_arch = "aarch64")]
        assert_eq!(e_machine, 183, "expected EM_AARCH64 (183), got {e_machine}");

        let e_phoff = u64::from_le_bytes(bytes[32..40].try_into().unwrap()) as usize;
        let e_phentsize = u16::from_le_bytes([bytes[54], bytes[55]]) as usize;
        let e_phnum = u16::from_le_bytes([bytes[56], bytes[57]]) as usize;
        assert!(e_phentsize >= 56);

        let mut prstatus = Vec::new();
        let mut fp_notes = 0usize;
        let mut auxv_entry = None;
        let mut loads = Vec::new();

        for i in 0..e_phnum {
            let ph_off = e_phoff + i * e_phentsize;
            let ph = &bytes[ph_off..ph_off + 56];
            let p_type = u32::from_le_bytes(ph[0..4].try_into().unwrap());
            let p_offset = u64::from_le_bytes(ph[8..16].try_into().unwrap());
            let p_vaddr = u64::from_le_bytes(ph[16..24].try_into().unwrap());
            let p_filesz = u64::from_le_bytes(ph[32..40].try_into().unwrap());

            if p_type == 1 {
                loads.push((p_offset, p_vaddr, p_filesz));
            } else if p_type == 4 {
                let mut cur = p_offset as usize;
                let end = cur + (p_filesz as usize);
                while cur + 12 <= end {
                    let namesz =
                        u32::from_le_bytes(bytes[cur..cur + 4].try_into().unwrap()) as usize;
                    let descsz =
                        u32::from_le_bytes(bytes[cur + 4..cur + 8].try_into().unwrap()) as usize;
                    let n_type = u32::from_le_bytes(bytes[cur + 8..cur + 12].try_into().unwrap());
                    cur += 12;
                    let name_raw = &bytes[cur..cur + namesz];
                    let name = std::str::from_utf8(name_raw)
                        .unwrap_or("")
                        .trim_end_matches('\0');
                    cur += namesz.next_multiple_of(4);
                    let desc = &bytes[cur..cur + descsz];
                    cur += descsz.next_multiple_of(4);

                    match (name, n_type) {
                        ("CORE", 1) => {
                            let pid = u32::from_le_bytes(desc[32..36].try_into().unwrap());
                            #[cfg(target_arch = "x86_64")]
                            let (sp, pc) = {
                                assert_eq!(desc.len(), 336);
                                let rip = u64::from_le_bytes(
                                    desc[112 + 16 * 8..112 + 17 * 8].try_into().unwrap(),
                                );
                                let rsp = u64::from_le_bytes(
                                    desc[112 + 19 * 8..112 + 20 * 8].try_into().unwrap(),
                                );
                                (rsp, rip)
                            };
                            #[cfg(target_arch = "aarch64")]
                            let (sp, pc) = {
                                assert_eq!(desc.len(), 392);
                                let sp = u64::from_le_bytes(
                                    desc[112 + 31 * 8..112 + 32 * 8].try_into().unwrap(),
                                );
                                let pc = u64::from_le_bytes(
                                    desc[112 + 32 * 8..112 + 33 * 8].try_into().unwrap(),
                                );
                                (sp, pc)
                            };
                            prstatus.push(PrStatusNote { pid, sp, pc });
                        }
                        #[cfg(target_arch = "x86_64")]
                        ("LINUX", 0x202) => {
                            assert!(desc.len() >= 576);
                            fp_notes += 1;
                        }
                        #[cfg(target_arch = "aarch64")]
                        ("CORE", 2) => {
                            assert_eq!(desc.len(), 528);
                            fp_notes += 1;
                        }
                        ("CORE", 6) => {
                            for chunk in desc.as_chunks::<16>().0 {
                                let k = u64::from_le_bytes(chunk[..8].try_into().unwrap());
                                let v = u64::from_le_bytes(chunk[8..].try_into().unwrap());
                                if k == 9 {
                                    auxv_entry = Some(v);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        CoreDumpSummary {
            bytes,
            prstatus,
            fp_notes,
            auxv_entry,
            loads,
        }
    }
}

#[cfg(all(
    feature = "crashdump",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod crashdump_tests {
    use hyperlight_unikraft::{Mount, SandboxBuilder};

    use super::support::{env_path, parse_core_in_dir};

    #[tokio::test]
    async fn single_vcpu_crashdump_respects_toggle_and_writes_et_core() {
        let c_rootfs = env_path(
            "HLUK_SMP_C_ROOTFS",
            &["build-elfloader/c-rootfs.cpio", "build-elfloader/c.cpio"],
        );
        let c_bins = env_path("HLUK_SMP_C_BINS", &["build-elfloader/bins/c"]);

        let dir_off = tempfile::tempdir().unwrap();
        let mut sb_off = SandboxBuilder::from_initrd(&c_rootfs)
            .scratch_mb(64)
            .mount(Mount::ro(&c_bins, "/mnt/bin"))
            .guest_core_dump(false)
            .echo_output(false)
            .boot()
            .unwrap();
        sb_off.run("/mnt/bin/hello").await.unwrap();
        assert!(sb_off.drain_output().contains("Hello"));
        sb_off.generate_crashdump_to_dir(dir_off.path()).unwrap();
        assert_eq!(
            std::fs::read_dir(dir_off.path()).unwrap().count(),
            0,
            "expected zero core dump files when guest_core_dump(false)"
        );
        drop(sb_off);

        let dir_on = tempfile::tempdir().unwrap();
        let mut sb_on = SandboxBuilder::from_initrd(&c_rootfs)
            .scratch_mb(64)
            .mount(Mount::ro(&c_bins, "/mnt/bin"))
            .guest_core_dump(true)
            .echo_output(false)
            .boot()
            .unwrap();
        sb_on.run("/mnt/bin/hello").await.unwrap();
        assert!(sb_on.drain_output().contains("Hello"));
        sb_on.generate_crashdump_to_dir(dir_on.path()).unwrap();
        let core = parse_core_in_dir(dir_on.path());
        assert_eq!(core.prstatus.len(), 1);
        assert_eq!(core.fp_notes, 1);
        assert_eq!(core.prstatus[0].pid, 1);
        assert_ne!(core.prstatus[0].sp, 0);
        assert_ne!(core.prstatus[0].pc, 0);
        assert_eq!(core.auxv_entry, Some(0x4000));
        assert!(core.contains_vaddr(core.prstatus[0].sp - 32, 32));
    }

    #[cfg(all(
        feature = "smp",
        any(
            all(target_os = "linux", target_arch = "x86_64"),
            all(target_os = "windows", target_arch = "x86_64"),
            all(target_os = "macos", target_arch = "aarch64")
        )
    ))]
    #[tokio::test]
    async fn smp_generate_crashdump_to_dir_writes_multi_vcpu_et_core() {
        use std::collections::HashSet;

        use super::support::smp_kernel_base;

        let py_rootfs = env_path(
            "HLUK_SMP_SYSCALL_ROOTFS",
            &[
                "build-elfloader/python-rootfs.cpio",
                "build-elfloader/python.cpio",
            ],
        );
        let dir = tempfile::tempdir().unwrap();
        let mut sb = smp_kernel_base()
            .initrd(&py_rootfs)
            .scratch_mb(256)
            .vcpus(2)
            .guest_core_dump(true)
            .echo_output(false)
            .boot()
            .unwrap();

        sb.run(
            "import threading; b = threading.Barrier(2); out = []; \
             ts = [threading.Thread(target=lambda i=i: (b.wait(), out.append(i * i))) for i in (3, 4)]; \
             [t.start() for t in ts]; [t.join() for t in ts]; print('pre-dump=' + str(sum(out)))",
        )
        .await
        .unwrap();
        assert!(sb.drain_output().contains("pre-dump=25"));

        sb.generate_crashdump_to_dir(dir.path()).unwrap();
        let core = parse_core_in_dir(dir.path());
        assert_eq!(core.prstatus.len(), 2);
        assert_eq!(core.fp_notes, 2);
        assert_eq!(core.auxv_entry, Some(0x4000));

        let tids: Vec<u32> = core.prstatus.iter().map(|n| n.pid).collect();
        assert_eq!(tids, vec![1, 2]);
        let mut seen_sps = HashSet::new();
        for note in &core.prstatus {
            assert_ne!(note.sp, 0);
            assert_ne!(note.pc, 0);
            assert!(
                seen_sps.insert(note.sp),
                "duplicate SP {:#x} across SMP vCPUs",
                note.sp
            );
            assert!(
                core.contains_vaddr(note.sp - 64, 64),
                "tid {} stack {:#x} missing from PT_LOAD",
                note.pid,
                note.sp
            );
        }

        // Sandbox stays healthy after explicit multi-vCPU crashdump generation.
        sb.run("print('post-dump=ok')").await.unwrap();
        assert!(sb.drain_output().contains("post-dump=ok"));
    }
}

#[cfg(all(
    feature = "smp",
    feature = "gdb",
    debug_assertions,
    any(
        all(target_os = "linux", target_arch = "x86_64"),
        all(target_os = "windows", target_arch = "x86_64"),
        all(target_os = "macos", target_arch = "aarch64")
    )
))]
mod gdb_tests {
    use std::collections::HashSet;
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream, ToSocketAddrs};
    use std::sync::{Arc, Barrier};
    use std::time::{Duration, Instant};

    use hyperlight_unikraft::{Error, Mount, SandboxBuilder};

    use super::support::{env_path, smp_kernel_base};

    #[cfg(target_arch = "x86_64")]
    const SW_BP_KIND: usize = 1;
    #[cfg(target_arch = "aarch64")]
    const SW_BP_KIND: usize = 4;

    struct RspClient {
        stream: TcpStream,
    }

    impl RspClient {
        fn connect(port: u16, timeout: Duration) -> Self {
            let addrs: Vec<_> = ("localhost", port).to_socket_addrs().unwrap().collect();
            let deadline = Instant::now() + timeout;
            let stream = loop {
                let mut connected = None;
                let mut last_err = None;
                for addr in &addrs {
                    match TcpStream::connect_timeout(addr, Duration::from_millis(50)) {
                        Ok(s) => {
                            connected = Some(s);
                            break;
                        }
                        Err(e) => last_err = Some(e),
                    }
                }
                if let Some(s) = connected {
                    break s;
                }
                assert!(
                    Instant::now() < deadline,
                    "failed to connect to GDB RSP on localhost:{port}: {last_err:?}"
                );
                std::thread::sleep(Duration::from_millis(10));
            };
            stream
                .set_read_timeout(Some(Duration::from_secs(15)))
                .unwrap();
            stream
                .set_write_timeout(Some(Duration::from_secs(15)))
                .unwrap();
            stream.set_nodelay(true).unwrap();
            Self { stream }
        }

        fn write_packet(&mut self, payload: &str) {
            let sum: u8 = payload.bytes().fold(0u8, |acc, b| acc.wrapping_add(b));
            let frame = format!("${payload}#{sum:02x}");
            self.stream.write_all(frame.as_bytes()).unwrap();
            self.stream.flush().unwrap();
        }

        fn send_cmd(&mut self, payload: &str) -> String {
            self.write_packet(payload);
            self.recv_packet()
        }

        fn recv_packet(&mut self) -> String {
            let mut byte = [0u8; 1];
            loop {
                self.stream.read_exact(&mut byte).unwrap();
                match byte[0] {
                    b'+' => continue,
                    b'$' => break,
                    other => panic!("unexpected GDB RSP framing byte: {other:#x}"),
                }
            }
            let mut raw = Vec::new();
            loop {
                self.stream.read_exact(&mut byte).unwrap();
                if byte[0] == b'#' {
                    break;
                }
                raw.push(byte[0]);
            }
            let mut csum = [0u8; 2];
            self.stream.read_exact(&mut csum).unwrap();
            self.stream.write_all(b"+").unwrap();
            self.stream.flush().unwrap();

            let mut expanded = Vec::with_capacity(raw.len());
            let mut i = 0;
            while i < raw.len() {
                if raw[i] == b'*' && i + 1 < raw.len() && !expanded.is_empty() {
                    let prev = *expanded.last().unwrap();
                    let count = usize::from(raw[i + 1] - 29);
                    expanded.extend(std::iter::repeat_n(prev, count));
                    i += 2;
                } else {
                    expanded.push(raw[i]);
                    i += 1;
                }
            }
            String::from_utf8(expanded).unwrap()
        }

        fn query_threads(&mut self) -> Vec<u32> {
            let mut tids = Vec::new();
            let mut reply = self.send_cmd("qfThreadInfo");
            while let Some(rest) = reply.strip_prefix('m') {
                for tok in rest.split(',') {
                    tids.push(u32::from_str_radix(tok, 16).unwrap());
                }
                reply = self.send_cmd("qsThreadInfo");
            }
            assert_eq!(reply, "l");
            tids
        }

        /// Select thread `tid` via `Hg<tid>` and decode `(sp, pc)` from `g`.
        fn read_sp_pc(&mut self, tid: u32) -> (u64, u64) {
            assert_eq!(self.send_cmd(&format!("Hg{tid:x}")), "OK");
            let hex = self.send_cmd("g");
            let parse_le64 = |reg_idx: usize| -> u64 {
                let sub = &hex[reg_idx * 16..(reg_idx + 1) * 16];
                let mut bytes = [0u8; 8];
                for (i, slot) in bytes.iter_mut().enumerate() {
                    *slot = u8::from_str_radix(&sub[i * 2..i * 2 + 2], 16).unwrap();
                }
                u64::from_le_bytes(bytes)
            };
            #[cfg(target_arch = "x86_64")]
            {
                assert!(
                    hex.len() >= 17 * 16,
                    "short x86-64 `g` packet: {}",
                    hex.len()
                );
                (parse_le64(7), parse_le64(16))
            }
            #[cfg(target_arch = "aarch64")]
            {
                assert!(
                    hex.len() >= 33 * 16,
                    "short AArch64 `g` packet: {}",
                    hex.len()
                );
                (parse_le64(31), parse_le64(32))
            }
        }

        fn read_mem(&mut self, tid: u32, addr: u64, len: usize) -> Vec<u8> {
            assert_eq!(self.send_cmd(&format!("Hg{tid:x}")), "OK");
            let hex = self.send_cmd(&format!("m{addr:x},{len:x}"));
            assert!(
                !hex.starts_with('E'),
                "GDB memory read failed on tid {tid} at {addr:#x}: {hex}"
            );
            assert_eq!(hex.len(), len * 2);
            (0..len)
                .map(|i| u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).unwrap())
                .collect()
        }
    }

    fn alloc_debug_port() -> u16 {
        // Probe both IPv4 and IPv6 loopback so `localhost:port` avoids Windows
        // WinNAT / Hyper-V IPv4 excluded-port ranges when dual-stack resolves `[::1]` first.
        for _ in 0..16 {
            let v4 = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = v4.local_addr().unwrap().port();
            if TcpListener::bind(("[::1]", port)).is_ok() {
                return port;
            }
        }
        TcpListener::bind("localhost:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port()
    }

    /// Entry of `hyperlight_dispatch_inner` in the pinned SMP `elfloader`
    /// (entered on `sb.run(...)` after `boot()` has started APs and restored
    /// BSP's C stack; override via `HLUK_SMP_DISPATCH_PC` when testing a
    /// custom `--smp-elf`).
    fn smp_dispatch_inner_pc() -> u64 {
        if let Ok(raw) = std::env::var("HLUK_SMP_DISPATCH_PC") {
            let trimmed = raw.trim();
            return trimmed
                .strip_prefix("0x")
                .or_else(|| trimmed.strip_prefix("0X"))
                .map_or_else(
                    || trimmed.parse::<u64>().unwrap(),
                    |hex| u64::from_str_radix(hex, 16).unwrap(),
                );
        }
        #[cfg(target_arch = "aarch64")]
        {
            0xe600
        }
        #[cfg(target_arch = "x86_64")]
        {
            0x122f0
        }
    }

    #[tokio::test]
    async fn smp_gdb_rsp_inspects_two_vcpus_and_detaches_cleanly() {
        let c_rootfs = env_path(
            "HLUK_SMP_C_ROOTFS",
            &["build-elfloader/c-rootfs.cpio", "build-elfloader/c.cpio"],
        );
        let c_bins = env_path("HLUK_SMP_C_BINS", &["build-elfloader/bins/c"]);

        // Snapshot restore refuses `guest_debug_port` with `Error::SnapshotSettings`.
        let mut snap_src = SandboxBuilder::from_initrd(&c_rootfs)
            .scratch_mb(64)
            .echo_output(false)
            .boot()
            .unwrap();
        let snap = snap_src.snapshot().unwrap();
        drop(snap_src);
        assert!(matches!(
            SandboxBuilder::from_snapshot(snap)
                .guest_debug_port(alloc_debug_port())
                .boot(),
            Err(Error::SnapshotSettings)
        ));

        let dispatch_pc = smp_dispatch_inner_pc();
        assert_ne!(dispatch_pc, 0);

        let port = alloc_debug_port();
        let boot_done = Arc::new(Barrier::new(2));
        let boot_done_client = Arc::clone(&boot_done);

        let client_handle = std::thread::spawn(move || {
            let mut rsp = RspClient::connect(port, Duration::from_secs(15));
            let _ = rsp.send_cmd("qSupported:multiprocess-;swbreak+;hwbreak+");
            let stop0 = rsp.send_cmd("?");
            assert!(
                stop0.starts_with("T05") || stop0.starts_with("S05"),
                "unexpected initial stop: {stop0}"
            );

            // At initial entry before StartVcpu, only Tid(1) (BSP) is initialized.
            assert_eq!(rsp.query_threads(), vec![1]);
            let (sp_entry, pc_entry) = rsp.read_sp_pc(1);
            assert_eq!(pc_entry, 0x4000);
            assert_ne!(sp_entry, 0);

            // Plant a software breakpoint at `hyperlight_dispatch_function` (entered on
            // `sb.run(...)` after boot completes and AP 1 has started), then continue boot.
            assert_eq!(
                rsp.send_cmd(&format!("Z0,{dispatch_pc:x},{SW_BP_KIND}")),
                "OK"
            );
            rsp.write_packet("vCont;c");

            boot_done_client.wait();

            let sw_stop = rsp.recv_packet();
            assert!(
                sw_stop.contains("T05") && sw_stop.contains("thread:01;"),
                "expected SW BP stop on tid 1 at {dispatch_pc:#x}, got {sw_stop}"
            );

            // Both vCPUs (`tid = 1, 2`) are initialized and inspectable.
            assert_eq!(rsp.query_threads(), vec![1, 2]);
            let mut sps = HashSet::new();
            for tid in [1u32, 2] {
                let (sp, pc) = rsp.read_sp_pc(tid);
                assert_ne!(sp, 0);
                assert_ne!(pc, 0);
                assert!(sps.insert(sp), "duplicate SP {sp:#x} on tid {tid}");
                assert_eq!(rsp.read_mem(tid, sp - 32, 32).len(), 32);
                if tid == 1 {
                    assert_eq!(pc, dispatch_pc);
                }
            }

            assert_eq!(
                rsp.send_cmd(&format!("z0,{dispatch_pc:x},{SW_BP_KIND}")),
                "OK"
            );
            assert_eq!(rsp.send_cmd("D"), "OK");
        });

        let mut sb = smp_kernel_base()
            .initrd(&c_rootfs)
            .scratch_mb(64)
            .vcpus(2)
            .mount(Mount::ro(&c_bins, "/mnt/bin"))
            .env("MY_VAR", "gdb_ok")
            .env("DEBUG", "1")
            .env("GREETING", "detached")
            .guest_debug_port(port)
            .echo_output(false)
            .boot()
            .unwrap();

        boot_done.wait();
        sb.run("/mnt/bin/hello").await.unwrap();
        client_handle.join().unwrap();
        assert!(sb.drain_output().contains("Hello"));

        sb.run("/mnt/bin/env_vars").await.unwrap();
        let out = sb.drain_output();
        assert!(
            out.contains("MY_VAR=gdb_ok") && out.contains("GREETING=detached"),
            "{out:?}"
        );
    }

    #[tokio::test]
    async fn smp_gdb_rsp_reads_2mib_pie_text_at_nonzero_page_offset() {
        #[cfg(feature = "crashdump")]
        use super::support::parse_core_in_dir;

        const ENTRY_OFF: usize = 0x123400;
        const PROBE_OFF: usize = 0x015234;
        const BOUNDARY_OFF: usize = 0x1fffe0;

        #[cfg(target_arch = "x86_64")]
        const ELF_MACHINE: u16 = 62;
        #[cfg(target_arch = "aarch64")]
        const ELF_MACHINE: u16 = 183;

        // Position-independent `_start` at `vabase + ENTRY_OFF` (`0x123400`):
        // writes 8-byte `entry_va` to stdout (`fd = 1`), blocks in `read(0, .., 1)`
        // so the 2.25 MiB `ET_DYN` PIE `.text` VMA remains mapped in Stage-1
        // with a 2 MiB block leaf over `[vabase, vabase + 0x200000)`, then
        // calls `exit_group(0)`.
        #[cfg(target_arch = "x86_64")]
        const STUB_CODE: &[u8] = &[
            0x48, 0x8d, 0x35, 0xf9, 0xff, 0xff, 0xff, // leaq -7(%rip), %rsi
            0x56, // pushq %rsi
            0x48, 0x89, 0xe6, // movq %rsp, %rsi
            0xbf, 0x01, 0x00, 0x00, 0x00, // movl $1, %edi
            0xba, 0x08, 0x00, 0x00, 0x00, // movl $8, %edx
            0xb8, 0x01, 0x00, 0x00, 0x00, // movl $1, %eax (write)
            0x0f, 0x05, // syscall
            0x31, 0xff, // xorl %edi, %edi
            0x48, 0x89, 0xe6, // movq %rsp, %rsi
            0xba, 0x01, 0x00, 0x00, 0x00, // movl $1, %edx
            0x31, 0xc0, // xorl %eax, %eax (read)
            0x0f, 0x05, // syscall
            0x31, 0xff, // xorl %edi, %edi
            0xb8, 0xe7, 0x00, 0x00, 0x00, // movl $231, %eax (exit_group)
            0x0f, 0x05, // syscall
        ];
        #[cfg(target_arch = "aarch64")]
        const STUB_CODE: &[u8] = &[
            0x01, 0x00, 0x00, 0x10, // adr x1, #0
            0xe1, 0x0f, 0x1f, 0xf8, // str x1, [sp, #-16]!
            0x20, 0x00, 0x80, 0xd2, // mov x0, #1
            0xe1, 0x03, 0x00, 0x91, // mov x1, sp
            0x02, 0x01, 0x80, 0xd2, // mov x2, #8
            0x08, 0x08, 0x80, 0xd2, // mov x8, #64 (write)
            0x01, 0x00, 0x00, 0xd4, // svc #0
            0x00, 0x00, 0x80, 0xd2, // mov x0, #0
            0xe1, 0x03, 0x00, 0x91, // mov x1, sp
            0x22, 0x00, 0x80, 0xd2, // mov x2, #1
            0xe8, 0x07, 0x80, 0xd2, // mov x8, #63 (read)
            0x01, 0x00, 0x00, 0xd4, // svc #0
            0x00, 0x00, 0x80, 0xd2, // mov x0, #0
            0xc8, 0x0b, 0x80, 0xd2, // mov x8, #94 (exit_group)
            0x01, 0x00, 0x00, 0xd4, // svc #0
        ];

        let expected_pattern = |off: usize, len: usize| -> Vec<u8> {
            (off..off + len)
                .map(|k| {
                    let tile_i = k & 4095;
                    ((tile_i.wrapping_mul(131) ^ (tile_i >> 8).wrapping_mul(17) ^ 0xa5) & 0xff)
                        as u8
                })
                .collect()
        };
        let expected_probe = expected_pattern(PROBE_OFF, 48);
        let expected_boundary = expected_pattern(BOUNDARY_OFF, 64);
        let stub_hex: String = STUB_CODE.iter().map(|b| format!("{b:02x}")).collect();

        let py_rootfs = env_path(
            "HLUK_SMP_SYSCALL_ROOTFS",
            &[
                "build-elfloader/python-rootfs.cpio",
                "build-elfloader/python.cpio",
            ],
        );
        let port = alloc_debug_port();
        let sync_dir = tempfile::tempdir().unwrap();
        let done_file = sync_dir.path().join("done");

        let boot_done = Arc::new(Barrier::new(2));
        let boot_done_client = Arc::clone(&boot_done);
        let (vabase_tx, vabase_rx) = std::sync::mpsc::channel::<u64>();

        let client_handle = std::thread::spawn(move || {
            let mut rsp = RspClient::connect(port, Duration::from_secs(15));
            let _ = rsp.send_cmd("qSupported:multiprocess-;swbreak+;hwbreak+");
            let stop0 = rsp.send_cmd("?");
            assert!(stop0.starts_with("T05") || stop0.starts_with("S05"));

            // Let `boot()` and Call 1 establish the 2.25 MiB `ET_DYN` PIE mapping,
            // then interrupt Call 2 via `\x03` while the guest waits on `/mnt/sync/done`.
            rsp.write_packet("vCont;c");
            boot_done_client.wait();

            let vabase = vabase_rx.recv().unwrap();
            rsp.stream.write_all(&[0x03]).unwrap();
            rsp.stream.flush().unwrap();
            let ctrlc_stop = rsp.recv_packet();
            assert!(
                ctrlc_stop.starts_with("T02") || ctrlc_stop.starts_with("T05"),
                "unexpected Ctrl-C stop reply: {ctrlc_stop}"
            );

            // Translate and read inside the 2 MiB Stage-1 block leaf (`[vabase, vabase + 2 MiB)`):
            // 1. Base of the 2 MiB block (`+0x0`).
            assert_eq!(&rsp.read_mem(1, vabase, 4), b"\x7fELF");
            // 2. Non-zero 4 KiB page index (`0x15`) and non-zero byte offset (`0x234`).
            assert_eq!(
                rsp.read_mem(1, vabase + PROBE_OFF as u64, expected_probe.len()),
                expected_probe
            );
            // 3. Entry stub at non-zero page index (`0x123`) and offset (`0x400`) on both vCPUs.
            for tid in [1u32, 2] {
                assert_eq!(
                    rsp.read_mem(tid, vabase + ENTRY_OFF as u64, STUB_CODE.len()),
                    STUB_CODE
                );
            }
            // 4. Cross-leaf read straddling `2 MiB - 32` into the 4 KiB tail leaf.
            assert_eq!(
                rsp.read_mem(1, vabase + BOUNDARY_OFF as u64, expected_boundary.len()),
                expected_boundary
            );

            std::fs::write(&done_file, b"ok").unwrap();
            assert_eq!(rsp.send_cmd("D"), "OK");
        });

        let mut sb = smp_kernel_base()
            .initrd(&py_rootfs)
            .scratch_mb(256)
            .vcpus(2)
            .mount(Mount::ro(sync_dir.path(), "/mnt/sync"))
            .guest_core_dump(true)
            .guest_debug_port(port)
            .echo_output(false)
            .boot()
            .unwrap();
        boot_done.wait();

        let setup_script = format!(
            r#"
import os, struct, subprocess
SIZE = 0x240000
ENTRY = {ENTRY_OFF}
tile = bytes(((k * 131 ^ ((k >> 8) * 17) ^ 0xa5) & 0xff) for k in range(4096))
buf = bytearray(tile * (SIZE // 4096))
ehdr = struct.pack(
    "<16sHHIQQQIHHHHHH",
    b"\x7fELF\x02\x01\x01" + b"\x00" * 9,
    3, {ELF_MACHINE}, 1, ENTRY, 64, 0, 0, 64, 56, 1, 0, 0, 0,
)
phdr = struct.pack("<IIQQQQQQ", 1, 5, 0, 0, 0, SIZE, SIZE, 0x200000)
buf[0:64] = ehdr
buf[64:120] = phdr
stub = bytes.fromhex("{stub_hex}")
buf[ENTRY:ENTRY + len(stub)] = stub
with open("/tmp/pie2m", "wb") as f:
    f.write(buf)
os.chmod("/tmp/pie2m", 0o755)
PIE_PROC = subprocess.Popen(["/tmp/pie2m"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
raw = PIE_PROC.stdout.read(8)
assert len(raw) == 8, f"short stdout from pie2m: {{raw!r}}"
entry_va = struct.unpack("<Q", raw)[0]
vabase = entry_va - ENTRY
print(f"PIE_VABASE=0x{{vabase:x}}")
"#
        );
        if let Err(e) = sb.run(setup_script).await {
            panic!("setup_script failed ({e:?}): {}", sb.drain_output());
        }
        let out1 = sb.drain_output();
        let vabase = out1
            .lines()
            .find_map(|l| l.strip_prefix("PIE_VABASE=0x"))
            .and_then(|h| u64::from_str_radix(h.trim(), 16).ok())
            .unwrap_or_else(|| panic!("missing PIE_VABASE in guest output: {out1:?}"));
        assert_ne!(vabase, 0);
        assert_eq!(
            vabase & 0x1f_ffff,
            0,
            "expected 2 MiB-aligned PIE vabase from MAP_ALIGNED(21), got {vabase:#x}"
        );

        #[cfg(feature = "crashdump")]
        {
            let dump_dir = tempfile::tempdir().unwrap();
            sb.generate_crashdump_to_dir(dump_dir.path()).unwrap();
            let core = parse_core_in_dir(dump_dir.path());
            assert!(
                core.contains_vaddr(vabase + ENTRY_OFF as u64, STUB_CODE.len() as u64),
                "ET_CORE missing 2 MiB PIE .text at {:#x}",
                vabase + ENTRY_OFF as u64
            );
        }

        vabase_tx.send(vabase).unwrap();

        sb.run(
            r#"
import os, time
deadline = time.monotonic() + 10.0
while not os.path.exists("/mnt/sync/done"):
    assert time.monotonic() < deadline, "timed out waiting for GDB client sentinel"
PIE_PROC.stdin.write(b"x")
PIE_PROC.stdin.close()
rc = PIE_PROC.wait(timeout=5)
os.unlink("/tmp/pie2m")
assert rc == 0, f"pie2m exited with {rc}"
print("PIE_DONE=ok")
"#,
        )
        .await
        .unwrap();
        client_handle.join().unwrap();
        assert!(sb.drain_output().contains("PIE_DONE=ok"));
    }
}
