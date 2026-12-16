// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! Combined SMP workload (plan litmus #4): an asynchronous HostCall from the
//! BSP driver, AP hostfs I/O, loopback datagrams and a timed AP wait, all in
//! flight while the host's async function is pending outside VM entry.
//!
//! One ordinary test drives the paired fixture `tests/fixtures/smp/combined.c`
//! (`HLUK_SMP_COMBINED_KERNEL`): a BSP driver serves one named call,
//! `combined`, and makes a single `combined.hold` HostCall. Its host handler is
//! an `async_host_function` whose future stays pending until the host has itself
//! witnessed, in order, after the function was actually invoked and before it
//! returns:
//!   * FS: all 196,731 bytes of the AP's `xfer.bin` write (the earlier read of
//!     `gate.bin` is counted separately),
//!   * START and DEADLINE: guest datagrams `S` then `D`, at least 280 ms apart
//!     on the host's clock (AP timer progress; NOT evidence of ParkVcpu),
//!   * ECHO: 64 datagrams `E`, sequence byte, 1,022 payload bytes
//!     `(seq*13+i*31+7)&255` (1,024 in all), in sequence with verified payload.
//!
//! The peer sends the guest workers `G` only after the invocation, so no
//! witness can precede it; early, repeated or late witnesses are violations.
//! No synchronous handler is held across an epoch join: the filesystem backend
//! and the peer never block. The workers meet at a spin barrier and the guest
//! reports three distinct AP CPUs; the BSP driver thread is the HostCall. This
//! is not a synchronous-HostCall or parked-vCPU claim.
//!
//! Network policy is `AllowAll`, the only one that permits loopback. A live run
//! needs a per-test loopback-only context; the kernel-driven test fails rather
//! than skips when its kernel is not provided.

#![allow(dead_code, unused_imports)] // the kernel-driven test is Linux x86-64 only

use std::io;
use std::net::UdpSocket;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use hyperlight_unikraft::{DirEntry, FileStat, FsBackend, FsFuture, Mount};

const FS: u32 = 1;
const START: u32 = 2;
const ECHO: u32 = 4;
const DEADLINE: u32 = 8;
const ALL: u32 = FS | START | ECHO | DEADLINE;
const XFER: u64 = 196_731;
const ROUNDS: u32 = 64;
const WAIT_MS: u64 = 300;

/// What the host itself saw. A witness counts once, and only between the
/// async function's invocation (`enter`) and its release.
#[derive(Default)]
struct Seen {
    mask: AtomicU32,
    early: AtomicU32,
    dup: AtomicU32,
    late: AtomicU32,
    entered: Mutex<Option<Instant>>,
    released: Mutex<Option<Instant>>,
    times: Mutex<[Option<Instant>; 4]>,
    udp_echo_bytes: AtomicU32,
    echo_ok: AtomicU32,
    echo_bad: AtomicU32,
    fs_written: AtomicU64,
    gate_reads: AtomicU32,
}

/// The payload of echo datagram `seq`.
fn echo_datagram(seq: u8) -> [u8; 1024] {
    let mut d = [0u8; 1024];
    d[0] = b'E';
    d[1] = seq;
    for (i, b) in d[2..].iter_mut().enumerate() {
        *b = (seq as usize * 13 + i * 31 + 7) as u8;
    }
    d
}

impl Seen {
    /// The async host function was invoked. A second invocation is a violation.
    fn enter(&self) {
        let mut at = self.entered.lock().unwrap();
        if at.is_some() {
            self.dup.fetch_or(1 << 31, Ordering::SeqCst);
        }
        at.get_or_insert_with(Instant::now);
    }
    fn release(&self) {
        *self.released.lock().unwrap() = Some(Instant::now());
    }
    fn violated(&self) -> bool {
        (self.early.load(Ordering::SeqCst)
            | self.dup.load(Ordering::SeqCst)
            | self.late.load(Ordering::SeqCst))
            != 0
    }
    fn active(&self, bit: u32) -> bool {
        if self.entered.lock().unwrap().is_none() {
            self.early.fetch_or(bit, Ordering::SeqCst);
            return false;
        }
        if self.released.lock().unwrap().is_some() {
            self.late.fetch_or(bit, Ordering::SeqCst);
            return false;
        }
        true
    }
    fn note(&self, bit: u32) {
        if !self.active(bit) {
            return;
        }
        if self.mask.fetch_or(bit, Ordering::SeqCst) & bit != 0 {
            self.dup.fetch_or(bit, Ordering::SeqCst);
            return;
        }
        self.times.lock().unwrap()[bit.trailing_zeros() as usize] = Some(Instant::now());
    }
    fn at(&self, bit: u32) -> Option<Instant> {
        self.times.lock().unwrap()[bit.trailing_zeros() as usize]
    }
}

/// The pending future of `combined.hold`: completes only when every witness
/// was seen after the invocation, or fails when `wait` runs out or any
/// witness was early, repeated or late.
async fn hold(seen: Arc<Seen>, args: String, wait: Duration) -> Result<String, String> {
    let start = Instant::now();
    loop {
        if seen.violated() {
            return Err("witness early, repeated or out of order".into());
        }
        if seen.mask.load(Ordering::SeqCst) == ALL {
            seen.release();
            return Ok(format!("ok:{args}"));
        }
        if start.elapsed() > wait {
            return Err("no concurrent witness".into());
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// A loopback-only peer on its own thread, independent of the sandbox's
/// executor. Stops when `done` is set or after 30 s.
struct Peer {
    port: u16,
    done: Arc<std::sync::atomic::AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Peer {
    fn start(seen: Arc<Seen>) -> Peer {
        Self::start_for(seen, 1)
    }

    fn start_for(seen: Arc<Seen>, min_ready: usize) -> Peer {
        let sock = UdpSocket::bind(("127.0.0.1", 0)).unwrap();
        sock.set_read_timeout(Some(Duration::from_millis(20)))
            .unwrap();
        let port = sock.local_addr().unwrap().port();
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = done.clone();
        let thread = std::thread::spawn(move || {
            let start = Instant::now();
            let mut buf = [0u8; 2048];
            let mut waiting: Vec<std::net::SocketAddr> = Vec::new();
            let mut released = false;
            while !flag.load(Ordering::SeqCst) && start.elapsed() < Duration::from_secs(30) {
                // Release the guest's workers once the function ran and all
                // expected AP workers have announced readiness ("R"), so no
                // early worker enters `meet()`'s spin barrier while a sibling
                // is still awaiting a host `net_wait` epoch turn.
                if seen.entered.lock().unwrap().is_some()
                    && (released || waiting.len() >= min_ready)
                {
                    if !released && min_ready > 1 {
                        // Let the guest's post-`sendto("R")` `net_poll` turn settle
                        // into `net_wait_async` before releasing all AP workers at
                        // once so `SocketRequest::Poll` never straddles `send_to("G")`.
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    released = true;
                    for a in waiting.drain(..) {
                        let _ = sock.send_to(b"G", a);
                    }
                }
                let Ok((n, from)) = sock.recv_from(&mut buf) else {
                    continue;
                };
                match buf[..n].first() {
                    Some(b'R') if n == 1 => waiting.push(from),
                    Some(b'S') if n == 1 => seen.note(START),
                    Some(b'D') if n == 1 => seen.note(DEADLINE),
                    Some(b'E') if n == 1024 => {
                        if !seen.active(ECHO) {
                            continue;
                        }
                        let want = seen.echo_ok.load(Ordering::SeqCst);
                        if want < ROUNDS && buf[..n] == echo_datagram(want as u8) {
                            seen.udp_echo_bytes.fetch_add(n as u32, Ordering::SeqCst);
                            if seen.echo_ok.fetch_add(1, Ordering::SeqCst) + 1 == ROUNDS {
                                seen.note(ECHO);
                            }
                            let _ = sock.send_to(&buf[..n], from);
                        } else {
                            seen.echo_bad.fetch_add(1, Ordering::SeqCst);
                        }
                    }
                    _ => {} // anything else is neither counted nor echoed
                }
            }
        });
        Peer {
            port,
            done,
            thread: Some(thread),
        }
    }
}

impl Drop for Peer {
    fn drop(&mut self) {
        self.done.store(true, Ordering::SeqCst);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// The hostfs backend. It never blocks: it records the AP's I/O to `gate.bin`
/// and `xfer.bin` as host witnesses.
struct Witnessed {
    root: std::path::PathBuf,
    seen: Arc<Seen>,
}

impl Witnessed {
    fn path(&self, path: &str) -> io::Result<std::path::PathBuf> {
        if path.contains("..") || path.contains('/') {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        Ok(self.root.join(path))
    }
}

impl FsBackend for Witnessed {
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
            let data = std::fs::read(&full)?;
            let from = (offset as usize).min(data.len());
            let n = (data.len() - from).min(buf.len());
            buf[..n].copy_from_slice(&data[from..from + n]);
            if path == "gate.bin" && self.seen.active(FS) {
                self.seen.gate_reads.fetch_add(1, Ordering::SeqCst);
            }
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
            f.write_all(data)?;
            if path == "xfer.bin" && self.seen.active(FS) {
                let total = self
                    .seen
                    .fs_written
                    .fetch_add(data.len() as u64, Ordering::SeqCst)
                    + data.len() as u64;
                if total == XFER {
                    self.seen.note(FS);
                }
            }
            Ok(())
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

/// The CPU of the single `combined <what> cpu=<n> ok` line; absent, repeated
/// or malformed lines fail.
fn cpu_of(out: &str, what: &str) -> u32 {
    let head = format!("combined {what} cpu=");
    let found: Vec<u32> = out
        .lines()
        .filter(|l| l.starts_with(&head))
        .map(|l| {
            l[head.len()..]
                .strip_suffix(" ok")
                .and_then(|n| n.parse().ok())
                .unwrap_or_else(|| panic!("malformed {l:?}"))
        })
        .collect();
    assert_eq!(found.len(), 1, "want one {what} line in {out:?}");
    found[0]
}

/// Everything the host observed, checked against the guest's report.
fn check(out: &str, result: &str, n: u32, seen: &Seen) {
    assert_eq!(result, "joined", "{out}");
    assert!(out.lines().any(|l| l == "combined joined ok"), "{out}");
    let (fs, dl, net, hc) = (
        cpu_of(out, "fs"),
        cpu_of(out, "deadline"),
        cpu_of(out, "net"),
        cpu_of(out, "hostcall"),
    );
    for c in [fs, dl, net] {
        assert!((1..n).contains(&c), "not an AP: {out}");
    }
    assert!(
        fs != dl && fs != net && dl != net,
        "APs not distinct: {out}"
    );
    assert_eq!(hc, 0, "HostCall is the BSP driver's: {out}");
    for line in [
        "combined xfer fs bytes=196731 ok",
        "combined xfer udp bytes=65536 ok",
    ] {
        assert!(
            out.lines().any(|l| l == line),
            "missing {line:?} in {out:?}"
        );
    }
    check_seen(seen, out);
}

/// The host's own view: every witness once, in the hold interval.
fn check_seen(seen: &Seen, out: &str) {
    assert_eq!(seen.mask.load(Ordering::SeqCst), ALL, "{out}");
    assert!(!seen.violated(), "early/duplicate/late witness: {out}");
    assert_eq!(seen.echo_bad.load(Ordering::SeqCst), 0, "{out}");
    assert_eq!(seen.echo_ok.load(Ordering::SeqCst), ROUNDS, "{out}");
    assert_eq!(seen.udp_echo_bytes.load(Ordering::SeqCst), 65536, "{out}");
    assert_eq!(seen.fs_written.load(Ordering::SeqCst), XFER, "{out}");
    assert_eq!(seen.gate_reads.load(Ordering::SeqCst), 1, "{out}");
    let entered = seen.entered.lock().unwrap().expect("never invoked");
    let released = seen.released.lock().unwrap().expect("never released");
    for bit in [FS, START, ECHO, DEADLINE] {
        let t = seen.at(bit).expect("witness missing");
        assert!(
            entered <= t && t <= released,
            "witness {bit} outside the hold"
        );
    }
    let waited = seen
        .at(DEADLINE)
        .unwrap()
        .duration_since(seen.at(START).unwrap());
    assert!(
        waited >= Duration::from_millis(WAIT_MS - 20) && waited < Duration::from_secs(4),
        "timed wait observed as {waited:?}: {out}"
    );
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
async fn async_hostcall_hostfs_hostnet_and_deadline_overlap_over_smp() {
    use hyperlight_unikraft::{NetworkPolicy, SandboxBuilder};
    let kernel = std::env::var_os("HLUK_SMP_COMBINED_KERNEL")
        .expect("HLUK_SMP_COMBINED_KERNEL must name the paired combined fixture kernel");
    // Independent of Tokio: a wedged guest cannot outlive the process deadline.
    std::thread::spawn(|| {
        std::thread::sleep(Duration::from_secs(240));
        eprintln!("combined: process deadline");
        std::process::exit(124);
    });
    for n in [4, 8] {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("gate.bin"), "GATE").unwrap();
        let seen = Arc::new(Seen::default());
        let peer = Peer::start_for(seen.clone(), 3);
        let fs = Arc::new(Witnessed {
            root: dir.path().to_owned(),
            seen: seen.clone(),
        });
        let calls = Arc::new(AtomicU32::new(0));
        let (s2, c2) = (seen.clone(), calls.clone());
        let mut sb = SandboxBuilder::from_kernel(&kernel)
            .scratch_mb(64)
            .vcpus(n)
            .network(NetworkPolicy::AllowAll)
            .mount(Mount::backend(fs, "/mnt/ap", false))
            .async_host_function("combined.hold", move |args| {
                c2.fetch_add(1, Ordering::SeqCst);
                s2.enter();
                hold(s2.clone(), args, Duration::from_secs(5))
            })
            .boot()
            .unwrap();
        let result = tokio::time::timeout(
            Duration::from_secs(60),
            sb.call("combined", &peer.port.to_string()),
        )
        .await
        .expect("guest stalled");
        // A driver is idle after its call, not Exited(0): only the call's
        // own result is asserted.
        let out = sb.drain_output() + &sb.drain_stderr();
        eprintln!("vcpus={n}\n{out}");
        let result = result.unwrap_or_else(|e| panic!("{e}: {out}"));
        assert_eq!(calls.load(Ordering::SeqCst), 1, "{out}");
        check(&out, &result, n, &seen);
        assert_eq!(
            std::fs::read(dir.path().join("xfer.bin")).unwrap().len() as u64,
            XFER
        );
        drop(sb);
        drop(peer);
    }
}

// Inert controls: the witness itself, with threads standing in for the guest.
#[cfg(test)]
mod inert {
    use super::*;

    fn fs(seen: &Arc<Seen>) -> (tempfile::TempDir, Witnessed) {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("gate.bin"), "GATE").unwrap();
        let w = Witnessed {
            root: dir.path().to_owned(),
            seen: seen.clone(),
        };
        (dir, w)
    }

    fn block<T>(f: impl std::future::Future<Output = T>) -> T {
        tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap()
            .block_on(f)
    }

    fn write_xfer(w: &Witnessed) {
        let chunk = vec![7u8; 4096];
        let mut left = XFER as usize;
        while left > 0 {
            let k = left.min(chunk.len());
            block(w.write("xfer.bin", None, &chunk[..k])).unwrap();
            left -= k;
        }
    }

    /// Without every witness after the invocation, the future fails.
    #[test]
    fn hold_fails_without_the_full_witness_set() {
        let seen = Arc::new(Seen::default());
        seen.enter();
        seen.note(START);
        let r = block(hold(seen.clone(), "h1".into(), Duration::from_millis(150)));
        assert_eq!(r, Err("no concurrent witness".into()));
        assert!(seen.released.lock().unwrap().is_none());
    }

    /// Real filesystem and peer observations, arriving after the invocation,
    /// release the future with the exact result.
    #[test]
    fn real_peer_fs_and_late_witnesses_release_the_hold() {
        let seen = Arc::new(Seen::default());
        let (_d, w) = fs(&seen);
        let peer = Peer::start(seen.clone());
        let sock = UdpSocket::bind(("127.0.0.1", 0)).unwrap();
        sock.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let to = ("127.0.0.1", peer.port);
        let mut echo = [0u8; 2048];
        sock.send_to(b"R", to).unwrap();
        // No go-ahead before the invocation.
        sock.set_read_timeout(Some(Duration::from_millis(200)))
            .unwrap();
        assert!(sock.recv_from(&mut echo).is_err(), "go before invocation");
        sock.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        seen.enter();
        let (s2, guest) = (
            seen.clone(),
            std::thread::spawn(move || {
                let n = sock.recv_from(&mut echo).unwrap().0;
                assert_eq!(&echo[..n], b"G");
                sock.send_to(b"S", to).unwrap();
                std::thread::sleep(Duration::from_millis(WAIT_MS));
                sock.send_to(b"D", to).unwrap();
                for seq in 0..ROUNDS as u8 {
                    let d = echo_datagram(seq);
                    sock.send_to(&d, to).unwrap();
                    let n = sock.recv_from(&mut echo).unwrap().0;
                    assert_eq!(&echo[..n], &d[..]);
                }
            }),
        );
        let mut buf = [0u8; 8];
        let n = block(w.read("gate.bin", 0, &mut buf)).unwrap();
        assert_eq!(&buf[..n], b"GATE");
        write_xfer(&w);
        let r = block(hold(s2, "h1".into(), Duration::from_secs(5)));
        guest.join().unwrap();
        assert_eq!(r, Ok("ok:h1".into()));
        check_seen(&seen, "inert");
    }

    /// A witness before the invocation, a repeated one, or one after the
    /// release is a violation, not a skipped control.
    #[test]
    fn early_duplicate_and_late_witnesses_are_violations() {
        let seen = Arc::new(Seen::default());
        seen.note(START);
        seen.enter();
        let r = block(hold(seen.clone(), "h1".into(), Duration::from_millis(150)));
        assert!(r.is_err());
        assert_eq!(seen.early.load(Ordering::SeqCst), START);

        let seen = Arc::new(Seen::default());
        seen.enter();
        seen.note(ECHO);
        seen.note(ECHO);
        assert!(block(hold(seen.clone(), "h1".into(), Duration::from_millis(150))).is_err());
        assert_ne!(seen.dup.load(Ordering::SeqCst) & ECHO, 0);

        let seen = Arc::new(Seen::default());
        seen.enter();
        for b in [FS, START, ECHO, DEADLINE] {
            seen.note(b);
        }
        assert_eq!(
            block(hold(seen.clone(), "h".into(), Duration::from_secs(1))),
            Ok("ok:h".into())
        );
        seen.note(FS);
        assert_ne!(seen.late.load(Ordering::SeqCst) & FS, 0);
        assert!(seen.violated());
    }

    /// An echo only counts with the next sequence and an intact payload.
    #[test]
    fn bad_echo_sequence_payload_or_length_is_not_counted() {
        let seen = Arc::new(Seen::default());
        let peer = Peer::start(seen.clone());
        let sock = UdpSocket::bind(("127.0.0.1", 0)).unwrap();
        let to = ("127.0.0.1", peer.port);
        let mut echo = [0u8; 2048];
        seen.enter();
        sock.set_read_timeout(Some(Duration::from_millis(300)))
            .unwrap();
        for bad in [
            echo_datagram(1).to_vec(),
            echo_datagram(0)[..1000].to_vec(),
            {
                let mut d = echo_datagram(0);
                d[500] ^= 1;
                d.to_vec()
            },
        ] {
            sock.send_to(&bad, to).unwrap();
            assert!(sock.recv_from(&mut echo).is_err(), "bad datagram echoed");
        }
        for seq in 0..3u8 {
            let d = echo_datagram(seq);
            sock.send_to(&d, to).unwrap();
            let n = sock.recv_from(&mut echo).unwrap().0;
            assert_eq!(&echo[..n], &d[..]);
        }
        assert_eq!(seen.echo_ok.load(Ordering::SeqCst), 3);
        assert_eq!(seen.echo_bad.load(Ordering::SeqCst), 2);
        assert_eq!(seen.udp_echo_bytes.load(Ordering::SeqCst), 3072);
    }

    /// Traffic before the invocation is not echoed or counted.
    #[test]
    fn traffic_before_invocation_is_early() {
        let seen = Arc::new(Seen::default());
        let peer = Peer::start(seen.clone());
        let sock = UdpSocket::bind(("127.0.0.1", 0)).unwrap();
        sock.set_read_timeout(Some(Duration::from_millis(300)))
            .unwrap();
        let mut echo = [0u8; 2048];
        sock.send_to(&echo_datagram(0), ("127.0.0.1", peer.port))
            .unwrap();
        assert!(sock.recv_from(&mut echo).is_err());
        assert_ne!(seen.early.load(Ordering::SeqCst) & ECHO, 0);
        assert_eq!(seen.echo_ok.load(Ordering::SeqCst), 0);
    }

    #[test]
    #[should_panic(expected = "want one fs line")]
    fn repeated_cpu_lines_are_rejected() {
        cpu_of("combined fs cpu=1 ok\ncombined fs cpu=2 ok\n", "fs");
    }

    #[test]
    #[should_panic(expected = "malformed")]
    fn malformed_cpu_line_is_rejected() {
        cpu_of("combined fs cpu=x ok\n", "fs");
    }
}
