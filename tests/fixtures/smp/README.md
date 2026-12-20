# SMP Guest Fixtures

Guest test fixtures paired with `tests/smp.rs` and `tests/smp_combined.rs`.
None is built or embedded by default Cargo builds.

## Native Unikraft C Fixtures

- `hostnet.c` (`e38b672f589a392b293aa23593ec13f586e597da54190b7988507af37845b151`):
  loopback socket options, immediate `POLLOUT`, timed `poll`, cross-vCPU UDP
  wake, and outbound policy checks (`HLUK_SMP_HOSTNET_KERNEL`).  Compile with
  `-DHOSTNET_HOLD_STDIN` for `HLUK_SMP_HOSTNET_PENDING_KERNEL`, which parks an
  auxiliary thread in `ReadStdin` across the socket waits.
- `initrdread.c` (`57291aa417e1e8f0e1fe4ad4718c3efe65a43be88ec2d332cbede9771b6b8666`):
  bounds-checked `newc` CPIO reader (`HLUK_SMP_INITRD_KERNEL`) verifying the
  two read-only SMP initrd windows (`0xFEF00000` up to `17,547,264` bytes;
  `0x100000000` up to `268,435,456` bytes), zero page-tail padding, known entry
  bytes (`hello` or `etc/hosts`), and `TRAILER!!!`.
- `combined.c` (`a313c8f786edd572e707473d94de0ba481f06a06aec2a95d5002728287aedbf6`):
  Litmus #4 guest (`HLUK_SMP_COMBINED_KERNEL`, host half in
  `tests/smp_combined.rs`).  A BSP driver parks on an asynchronous
  `combined.hold` `HostCall` while three candidate workers on distinct APs
  overlap synchronous `hostfs` I/O, UDP datagram echoes, and a timed `poll`.
- `kernel/unikraft/plat/hyperlight/tests/lifecycle/sockwait.c`:
  `!CONFIG_LIBDEVFS` UDP readiness and step-by-step datagram delivery fixture
  (`HLUK_SMP_SOCKWAIT_KERNEL`, driven by
  `sockwait_ap_udp_poll_and_recv_across_steps` in `tests/smp.rs`).  Verifies
  immediate `POLLOUT` on an idle UDP socket while an AP receiver parks in
  `poll(rx, POLLIN, -1)` across the first `step` and receives bytes `1..=16`
  one datagram per `step`.

Build native C fixtures against the SMP Unikraft tree (`CONFIG_PLAT_HYPERLIGHT=y`,
`CONFIG_HYPERLIGHT_SMP=y`, `CONFIG_HYPERLIGHT_SMP_SCHED=y`,
`CONFIG_UKPLAT_CPU_MAXCOUNT=8`, `CONFIG_LIBMUSL=y`).  Filesystem and socket
fixtures require all eight VFS/devfs/hostfs Kconfig symbols enabled together:
`CONFIG_LIBVFSCORE`, `CONFIG_LIBVFSCORE_AUTOMOUNT_CI`,
`CONFIG_LIBVFSCORE_AUTOMOUNT_CI_RAMFS`, `CONFIG_LIBVFSCORE_AUTOMOUNT_UP`,
`CONFIG_LIBDEVFS`, `CONFIG_LIBDEVFS_AUTOMOUNT`, `CONFIG_LIBHOSTFS`, and
`CONFIG_LIBUKRANDOM`.

## `hl_litmusdriver.rs` (`dfdc52a1e5e570cbae7ca0ca99f6a67a956fe134c7269244f8863a4b9bd4104a`)

`#![no_std]` static-PIE Linux x86-64 `/dev/hlcall` guest driver compiled
offline by `tests/smp.rs` via `rustc` and packed into an in-memory `newc` CPIO
initrd at `usr/local/bin/hl_litmusdriver`.  It spawns `CLONE_THREAD` workers
across `0..vcpus - 1` and re-executes itself via `CLONE_VFORK` + `execve`
(`--exec-probe`, `--fence-probe`, `--stage-a`, `--stage-b`, `--stage-c`) to
drive:

- **Litmus #1:** concurrent `mmap`, `madvise(MADV_DONTNEED)`, and `munmap`
  frame-reuse stress across 1-to-1 `PausedMachine` live moves.
- **Litmus #2:** cross-vCPU `FUTEX_WAIT`, `FUTEX_WAKE`, `FUTEX_REQUEUE`, and
  `FUTEX_CMP_REQUEUE` ping-pong, including live moves with waiters requeued.
- **Litmus #3:** `timerfd_create`/`timerfd_settime`/`read`, cross-vCPU thread
  cancellation with `CLONE_CHILD_CLEARTID` join, and concurrent `vfork` +
  `execve`.
- **Litmus #5:** lock-free multi-stage `stage_a | stage_b | stage_c` pipelines
  over `pipe2` + `vfork` + `execve` alongside background `mmap(NULL)`/`munmap`
  churn.
- **Cross-owner VMA fence:** verifies `-EPERM` on cross-process `munmap`,
  anonymous and file-backed `MAP_FIXED`, `mprotect`, `madvise`, and `mremap`
  shrink, plus `-ENOMEM` on `mremap` grow, under Unikraft's shared-VAS
  `MMAP_OWNER()` isolation.
- **Litmus #6:** random-offset `InterruptHandle::kill()` during guest compute,
  TLB shootdown IPIs, and concurrent AP `hostfs`/`HostWrite` + BSP `HostCall`
  storms, followed by recovery onto a fresh `PausedMachine`.

## `hl_roshare_bbm.rs`

Dual-architecture (`x86_64` and `aarch64`) `#![no_std]` static-PIE stress
binary compiled offline by `tests/smp.rs` (`large_page_and_ramfs_stress`) via
`rustc`.  Drives `2 MiB`-aligned `mmap_roshare` block mappings over a `6 MiB`
regular `ramfs` file across `8` `CLONE_THREAD` sibling workers (`MMAP_OWNER_MULTI`)
and `4` concurrent child processes, exercising sub-`2 MiB` break-before-make
page splits (`mprotect(PROT_WRITE)`, `madvise(MADV_DONTNEED)`, interior
`munmap`), `roshare_privatize`, and cross-CPU TLB shootdowns.
