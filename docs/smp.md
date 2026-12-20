# Multi-vCPU Execution and Stopped-Machine Live Move (`smp`)

`SandboxBuilder::vcpus(n)`, `hluk run --cpus N`, and the manifest's `run.cpus`
field configure multi-vCPU execution on Linux x86-64 (KVM by default, plus MSHV
under `--features mshv`), Windows x86-64 WHP, and macOS Apple Silicon
`Hypervisor.framework` (`2..=8` vCPUs; default `1`).  Requests that cannot be
satisfied fail with `Error::Vcpus` before boot; `hluk` never falls back silently
to one vCPU.

## Cargo Features and Guest Selection

- `smp`: enables multi-vCPU boot (`SandboxBuilder::vcpus`,
  `SandboxBuilder::smp_cpl0_syscalls`, `SandboxBuilder::sealed_smp_initrd` /
  `SealedSmpInitrd`, `SandboxBuilder::smp_timeout`), the two fixed read-only
  initrd windows, concurrent `fs_*` and `net_*` host-function registration,
  platform exit telemetry (`AppSandbox::smp_exit_stats`), and 1-to-1
  stopped-machine live move (`PausedMachine` across KVM, MSHV, and HVF).
  Requires no external build-time inputs.
- `mshv`: enables the Microsoft Hypervisor (`/dev/mshv`) backend on Linux in
  addition to KVM; when combined with `smp`, `SealedSmpInitrd`, fresh-boot SMP,
  `PausedMachine` (`pause_smp` / `resume_paused_smp` / `move_smp` /
  `restore_paused_smp`), and `AppSandbox::smp_exit_stats` dispatch at runtime
  between `/dev/mshv` and `/dev/kvm`.
- `smp-embedded-guest` (implies `smp`): embeds one verified SMP `elfloader` at
  build time, checked in `build.rs` against its pinned SHA-256 and byte length
  (reading `HLUK_SMP_ARM64_ELF` / `HLUK_SMP_CPL0_ELF` first and falling back to
  `kernel/.build/elfloader_hyperlight-smp-<arch>` built by
  `just build-smp-kernel`):
  - **Linux and Windows x86-64 (`HLUK_SMP_CPL0_ELF` or `kernel/.build/elfloader_hyperlight-smp-x86_64`):**
    `SMP_CPL0_ELF_SHA256`
    (`76e041cbc03e133ef041182e4d1c57036bb976d737b1025b2395c60a4a873ddf`),
    `SMP_CPL0_ELF_SIZE` (`1,126,360` bytes).
  - **macOS Apple Silicon (`HLUK_SMP_ARM64_ELF`, `HLUK_SMP_CPL0_ELF`, or `kernel/.build/elfloader_hyperlight-smp-arm64`):**
    `SMP_ARM64_ELF_SHA256`
    (`093302d567cf1d2ed9521e7a29e6935516cb9b50a85f773a0134938934c7421d`),
    `SMP_ARM64_ELF_SIZE` (`1,286,368` bytes).

```sh
# Build and verify the pinned SMP kernel(s) into kernel/.build/ (Docker or Podman):
git submodule update --init --recursive
just build-smp-kernel
just verify-smp-kernel

# Linux x86-64 (KVM):
cargo build --release --features smp-embedded-guest

# Linux x86-64 (MSHV + KVM):
cargo build --release --features mshv,smp-embedded-guest

# Windows x86-64 (WHP, PowerShell; copy elfloader_hyperlight-smp-x86_64 from Unix):
$env:HLUK_SMP_CPL0_ELF = "C:\path\to\elfloader_hyperlight-smp-x86_64"
cargo build --release --features smp-embedded-guest

# macOS Apple Silicon (HVF):
cargo build --release --features smp-embedded-guest
```

Two guest boot modes exist at `2..=8` vCPUs:

1. **Self-contained native SMP kernel** (`SandboxBuilder::from_kernel(path)` or
   `hluk run --kernel <elf> --cpus N`): boots an application-in-kernel Unikraft
   ELF carrying the SMP note (`FEATURE_SMP` bit 0).
2. **Linux ELF guest** (`SandboxBuilder::from_embedded_smp_elf()` /
   `SandboxBuilder::from_embedded_smp_cpl0()`,
   `SandboxBuilder::from_kernel(path).smp_cpl0_syscalls(true)`, or
   `hluk run --smp-elf --cpus N` / `--smp-cpl0`): boots the SMP `elfloader` so
   unmodified Linux PIE binaries and language runtimes (CPython 3.12, Bash, C)
   run across all configured vCPUs (same-privilege CPL0 `SYSCALL` on x86-64;
   native `SVC #0` via `VBAR_EL1` on arm64).  `--smp-elf` / `--smp-cpl0`
   requires `--cpus` of at least 2 and conflicts with `--kernel` and `--warm`.

## Memory, Initrd Windows, and Single-VAS Isolation

- **Scratch sizing:** Each vCPU owns a dedicated guest-to-host virtqueue pool in
  scratch memory (`vcpus * G2H_POOL_PAGES * PAGE_SIZE`); scratch sizes too small
  for those pools fail validation before boot.
- **Read-only initrd windows and `SealedSmpInitrd`:** On SMP boot (and Linux
  x86-64 `restore_paused_kvm_smp`), `.initrd(path)` stream-seals a regular,
  non-empty CPIO archive (up to `268,435,456` bytes, `0x1000_0000`, `256 MiB`)
  into an immutable host backing (`SealedKvmSmpInitrd` `2 MiB`-aligned
  read-only anonymous THP mapping with `PROT_NONE` guard pages, pre-faulted
  into Stage-2 EPT via `KVM_PRE_FAULT_MEMORY`, on Linux KVM;
  `SealedMshvSmpInitrd` host-pinnable `ReadonlySharedMemory` mapped
  read-only/NX in Stage-2 SLAT on Linux MSHV; `SealedWhpSmpInitrd` read-only
  section on Windows WHP; `SealedHvfSmpInitrd` read-only `mmap` padded to
  16 KiB Stage-2 alignment on macOS HVF) without buffering the whole archive on
  the host heap, and maps it read-only into one of two fixed guest physical
  windows:
  - `1..=17,547,264` bytes (`0x10BC000`) -> `0xFEF0_0000`
  - `17,547,265..=268,435,456` bytes (`0x1000_0000`) -> `0x1_0000_0000`
  Embedders booting multiple sandboxes from one archive can seal it once
  (`SealedSmpInitrd::from_file` or `SealedSmpInitrd::new`) and pass
  `SandboxBuilder::sealed_smp_initrd(sealed.clone())` (supplying
  `.entry(...)`/`driver_entry` and `.scratch_mb(...)`/`default_scratch_mb` for
  runtime rootfses).  Empty, non-regular, oversize, concurrently mutated,
  `vcpus == 1`, snapshot, or `.initrd(...)` + `.sealed_smp_initrd(...)` inputs
  fail with `Error::Vcpus` and are never truncated.
- **Single-VAS PIE reservation, `2 MiB` `ramfs` sharing, and cross-owner VMA
  fence:** Unikraft's multi-process mode (`CONFIG_LIBPOSIX_PROCESS_MULTIPROCESS=y`)
  shares one `uk_vas` (`CR3` / `TTBR0_EL1`) across processes while tagging each
  process's user VMAs with a distinct `mmap_owner`.  During `ET_DYN` PIE
  `execve`, `app-elfloader`'s `elf_vfs_parse_and_load` reads ELF and program
  headers via bounded `pread`, reserves `[vabase, vabase + valen)` as
  `PROT_NONE` under `mmap_exec_owner` via `MAP_ALIGNED` (`2 MiB` alignment for
  spans `>= 2 MiB`, falling back to over-map and trim), and maps `PT_LOAD` and
  `.bss` segments in place with `MAP_FIXED` (maintaining `IC IVAU` / `DSB ISH` /
  `ISB` I/D-cache coherence on arm64).  Read-only private `ramfs` mappings share
  cached `2 MiB` and `4 KiB` physical frames (`mmap_roshare_ops`) and use
  break-before-make invalidation and TLB flushes when sub-`2 MiB`
  `mprotect(PROT_WRITE)`, `madvise(MADV_DONTNEED)`, or `munmap` operations split
  a large leaf; SMP anonymous VMAs (`MADV_HUGEPAGE`, `MAP_SHARED`, and private
  anonymous mappings `>= 4 MiB`) opportunistically fault `2 MiB` frames outside
  `pt->sync.lock` and fall back cleanly to `4 KiB` pages when fragmented; on
  x86-64, sole-owner and exiting VMA unmaps enter a bounded TLB quarantine
  (`<= 64` VMAs / `32 MiB`) and sole-owner `mprotect` flushes locally while
  `ramfs` indexes directory entries via an open-chained FNV-1a hash table and
  single-walk `ukcpio` extraction.  Under `vmem_lock(vas)`, `uk_vma_check_owner`
  refuses (`-EPERM`,
  or `-ENOMEM` on `mremap` grow) any user `munmap`, anonymous or file-backed
  `MAP_FIXED`, `mprotect`, `mremap` shrink, or `madvise` overlapping another
  process's VMA.

## Concurrent Host I/O, Epoch Scheduling, and Exit Telemetry

- **BSP parking, concurrent host reactor, and IPI coalescing:** On Linux x86-64
  (KVM and MSHV) and Windows x86-64 WHP, BSP 0 runs inline on the caller
  thread; on macOS Apple Silicon HVF, the caller thread synchronously drives
  BSP 0 on its dedicated persistent owner thread (`hl-hvf-bsp-0`) with
  `QOS_CLASS_USER_INTERACTIVE` and unified `CNTVOFF_EL2` across vCPUs so
  `AppSandbox` remains `Send` while keeping `hv_vcpu_create`, `hv_vcpu_run`,
  and `hv_vcpu_destroy` pinned to each vCPU's owning OS thread within the host
  process's Stage-2 `MAX_CPUS` reservation.  When BSP 0 is idle while APs are
  active, BSP 0 parks via `ParkVcpu` on per-vCPU host condition variables
  instead of spinning in the guest.  Each multi-vCPU `AppSandbox` owns a
  persistent `"hl-smp-reactor"` thread running a single-threaded Tokio runtime
  that polls `AsyncCalls`, timers, and `net_wait_async` concurrently during VM
  entries, signals vector `0xf4` (`SmpWakeHandle::signal_pv_irq`) so CPU 0
  wakes and drains batched completions via `"AsyncHostCallPoll"` without halting
  APs, and quiesces via RAII `Drop` before every entry exit, `PausedMachine`
  capture, or `Snapshot` restore.
  APs `1..vcpus` run on a persistent worker pool, and untimed-parked APs with
  empty run queues and no pending wake remain dormant across host `Step` epochs
  without thread switches or VM entries; Unikraft places new and woken unpinned
  threads on idle vCPUs, polls `8 us` pre-park, and steals runnable off-stack
  unpinned work across idle peers while pinning BSP-only transport paths
  (`UK_THREADF_PINNED`).
  Cross-vCPU wakes and reschedules coalesce under per-target masks (`SendIpi` +
  `KVM_SIGNAL_MSI` on KVM, `MSHV_REQUEST_INTERRUPT` on MSHV, or
  `WHvRequestInterrupt` on WHP; host-routed software SGI mailbox +
  `hv_vcpus_exit` / `VI` injection on HVF, eliding `WAKE_VECTOR` vIRQs when
  waking parked APs, with hardware `TLBI ... ISH` shootdowns on arm64).
- **`AppSandbox::smp_exit_stats` (`kvm_smp_exit_stats` / `mshv_smp_exit_stats` /
  `whp_smp_exit_stats` / `hvf_smp_exit_stats`):** Under `smp`,
  `AppSandbox::smp_exit_stats(&self) -> Result<KvmSmpExitStats>` returns
  cumulative host-call, per-action VM exit, IPI/SGI, coalesced-wake, and
  dormant-AP epoch counters (`Sub` yields interval deltas).
- **`hostnet` and `HostSockRing`:** `SocketTable` uses an `RwLock` over the
  descriptor map and a per-socket `Mutex<Socket>`, so operations on distinct
  sockets proceed concurrently across vCPUs.  `Socket::handle` wraps an
  `Arc<OwnedFd>` so `net_poll` clones an `Arc` and probes descriptors outside
  socket locks with zero `dup`/`close` syscalls while dropping stale readiness
  updates via per-socket `poll_seq`.  Connected non-DNS TCP stream sockets
  lazily bind a `68 KiB` (`17`-page: `4 KiB` header + `32 KiB` RX + `32 KiB` TX)
  shared-memory ring in guest user scratch (`net_stream_ring_bind`,
  `net_stream_ring_unbind`, `net_stream_kick` via `UserScratchHandle`), pumped
  immediately on `net_stream_kick` and concurrently by `"hl-smp-reactor"` (and
  between entries on 1-vCPU) with a `100 us` `OFF_HOST_TX_ACTIVE` hot-poll
  window, bounded shared-memory peeks, `SeqCst` Dekker cool-down and wakeups
  (`0xf4`), `15 us` guest `epoll_wait` ring spin, full-window `host_rx_parked`
  backpressure, and synchronous detach before frame reclamation.
  Deferred policy verdicts (`NetworkPolicy::Filter` and DNS lookups) run off the
  submission path while `TurnTicket` preserves per-socket FIFO I/O order;
  resetting the table advances `epoch` so previously authorized handles fail
  with `EBADF`.
- **Guest `libhostsock`:** Under SMP, `libhostsock` serializes `(hs->revents,
  pollq.events)` updates and BSP `net_poll` / `HostSockRing` readiness
  publication with a per-socket IRQ-safe spinlock (`ev_lock`, `uk_smp_lock_t`),
  paired with per-direction `rx_lock` / `tx_lock` mutexes for shared descriptors
  and a monotonic generation counter (`ev_gen`), preventing concurrent scans and
  AP socket operations from leaving readiness or ring cursors torn.
- **`hostfs`:** Under `smp`, synchronous `fs_*` host functions register with
  `HostFunction::concurrent` and serve BSP and AP calls concurrently over
  per-vCPU `G2H` queues while `HostFs` tracks open guest handles and in-flight
  sync/async operations (including `spawn_blocking` workers).
- **Standard input:** `AppSandbox::stdin_canceller()` returns a
  `StdinCanceller` that ends in-progress Unix `ReadStdin` waits as EOF in 50 ms
  poll slices (and permanently on `AppSandbox` drop), so cancelling a guest call
  with `InterruptHandle::kill()` cannot leave a vCPU wedged in host stdin.

## 1-to-1 Stopped-Machine Live Move (`PausedMachine`) vs. 1-to-N Snapshots

`PausedMachine` (format version 3, `PAUSED_MACHINE_FORMAT_VERSION = 3`) moves
one stopped SMP machine to one fresh VM on the matching hypervisor backend
(`PausedBackendKind::KvmX86_64`, `PausedBackendKind::MshvX86_64`, or
`PausedBackendKind::HvfAarch64`) at identical guest physical addresses without
advancing `snapshot_generation` or running guest `hl_resume()`.  Windows WHP
supports fresh-boot SMP execution (`2..=8` vCPUs) and returns
`HyperlightError::NotSupported` on `pause_smp`, `resume_paused_smp`,
`move_smp`, and `restore_paused_smp` without poisoning the sandbox.  The
KVM-specific wrappers (`pause_kvm_smp`, `resume_paused_kvm_smp`, `move_kvm_smp`,
and `restore_paused_kvm_smp`) remain available and return
`HyperlightError::NotSupported` on non-KVM backends.

On supported backends, `PausedMachine` is a linear, single-use token (`!Clone`):

- `AppSandbox::pause_smp(&mut self) -> Result<PausedMachine>` stops and revokes
  the source VM (releasing HVF's per-process `MAX_CPUS` reservation immediately
  even while the revoked `AppSandbox` remains in scope), returning one
  `PausedMachine` (`application/vnd.hyperlight.paused-machine.config.v1+json`,
  format version 3) carrying 4 KiB-sparse guest memory (`SparsePageBlob`,
  skipping unpopulated host scratch pages and memoizing blob SHA-256 digests),
  backend-tagged architectural and interrupt-controller state (`KvmX86_64`
  split-irqchip + `MSR_KVM_STEAL_TIME`, `MshvX86_64` VP/LAPIC/Xsave/time-ref, or
  `HvfAarch64` EL1/VFP/CNTV/SGI), frozen host continuations, pending wake masks,
  and `GuestConfig` call state.
- `SandboxBuilder::restore_paused_smp(self, paused)` consumes `paused` into a
  new `AppSandbox`.
- `AppSandbox::resume_paused_smp(&mut self, paused)` and
  `AppSandbox::move_smp(&mut self)` replace the underlying VM in place while
  preserving the caller's `InterruptHandle`; `resume_paused_smp` also recovers a
  sandbox cancelled by `InterruptHandle::kill()` by clearing orphaned
  dead-timeline host state before checking destination quiescence.

Requirements and boundaries:

- **Host backends:** Linux x86-64 KVM split-irqchip (`enable_apicv=N`,
  calibrated guest TSC), Linux x86-64 `/dev/mshv` (`--features mshv`), and macOS
  Apple Silicon HVF.  Cross-backend `PausedMachine` tokens fail preflight with
  `HyperlightError::InvalidPausedMachine` before mutating destination state;
  Windows WHP and APICv-enabled KVM hosts return
  `HyperlightError::NotSupported`.
- **Approved guest profile:** SMP guests require an approved
  `StoppedMoveGuestProfile` (`SMP_CPL0_STOPPED_MOVE_PROFILE` on x86-64 and
  `SMP_ARM64_STOPPED_MOVE_PROFILE` on arm64 by default, overridable via
  `SandboxBuilder::stopped_move_profile` or
  `AppSandbox::approve_stopped_move_profile`) whose warm-entry path preserves
  TLB and register invariants across stopped-machine cuts.
- **External-resource quiescence:** Capture and restore require
  `AppSandbox::is_external_resources_quiesced()` to hold: zero open `HostFs`
  file/directory handles or in-flight `fs_*` operations, zero open
  `SocketTable` descriptors, in-flight socket operations, or active readiness
  waiters, and zero pending async host calls.  Refusal happens before mutating
  the source VM.  After a guest closes its last socket, drive bounded
  `AppSandbox::step` turns until `is_external_resources_quiesced()` turns `true`
  so `libhostsock`'s background `net_poll`/`net_close`/`net_wait` batch retires.
- **1-to-N clone snapshots refused:** `snapshot`, `snapshot_with_scratch_mb`,
  `snapshot_to`, `restore`, `restore_from`, `from_snapshot` with `.vcpus(n > 1)`,
  `hluk snapshot save --cpus N`, and `hluk run --warm --cpus N` all fail with
  `Error::Vcpus` across all SMP platforms.  Cloning one image into multiple
  instances requires CSPRNG reseeding via `hl_resume()`, which 1-to-1
  `PausedMachine` intentionally omits.

## ELF Crash Dumps (`crashdump`) and Multi-Thread GDB Stub (`gdb`)

- **`crashdump` feature (`x86_64` and `aarch64`, 1-vCPU and `2..=8` vCPUs):**
  `SandboxBuilder::guest_core_dump(enabled)` toggles automatic ELF64 `ET_CORE`
  core dump generation (`hl_core_*.elf`) on unexpected guest faults, and
  `AppSandbox::generate_crashdump()` / `AppSandbox::generate_crashdump_to_dir(dir)`
  capture an explicit core dump containing one `NT_PRSTATUS` note and one
  extended floating-point note (`NT_X86_XSTATE` on x86-64; `NT_PRFPREG` on
  arm64) per initialized vCPU (`tid = 1..=N`), `NT_AUXV` (`AT_ENTRY`), and
  page-aligned `PT_LOAD` segments walked from the guest Stage-1 page tables.  On
  the CLI, `hluk run --core-dump` and `hluk run --crashdump-dir <DIR>` enable
  automatic core dumps (`HYPERLIGHT_CORE_DUMP_DIR` also sets the output
  directory).
- **`gdb` feature (debug builds on `x86_64` and `aarch64`, 1-vCPU and `2..=8`
  vCPUs):** `SandboxBuilder::guest_debug_port(port)` and `hluk run --gdb <PORT>`
  bind Hyperlight's multi-thread all-stop GDB Remote Serial Protocol stub to
  `localhost:PORT` on fresh-boot sandboxes (snapshot restore refuses
  `guest_debug_port` with `Error::SnapshotSettings`).  Threads map to
  initialized vCPUs (`tid = 1..=N`); software breakpoints (`INT3` on x86-64,
  `BRK #0` with I-cache invalidation on arm64) privatize ELF segments per
  sandbox so shared image templates stay unmodified, and `D` detaches cleanly
  while restoring any planted software breakpoints.

## Verification and Test Suites

```sh
# Host unit, Loom interleaving, finite-state BFS, and proptest suites (offline):
RUSTFLAGS='--cfg hluk_loom' cargo test --locked --lib
cargo test --locked --features smp --lib
cargo test --locked --test smp_combined

# Live multi-vCPU ELF crashdump and GDB RSP suite (debug build):
HLUK_SMP_CPL0_ELF=/path/to/elfloader \
  cargo test --locked --features smp-embedded-guest,crashdump,gdb \
    --test debug -- --test-threads=1

# Live macOS Apple Silicon HVF SMP suites:
HLUK_SMP_ARM64_ELF=/path/to/elfloader_hyperlight-arm64 \
HLUK_SMP_SYSCALL_ROOTFS=build-elfloader/python.cpio \
  cargo test --release --locked --features smp-embedded-guest \
    --test smp multi_vcpu_runtimes -- --test-threads=1

# Live Linux x86-64 /dev/kvm SMP suites (enable_apicv=N):
HLUK_SMP_CPL0_ELF=/path/to/elfloader_hyperlight-x86_64 \
HLUK_SMP_SYSCALL_ROOTFS=/path/to/python-rootfs.cpio \
  cargo test --release --locked --features smp-embedded-guest \
    --test smp stopped_machine_litmus -- --test-threads=1

# Parallel CPython 3.12 SMP conformance sweep (Linux KVM/MSHV, Windows WHP, or macOS HVF):
HLUK_SMP_CPL0_ELF=/path/to/elfloader \
HLUK_CONF_ROOTFS=build-elfloader/python-conformance.cpio \
  cargo test --release --locked --features smp-embedded-guest \
    --test smp_conformance smp_python_conformance_all_modules -- --nocapture
```
