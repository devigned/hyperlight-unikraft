# Multi-vCPU Execution and Stopped-Machine Live Move (`smp`)

`SandboxBuilder::vcpus(n)`, `hluk run --cpus N`, and the manifest's `run.cpus`
field configure multi-vCPU execution on Linux x86-64 KVM (`2..=8` vCPUs; default
`1`).  Requests that cannot be satisfied fail with `Error::Vcpus` before boot;
`hluk` never falls back silently to one vCPU.

## Cargo Features and Guest Selection

- `smp`: enables multi-vCPU boot (`SandboxBuilder::vcpus`,
  `SandboxBuilder::smp_cpl0_syscalls`, `SandboxBuilder::sealed_smp_initrd`,
  `SandboxBuilder::smp_timeout`), the two fixed read-only initrd windows,
  concurrent `fs_*` and `net_*` host-function registration, and 1-to-1
  stopped-machine live move (`PausedMachine`).  Requires no external build-time
  inputs.
- `smp-embedded-guest` (implies `smp`): embeds one verified CPL0 SMP guest ELF
  at build time from the local path in `HLUK_SMP_CPL0_ELF`, checked in
  `build.rs` against `SMP_CPL0_ELF_SHA256`
  (`537c2598e68b513e1d8aef7735fce3d831171deb69efdc3fc99f29f7dab30b85`) and
  `SMP_CPL0_ELF_SIZE` (`1,003,224` bytes).

```sh
HLUK_SMP_CPL0_ELF=/path/to/elfloader_hyperlight-x86_64 \
  cargo build --release --features smp-embedded-guest
```

Two guest boot modes exist at `2..=8` vCPUs:

1. **Self-contained native SMP kernel** (`SandboxBuilder::from_kernel(path)` or
   `hluk run --kernel <elf> --cpus N`): boots an application-in-kernel Unikraft
   ELF carrying the SMP note (`FEATURE_SMP` bit 0).
2. **CPL0 Linux ELF guest** (`SandboxBuilder::from_embedded_smp_cpl0()`,
   `SandboxBuilder::from_kernel(path).smp_cpl0_syscalls(true)`, or
   `hluk run --smp-cpl0 --cpus N`): boots an SMP `elfloader` exporting
   `_hyperlight_cpl0_syscall_v1` so unmodified Linux x86-64 PIE binaries and
   language runtimes (such as CPython 3.12) execute `SYSCALL` at CPL0 across all
   configured vCPUs.  `--smp-cpl0` requires `--cpus` of at least 2 and conflicts
   with `--kernel` and `--warm`.

## Memory, Initrd Windows, and Single-VAS Isolation

- **Scratch sizing:** Each vCPU owns a dedicated guest-to-host virtqueue pool in
  scratch memory (`vcpus * G2H_POOL_PAGES * PAGE_SIZE`); scratch sizes too small
  for those pools fail validation before boot.
- **Read-only initrd windows and `SealedKvmSmpInitrd`:** On SMP boot or
  `restore_paused_kvm_smp`, `.initrd(path)` stream-seals a regular, non-empty
  CPIO archive (up to `268,435,456` bytes, `0x1000_0000`, `256 MiB`) into an
  immutable `memfd` (`SealedKvmSmpInitrd::from_file`) without buffering the
  whole archive on the host heap, and maps it read-only into one of two fixed
  guest physical windows:
  - `1..=17,547,264` bytes (`0x10BC000`) -> `0xFEF0_0000`
  - `17,547,265..=268,435,456` bytes (`0x1000_0000`) -> `0x1_0000_0000`
  Embedders booting or restoring multiple sandboxes from one archive can seal it
  once (`SealedKvmSmpInitrd::from_file` or `SealedKvmSmpInitrd::new`) and pass
  `SandboxBuilder::sealed_smp_initrd(sealed.clone())` (supplying
  `.entry(...)`/`driver_entry` and `.scratch_mb(...)`/`default_scratch_mb` for
  runtime rootfses).  Empty, non-regular, oversize, concurrently mutated,
  `vcpus == 1`, snapshot, or `.initrd(...)` + `.sealed_smp_initrd(...)` inputs
  fail with `Error::Vcpus` and are never truncated.
- **Single-VAS PIE reservation and cross-owner VMA fence:** Unikraft's
  multi-process mode (`CONFIG_LIBPOSIX_PROCESS_MULTIPROCESS=y`) shares one
  `uk_vas` (`CR3`) across processes while tagging each process's user VMAs with
  a distinct `mmap_owner`.  During `ET_DYN` PIE `execve`, `app-elfloader`'s
  `do_elf_load_vfs` reserves `[vabase, vabase + valen)` as `PROT_NONE` under the
  new process's `mmap_exec_owner`, trims alignment padding, and maps `PT_LOAD`
  and `.bss` segments in place with `MAP_FIXED`, keeping the range continuously
  occupied against concurrent `mmap(NULL)` and sibling `execve` calls.  Under
  `vmem_lock(vas)`, `uk_vma_check_owner` refuses (`-EPERM`, or `-ENOMEM` on
  `mremap` grow) any user `munmap`, anonymous or file-backed `MAP_FIXED`,
  `mprotect`, `mremap` shrink, or `madvise` overlapping another process's VMA.

## Concurrent Host I/O, Epoch Scheduling, and Exit Telemetry

- **Inline BSP, dormant APs, and IPI coalescing:** On Linux x86-64 KVM, BSP 0
  runs inline on the caller thread while APs `1..vcpus` run on a persistent
  worker pool.  Untimed-parked APs with empty run queues and no pending wake
  remain dormant across host `Step` epochs with zero OS thread switches or
  `KVM_RUN` ioctls; Unikraft places new unpinned threads on the least-loaded
  vCPU and steals runnable off-stack unpinned work across idle peers while
  pinning BSP-only transport paths (`UK_THREADF_PINNED`); multi-target TLB
  shootdowns issue a single multicast `SendIpi` exit via
  `VcpuIpiControl.send_mask`, and duplicate parked-AP wakes coalesce under a
  per-target token bucket.
- **`AppSandbox::kvm_smp_exit_stats`:** Under `smp` on Linux x86-64,
  `AppSandbox::kvm_smp_exit_stats(&self) -> Result<KvmSmpExitStats>` returns
  cumulative host-call, per-port `KVM_RUN` exit (`VirtqNotify`, `Halt`,
  `StartVcpu`, `SendIpi`, `ParkVcpu`, signal `EINTR`, scalar-`OUT` retirement),
  `KVM_SIGNAL_MSI`, coalesced-IPI, and dormant-AP epoch counters (`Sub` yields
  interval deltas alongside `KVM_GET_STATS_FD` hardware exit counts).
- **`hostnet`:** `SocketTable` uses an `RwLock` over the descriptor map and a
  per-socket `Mutex<Socket>`, so operations on distinct sockets proceed
  concurrently across vCPUs.  `net_poll` probes duplicate descriptors outside
  socket locks and drop stale readiness updates via per-socket `poll_seq`.
  Deferred policy verdicts (`NetworkPolicy::Filter` and DNS lookups) run off the
  submission path while `TurnTicket` preserves per-socket FIFO I/O order;
  resetting the table advances `epoch` so previously authorized handles fail
  with `EBADF`.
- **Guest `libhostsock`:** Under SMP, `libhostsock` serializes `(hs->revents,
  pollq.events)` updates and BSP `net_poll` snapshot publication with a
  per-socket sleeping mutex (`ev_lock`, `struct uk_mutex`, so `pollq_propagate`
  can lock `proplock`) and monotonic generation counter (`ev_gen`), preventing
  BSP `net_poll` scans and AP socket operations from leaving readiness state
  torn.
- **`hostfs`:** Under `smp`, synchronous `fs_*` host functions register with
  `HostFunction::concurrent` and serve BSP and AP calls concurrently over
  per-vCPU `G2H` queues while `HostFs` tracks open guest handles and in-flight
  sync/async operations (including `spawn_blocking` workers).
- **Standard input:** `AppSandbox::stdin_canceller()` returns a
  `StdinCanceller` that ends in-progress Unix `ReadStdin` waits as EOF in 50 ms
  poll slices (and permanently on `AppSandbox` drop), so cancelling a guest call
  with `InterruptHandle::kill()` cannot leave a vCPU wedged in host stdin.

## 1-to-1 Stopped-Machine Live Move (`PausedMachine`) vs. 1-to-N Snapshots

`PausedMachine` moves one stopped Linux x86-64 KVM split-irqchip SMP machine to
one fresh KVM VM at identical guest physical addresses without advancing
`snapshot_generation` or running guest `hl_resume()`.  It is a linear,
single-use token (`!Clone`):

- `AppSandbox::pause_kvm_smp(&mut self) -> Result<PausedMachine>` stops and
  revokes the source VM, returning one `PausedMachine`
  (`application/vnd.hyperlight.paused-machine.config.v1+json`) carrying
  4 KiB-sparse guest memory (`SparsePageBlob`), architectural and split-irqchip
  state, frozen host continuations, pending wake masks, and `GuestConfig` call
  state.
- `SandboxBuilder::restore_paused_kvm_smp(self, paused)` consumes `paused` into
  a new `AppSandbox`.
- `AppSandbox::resume_paused_kvm_smp(&mut self, paused)` and
  `AppSandbox::move_kvm_smp(&mut self)` replace the underlying KVM VM in place
  while preserving the caller's `InterruptHandle`; `resume_paused_kvm_smp` also
  recovers a sandbox cancelled by `InterruptHandle::kill()` by clearing
  orphaned dead-timeline host state before checking destination quiescence.

Requirements and boundaries:

- **Host backend:** Linux x86-64 KVM split-irqchip with `enable_apicv=N` and a
  calibrated guest TSC (`CPUID.15H`, `0x40000010`, or `GetTscHz`).  Other
  platforms and APICv-enabled hosts return `HyperlightError::NotSupported`.
- **Approved guest profile:** CPL0 syscall guests require an approved
  `StoppedMoveGuestProfile` (`SMP_CPL0_STOPPED_MOVE_PROFILE` by default,
  overridable via `SandboxBuilder::stopped_move_profile` or
  `AppSandbox::approve_stopped_move_profile`) whose assembly warm-entry path
  flushes TLBs before dereferencing C or page-table state.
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
  `Error::Vcpus`.  Cloning one image into multiple instances requires CSPRNG
  reseeding via `hl_resume()`, which 1-to-1 `PausedMachine` intentionally omits.

## Verification and Test Suites

```sh
# Host unit, Loom interleaving, finite-state BFS, and proptest suites (offline):
RUSTFLAGS='--cfg hluk_loom' cargo test --locked --lib
cargo test --locked --features smp --lib
cargo test --locked --test smp_combined

# Live Linux x86-64 /dev/kvm SMP suites (enable_apicv=N):
HLUK_SMP_CPL0_ELF=/path/to/elfloader_hyperlight-x86_64 \
HLUK_SMP_SYSCALL_ROOTFS=/path/to/python-rootfs.cpio \
  cargo test --release --locked --features smp-embedded-guest \
    --test smp stopped_machine_litmus -- --test-threads=1

# Full parallel CPython 3.12 SMP conformance sweep (default 4 jobs x 2 vCPUs):
HLUK_SMP_CPL0_ELF=/path/to/elfloader_hyperlight-x86_64 \
HLUK_CONF_ROOTFS=/path/to/python-conformance.cpio \
  cargo test --release --locked --features smp-embedded-guest \
    --test smp_conformance smp_python_conformance_all_modules -- --nocapture
```
