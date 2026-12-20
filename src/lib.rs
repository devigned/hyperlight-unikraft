// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! Hyperlight-Unikraft — host library for running Unikraft unikernels
//! on Hyperlight.
//!
//! ```no_run
//! use hyperlight_unikraft::SandboxBuilder;
//!
//! #[tokio::main(flavor = "current_thread")]
//! async fn main() -> hyperlight_unikraft::Result<()> {
//!     let mut sandbox = SandboxBuilder::from_initrd("rootfs/python.cpio")
//!         .scratch_mb(256)
//!         .boot()?;
//!     sandbox.run("print('hello')").await?;
//!     let output = sandbox.drain_output();
//!     assert!(output.contains("hello"));
//!     Ok(())
//! }
//! ```
//!
//! Driving methods are async and require Tokio's time and I/O drivers.
//! There is no separate blocking driver. Boot, submission, snapshots and
//! restore remain synchronous and may enqueue work for the next async step.

use std::fmt::Write as _;
use std::fs::File;
use std::io::{Read as _, Seek};
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub use hyperlight_host;

use hyperlight_host::{
    HyperlightError, Sandbox, SandboxBuilder as VmBuilder,
    func::Registerable,
    sandbox::snapshot::{OciTag, SnapshotOptions},
};

// Re-export snapshot, stopped-machine move, and SMP exit counter / initrd types so dependents don't need hyperlight-host directly.
#[cfg(all(feature = "smp", target_os = "macos", target_arch = "aarch64"))]
pub use hyperlight_host::SealedHvfSmpInitrd;
#[cfg(all(feature = "smp", target_os = "linux", target_arch = "x86_64"))]
pub use hyperlight_host::SealedKvmSmpInitrd;
#[cfg(all(
    feature = "smp",
    feature = "mshv",
    target_os = "linux",
    target_arch = "x86_64"
))]
pub use hyperlight_host::SealedMshvSmpInitrd;
#[cfg(all(feature = "smp", target_os = "windows", target_arch = "x86_64"))]
pub use hyperlight_host::SealedWhpSmpInitrd;
/// Host-sealed SMP initrd handle for this target's SMP backend
/// (`SealedKvmSmpInitrd` on default Linux x86-64 builds; runtime MSHV/KVM
/// wrapper under `--features mshv`; `SealedWhpSmpInitrd` on Windows x86-64;
/// `SealedHvfSmpInitrd` on macOS Apple Silicon).
#[cfg(all(
    feature = "smp",
    not(feature = "mshv"),
    target_os = "linux",
    target_arch = "x86_64"
))]
pub type SealedSmpInitrd = SealedKvmSmpInitrd;
/// Host-sealed SMP initrd handle for this target's SMP backend
/// (`SealedWhpSmpInitrd` on Windows x86-64).
#[cfg(all(feature = "smp", target_os = "windows", target_arch = "x86_64"))]
pub type SealedSmpInitrd = SealedWhpSmpInitrd;
/// Host-sealed SMP initrd handle for this target's SMP backend
/// (`SealedHvfSmpInitrd` on macOS Apple Silicon).
#[cfg(all(feature = "smp", target_os = "macos", target_arch = "aarch64"))]
pub type SealedSmpInitrd = SealedHvfSmpInitrd;
pub use hyperlight_host::{
    FrozenContinuation, HostFunctions, KvmSmpExitStats, PAUSED_MACHINE_FORMAT_VERSION,
    PausedBackendKind, StoppedMoveGuestProfile, sandbox::snapshot::Snapshot,
};

#[cfg(all(
    feature = "smp",
    feature = "mshv",
    target_os = "linux",
    target_arch = "x86_64"
))]
fn linux_mshv_active() -> bool {
    static ACTIVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ACTIVE.get_or_init(|| {
        std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open("/dev/mshv")
            .is_ok()
            || (Path::new("/dev/mshv").exists() && !Path::new("/dev/kvm").exists())
    })
}

/// Host-sealed SMP initrd handle for Linux x86-64 builds with `mshv` enabled,
/// dispatching at runtime between [`SealedMshvSmpInitrd`] (`/dev/mshv`) and
/// [`SealedKvmSmpInitrd`] (`/dev/kvm`).
#[cfg(all(
    feature = "smp",
    feature = "mshv",
    target_os = "linux",
    target_arch = "x86_64"
))]
#[derive(Clone, Debug)]
pub enum SealedSmpInitrd {
    /// Sealed archive for `/dev/mshv`.
    Mshv(SealedMshvSmpInitrd),
    /// Sealed archive for `/dev/kvm`.
    Kvm(SealedKvmSmpInitrd),
}

#[cfg(all(
    feature = "smp",
    feature = "mshv",
    target_os = "linux",
    target_arch = "x86_64"
))]
const _: () = {
    fn assert_traits<T: Clone + Send + Sync + std::fmt::Debug>() {}
    let _ = assert_traits::<SealedSmpInitrd>;
};

#[cfg(all(
    feature = "smp",
    feature = "mshv",
    target_os = "linux",
    target_arch = "x86_64"
))]
impl SealedSmpInitrd {
    /// Seal `bytes` once into an immutable page-padded backing and cache its SHA-256 digest.
    pub fn new(bytes: &[u8]) -> hyperlight_host::Result<Self> {
        if linux_mshv_active() {
            SealedMshvSmpInitrd::new(bytes).map(Self::Mshv)
        } else {
            SealedKvmSmpInitrd::new(bytes).map(Self::Kvm)
        }
    }

    /// Stream `path` into an immutable page-padded backing without buffering the archive on the heap.
    pub fn from_file(path: impl AsRef<Path>) -> hyperlight_host::Result<Self> {
        if linux_mshv_active() {
            SealedMshvSmpInitrd::from_file(path).map(Self::Mshv)
        } else {
            SealedKvmSmpInitrd::from_file(path).map(Self::Kvm)
        }
    }

    /// Unpadded archive byte length supplied by the caller.
    pub const fn orig_len(&self) -> usize {
        match self {
            Self::Mshv(s) => s.orig_len(),
            Self::Kvm(s) => s.orig_len(),
        }
    }

    /// Page-aligned mapping byte length exposed to the guest.
    pub fn padded_len(&self) -> usize {
        match self {
            Self::Mshv(s) => s.padded_len(),
            Self::Kvm(s) => s.padded_len(),
        }
    }

    /// SHA-256 digest of the zero-padded `padded_len` bytes.
    pub const fn padded_sha256(&self) -> [u8; 32] {
        match self {
            Self::Mshv(s) => s.padded_sha256(),
            Self::Kvm(s) => s.padded_sha256(),
        }
    }
}

#[cfg(all(
    feature = "smp",
    feature = "mshv",
    target_os = "linux",
    target_arch = "x86_64"
))]
impl From<SealedMshvSmpInitrd> for SealedSmpInitrd {
    fn from(initrd: SealedMshvSmpInitrd) -> Self {
        Self::Mshv(initrd)
    }
}

#[cfg(all(
    feature = "smp",
    feature = "mshv",
    target_os = "linux",
    target_arch = "x86_64"
))]
impl From<SealedKvmSmpInitrd> for SealedSmpInitrd {
    fn from(initrd: SealedKvmSmpInitrd) -> Self {
        Self::Kvm(initrd)
    }
}

fn kvm_stopped_move_supported() -> bool {
    #[cfg(all(
        feature = "smp",
        feature = "mshv",
        target_os = "linux",
        target_arch = "x86_64"
    ))]
    {
        !linux_mshv_active()
    }
    #[cfg(all(
        feature = "smp",
        not(feature = "mshv"),
        target_os = "linux",
        target_arch = "x86_64"
    ))]
    {
        true
    }
    #[cfg(not(all(feature = "smp", target_os = "linux", target_arch = "x86_64")))]
    {
        false
    }
}

fn expected_paused_backend_kind() -> Result<PausedBackendKind> {
    #[cfg(all(
        feature = "smp",
        feature = "mshv",
        target_os = "linux",
        target_arch = "x86_64"
    ))]
    {
        Ok(if linux_mshv_active() {
            PausedBackendKind::MshvX86_64
        } else {
            PausedBackendKind::KvmX86_64
        })
    }
    #[cfg(all(
        feature = "smp",
        not(feature = "mshv"),
        target_os = "linux",
        target_arch = "x86_64"
    ))]
    {
        Ok(PausedBackendKind::KvmX86_64)
    }
    #[cfg(all(feature = "smp", target_os = "macos", target_arch = "aarch64"))]
    {
        Ok(PausedBackendKind::HvfAarch64)
    }
    #[cfg(all(feature = "smp", target_os = "windows", target_arch = "x86_64"))]
    {
        Err(HyperlightError::NotSupported {
            reason: "stopped-machine live move is not supported on WHP",
        }
        .into())
    }
    #[cfg(not(all(
        feature = "smp",
        any(
            all(target_os = "linux", target_arch = "x86_64"),
            all(target_os = "macos", target_arch = "aarch64"),
            all(target_os = "windows", target_arch = "x86_64"),
        )
    )))]
    {
        Err(HyperlightError::NotSupported {
            reason: "stopped-machine live move requires a KVM, MSHV, or HVF SMP sandbox",
        }
        .into())
    }
}

fn validate_paused_backend_kind(
    paused: &PausedMachine,
    expected: PausedBackendKind,
    mismatch_reason: &'static str,
) -> Result<()> {
    match paused.backend_kind() {
        Some(actual) if actual == expected => Ok(()),
        Some(_) => Err(HyperlightError::InvalidPausedMachine {
            reason: mismatch_reason,
        }
        .into()),
        None => Err(HyperlightError::InvalidPausedMachine {
            reason: "PausedMachine payload already taken",
        }
        .into()),
    }
}

use tracing::{debug, info};

mod async_batch;
mod async_calls;
#[cfg(feature = "smp")]
macro_rules! concurrent_host_fn {
    ($f:expr) => {
        hyperlight_host::func::HostFunction::concurrent($f)
    };
}
#[cfg(not(feature = "smp"))]
macro_rules! concurrent_host_fn {
    ($f:expr) => {
        $f
    };
}
pub(crate) use concurrent_host_fn;

mod cgroup;
#[cfg(feature = "cpio")]
pub mod cpio;
mod errno;
#[cfg(feature = "fuzzing")]
#[doc(hidden)]
pub mod fuzzing;
mod hostconsole;
mod hostfs;
mod hostnet;
pub mod net_policy;
mod profile;
mod timer;

pub use cgroup::{CONTAINER_SCRATCH_HEADROOM_MB, cgroup_memory_limit_mb, scratch_mb_within};
pub use hostfs::{DirEntry, FileStat, FsBackend, FsFuture, S_IFDIR, S_IFMT, S_IFREG};
pub use net_policy::{
    AllowList, BlockList, Destination, Filter, ListenPorts, NetworkFilter, NetworkPolicy,
    ResolveError,
};
pub use profile::Profile;

// ── Errors ──────────────────────────────────────────────────────────────

/// Why a sandbox operation failed.
///
/// The guest's conditions and this crate's contract have a variant each,
/// so an embedder can match them; what the hypervisor layer reports comes
/// through as [`Hyperlight`](Self::Hyperlight).
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// This kernel lacks the async transport and restore interruption required
    /// by user host functions, including synchronous registrations.
    #[error("the kernel does not support async host calls with restore interruption")]
    AsyncHostCallsUnsupported,
    /// A host readiness wait failed.
    #[error("waiting for guest I/O: {0}")]
    Wait(#[source] std::io::Error),
    /// The driver reported the call failed, with the status it gave (see
    /// [`Yield::CallFailed`]).  The guest is alive; its output has the
    /// details.
    #[error("the call failed in the guest with status {status} (see its output)")]
    CallFailed { status: i32 },
    /// The guest process has exited with `status`: before the call
    /// returned, or before one could be submitted.  Nothing will run
    /// again.
    #[error("the guest exited with status {status}")]
    GuestExited { status: i32 },
    /// Every guest thread is blocked with no timer pending and no host
    /// socket that could wake it, while a call's return or the process's
    /// exit is still owed.
    #[error(
        "the guest is deadlocked: every thread is blocked with no timer pending and no host \
         socket that could wake it"
    )]
    Deadlocked,
    /// The guest has no driver to serve calls: its entry point is a plain
    /// program, driven with [`AppSandbox::join`].
    #[error(
        "the guest has no driver to serve calls: its entry point is a plain program (drive it \
         with join)"
    )]
    NoDriver,
    /// A call is already in flight; step until it is done first.
    #[error("a call is already in flight; step until it is done first")]
    CallInFlight,
    /// Nothing in the guest can exit: its driver is waiting for a call
    /// (use [`AppSandbox::run`] or [`AppSandbox::submit`], not `join`).
    #[error(
        "nothing in the guest can exit: its driver is waiting for a call (use run or submit \
         instead of join)"
    )]
    NothingToJoin,
    /// A call too large for the transport: a script, inline code, a guest
    /// command or a call's input of `bytes` bytes, past [`CALL_PAYLOAD_MAX`].
    #[error("a call of {bytes} bytes is past the {CALL_PAYLOAD_MAX} a guest function call carries")]
    CallTooLarge { bytes: usize },
    /// The kernel refused the call: nothing is reading `/dev/hlcall`.
    #[error("the guest refused the call: nothing is reading /dev/hlcall")]
    CallRejected,
    /// The guest halted without reporting a boundary or an exit: its
    /// kernel is not one of ours, or the entry failed.
    #[error("the guest halted without a word: its kernel reported neither a boundary nor an exit")]
    GuestSilent,
    /// The snapshot in `dir` was saved by a build with another
    /// [`SNAPSHOT_KEY`]: another kernel, or another host contract.
    #[error(
        "the snapshot in {} was saved by hyperlight-unikraft {saved_by}, whose kernel or host \
         contract differs from this build's, {this}; save it again with this build (`hluk \
         snapshot save`)",
        dir.display()
    )]
    SnapshotRelease {
        dir: PathBuf,
        saved_by: String,
        this: String,
    },
    /// More mounts, or longer entries, than the kernel takes.
    #[error(
        "a mount table of {mounts} mounts and {bytes} bytes of entries; the kernel takes at \
         most {MOUNTS_MAX} mounts and {FSTAB_ENTRIES_MAX} bytes"
    )]
    MountTable { mounts: usize, bytes: usize },
    /// A guest mount path the kernel's fstab list would misparse: not
    /// absolute, or containing whitespace, `:` or brackets.
    #[error(
        "guest mount path {guest_path:?} must be absolute and contain no whitespace, ':' or \
         brackets (it is passed to the kernel in its vfs.fstab list)"
    )]
    MountPath { guest_path: String },
    /// A host mount directory could not be opened.
    #[error(
        "cannot open the host directory {} for the guest mount {guest_path}: {source}",
        host_path.display()
    )]
    Mount {
        host_path: PathBuf,
        guest_path: String,
        #[source]
        source: std::io::Error,
    },
    /// A `from_snapshot` builder was given a kernel, initrd, entry point
    /// or scratch size; the snapshot carries its own.
    #[error(
        "a snapshot carries its own kernel, initrd, entry point and scratch size: \
         kernel/initrd/entry/scratch_mb do not apply to from_snapshot"
    )]
    SnapshotSettings,
    /// The requested vCPU count cannot be honoured; nothing falls back to
    /// one vCPU.
    #[error("cannot run with {requested} vCPUs: {reason}")]
    Vcpus { requested: u32, reason: String },
    /// A name given to [`SandboxBuilder::host_function`] cannot be one:
    /// empty (it asks for the list of functions) or with a line break
    /// (the list has one name per line).
    #[error("{name:?} cannot name a host function: it must be non-empty and on one line")]
    HostFunctionName { name: String },
    /// A call's result was not UTF-8 text; [`AppSandbox::take_result`]
    /// hands it over as bytes.
    #[error("the call's result is not UTF-8 text")]
    ResultNotText,

    /// [`AppSandbox::set_network_policy`] on a sandbox booted without a
    /// network: give it one with [`SandboxBuilder::network`] (an empty
    /// [`AllowList`] reaches nothing until a policy replaces it).
    #[error("the sandbox was booted without a network, so no policy can give it one")]
    NetworkDisabled,
    /// The script of an [`Exec::File`] could not be read.
    #[error("failed to read script {}: {source}", path.display())]
    Script {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    /// The hypervisor layer failed.
    #[error(transparent)]
    Hyperlight(#[from] HyperlightError),
}

/// The result of a sandbox operation.
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// A function the embedder offers the guest (see
/// [`SandboxBuilder::host_function`]): its argument text in, its result
/// text out, or an error message the guest raises as its own error.  The
/// drivers speak JSON on both sides; the library passes the text through.
pub type HostFunction =
    Arc<dyn Fn(&str) -> std::result::Result<String, String> + Send + Sync + 'static>;

fn closure_handler<F, Fut>(function: F) -> async_calls::Handler
where
    F: Fn(String) -> Fut + Send + Sync + 'static,
    Fut: std::future::Future<Output = std::result::Result<String, String>> + Send + 'static,
{
    Arc::new(move |args| Box::pin(function(args)))
}

/// The host functions a sandbox offers, by name.
#[derive(Clone)]
enum RegisteredHostFunction {
    Sync(HostFunction),
    Async(async_calls::Handler),
}

type HostFunctionTable = Arc<std::collections::BTreeMap<String, RegisteredHostFunction>>;

/// The function [`SandboxBuilder::on_interrupt_handle`] stores.  The mutex
/// keeps the builder `Sync` without asking that of the function, which is
/// only ever taken out whole by `boot`; it is never locked.
type InterruptHandleHook =
    Mutex<Box<dyn FnOnce(Arc<dyn hyperlight_host::hypervisor::InterruptHandle>) + Send + 'static>>;

/// What `HostCall` answers: a tag byte, then the result or the error
/// message.  The drivers read it back (`hl_driver.h`'s `hl_host_call`).
const HOST_CALL_OK: u8 = 0;
const HOST_CALL_ERR: u8 = 1;

/// Run the host function `name` for the guest and encode its reply.  The
/// empty name, which no function can have, lists the registered names one
/// per line: how a driver learns what to offer before anything is called
/// (the quickjs driver builds its `host:` modules from it).
fn dispatch_host_call(
    table: &HostFunctionTable,
    inbox: &async_calls::InboxMutex,
    name: &str,
    args: &[u8],
) -> Vec<u8> {
    // The name is the guest's: quoted in an error, it is cut short, so a
    // long one cannot push the reply past what the guest can take.
    let shown = || name.chars().take(128).collect::<String>();
    let reply = if name.is_empty() {
        Ok(table
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>()
            .join("\n"))
    } else {
        match (table.get(name), std::str::from_utf8(args)) {
            (Some(function), Ok(args)) => {
                let function = function.clone();
                let handler = closure_handler(move |args: String| {
                    let function = function.clone();
                    async move {
                        match function {
                            RegisteredHostFunction::Sync(f) => f(&args),
                            RegisteredHostFunction::Async(f) => f(args).await,
                        }
                    }
                });
                match inbox
                    .lock()
                    .unwrap()
                    .submit(name.into(), args.into(), handler)
                {
                    Ok(id) => {
                        return async_calls::pending_reply(id);
                    }
                    Err(error) => Err(error),
                }
            }
            (Some(_), Err(_)) => Err(format!("{}: the arguments are not UTF-8 text", shown())),
            (None, _) => Err(format!("no host function {:?}", shown())),
        }
    };
    encode_host_reply(name, reply)
}

fn encode_host_reply(name: &str, reply: std::result::Result<String, String>) -> Vec<u8> {
    let shown = || name.chars().take(128).collect::<String>();
    let (tag, text) = match reply {
        Ok(text) => (HOST_CALL_OK, text),
        Err(message) => (HOST_CALL_ERR, message),
    };
    // A reply the guest's buffer cannot take would be refused by the
    // kernel, and the call fail with nothing to say why; it becomes an
    // error the guest can report instead.
    let (tag, text) = if text.len() + 1 > HOST_CALL_MAX {
        (
            HOST_CALL_ERR,
            format!(
                "{}: a {}-byte result exceeds the {HOST_CALL_MAX}-byte host call limit",
                shown(),
                text.len()
            ),
        )
    } else {
        (tag, text)
    };
    let mut out = Vec::with_capacity(text.len() + 1);
    out.push(tag);
    out.extend_from_slice(text.as_bytes());
    out
}

// ── Constants ───────────────────────────────────────────────────────────

/// Embedded Unikraft app-elfloader kernel binary, built for the host's
/// architecture: a guest runs on the host CPU.
#[cfg(target_arch = "x86_64")]
static KERNEL: &[u8] = include_bytes!("../kernel/elfloader_hyperlight-x86_64");

/// The SMP guest `--smp-cpl0` / `--smp-elf` boots, embedded by `build.rs`
/// from a local input checked against the target's pinned SHA-256 and size
/// ([`SMP_CPL0_ELF_SHA256`] on Linux/Windows x86-64; [`SMP_ARM64_ELF_SHA256`]
/// on macOS Apple Silicon).
#[cfg(all(
    feature = "smp-embedded-guest",
    any(
        all(target_os = "linux", target_arch = "x86_64"),
        all(target_os = "windows", target_arch = "x86_64"),
        all(target_os = "macos", target_arch = "aarch64")
    )
))]
static SMP_CPL0_ELF: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/smp-cpl0.elf"));

mod smp_guest_pin {
    include!("smp_guest_pin.rs");
}
pub use smp_guest_pin::{
    SMP_ARM64_ELF_SHA256, SMP_ARM64_ELF_SIZE, SMP_CPL0_ELF_SHA256, SMP_CPL0_ELF_SIZE,
};

/// Stopped-machine move profile approving the pinned unified CPL0
/// `elfloader_hyperlight-x86_64` ([`SMP_CPL0_ELF_SHA256`], [`SMP_CPL0_ELF_SIZE`]).
pub const SMP_CPL0_STOPPED_MOVE_PROFILE: StoppedMoveGuestProfile =
    StoppedMoveGuestProfile::from_elf_sha256(smp_guest_pin::SMP_CPL0_ELF_SHA256_BYTES);

/// Stopped-machine move profile approving the pinned AArch64 SMP
/// `elfloader_hyperlight-arm64` ([`SMP_ARM64_ELF_SHA256`], [`SMP_ARM64_ELF_SIZE`]).
pub const SMP_ARM64_STOPPED_MOVE_PROFILE: StoppedMoveGuestProfile =
    StoppedMoveGuestProfile::from_elf_sha256(smp_guest_pin::SMP_ARM64_ELF_SHA256_BYTES);

#[cfg(any(
    all(test, not(any(loom, hluk_loom))),
    all(
        feature = "smp",
        any(
            all(target_os = "linux", target_arch = "x86_64"),
            all(target_os = "windows", target_arch = "x86_64"),
            all(target_os = "macos", target_arch = "aarch64"),
        )
    )
))]
const fn default_stopped_move_profile() -> StoppedMoveGuestProfile {
    if cfg!(target_arch = "aarch64") {
        SMP_ARM64_STOPPED_MOVE_PROFILE
    } else {
        SMP_CPL0_STOPPED_MOVE_PROFILE
    }
}

#[cfg(target_arch = "aarch64")]
static KERNEL: &[u8] = include_bytes!("../kernel/elfloader_hyperlight-arm64");

/// Most bytes one GetRandomBytes answers: far more than a CSPRNG seed.
const RANDOM_BYTES_MAX: u64 = 4096;

/// GPA where the initrd is mapped via `map_file_cow`.
///
/// Past the x86 LAPIC MMIO page (0xFEE0_0000) to avoid collisions
/// with KVM's in-kernel IRQCHIP reservation.
#[cfg(target_arch = "x86_64")]
const INITRD_MAP_BASE: u64 = 0xFEF0_0000;

/// GPA where the initrd is mapped via `map_file_cow`.
///
/// At 4 GiB, above the guest physical ranges hyperlight-host gives WHP's
/// emulated GIC (`hyperlight_common::layout`: the distributor sits at
/// 0xFFFF_0000, so an initrd mapped just below 4 GiB reads GIC registers
/// past its first ~17 MiB).  Aligned for HVF's 16 KiB pages, and far
/// below the scratch region at the top of the 36-bit guest physical space.
#[cfg(target_arch = "aarch64")]
const INITRD_MAP_BASE: u64 = 0x1_0000_0000;

// Clear of WHP's GIC: the ITS translator and distributor take 64 KiB
// each, the one vCPU's redistributor 128 KiB.
#[cfg(target_arch = "aarch64")]
const _: () = {
    use hyperlight_common::layout::{
        WHP_GICD_BASE_GPA, WHP_GICR_BASE_GPA, WHP_GITS_TRANSLATOR_BASE_GPA,
    };
    assert!(INITRD_MAP_BASE >= WHP_GITS_TRANSLATOR_BASE_GPA + 0x1_0000);
    assert!(INITRD_MAP_BASE >= WHP_GICR_BASE_GPA + 0x2_0000);
    assert!(INITRD_MAP_BASE >= WHP_GICD_BASE_GPA + 0x1_0000);
};

/// Scratch memory in MiB for a guest with no initrd to size from (a
/// native kernel), and the fallback when the initrd cannot be read.  A
/// guest booted from an initrd is sized by [`default_scratch_mb`].
///
/// The frame allocator gets 75% of the scratch; the rest covers CoW
/// faults and boot overhead.
pub const DEFAULT_SCRATCH_MB: usize = 256;

/// Guest memory per runtime image, in MiB: the sizes the repository's
/// tests and benchmarks run each published image with (the justfile's
/// `scratch_*`).  A rootfs is unpacked into this memory, so an image that
/// has grown past what these leave free needs more, and `hluk` says so.
pub const RUNTIME_SCRATCH_MB: &[(&str, usize)] = &[
    ("c", 64),
    ("rust", 64),
    ("quickjs", 64),
    ("go", 128),
    ("php", 128),
    ("bash", 256),
    ("python", 256),
    ("python-shell", 256),
    ("wasmtime", 256),
    ("dotnet-aot", 256),
    ("node", 512),
    ("java", 512),
    ("dotnet-jit", 768),
    ("powershell", 1024),
    ("agent", 1536),
];

/// The runtime image a driver binary belongs to, for an initrd that is
/// only a file.  The two Python variants share a driver and resolve to the
/// smaller; the `agent` image is known by name (see
/// [`runtime_scratch_mb`]).
const DRIVER_RUNTIME: &[(&str, &str)] = &[
    ("hl_pydriver", "python"),
    ("hl_pywarmdriver", "python-shell"),
    ("hl_nodedriver", "node"),
    ("hl_dotnetdriver", "dotnet-jit"),
    ("hl_javadriver", "java"),
    ("hl_pwshdriver", "powershell"),
    ("hl_quickjsdriver", "quickjs"),
    ("hl_phpdriver", "php"),
    ("hl_wasmtimedriver", "wasmtime"),
    ("hl_bashdriver", "bash"),
    ("hl_godriver", "go"),
    ("hl_cdriver", "c"),
    ("hl_rustdriver", "rust"),
    ("hl_dotnetaotdriver", "dotnet-aot"),
];

/// The tested memory for a runtime image, by name (`python`, `node`,
/// `agent`, …): [`RUNTIME_SCRATCH_MB`].
pub fn runtime_scratch_mb(runtime: &str) -> Option<usize> {
    RUNTIME_SCRATCH_MB
        .iter()
        .find(|(name, _)| *name == runtime)
        .map(|(_, mb)| *mb)
}

/// The scratch memory a guest booted from `initrd` gets when none is asked
/// for: the runtime named in `etc/hluk-runtime` if the image carries one,
/// else the tested size of the runtime image its driver belongs to
/// ([`RUNTIME_SCRATCH_MB`]), else [`DEFAULT_SCRATCH_MB`].
/// [`SandboxBuilder::boot`] uses it when
/// [`scratch_mb`](SandboxBuilder::scratch_mb) was not called.
pub fn default_scratch_mb(initrd: &Path) -> usize {
    let scan = scan_cpio_with(initrd, true);
    // A runtime marker takes priority: images that share a driver binary
    // (agent and python-shell both use hl_pywarmdriver) write it so the
    // right scratch size is chosen without --scratch-mb.
    if let Some(mb) = scan.runtime.as_deref().and_then(runtime_scratch_mb) {
        return mb;
    }
    scan.entry
        .as_deref()
        .and_then(|p| p.rsplit('/').next())
        .and_then(driver_scratch_mb)
        .unwrap_or(DEFAULT_SCRATCH_MB)
}

/// Whether `name` is the file name of one of the runtime drivers
/// (`hl_pydriver`, …), each of which takes the host's environment again
/// before every call.
pub fn is_runtime_driver(name: &str) -> bool {
    DRIVER_RUNTIME.iter().any(|(d, _)| *d == name)
}

/// [`default_scratch_mb`] from the driver's file name.
fn driver_scratch_mb(driver: &str) -> Option<usize> {
    DRIVER_RUNTIME
        .iter()
        .find(|(d, _)| *d == driver)
        .and_then(|(_, runtime)| runtime_scratch_mb(runtime))
}

#[cfg(test)]
mod scratch_tests {
    use super::*;

    #[test]
    fn every_driver_maps_to_a_tested_size() {
        for (driver, runtime) in DRIVER_RUNTIME {
            assert!(
                runtime_scratch_mb(runtime).is_some(),
                "{driver}: {runtime} is not in RUNTIME_SCRATCH_MB"
            );
        }
        assert_eq!(runtime_scratch_mb("python"), Some(256));
        assert_eq!(runtime_scratch_mb("agent"), Some(1536));
        assert_eq!(runtime_scratch_mb("cobol"), None);
        assert_eq!(driver_scratch_mb("hl_nodedriver"), Some(512));
        assert_eq!(
            driver_scratch_mb("hl_pywarmdriver"),
            Some(256),
            "the shared Python driver resolves to the smaller image"
        );
        assert_eq!(driver_scratch_mb("hl_execdriver"), None);
        assert!(is_runtime_driver("hl_pywarmdriver"));
        assert!(!is_runtime_driver("hl_server"));
    }

    #[test]
    fn an_unreadable_initrd_gets_the_flat_default() {
        assert_eq!(
            default_scratch_mb(Path::new("/nonexistent/rootfs.cpio")),
            DEFAULT_SCRATCH_MB
        );
    }
}

/// Guest page size, the unit the virtqueue pools are sized in.
const PAGE_SIZE: usize = hyperlight_common::vmem::PAGE_SIZE;

/// What the guest keeps back from each half of the G2H pool: the
/// message header, and a 4 KiB reserve for the Postcard control data
/// (`HL_HCALL_FRAMING` in `plat/hyperlight/hcall.c`).
const MSG_OVERHEAD: usize = hyperlight_common::transport::MsgHeader::SIZE + 4096;

/// Pages in each half of the guest-to-host pool.  The guest splits the
/// pool in two, a host call's request and its reply, and each half
/// carries a 64 KiB payload (a file or socket transfer) plus
/// [`MSG_OVERHEAD`].  Hyperlight's default pool (12 pages) is too small
/// for that.
const G2H_HALF_PAGES: usize = (64 * 1024 + MSG_OVERHEAD).div_ceil(PAGE_SIZE);
const G2H_POOL_PAGES: usize = 2 * G2H_HALF_PAGES;

/// Largest payload of one host call, in either direction: exactly what
/// the guest computes from the pool geometry (`hl_hcall_max_payload()`
/// in `plat/hyperlight/hcall.c`), 69,616 bytes. The host decides it
/// alone, through the pool sizes, and the guest sizes every transfer
/// buffer from it.  So a guest never sends more than this, and the host
/// functions that hand back data (`fs_*` reads and listings,
/// `net_recvfrom`, `HostCall` results) keep their whole reply within it,
/// data and what comes with it; the kernel refuses a larger result rather
/// than cut it short.
pub(crate) const HOST_CALL_MAX: usize = G2H_HALF_PAGES * PAGE_SIZE - MSG_OVERHEAD;

/// The largest guest function call, in bytes: a script, inline code or a
/// call's input.  The kernel sizes its call buffers from the host-to-guest
/// pool, so this is the host's alone to set.  1 MiB: past what a script
/// usually is.  The pool and each buffer sized from it (the kernel's two
/// copies of a call; a driver's call, result and reply buffers) take that
/// much of the guest's memory, about 6 MiB, though pages only a call that
/// large touches cost a snapshot and a restore nothing.
pub const GUEST_CALL_MAX: usize =
    H2G_BUFFERS * H2G_BUFFER_SIZE - hyperlight_common::transport::MsgHeader::SIZE;

/// Receive buffers posted on the host-to-guest queue, one per descriptor of
/// Hyperlight's default queue: the guest posts no more than the queue holds.
const H2G_BUFFERS: usize = VmBuilder::DEFAULT_HOST_TO_GUEST_QUEUE_SIZE;

/// Each host-to-guest receive buffer, sized for [`H2G_BUFFERS`] to carry
/// 1 MiB and its message header.
const H2G_BUFFER_SIZE: usize = 32 * 1024;

const H2G_POOL_PAGES: usize = H2G_BUFFERS * H2G_BUFFER_SIZE / PAGE_SIZE;

/// The most a guest function call's strings may hold together (a script
/// and its environment version, say): [`GUEST_CALL_MAX`] less a 4 KiB
/// reserve for the Postcard control data, as a host call keeps
/// ([`MSG_OVERHEAD`]).  A larger call is refused before it is sent
/// ([`Error::CallTooLarge`]).
pub const CALL_PAYLOAD_MAX: usize = GUEST_CALL_MAX - 4096;

const _: () = {
    assert!(HOST_CALL_MAX >= 64 * 1024);
    // A guest function call can be as large as a host call's whole
    // message (the kernel sizes `/dev/hlcall` buffers, which also take
    // host call replies, from the larger of the two).
    assert!(GUEST_CALL_MAX >= HOST_CALL_MAX);
    assert!(H2G_BUFFER_SIZE.is_multiple_of(PAGE_SIZE));
};

/// Size the virtqueue pools for [`HOST_CALL_MAX`] and [`GUEST_CALL_MAX`]
/// transfers.  The queue depths keep Hyperlight's defaults: this guest
/// copies every message out of the pools, so buffer sizes and queue
/// depths change nothing it measures, past how large a guest function
/// call can be (see the transport notes in `docs/`).
fn apply_transport(builder: VmBuilder) -> VmBuilder {
    builder
        .guest_to_host_pool_pages(G2H_POOL_PAGES)
        .host_to_guest_buffer_size(H2G_BUFFER_SIZE)
        .host_to_guest_pool_pages(H2G_POOL_PAGES)
}

/// A decoder for one stream of guest console output.  The guest sends
/// bytes; a character split between two writes is held back until its end
/// arrives, across drains (a program may print half of one in one step and
/// the rest in the next), or the guest ends; bytes that are not UTF-8 read
/// as U+FFFD.
#[derive(Default)]
struct GuestOutput {
    /// The start of a character whose end is still to come.
    partial: Vec<u8>,
}

impl GuestOutput {
    /// Take `bytes` in; returns the text they completed.
    fn push(&mut self, bytes: &[u8]) -> String {
        let mut text = String::new();
        self.join(bytes, &mut text);
        text
    }

    /// [`push`](Self::push), for a write the caller owns: with nothing held
    /// and bytes that are UTF-8, perhaps but for a character cut short at
    /// the end (most writes), the text is the bytes themselves, not a copy.
    fn push_owned(&mut self, bytes: Vec<u8>) -> String {
        if !self.partial.is_empty() {
            return self.push(&bytes);
        }
        match String::from_utf8(bytes) {
            Ok(text) => text,
            Err(e) if e.utf8_error().error_len().is_none() => {
                let valid = e.utf8_error().valid_up_to();
                let mut bytes = e.into_bytes();
                self.partial = bytes.split_off(valid);
                // `valid_up_to` bytes are UTF-8: this never falls back.
                String::from_utf8(bytes).unwrap_or_default()
            }
            Err(e) => self.push(e.as_bytes()),
        }
    }

    /// End the output: a character still cut short reads as U+FFFD.
    /// Returns the text that adds.
    fn finish(&mut self) -> String {
        if self.partial.is_empty() {
            return String::new();
        }
        self.partial.clear();
        char::REPLACEMENT_CHARACTER.to_string()
    }

    fn join(&mut self, mut bytes: &[u8], text: &mut String) {
        // Finish a character cut short by the last write with the few
        // bytes it lacks; the rest is decoded where it lies.  The joined
        // bytes can leave a new character cut short (the held one was
        // not continued, and what follows starts another), so this goes
        // on until nothing is held or the write is used up.
        while let Some(&lead) = self.partial.first() {
            if bytes.is_empty() {
                return;
            }
            let width: usize = match lead {
                0xf0.. => 4,
                0xe0.. => 3,
                _ => 2,
            };
            let take = width
                .saturating_sub(self.partial.len())
                .clamp(1, bytes.len());
            self.partial.extend_from_slice(&bytes[..take]);
            bytes = &bytes[take..];
            let joined = std::mem::take(&mut self.partial);
            self.decode(&joined, text);
        }
        self.decode(bytes, text);
    }

    fn decode(&mut self, mut rest: &[u8], text: &mut String) {
        loop {
            match std::str::from_utf8(rest) {
                Ok(s) => {
                    text.push_str(s);
                    return;
                }
                Err(e) => {
                    let (valid, after) = rest.split_at(e.valid_up_to());
                    // `valid_up_to` bytes are UTF-8: this never falls back.
                    text.push_str(std::str::from_utf8(valid).unwrap_or_default());
                    match e.error_len() {
                        Some(bad) => {
                            text.push(char::REPLACEMENT_CHARACTER);
                            rest = &after[bad..];
                        }
                        // Cut short: keep it for the next write.
                        None => {
                            self.partial.extend_from_slice(after);
                            return;
                        }
                    }
                }
            }
        }
    }
}

/// The most vCPUs Hyperlight accepts in any configuration.
pub const MAX_VCPUS: u32 = 64;

/// The most vCPUs the Linux x86-64 KVM SMP backend runs.
pub const KVM_SMP_MAX_VCPUS: u32 = 8;

/// The most vCPUs the macOS Apple Silicon HVF SMP backend runs.
pub const HVF_SMP_MAX_VCPUS: u32 = 8;

/// The most vCPUs the SMP backends (Linux x86-64 KVM and macOS Apple Silicon HVF) run.
pub const SMP_MAX_VCPUS: u32 = 8;

/// How long one SMP guest entry may run unless
/// [`SandboxBuilder::smp_timeout`] says otherwise.
pub const DEFAULT_SMP_TIMEOUT: Duration = Duration::from_secs(60);

fn vcpus_error(requested: u32, reason: impl Into<String>) -> Error {
    Error::Vcpus {
        requested,
        reason: reason.into(),
    }
}

/// Whether this build can run `count` vCPUs at all, as
/// [`SandboxBuilder::boot`] checks first, for a caller that wants the
/// refusal before it prepares anything else.  The settings the count also
/// depends on (initrd, scratch, snapshot) are checked at boot.
pub fn check_vcpus(count: u32) -> Result<()> {
    validate_vcpus(count, false, false, None, None)
}

/// Refuse a snapshot operation on a multi-vCPU guest, before anything is
/// changed: SMP guests have no clone resume, so a capture, restore or clone
/// would fail late or leave the sandbox poisoned.
fn refuse_smp_snapshot(vcpus: u32, operation: &str) -> Result<()> {
    if vcpus > 1 {
        return Err(vcpus_error(
            vcpus,
            format!("{operation}: SMP guests cannot be snapshotted or restored"),
        ));
    }
    Ok(())
}

/// The two fixed windows Hyperlight's `build_kvm_smp_with_initrd` admits: up
/// to the KVM identity page at 0xFEF00000, and above 32-bit MMIO at 4 GiB.
const SMP_INITRD_LOW_BASE: u64 = 0xFEF0_0000;
const SMP_INITRD_LOW_MAX: u64 = 0x10B_C000;
const SMP_INITRD_HIGH_BASE: u64 = 0x1_0000_0000;
/// The largest initrd an SMP guest takes (`256 MiB` high window).
const SMP_INITRD_MAX: u64 = 0x1000_0000;

/// The window an archive of `len` bytes goes in: the low one when it fits
/// there, else the high one; none when it fits neither.  Never any other base.
#[cfg_attr(
    not(all(
        feature = "smp",
        any(
            all(target_os = "linux", target_arch = "x86_64"),
            all(target_os = "windows", target_arch = "x86_64"),
            all(target_os = "macos", target_arch = "aarch64")
        )
    )),
    allow(dead_code)
)]
fn smp_initrd_base(len: u64) -> Option<u64> {
    match len {
        0 => None,
        1..=SMP_INITRD_LOW_MAX => Some(SMP_INITRD_LOW_BASE),
        _ if len <= SMP_INITRD_MAX => Some(SMP_INITRD_HIGH_BASE),
        _ => None,
    }
}

fn check_smp_initrd_bounds(len: u64, vcpus: u32, max: u64) -> Result<u64> {
    if len == 0 || len > max {
        return Err(vcpus_error(
            vcpus,
            format!(
                "the initrd is {len} bytes; an SMP guest takes 1 to {max} bytes \
                 (an archive is never truncated)"
            ),
        ));
    }
    Ok(len)
}

/// The length of an SMP guest's initrd, if it is a regular file of 1 to `max`
/// bytes.
fn smp_initrd_len(path: &Path, vcpus: u32, max: u64) -> Result<u64> {
    let meta = std::fs::metadata(path)
        .map_err(|e| vcpus_error(vcpus, format!("cannot read the initrd: {e}")))?;
    if !meta.is_file() {
        return Err(vcpus_error(vcpus, "the initrd is not a regular file"));
    }
    check_smp_initrd_bounds(meta.len(), vcpus, max)
}

fn validate_sealed_smp_initrd(
    vcpus: u32,
    restored: bool,
    has_initrd_path: bool,
    sealed_orig_len: Option<u64>,
    max: u64,
) -> Result<()> {
    let Some(len) = sealed_orig_len else {
        return Ok(());
    };
    if restored {
        return Err(vcpus_error(
            vcpus,
            "a sealed SMP initrd cannot be used with a snapshot",
        ));
    }
    if has_initrd_path {
        return Err(vcpus_error(
            vcpus,
            "cannot combine initrd with sealed_smp_initrd",
        ));
    }
    if vcpus < 2 {
        return Err(vcpus_error(
            vcpus,
            "a sealed SMP initrd needs at least 2 vCPUs",
        ));
    }
    check_smp_initrd_bounds(len, vcpus, max)?;
    Ok(())
}

/// Stream-seal an SMP guest's initrd file into an immutable host backing
/// (`2 MiB`-aligned read-only anonymous THP mapping with `PROT_NONE` guard
/// pages, pre-faulted into Stage-2 EPT via `KVM_PRE_FAULT_MEMORY`, on Linux
/// KVM; host-pinnable `ReadonlySharedMemory` mapped read-only/NX in Stage-2
/// SLAT on Linux MSHV; read-only section on Windows WHP; anonymous `mmap` on
/// macOS Apple Silicon HVF) without buffering the whole archive on the host
/// heap: an archive that does not fit `1..=max` or is not a regular file is an
/// error, never truncated, and one whose size changes before or during sealing
/// is refused.
#[cfg(all(
    feature = "smp",
    any(
        all(target_os = "linux", target_arch = "x86_64"),
        all(target_os = "windows", target_arch = "x86_64"),
        all(target_os = "macos", target_arch = "aarch64")
    )
))]
fn seal_smp_initrd_file(
    path: &Path,
    expected_len: Option<u64>,
    vcpus: u32,
    max: u64,
) -> Result<SealedSmpInitrd> {
    let len = smp_initrd_len(path, vcpus, max)?;
    if expected_len.is_some_and(|exp| exp != len) {
        return Err(vcpus_error(vcpus, "the initrd changed while it was read"));
    }
    let sealed = SealedSmpInitrd::from_file(path).map_err(|e| {
        let msg = e.to_string();
        if msg.contains("truncated during seal") || msg.contains("grew during seal") {
            vcpus_error(vcpus, "the initrd changed while it was read")
        } else {
            vcpus_error(vcpus, format!("cannot read the initrd: {e}"))
        }
    })?;
    let sealed_len = sealed.orig_len() as u64;
    check_smp_initrd_bounds(sealed_len, vcpus, max)?;
    if sealed_len != len {
        return Err(vcpus_error(vcpus, "the initrd changed while it was read"));
    }
    Ok(sealed)
}

/// Check a vCPU count against what this build and the other settings can
/// run.  One vCPU is always accepted; more never fall back to one.
fn validate_vcpus(
    vcpus: u32,
    restored: bool,
    guest_log_level: bool,
    scratch_mb: Option<usize>,
    cpl0_syscalls: Option<bool>,
) -> Result<()> {
    // `Some(external_kernel)` when the SMP ELF syscall boot was asked for.
    if let Some(external_kernel) = cpl0_syscalls {
        if vcpus < 2 {
            return Err(vcpus_error(
                vcpus,
                "the SMP ELF syscall boot is an SMP boot and needs at least 2 vCPUs",
            ));
        }
        if !cfg!(all(
            feature = "smp",
            any(
                all(target_os = "linux", target_arch = "x86_64"),
                all(target_os = "windows", target_arch = "x86_64"),
                all(target_os = "macos", target_arch = "aarch64")
            )
        )) {
            return Err(vcpus_error(
                vcpus,
                "this build cannot boot the SMP ELF syscall ABI (needs the `smp` feature on Linux x86-64, Windows x86-64, or macOS Apple Silicon)",
            ));
        }
        if !external_kernel {
            return Err(vcpus_error(
                vcpus,
                "the SMP ELF syscall boot needs an explicit SMP kernel, not the 1-vCPU embedded one",
            ));
        }
    }
    if vcpus == 0 || vcpus > MAX_VCPUS {
        return Err(vcpus_error(
            vcpus,
            format!("the count must be 1 to {MAX_VCPUS}"),
        ));
    }
    if vcpus == 1 {
        return Ok(());
    }
    if vcpus > SMP_MAX_VCPUS {
        return Err(vcpus_error(
            vcpus,
            format!("the SMP backend runs at most {SMP_MAX_VCPUS}"),
        ));
    }
    if !cfg!(all(
        feature = "smp",
        any(
            all(target_os = "linux", target_arch = "x86_64"),
            all(target_os = "windows", target_arch = "x86_64"),
            all(target_os = "macos", target_arch = "aarch64")
        )
    )) {
        return Err(vcpus_error(
            vcpus,
            "multi-vCPU needs Linux x86-64 (KVM or MSHV), Windows x86-64 WHP, or macOS Apple Silicon HVF and a build with the `smp` feature",
        ));
    }
    if restored {
        return Err(vcpus_error(
            vcpus,
            "a snapshot restores one vCPU; SMP checkpoints need stopped-machine live move",
        ));
    }
    if guest_log_level {
        return Err(vcpus_error(
            vcpus,
            "the SMP backend does not support a guest log level override",
        ));
    }
    // Every vCPU has its own G2H pool, which the scratch area holds.
    let pools = vcpus as usize * G2H_POOL_PAGES * PAGE_SIZE;
    if let Some(mb) = scratch_mb
        && mb_to_bytes(mb) <= pools
    {
        return Err(vcpus_error(
            vcpus,
            format!(
                "{mb} MiB of scratch cannot hold {vcpus} G2H pools of {} bytes",
                pools / vcpus as usize
            ),
        ));
    }
    Ok(())
}

/// What a snapshot depends on, as a tag suffix `k<kernel>-c<contract>`:
/// the embedded kernel's SHA-256 (its first 16 hex digits; the kernel's
/// code and host-call protocol are in the snapshot's memory) and the host
/// contract number kept in `build.rs` (the host functions and their
/// meaning, the pool sizes, the layout, the MSRs, the hyperlight-host
/// release).  A snapshot loads under any release with the same key, so a
/// release that changes neither keeps every saved snapshot.  (Hyperlight
/// versions its own snapshot format besides, and refuses one it cannot
/// read.)
pub const SNAPSHOT_KEY: &str = env!("HLUK_SNAPSHOT_KEY");

/// The name a snapshot is saved under in its directory: this release and
/// its [`SNAPSHOT_KEY`], `<release>-<key>`.  A load matches the key
/// ([`load_snapshot`]); the release is for the message when none does.
/// (Both must stay valid in an OCI tag: no `+build` metadata; the unit
/// test below keeps that honest.)
fn snapshot_tag() -> OciTag {
    format!("{}-{SNAPSHOT_KEY}", env!("CARGO_PKG_VERSION"))
        .parse()
        .expect("the crate version and the snapshot key make a valid OCI tag")
}

/// The key of a snapshot tag, `<release>-<key>`, or `None` for a tag of
/// another shape (a snapshot from before keys was tagged by release alone).
fn snapshot_tag_key(tag: &str) -> Option<&str> {
    let at = tag.rfind("-k")?;
    let key = &tag[at + 1..];
    let (kernel, contract) = key[1..].split_once("-c")?;
    let hex = kernel.len() == 16 && kernel.bytes().all(|b| b.is_ascii_hexdigit());
    (hex && !contract.is_empty() && contract.bytes().all(|b| b.is_ascii_digit())).then_some(key)
}

/// A snapshot tag as a message names it: `0.14.1 (k…-c1)`, or the tag
/// itself when it carries no key.
fn describe_snapshot_tag(tag: &str) -> String {
    match snapshot_tag_key(tag) {
        Some(key) => format!("{} ({key})", &tag[..tag.len() - key.len() - 1]),
        None => tag.to_string(),
    }
}

/// A MiB, the unit guest memory is sized in.
pub const MIB: usize = 1024 * 1024;

/// `n` MiB as a guest memory size: more than nothing, and a byte count
/// that fits.
pub fn scratch_mb_from(n: u64) -> Option<usize> {
    usize::try_from(n)
        .ok()
        .filter(|mb| *mb > 0 && mb.checked_mul(MIB).is_some())
}

/// The namespace of what `hluk` records in a snapshot's metadata.
const SNAPSHOT_META: &str = "hluk";

/// The guest memory a snapshot was taken with, in MiB, as
/// [`AppSandbox::snapshot`] records it; `None` for a snapshot a release
/// before that took, or one of a guest restored from such a snapshot,
/// whose size `hluk` does not know.
pub fn snapshot_scratch_mb(snapshot: &Snapshot) -> Option<usize> {
    let meta = snapshot
        .metadata::<serde_json::Value>(SNAPSHOT_META)
        .ok()??;
    scratch_mb_from(meta.get("scratch_mb")?.as_u64()?)
}

/// Record in `snapshot` the guest memory it restores with, `scratch_mb`:
/// the snapshot's layout holds it but does not show it, and a restore
/// wants to tell whether the memory limit it runs under holds the guest.
/// A snapshot taken to restore at another size records that size.  `None`
/// (a guest restored from a snapshot that recorded nothing) records
/// nothing rather than a guess.
fn record_scratch_mb(snapshot: Arc<Snapshot>, scratch_mb: Option<usize>) -> Result<Arc<Snapshot>> {
    let Some(scratch_mb) = scratch_mb else {
        return Ok(snapshot);
    };
    Ok(snapshot.with_metadata(
        SNAPSHOT_META,
        &serde_json::json!({ "scratch_mb": scratch_mb }),
    )?)
}

/// Write a snapshot from [`AppSandbox::snapshot`] (or
/// [`AppSandbox::snapshot_with_scratch_mb`], whose scratch size it keeps)
/// to `dir` as an OCI image layout, named by this release and its
/// [`SNAPSHOT_KEY`].  Another process, or a later run of this one, reads
/// it back with [`load_snapshot`], [`SandboxBuilder::from_snapshot_dir`]
/// or [`AppSandbox::restore_from`]; any build with the same key can, since
/// the key is the kernel and the host contract a snapshot depends on.
/// [`AppSandbox::snapshot_to`] does both steps in one.
pub fn save_snapshot(snapshot: &Snapshot, dir: impl AsRef<Path>) -> Result<()> {
    let digest = snapshot.save(dir.as_ref(), &snapshot_tag())?;
    debug!(dir = %dir.as_ref().display(), %digest, "snapshot saved");
    Ok(())
}

/// Read a snapshot written by [`save_snapshot`] back into memory, to boot
/// ([`SandboxBuilder::from_snapshot`]) or restore ([`AppSandbox::restore`])
/// any number of guests from one load.  The snapshot must have been saved
/// with this build's [`SNAPSHOT_KEY`]; see [`save_snapshot`].
pub fn load_snapshot(dir: impl AsRef<Path>) -> Result<Arc<Snapshot>> {
    let dir = dir.as_ref();
    // The index names every save by release and key.  Load the one with
    // this build's key, whichever release saved it; otherwise say which
    // releases did, and what to do.  With no index to read, the layout
    // code reports that.
    let tag = match snapshot_tags(dir) {
        Some(tags) => match tags
            .iter()
            .find(|t| snapshot_tag_key(t) == Some(SNAPSHOT_KEY))
        {
            Some(tag) => tag.parse::<OciTag>().map_err(|e| {
                Error::Hyperlight(hyperlight_host::new_error!("snapshot tag {:?}: {}", tag, e))
            })?,
            None => {
                return Err(Error::SnapshotRelease {
                    dir: dir.to_path_buf(),
                    saved_by: if tags.is_empty() {
                        "an unknown release".to_string()
                    } else {
                        tags.iter()
                            .map(|t| describe_snapshot_tag(t))
                            .collect::<Vec<_>>()
                            .join(", ")
                    },
                    this: format!("{} ({SNAPSHOT_KEY})", env!("CARGO_PKG_VERSION")),
                });
            }
        },
        None => snapshot_tag(),
    };
    Ok(Arc::new(Snapshot::load(dir, tag)?))
}

/// The tags of the OCI index in `dir`, one per save.  `None` when there
/// is no index to read, which [`Snapshot::load`] reports.
fn snapshot_tags(dir: &Path) -> Option<Vec<String>> {
    let index: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("index.json")).ok()?).ok()?;
    Some(
        index["manifests"]
            .as_array()?
            .iter()
            .filter_map(|m| m["annotations"]["org.opencontainers.image.ref.name"].as_str())
            .map(str::to_string)
            .collect(),
    )
}

/// MSRs the Unikraft guest reads/writes, which hyperlight 0.17.0's
/// default-deny KVM MSR filter must permit (x86 only).
///
/// From 0.17.0 the vCPU runs behind a KVM MSR filter that faults (#GP)
/// on any guest rdmsr/wrmsr of an MSR the host has not declared.  The
/// kernel needs the SYSCALL entry set so the elfloader can drop ring-3
/// ELFs into a `syscall`, plus PAT, which the native paging init resets.
///
/// Both the boot path and the restore path (both under
/// [`SandboxBuilder::boot`]) must declare the SAME set: a snapshot persists exactly
/// the declared MSRs and restore rejects any it cannot map back onto the
/// restoring VM's declared set.
#[cfg(target_arch = "x86_64")]
const GUEST_MSRS: &[u32] = &[
    0x277,       // IA32_PAT   — page-attribute table (paging init)
    0xC000_0081, // IA32_STAR  — syscall CS/SS selectors
    0xC000_0082, // IA32_LSTAR — syscall entry RIP
    0xC000_0084, // IA32_FMASK — syscall RFLAGS mask
];

/// The TSC frequency, in Hz, measured once against the monotonic clock.
///
/// Hyperlight passes the host TSC through unscaled (it only saves and
/// restores the TSC register), so the rate the guest sees is this one.
/// Twenty milliseconds against a nanosecond clock give it to a few parts
/// per million, provided the two endpoints are clean: each clock reading
/// is bracketed by two counter reads and kept only when nothing ran in
/// between, so a preemption cannot skew the one sample the process keeps.
/// The invariant TSC does not drift with the core frequency, so measuring
/// once is enough.
///
/// TODO: the kernel asks only at boot.  A snapshot restored on a host with
/// a different TSC rate keeps the old frequency, so its monotonic clock
/// and sleeps run fast or slow by the ratio; the resume entry should ask
/// again and re-base the clock (the wall clock is already re-anchored
/// there).
/// Yield flags (plat/hyperlight/step.c): the call in flight started and is
/// still running; it returned, with a status and a result.
const YIELD_CALL_STARTED: i32 = 1;
const YIELD_CALL_DONE: i32 = 2;

/// A fresh environment version: the kernel answers a driver's GETENV
/// from its copy while calls carry the version it fetched under.  Unique
/// across processes in practice (seeded from the clock), so a snapshot
/// taken by one never matches a version another hands out.
fn next_env_version() -> u64 {
    static NEXT: std::sync::OnceLock<std::sync::atomic::AtomicU64> = std::sync::OnceLock::new();
    NEXT.get_or_init(|| std::sync::atomic::AtomicU64::new(wall_clock_ns() | 1))
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// The host's wall clock, in ns since the Unix epoch (0 if it is set
/// before it): GetWallClockNs's answer, and GetResumeState's.
fn wall_clock_ns() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

fn host_tsc_hz() -> u64 {
    static HZ: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *HZ.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::_rdtsc;
            /// The clock and the counter at one instant: the tightest of
            /// up to a hundred brackets, taken at once when the bracket is
            /// under 10 000 ticks (a few microseconds at any plausible
            /// rate, which no preemption fits in).
            fn sample() -> (Instant, u64) {
                let mut best: Option<(u64, Instant, u64)> = None;
                for _ in 0..100 {
                    let a = unsafe { _rdtsc() };
                    let t = Instant::now();
                    let b = unsafe { _rdtsc() };
                    let width = b.wrapping_sub(a);
                    if best.is_none_or(|(w, _, _)| width < w) {
                        best = Some((width, t, a + width / 2));
                    }
                    if width < 10_000 {
                        break;
                    }
                }
                let (_, t, c) = best.expect("at least one sample");
                (t, c)
            }
            let (t0, c0) = sample();
            std::thread::sleep(Duration::from_millis(20));
            let (t1, c1) = sample();
            let ns = t1.duration_since(t0).as_nanos();
            ((c1 - c0) as u128 * 1_000_000_000 / ns) as u64
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            0
        }
    })
}

/// Declare [`GUEST_MSRS`] on a VM builder.
#[cfg(target_arch = "x86_64")]
fn apply_guest_msrs(builder: VmBuilder) -> Result<VmBuilder> {
    builder
        .guest_msrs(GUEST_MSRS)
        .map_err(|e| Error::Hyperlight(hyperlight_host::new_error!("declaring guest MSRs: {}", e)))
}

/// arm64 has no MSRs to declare.
#[cfg(not(target_arch = "x86_64"))]
fn apply_guest_msrs(builder: VmBuilder) -> Result<VmBuilder> {
    Ok(builder)
}

// ── Windows surrogate processes ────────────────────────────────────────

/// Choose how many WHP *surrogate processes* Hyperlight may use.
///
/// On Windows, Hyperlight maps each VM's memory through a helper
/// process so that many VMs can share one host process, spawning
/// helpers lazily on demand (`0` initial, up to `512` concurrent
/// sandboxes on x86-64 by default).  Pass `0` to disable surrogates
/// altogether: memory is mapped directly in this process with no helper
/// process, and the process may hold **one live sandbox at a time**,
/// which is right for anything that runs one guest per process (the
/// `hluk` CLI does this).  Pass `max > 0` to cap concurrent sandboxes
/// at `max`, with helpers spawned on demand.
///
/// Hyperlight reads this only from the environment, once, before the
/// first sandbox exists, so this sets `HYPERLIGHT_MAX_SURROGATES` and
/// `HYPERLIGHT_INITIAL_SURROGATES` and must be called before any
/// sandbox is created; later calls have no effect.
#[cfg(windows)]
pub fn configure_surrogates(max: usize) {
    // SAFETY: on Windows `set_var` is backed by `SetEnvironmentVariableW`,
    // which is thread-safe; the unsafety of `set_var` concerns POSIX
    // `getenv` races, which cannot occur here.
    unsafe {
        std::env::set_var("HYPERLIGHT_MAX_SURROGATES", max.to_string());
        std::env::set_var("HYPERLIGHT_INITIAL_SURROGATES", "0");
    }
}

// ── Mount ───────────────────────────────────────────────────────────────

/// A host filesystem mount passed to the guest: a host directory, or an
/// embedder's [`FsBackend`].
#[derive(Clone)]
pub struct Mount {
    /// Guest-visible mount point (e.g. `/mnt/data`).
    pub guest_path: String,
    /// Host directory to expose; empty for a mount served by a backend.
    pub host_path: PathBuf,
    /// Mount read-only (`true` → `MNT_RDONLY`, writes return `EROFS`).
    pub readonly: bool,
    backend: Option<Arc<dyn FsBackend>>,
}

impl std::fmt::Debug for Mount {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Mount")
            .field("guest_path", &self.guest_path)
            .field("host_path", &self.host_path)
            .field("readonly", &self.readonly)
            .field("backend", &self.backend.is_some())
            .finish()
    }
}

impl Mount {
    /// Create a read-write mount.
    ///
    /// Parameter order matches Docker convention: host (source) first,
    /// guest (target) second.
    pub fn rw(host_path: impl Into<PathBuf>, guest_path: impl Into<String>) -> Self {
        Self {
            guest_path: guest_path.into(),
            host_path: host_path.into(),
            readonly: false,
            backend: None,
        }
    }

    /// Create a read-only mount.
    ///
    /// Parameter order matches Docker convention: host (source) first,
    /// guest (target) second.
    pub fn ro(host_path: impl Into<PathBuf>, guest_path: impl Into<String>) -> Self {
        Self {
            readonly: true,
            ..Self::rw(host_path, guest_path)
        }
    }

    /// Create a mount whose file operations `backend` serves, instead of
    /// a host directory: the embedder decides each one (see
    /// [`FsBackend`]).  Read-only if `readonly`, and then the backend is
    /// asked only to read.
    ///
    /// The mount has no host directory: its `host_path` is empty.
    ///
    /// ```no_run
    /// # use std::sync::Arc;
    /// # use hyperlight_unikraft::{FsBackend, Mount, SandboxBuilder};
    /// # fn quota_backend() -> Arc<dyn FsBackend> { unimplemented!() }
    /// # #[tokio::main(flavor = "current_thread")]
    /// # async fn main() -> hyperlight_unikraft::Result<()> {
    /// let mut sandbox = SandboxBuilder::from_initrd("rootfs/python.cpio")
    ///     .mount(Mount::backend(quota_backend(), "/output", false))
    ///     .boot()?;
    /// sandbox.run("open('/output/result.txt', 'w').write('42')").await?;
    /// # Ok::<(), hyperlight_unikraft::Error>(())
    /// # }
    /// ```
    pub fn backend(
        backend: Arc<dyn FsBackend>,
        guest_path: impl Into<String>,
        readonly: bool,
    ) -> Self {
        Self {
            guest_path: guest_path.into(),
            host_path: PathBuf::new(),
            readonly,
            backend: Some(backend),
        }
    }
}

// ── Cooperative step ────────────────────────────────────────────────────

/// Why [`AppSandbox::step`] handed control back.
///
/// The guest runs its scheduler only until every thread is blocked, then
/// yields the vCPU with a report; the host waits for what the report says
/// and re-enters.  Guest memory — every parked thread, the scheduler
/// queues, the application heap — persists across the boundary, and a
/// snapshot taken there resumes exactly where the guest left off.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Yield {
    /// The guest process ended and the kernel shut down with its exit
    /// status.  Nothing will run again; every later step reports this.
    Exited { status: i32 },
    /// The call started with [`AppSandbox::submit`] has returned.  The
    /// guest is alive and can take another.
    CallDone,
    /// The call returned but the driver reported it failed, with `status`
    /// as the driver put it: a program's or an `exit()`'s own code, 1 for
    /// an uncaught exception (what the runtime's script would exit with),
    /// -1 when the driver could not run the call at all.  The guest is
    /// alive and can take another call; its output has the details.
    CallFailed { status: i32 },
    /// Every guest thread is blocked.  `until` is the guest's next timer,
    /// or `None` when only I/O on one of its host sockets can wake it.
    ///
    /// [`AppSandbox::step`] returns this in two cases it does not tell
    /// apart: the guest ran and blocked again, or the timeout ran out and
    /// the VM was never entered (then `until` is the last one heard).
    /// TODO: a distinct variant if a caller ever needs to know whether
    /// guest code ran.
    Blocked { until: Option<Instant> },
}

/// One thing the guest said, through one of its six event host functions
/// (see the kernel's `plat/hyperlight/step.c`).  Three of them are a
/// [`Yield`] as is: `Yield(ns)` is [`Yield::Blocked`], `CallDone(status)`
/// is [`Yield::CallDone`] or [`Yield::CallFailed`], `Exited(status)` is
/// [`Yield::Exited`].  The other three are facts about the guest that no
/// step returns by themselves.  An entry can say several (`CallDone`,
/// then `Blocked`; or nothing at all), while the VM is still running; once
/// it halts, [`GuestConfig::absorb`] reads them in order and reduces them
/// to the one [`Yield`] the entry amounts to.
#[derive(Debug, Clone, Copy)]
enum Event {
    /// A way the entry could end, as the guest put it.
    Outcome(Yield),
    /// `/dev/hlcall` was opened: named calls are served.
    DriverReady,
    /// The driver took a named call.
    CallStarted,
    /// A named call had no reader, or did not fit: it never ran.
    CallRejected,
}

/// The host's standing picture of the guest, folded from its events.
#[derive(Debug, Default, Clone, Copy)]
struct Guest {
    /// Named calls are served.
    has_driver: bool,
    /// Between `CallStarted` and `CallDone`.
    call_in_flight: bool,
    /// Absolute deadline of its next timer, from its last `Yield`.
    next_wakeup_at: Option<Instant>,
}

// ── GuestConfig ─────────────────────────────────────────────────────────

/// A guest output stream, and the host function that carries it.
#[derive(Clone, Copy)]
enum Stream {
    Out = 0,
    Err = 1,
}

impl Stream {
    fn host_function(self) -> &'static str {
        match self {
            Stream::Out => "HostWrite",
            Stream::Err => "HostWriteErr",
        }
    }
}

/// Guest output taken from a sandbox ([`AppSandbox::take_output`],
/// [`AppSandbox::take_stderr`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CapturedOutput {
    /// What was kept: everything the guest wrote since the last drain, or
    /// its first bytes, up to [`SandboxBuilder::output_limit`], cut between
    /// characters.
    pub text: String,
    /// How many bytes of text were left out: `text.len() + omitted` is all
    /// the guest wrote since the last drain, as text (UTF-8, with a byte
    /// that is not read as U+FFFD, three bytes); a character the guest has
    /// only begun to write is in neither until it ends.
    pub omitted: u64,
}

impl CapturedOutput {
    /// Whether the limit left anything out.
    pub fn truncated(&self) -> bool {
        self.omitted > 0
    }
}

/// What the write host functions keep of one stream until it is drained.
#[derive(Default)]
struct Capture {
    text: String,
    omitted: u64,
}

impl Capture {
    /// Keep `msg`, or as much of it as fits in `limit` bytes, cut between
    /// characters, and count the rest.  Once anything is left out, so is
    /// everything after it until the next drain: what is kept is always the
    /// beginning of the stream, never a beginning with holes.
    fn push(&mut self, msg: &str, limit: usize) {
        let mut keep = if self.omitted > 0 {
            0
        } else {
            msg.len().min(limit.saturating_sub(self.text.len()))
        };
        while !msg.is_char_boundary(keep) {
            keep -= 1;
        }
        if keep > 0 {
            // Grown up to the limit and no further: doubling the capacity
            // would allocate up to twice the limit.
            let need = self.text.len() + keep;
            if need > self.text.capacity() {
                let want = need.max(self.text.capacity() * 2).min(limit);
                self.text.reserve_exact(want - self.text.len());
            }
            self.text.push_str(&msg[..keep]);
        }
        self.omitted += (msg.len() - keep) as u64;
    }

    fn take(&mut self) -> CapturedOutput {
        let Capture { text, omitted } = std::mem::take(self);
        CapturedOutput { text, omitted }
    }
}

/// The guest's output on the host: where the write host functions send it,
/// and what they keep of it for the embedder ([`SandboxBuilder::output_limit`],
/// [`SandboxBuilder::echo_output`]).
struct Console {
    pending: hostconsole::OutputQueue,
    /// Bytes each capture keeps between drains.
    limit: usize,
    /// Whether the output also goes to this process's stdout and stderr.
    echo: bool,
    /// Whether the guest may see its console as a terminal, where this
    /// process's stdio is one ([`AppSandbox::console_terminal`]).
    terminal: std::sync::atomic::AtomicBool,
    /// Standard output and standard error, in the order written.
    output: Mutex<Capture>,
    /// Standard error alone.
    stderr: Mutex<Capture>,
    /// Each stream's decoder (standard output, standard error), so a
    /// character one leaves cut short is not joined to the other's next
    /// write.
    decoders: Mutex<[GuestOutput; 2]>,
    /// Whether each stream's echo is its decoded text rather than its bytes
    /// (standard output, standard error): only for a Windows console, which
    /// takes nothing but UTF-8 (Rust's stdio refuses other bytes there), so
    /// there bytes that are not UTF-8, and a character the guest leaves cut
    /// short, read as U+FFFD, as in the captures.
    echo_text: [bool; 2],
}

impl Console {
    fn new(limit: usize, echo: bool, terminal: bool) -> Self {
        Self {
            pending: hostconsole::OutputQueue::default(),
            limit,
            echo,
            terminal: terminal.into(),
            output: Mutex::default(),
            stderr: Mutex::default(),
            decoders: Mutex::default(),
            echo_text: [Stream::Out, Stream::Err].map(|stream| {
                use std::io::IsTerminal;
                echo && cfg!(windows)
                    && match stream {
                        Stream::Out => std::io::stdout().is_terminal(),
                        Stream::Err => std::io::stderr().is_terminal(),
                    }
            }),
        }
    }

    /// Take `bytes` written to `stream` in: echo them, decode them as they
    /// come (see [`GuestOutput`]), and capture the text.  Echoed before they
    /// are decoded, so a failed echo (a closed pipe) leaves the decoder and
    /// both captures as they were, unless the echo is the decoded text
    /// ([`echo_text`](Self::echo_text)).
    fn write(&self, stream: Stream, bytes: Vec<u8>) {
        let echo_text = self.echo_text[stream as usize];
        if !echo_text {
            self.echo(stream, &bytes);
        }
        let text = self.decoders.lock().unwrap()[stream as usize].push_owned(bytes);
        if echo_text {
            self.echo(stream, text.as_bytes());
        }
        self.capture(stream, &text);
    }

    /// Echo `bytes`, written to `stream`, to this process's stdout or
    /// stderr as they are, flushed, unless echo is off.  [`write`](Self::write)
    /// passes the guest's bytes, not their decoded text, but for a text echo
    /// ([`echo_text`](Self::echo_text)): what a program writes need not be
    /// UTF-8 (`gzip -c`, `tar c`, an image), and a character split between
    /// two writes goes out whole once both have.  A failed write panics, as
    /// `print!` does, so `hluk run | head -1` ends when its reader does.
    /// A chunk that is UTF-8 on its own goes through `print!`/`eprint!`, so a
    /// test harness still captures it; only one that is not is written as
    /// bytes, past that capture: a test of such output runs the program, or
    /// itself, in a child.  Either way the same bytes reach the fd.
    fn echo(&self, stream: Stream, bytes: &[u8]) {
        use std::io::Write;
        if !self.echo || bytes.is_empty() {
            return;
        }
        match stream {
            Stream::Out => {
                let mut out = std::io::stdout().lock();
                match std::str::from_utf8(bytes) {
                    Ok(text) => {
                        print!("{text}");
                        out.flush()
                    }
                    Err(_) => out.write_all(bytes).and_then(|()| out.flush()),
                }
                .unwrap_or_else(|e| panic!("failed printing to stdout: {e}"));
            }
            // Unbuffered: nothing to flush.
            Stream::Err => match std::str::from_utf8(bytes) {
                Ok(text) => eprint!("{text}"),
                Err(_) => std::io::stderr()
                    .lock()
                    .write_all(bytes)
                    .unwrap_or_else(|e| panic!("failed printing to stderr: {e}")),
            },
        }
    }

    /// Keep `text`, written to `stream`, up to the limit: with the rest, and
    /// on its own for standard error.
    fn capture(&self, stream: Stream, text: &str) {
        if let Stream::Err = stream {
            self.stderr.lock().unwrap().push(text, self.limit);
        }
        self.output.lock().unwrap().push(text, self.limit);
    }

    /// End the output: a character either stream left cut short reads as
    /// U+FFFD in the captures, and in a text echo
    /// ([`echo_text`](Self::echo_text)); a byte echo already has its bytes.
    fn finish(&self) {
        for stream in [Stream::Out, Stream::Err] {
            let text = self.decoders.lock().unwrap()[stream as usize].finish();
            if self.echo_text[stream as usize] {
                self.echo(stream, text.as_bytes());
            }
            self.capture(stream, &text);
        }
    }

    /// Drop a character cut short, on a restore: the bytes held may be the
    /// discarded timeline's, and which they are is not known here, so a
    /// character the snapshot's own timeline left cut short is dropped too
    /// (its end, should the restored guest write it, reads as U+FFFD).
    fn forget(&self) {
        self.pending.clear();
        for decoder in self.decoders.lock().unwrap().iter_mut() {
            decoder.partial.clear();
        }
    }
}

impl Default for Console {
    fn default() -> Self {
        Self::new(usize::MAX, true, false)
    }
}

/// Lets a guest's stdin wait give up.  A counter: each [`cancel`](Self::cancel)
/// ends the waits in progress, and later reads wait as before; dropping the
/// owner ends every wait for good.
#[derive(Clone, Default)]
pub struct StdinCanceller(Arc<std::sync::atomic::AtomicU64>);

const STDIN_CLOSED: u64 = 1 << 63;

impl StdinCanceller {
    /// End each `ReadStdin` now waiting on a vCPU: the guest sees end of
    /// input.  Use it with the interrupt handle's `kill`, which cannot
    /// reach a host call that is waiting on this process's stdin.
    pub fn cancel(&self) {
        self.0.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }
}

/// The owner's half: raised for good on drop.
#[derive(Default)]
struct StdinCancel(StdinCanceller);

impl Drop for StdinCancel {
    fn drop(&mut self) {
        (self.0)
            .0
            .fetch_or(STDIN_CLOSED, std::sync::atomic::Ordering::AcqRel);
    }
}

/// Read what stdin has, waiting in short slices so a cancel ends the wait
/// (as EOF) instead of the call holding its vCPU for good.
///
/// Supported input: file descriptor 0 is read only by the sandbox.  Another
/// reader of the same descriptor can take the bytes between the readiness
/// check and the read, leaving this read blocked until more arrive; the
/// descriptor's flags are not changed to avoid that.
#[cfg(unix)]
fn read_stdin(cancel: &StdinCanceller) -> std::io::Result<Vec<u8>> {
    read_fd(&std::io::stdin(), cancel, 50_000_000)
}

#[cfg(unix)]
fn read_fd(
    fd: &impl std::os::fd::AsFd,
    cancel: &StdinCanceller,
    slice_ns: i64,
) -> std::io::Result<Vec<u8>> {
    use rustix::event::{PollFd, PollFlags, Timespec, poll};
    use std::sync::atomic::Ordering;
    let slice = Timespec {
        tv_sec: 0,
        tv_nsec: slice_ns as _,
    };
    let start = cancel.0.load(Ordering::Acquire);
    loop {
        let now = cancel.0.load(Ordering::Acquire);
        if now != start || now & STDIN_CLOSED != 0 {
            return Ok(Vec::new());
        }
        let mut fds = [PollFd::new(fd, PollFlags::IN)];
        match poll(&mut fds, Some(&slice)) {
            Ok(0) => continue,
            Ok(_) => {
                // The descriptor itself: std's buffered reader could hold
                // bytes the poll above would never report.
                let mut data = vec![0u8; 4096];
                let n = rustix::io::read(fd, &mut data)?;
                data.truncate(n);
                return Ok(data);
            }
            Err(rustix::io::Errno::INTR) => continue,
            Err(e) => return Err(e.into()),
        }
    }
}

#[cfg(not(unix))]
fn read_stdin(cancel: &StdinCanceller) -> std::io::Result<Vec<u8>> {
    use std::io::Read;
    if cancel.0.load(std::sync::atomic::Ordering::Acquire) & STDIN_CLOSED != 0 {
        return Ok(Vec::new());
    }
    let mut data = vec![0u8; 4096];
    let n = std::io::stdin().read(&mut data)?;
    data.truncate(n);
    Ok(data)
}

fn async_host_call_init(
    inbox: &async_calls::InboxMutex,
    version: u64,
) -> hyperlight_host::Result<u64> {
    if version != async_calls::VERSION {
        return Err(HyperlightError::Error(
            "incompatible async host-call ABI".into(),
        ));
    }
    inbox.lock().unwrap().negotiated = true;
    Ok(async_calls::VERSION)
}

/// Runtime parameters for the guest's host functions.
///
/// Built once during sandbox setup, then used to register identical
/// host functions for both the init and snapshot-restore paths.
///
/// The fields are internal — a caller receives a `GuestConfig` from
/// [`SandboxBuilder::boot`] and interacts with it through the
/// methods ([`set_env_vars`](Self::set_env_vars), [`take_stderr`](Self::take_stderr),
/// [`drain_output`](Self::drain_output)).
pub(crate) struct GuestConfig {
    cmdline: String,
    /// The guest's memory in bytes; `None` for a guest restored from a
    /// snapshot that did not record its size, which the snapshot's own
    /// layout sizes.
    scratch_size: Option<usize>,
    initrd_base: u64,
    initrd_size: u64,
    /// Host filesystem mounts.
    mounts: Vec<Mount>,
    /// The guest's output, captured by the HostWrite and HostWriteErr
    /// callbacks.
    console: Arc<Console>,
    /// NUL-separated KEY=VALUE pairs for guest env vars.
    env_str: Arc<Mutex<String>>,
    /// The guest's `/etc/resolv.conf`, written by the kernel at boot and on
    /// every restore; empty leaves the rootfs's own file in place.
    resolv_conf: Arc<Mutex<String>>,
    /// Host networking state (disabled when no policy or listen ports are
    /// configured).  Shared across `net_*`, async batches, inter-step
    /// readiness waits, and external-resource quiescence checks.
    net: Arc<hostnet::Net>,
    /// Host filesystem state and open-handle / in-flight accounting.
    hostfs: Arc<hostfs::HostFs>,
    /// Events from the guest's last entry, in order; shared with the event
    /// host functions, which push, and drained by [`absorb`](Self::absorb).
    events: Arc<Mutex<Vec<Event>>>,
    /// What the call in flight returned (with `CallDone`), taken by
    /// [`AppSandbox::take_result`]; cleared when a call is submitted.
    result: Arc<Mutex<Option<Vec<u8>>>>,
    /// The embedder's functions, served through `HostCall`.
    host_functions: HostFunctionTable,
    async_inbox: Arc<async_calls::InboxMutex>,
    async_calls: Arc<async_calls::PendingCalls>,
    halt_failed: std::sync::atomic::AtomicBool,
    /// What those events add up to.
    guest: Mutex<Guest>,
    /// Where this sandbox's time goes (off unless asked for).
    profile: Arc<profile::Profile>,
    /// Ends a `ReadStdin` wait, which would otherwise hold its vCPU while
    /// nothing arrives; set when the config is dropped.
    stdin_cancel: StdinCancel,
    /// The environment's version, sent with every call (see
    /// [`next_env_version`]): new when it changes, and on every restore.
    env_version: std::sync::atomic::AtomicU64,
}

impl GuestConfig {
    /// Assemble a config; `register` must be called on the sandbox next.
    #[allow(clippy::too_many_arguments)]
    fn new(
        cmdline: String,
        scratch_size: Option<usize>,
        initrd_base: u64,
        initrd_size: u64,
        mounts: Vec<Mount>,
        network: Option<NetworkPolicy>,
        listen_ports: Option<ListenPorts>,
        listen_redirect: Option<IpAddr>,
    ) -> Self {
        // Networking is opt-in: no policy, no host sockets and nothing for
        // the inter-step wait to watch (the `net_*` functions still exist,
        // refusing; see `register`).  Ports to listen on are an opt-in of
        // their own, for inbound only: the guest may serve on them but
        // reach nothing, as under an allow list that lists nothing.
        let network = network.or_else(|| {
            listen_ports
                .as_ref()
                .map(|_| NetworkPolicy::AllowList(AllowList::empty()))
        });
        let net = match network {
            Some(policy) => Arc::new(
                hostnet::Net::new(policy, listen_ports).with_listen_redirect(listen_redirect),
            ),
            None => Arc::new(hostnet::Net::disabled()),
        };
        let async_inbox = async_calls::new_shared_inbox();
        let async_calls = Arc::new(async_calls::PendingCalls::new(async_inbox.clone()));
        Self {
            cmdline,
            scratch_size,
            initrd_base,
            initrd_size,
            mounts,
            console: Arc::default(),
            env_str: Arc::new(Mutex::new(String::new())),
            resolv_conf: Arc::new(Mutex::new(String::new())),
            net,
            hostfs: Arc::new(hostfs::HostFs::new()),
            events: Arc::new(Mutex::new(Vec::new())),
            result: Arc::new(Mutex::new(None)),
            host_functions: HostFunctionTable::default(),
            async_inbox,
            async_calls,
            halt_failed: std::sync::atomic::AtomicBool::new(false),
            guest: Mutex::new(Guest::default()),
            profile: profile::Profile::new(),
            stdin_cancel: StdinCancel::default(),
            env_version: std::sync::atomic::AtomicU64::new(next_env_version()),
        }
    }

    /// The embedder's host functions; set before [`register`](Self::register).
    fn with_host_functions(mut self, table: HostFunctionTable) -> Self {
        self.host_functions = table;
        self
    }

    /// Where the guest's output goes; set before [`register`](Self::register).
    fn with_console(mut self, console: Console) -> Self {
        self.console = Arc::new(console);
        self
    }

    /// How much scratch memory to give the paging frame allocator (75%).
    fn paging_budget(&self) -> u64 {
        (self.scratch_size.unwrap_or(DEFAULT_SCRATCH_MB * MIB) as u64) * 3 / 4
    }

    /// Top of the exception stack in guest virtual address space.
    fn exn_stack_top(&self) -> u64 {
        hyperlight_common::layout::SCRATCH_TOP_GVA as u64
            - hyperlight_common::layout::SCRATCH_TOP_EXN_STACK_OFFSET
            + 1
    }

    /// Set environment variables to pass to the guest.
    ///
    /// For env that should be present from the guest's first dispatch,
    /// prefer [`SandboxBuilder::env`], which applies these before the guest
    /// boots.  This setter updates the environment for subsequent `run()`
    /// dispatches: each dispatch calls `hl_env_refresh()`, which re-queries
    /// the host and sets each returned variable that changed.
    ///
    /// **Caveat — full replace, not merge**: This replaces the entire
    /// env var set, not merging with the previous one.  The Python
    /// drivers unset a variable removed from the host side; the others'
    /// `hl_env_refresh()` only sets variables, never unsets them, so
    /// there stale variables from earlier dispatches linger until the
    /// guest is restored from a snapshot.
    ///
    /// ```no_run
    /// # use hyperlight_unikraft::SandboxBuilder;
    /// let sandbox = SandboxBuilder::from_initrd("rootfs/python.cpio").boot().unwrap();
    /// sandbox.set_env_vars(&[("MY_VAR", "hello"), ("DEBUG", "1")]);
    /// // the next sandbox.run(…) observes them
    /// ```
    pub fn set_env_vars(&self, vars: &[(&str, &str)]) {
        let mut s = String::new();
        // A name given twice (a project's and a run's): the last wins, and
        // the guest is told it once.
        let last = |i: usize, k: &str| !vars[i + 1..].iter().any(|(later, _)| *later == k);
        for (_, (k, v)) in vars.iter().enumerate().filter(|(i, (k, _))| last(*i, k)) {
            s.push_str(k);
            s.push('=');
            s.push_str(v);
            s.push('\0');
        }
        *self.env_str.lock().unwrap() = s;
        self.env_version
            .store(next_env_version(), std::sync::atomic::Ordering::Relaxed);
    }

    fn env_version(&self) -> u64 {
        self.env_version.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The resolver configuration the kernel writes as the guest's
    /// `/etc/resolv.conf`: at boot, and again on every restore, so a
    /// snapshot taken elsewhere resolves names where it now runs.  Empty
    /// leaves the rootfs's own file in place.
    ///
    /// glibc's parallel A and AAAA queries do not work through the socket
    /// layer, so `options single-request` is added unless the caller set
    /// an options line of their own that has it.
    fn set_resolv_conf(&self, content: &str) {
        *self.resolv_conf.lock().unwrap() = with_single_request(content);
    }

    /// Take the captured guest output, clearing it and the standard-error
    /// capture, so a caller that never drains standard error does not
    /// grow it.
    pub fn take_output(&self) -> CapturedOutput {
        self.console.stderr.lock().unwrap().take();
        self.console.output.lock().unwrap().take()
    }

    /// Take the captured guest standard error, clearing it.
    pub fn take_stderr(&self) -> CapturedOutput {
        self.console.stderr.lock().unwrap().take()
    }

    /// Drain captured guest output: [`take_output`](Self::take_output)'s
    /// text.
    pub fn drain_output(&self) -> String {
        self.take_output().text
    }

    /// The write host function for `stream`: the guest's bytes, echoed and
    /// captured up to the limit (see [`Console::write`]) — standard error
    /// both with the rest and on its own.  The guest is told all of its
    /// bytes were written, kept or not.
    fn write_host_function(
        &self,
        stream: Stream,
    ) -> impl Fn(Vec<u8>) -> hyperlight_host::Result<i32> + Send + Sync + 'static {
        let prof = self.profile.clone();
        let console = self.console.clone();
        let name = stream.host_function();
        move |bytes: Vec<u8>| {
            let _profile = prof.host(name);
            let written = bytes.len() as i32;
            console.write(stream, bytes);
            Ok(written)
        }
    }

    /// Register `stream`'s write host function, name and closure from the
    /// one value so they cannot disagree.
    fn register_write(&self, target: &mut impl Registerable, stream: Stream) -> Result<()> {
        target.register_host_function(stream.host_function(), self.write_host_function(stream))?;
        Ok(())
    }

    /// Register host functions on any [`Registerable`] target.
    ///
    /// Both a boot and a snapshot restore register into a `HostFunctions`
    /// that the VM builder takes.
    pub fn register(&self, target: &mut impl Registerable) -> Result<()> {
        // Guest console output, uncolored (Hyperlight's own HostPrint wraps
        // it in green ANSI), and captured for programmatic access.
        self.register_write(target, Stream::Out)?;

        // Hyperlight registers a HostPrint of its own, which this kernel
        // does not call; one that another guest or driver might is taken as
        // standard output, so it is captured and echoed like the rest
        // rather than printed in green past `echo_output(false)`.
        // Through the same decoder, so it lands in order with HostWrite
        // (and is timed as HostWrite by `--profile`).
        let write = self.write_host_function(Stream::Out);
        target.register_host_function(
            "HostPrint",
            move |msg: String| -> hyperlight_host::Result<i32> { write(msg.into_bytes()) },
        )?;

        self.register_write(target, Stream::Err)?;

        let cmdline = self.cmdline.clone();
        let prof = self.profile.clone();
        target.register_host_function(
            "GetCmdLine",
            move || -> hyperlight_host::Result<String> {
                let _profile = prof.host("GetCmdLine");
                Ok(cmdline.clone())
            },
        )?;

        // The mount table this host serves.  A restored guest makes its own
        // match on `resume`; a fresh guest boots with the same list from its
        // cmdline.
        let fstab = fstab_entries(&self.mounts)?;
        let mounts = fstab.clone();
        let prof = self.profile.clone();
        target.register_host_function(
            "GetMounts",
            move || -> hyperlight_host::Result<String> {
                let _profile = prof.host("GetMounts");
                Ok(mounts.clone())
            },
        )?;

        let budget = self.paging_budget();
        let prof = self.profile.clone();
        target.register_host_function(
            "GetPagingBudget",
            move || -> hyperlight_host::Result<u64> {
                let _profile = prof.host("GetPagingBudget");
                Ok(budget)
            },
        )?;

        let base = self.initrd_base;
        let prof = self.profile.clone();
        target.register_host_function(
            "GetInitrdBase",
            move || -> hyperlight_host::Result<u64> {
                let _profile = prof.host("GetInitrdBase");
                Ok(base)
            },
        )?;

        let size = self.initrd_size;
        let prof = self.profile.clone();
        target.register_host_function(
            "GetInitrdSize",
            move || -> hyperlight_host::Result<u64> {
                let _profile = prof.host("GetInitrdSize");
                Ok(size)
            },
        )?;

        let est = self.exn_stack_top();
        let prof = self.profile.clone();
        target.register_host_function(
            "GetExnStackTop",
            move || -> hyperlight_host::Result<u64> {
                let _profile = prof.host("GetExnStackTop");
                Ok(est)
            },
        )?;

        let prof = self.profile.clone();
        target.register_host_function(
            "GetWallClockNs",
            move || -> hyperlight_host::Result<u64> {
                let _profile = prof.host("GetWallClockNs");
                Ok(wall_clock_ns())
            },
        )?;

        // The guest's clock is the TSC, whose frequency KVM does not tell
        // it (no CPUID.15H, no hypervisor leaf); without this it assumes
        // 2.5 GHz and its clock runs fast or slow by the difference.
        let prof = self.profile.clone();
        target.register_host_function("GetTscHz", move || -> hyperlight_host::Result<u64> {
            let _profile = prof.host("GetTscHz");
            Ok(host_tsc_hz())
        })?;

        // Entropy for the guest's CSPRNG where the CPU has no generator the
        // kernel can use (arm64 without FEAT_RNG).  The guest asks at boot
        // and again when it reseeds after a restore, so clones diverge.
        let prof = self.profile.clone();
        target.register_host_function(
            "GetRandomBytes",
            move |len: u64| -> hyperlight_host::Result<Vec<u8>> {
                let _profile = prof.host("GetRandomBytes");
                let mut buf = vec![0u8; len.min(RANDOM_BYTES_MAX) as usize];
                getrandom::fill(&mut buf)
                    .map_err(|e| hyperlight_host::new_error!("host entropy unavailable: {}", e))?;
                Ok(buf)
            },
        )?;

        let prof = self.profile.clone();
        target.register_host_function(
            "GetHostFsChunkSize",
            move || -> hyperlight_host::Result<u64> {
                let _profile = prof.host("GetHostFsChunkSize");
                Ok(hostfs::CHUNK as u64)
            },
        )?;

        // ── Environment variables ─────────────────────────────────
        let env_str = self.env_str.clone();
        let prof = self.profile.clone();
        target.register_host_function(
            "GetEnvVars",
            move || -> hyperlight_host::Result<String> {
                let _profile = prof.host("GetEnvVars");
                Ok(env_str.lock().unwrap().clone())
            },
        )?;

        // ── Resume state ──────────────────────────────────────────
        // What a restored guest asks its new host for on `resume`, in one
        // exit rather than three: the wall clock (u64 ns), then the mount
        // table and the resolver configuration, each a u32 length and its
        // bytes, as GetMounts and GetResolvConf answer them.
        let mounts = fstab;
        let resolv_conf = self.resolv_conf.clone();
        let prof = self.profile.clone();
        target.register_host_function(
            "GetResumeState",
            move || -> hyperlight_host::Result<Vec<u8>> {
                let _profile = prof.host("GetResumeState");
                // The same answers GetWallClockNs, GetMounts and
                // GetResolvConf give, one exit for all three.
                let resolv = resolv_conf.lock().unwrap();
                let mut state = Vec::with_capacity(16 + mounts.len() + resolv.len());
                state.extend_from_slice(&wall_clock_ns().to_le_bytes());
                for part in [mounts.as_bytes(), resolv.as_bytes()] {
                    state.extend_from_slice(&(part.len() as u32).to_le_bytes());
                    state.extend_from_slice(part);
                }
                Ok(state)
            },
        )?;

        // ── Resolver configuration ────────────────────────────────
        let resolv_conf = self.resolv_conf.clone();
        let prof = self.profile.clone();
        target.register_host_function(
            "GetResolvConf",
            move || -> hyperlight_host::Result<String> {
                let _profile = prof.host("GetResolvConf");
                Ok(resolv_conf.lock().unwrap().clone())
            },
        )?;

        // ── Stdin ─────────────────────────────────────────────────
        // Bytes, as stdin has them: a read can end inside a character, and
        // what is piped in need not be text.
        let prof = self.profile.clone();
        let cancel = self.stdin_cancel.0.clone();
        target.register_host_function(
            "ReadStdin",
            move || -> hyperlight_host::Result<Vec<u8>> {
                let _profile = prof.host("ReadStdin");
                read_stdin(&cancel)
                    .map_err(|error| hyperlight_host::new_error!("stdin read failed: {}", error))
            },
        )?;

        // ── Terminal ──────────────────────────────────────────────
        // Whether the guest's console is a terminal, which programs ask
        // (isatty) to choose colours, prompts and buffering.  Stream 0 is
        // its input and output, one file in the guest: a terminal only
        // where this process's stdin is one and the output reaches one.
        // Stream 1 is its standard error.  Never before the embedder says
        // ([`AppSandbox::console_terminal`]), and asked each time, so a
        // restored guest answers for the run that restored it.
        let console = self.console.clone();
        let prof = self.profile.clone();
        target.register_host_function(
            "ConsoleIsTerminal",
            move |stream: i32| -> hyperlight_host::Result<i32> {
                let _profile = prof.host("ConsoleIsTerminal");
                Ok(hostconsole::is_terminal(&console, stream))
            },
        )?;

        // ── Cooperative step ──────────────────────────────────────
        // The guest reports through named host functions, one fact each.
        // They are only recorded here, in order; `absorb` reads them once
        // the entry has halted.
        let events = self.events.clone();
        let prof = self.profile.clone();
        let result = self.result.clone();
        target.register_host_function(
            "Yield",
            move |ns: u64,
                  flags: i32,
                  status: i32,
                  bytes: Vec<u8>|
                  -> hyperlight_host::Result<i32> {
                let _profile = prof.host("Yield");
                Self::record_yield(&events, &result, ns, flags, status, bytes)
                    .map_err(|error| HyperlightError::Error(error.to_string()))?;
                Ok(0)
            },
        )?;
        let events = self.events.clone();
        let prof = self.profile.clone();
        target.register_host_function("DriverReady", move || -> hyperlight_host::Result<i32> {
            let _profile = prof.host("DriverReady");
            events.lock().unwrap().push(Event::DriverReady);
            Ok(0)
        })?;
        let events = self.events.clone();
        let prof = self.profile.clone();
        target.register_host_function("CallStarted", move || -> hyperlight_host::Result<i32> {
            let _profile = prof.host("CallStarted");
            events.lock().unwrap().push(Event::CallStarted);
            Ok(0)
        })?;
        // The call returned: its status, and what it returned (empty:
        // nothing), in one exit.
        let events = self.events.clone();
        let result = self.result.clone();
        let prof = self.profile.clone();
        target.register_host_function(
            "CallDone",
            move |status: i32, bytes: Vec<u8>| -> hyperlight_host::Result<i32> {
                let _profile = prof.host("CallDone");
                if !bytes.is_empty() {
                    *result.lock().unwrap() = Some(bytes);
                }
                let done = if status == 0 {
                    Yield::CallDone
                } else {
                    Yield::CallFailed { status }
                };
                events.lock().unwrap().push(Event::Outcome(done));
                Ok(0)
            },
        )?;
        // The embedder's functions, all behind one name: the kernel
        // forwards a driver's HLCALL_IOC_HOSTCALL here as it is.
        let table = self.host_functions.clone();
        let inbox = self.async_inbox.clone();
        let prof = self.profile.clone();
        target.register_host_function(
            "HostCall",
            move |name: String, args: Vec<u8>| -> hyperlight_host::Result<Vec<u8>> {
                let _profile = prof.host("HostCall");
                Ok(dispatch_host_call(&table, &inbox, &name, &args))
            },
        )?;
        let inbox = self.async_inbox.clone();
        target.register_host_function(
            "AsyncHostCallInit",
            move |version: u64| -> hyperlight_host::Result<u64> {
                async_host_call_init(&inbox, version)
            },
        )?;
        let filesystem = hostfs::register(
            &self.hostfs,
            target,
            &self.mounts,
            &self.profile,
            &self.async_inbox,
        )?;
        let table = self.host_functions.clone();
        let inbox = self.async_inbox.clone();
        let net = self.net.clone();
        let prof = self.profile.clone();
        let console = self.console.clone();
        target.register_host_function(
            "AsyncHostCallBatch",
            move |bytes: Vec<u8>| -> hyperlight_host::Result<Vec<u8>> {
                let _profile = prof.host("AsyncHostCallBatch");
                async_batch::submit(
                    &bytes,
                    &table,
                    &net,
                    &inbox,
                    &filesystem,
                    &console,
                    &prof,
                    false,
                )
                .map_err(|error| HyperlightError::Error(error.to_string()))
            },
        )?;
        let calls = self.async_calls.clone();
        let prof = self.profile.clone();
        target.register_host_function(
            "AsyncHostCallPoll",
            crate::concurrent_host_fn!(move || -> hyperlight_host::Result<Vec<u8>> {
                let _profile = prof.host("AsyncHostCallPoll");
                calls.poll_host_call().map_err(HyperlightError::Error)
            }),
        )?;
        let events = self.events.clone();
        let prof = self.profile.clone();
        target.register_host_function(
            "CallRejected",
            move || -> hyperlight_host::Result<i32> {
                let _profile = prof.host("CallRejected");
                events.lock().unwrap().push(Event::CallRejected);
                Ok(0)
            },
        )?;
        let events = self.events.clone();
        let prof = self.profile.clone();
        let console = self.console.clone();
        target.register_host_function(
            "Exited",
            move |status: i32| -> hyperlight_host::Result<i32> {
                let _profile = prof.host("Exited");
                // Nothing will finish a character the process left cut short.
                console.finish();
                events
                    .lock()
                    .unwrap()
                    .push(Event::Outcome(Yield::Exited { status }));
                Ok(0)
            },
        )?;

        // The `fs_*` and `net_*` functions are registered on every path, so
        // a restore offers every host function the snapshot's guest can
        // call.  Without a policy the network refuses every `socket()`, so
        // a guest saved under one and restored without it has its sockets
        // die on resume, and one saved without and restored under one gets
        // to use the network.
        hostnet::register(target, &self.net, &self.profile, &self.async_inbox)?;

        Ok(())
    }

    // ── Cooperative step (driven by AppSandbox) ─────────────────────

    /// Whether a runtime driver is serving named calls, per what the
    /// guest has said.
    fn has_driver(&self) -> bool {
        self.guest.lock().unwrap().has_driver
    }

    /// Whether the guest is serving a named call, per what it has said.
    fn call_in_flight(&self) -> bool {
        self.guest.lock().unwrap().call_in_flight
    }

    /// The guest's next timer, from its last `Yield`.
    fn next_wakeup_at(&self) -> Option<Instant> {
        self.guest.lock().unwrap().next_wakeup_at
    }

    /// One VM entry: call `name`, then read what the guest said during it.
    /// The guest runs its scheduler until every thread is blocked and
    /// halts; see [`absorb`](Self::absorb) for how the events reduce.
    fn enter<Args>(&self, sandbox: &mut Sandbox, name: &str, args: Args) -> Result<Yield>
    where
        Args: hyperlight_host::func::ValueTuple,
    {
        #[cfg(not(loom))]
        {
            self.enter_with_reactor(sandbox, None, name, args)
        }
        #[cfg(loom)]
        {
            self.enter_core(sandbox, name, args)
        }
    }

    #[cfg(not(loom))]
    fn enter_with_reactor<Args>(
        &self,
        sandbox: &mut Sandbox,
        reactor: Option<&async_calls::SmpReactor>,
        name: &str,
        args: Args,
    ) -> Result<Yield>
    where
        Args: hyperlight_host::func::ValueTuple,
    {
        // An entry starts with an empty inbox: a previous one that failed
        // in the hypervisor may have left events behind.
        self.events.lock().unwrap().clear();
        self.net.ack_all_ring_irqs();
        let report_res = {
            let _reactor_guard = reactor.map(|r| r.arm_step(Arc::new(sandbox.smp_wake_handle())));
            self.profile
                .entry(name, || sandbox.call::<Vec<u8>>(name, args))
        };
        if report_res.is_ok() {
            let _ = sandbox.pump_stopped_net_rings(&self.net, reactor.is_some());
        }
        let report = match report_res {
            Ok(report) => {
                if name == "step_async" {
                    use crate::async_calls::SharedInboxExt;
                    self.async_inbox.retire_in_flight_step();
                }
                report
            }
            Err(e) => {
                let reactor_err = if reactor.is_some() {
                    self.async_calls.take_error()
                } else {
                    None
                };
                // A guest stopped short (an abort, a crash, a cancel) poisons
                // the sandbox: its timeline ends here, and any pending async
                // calls or cut-short console character end with it.  A call
                // refused before the guest ran (too large for H2G, say) leaves
                // it going, and both intact.
                self.finish_entry_error(
                    sandbox.status().is_poisoned() || sandbox.status().is_unrecoverable(),
                );
                if let Some(err) = reactor_err {
                    return Err(Error::Wait(err));
                }
                return Err(e.into());
            }
        };
        if !report.is_empty()
            && let Err(error) = self.accept_halt_report(&report)
        {
            self.halt_failed
                .store(true, std::sync::atomic::Ordering::Relaxed);
            self.async_calls.clear();
            self.console.finish();
            return Err(Error::Wait(std::io::Error::other(error.to_string())));
        }
        let yielded = self.absorb()?;
        debug!(?yielded, name, "entry");
        Ok(yielded)
    }

    #[cfg(loom)]
    fn enter_core<Args>(&self, sandbox: &mut Sandbox, name: &str, args: Args) -> Result<Yield>
    where
        Args: hyperlight_host::func::ValueTuple,
    {
        self.events.lock().unwrap().clear();
        let report = match self
            .profile
            .entry(name, || sandbox.call::<Vec<u8>>(name, args))
        {
            Ok(report) => {
                if name == "step_async" {
                    use crate::async_calls::SharedInboxExt;
                    self.async_inbox.retire_in_flight_step();
                }
                report
            }
            Err(e) => {
                self.finish_entry_error(
                    sandbox.status().is_poisoned() || sandbox.status().is_unrecoverable(),
                );
                return Err(e.into());
            }
        };
        if !report.is_empty()
            && let Err(error) = self.accept_halt_report(&report)
        {
            self.halt_failed
                .store(true, std::sync::atomic::Ordering::Relaxed);
            self.async_calls.clear();
            self.console.finish();
            return Err(Error::Wait(std::io::Error::other(error.to_string())));
        }
        let yielded = self.absorb()?;
        debug!(?yielded, name, "entry");
        Ok(yielded)
    }

    fn finish_entry_error(&self, terminal_timeline: bool) {
        if terminal_timeline {
            self.async_calls.clear();
            self.net.detach_all_rings();
            self.console.finish();
        }
    }

    fn record_yield(
        events: &Mutex<Vec<Event>>,
        result: &Mutex<Option<Vec<u8>>>,
        ns: u64,
        flags: i32,
        status: i32,
        bytes: Vec<u8>,
    ) -> anyhow::Result<()> {
        let until = if ns == 0 {
            None
        } else {
            Some(
                Instant::now()
                    .checked_add(Duration::from_nanos(ns))
                    .ok_or_else(|| anyhow::anyhow!("guest deadline out of range"))?,
            )
        };
        let mut events = events.lock().unwrap();
        if flags & YIELD_CALL_STARTED != 0 {
            events.push(Event::CallStarted);
        }
        if flags & YIELD_CALL_DONE != 0 {
            if !bytes.is_empty() {
                *result.lock().unwrap() = Some(bytes);
            }
            events.push(Event::Outcome(if status == 0 {
                Yield::CallDone
            } else {
                Yield::CallFailed { status }
            }));
        }
        events.push(Event::Outcome(Yield::Blocked { until }));
        Ok(())
    }

    fn accept_halt_report(&self, bytes: &[u8]) -> anyhow::Result<()> {
        let report = async_batch::HaltReport::decode(bytes)?;
        self.async_inbox
            .lock()
            .unwrap()
            .check_guest_ids(&report.ids)
            .map_err(anyhow::Error::msg)?;
        // Anchor the deadline before preparing host operations.
        Self::record_yield(
            &self.events,
            &self.result,
            report.ns,
            report.flags,
            report.status,
            report.result.to_vec(),
        )?;
        if !report.batch.is_empty() {
            let filesystem = self.hostfs.batch_functions();
            let net = self.net.clone();
            let ids = self.profile.time("halt submissions", || {
                async_batch::submit(
                    report.batch,
                    &self.host_functions,
                    &net,
                    &self.async_inbox,
                    &filesystem,
                    &self.console,
                    &self.profile,
                    true,
                )
            })?;
            let mut inbox = self.async_inbox.lock().unwrap();
            for (record, guest_id) in ids.as_chunks::<12>().0.iter().zip(report.ids) {
                let id = u64::from_le_bytes(record[..8].try_into()?);
                inbox.bind_guest_id(id, guest_id);
            }
        }
        Ok(())
    }

    /// Take the events of the entry that just halted, in order, fold them
    /// into the standing picture of the guest, and reduce them to what the
    /// entry amounts to: a terminal event (the call returned, the process
    /// ended) wins; else a `Yield` means a boundary was reached.  A halt
    /// with neither is an error: every kernel on this platform reports one
    /// or the other, so silence is a kernel that is not one of ours or a
    /// dispatch that failed.  A rejected call is an error too: nothing in
    /// the guest could run it.
    fn absorb(&self) -> Result<Yield> {
        let events = std::mem::take(&mut *self.events.lock().unwrap());
        let mut guest = self.guest.lock().unwrap();
        let mut terminal = None;
        let mut boundary = None;
        let mut rejected = false;

        guest.next_wakeup_at = None;
        for event in events {
            match event {
                Event::Outcome(Yield::Blocked { until }) => {
                    guest.next_wakeup_at = until;
                    boundary = Some(Yield::Blocked { until });
                }
                Event::Outcome(Yield::Exited { status }) => {
                    terminal = Some(Yield::Exited { status });
                }
                Event::Outcome(done @ (Yield::CallDone | Yield::CallFailed { .. })) => {
                    guest.call_in_flight = false;
                    // A failed call's result, should a driver send one, is
                    // not the call's.
                    if matches!(done, Yield::CallFailed { .. }) {
                        *self.result.lock().unwrap() = None;
                    }
                    terminal = Some(done);
                }
                Event::DriverReady => guest.has_driver = true,
                Event::CallStarted => guest.call_in_flight = true,
                Event::CallRejected => rejected = true,
            }
        }
        if rejected {
            return Err(Error::CallRejected);
        }
        terminal.or(boundary).ok_or(Error::GuestSilent)
    }

    /// Forget everything heard: the guest state the picture described was
    /// just replaced by a restored snapshot.  The `resume` entry that
    /// follows has the guest say again what still holds.
    fn forget(&self) {
        self.events.lock().unwrap().clear();
        // A result from the timeline the restore discarded is not this one's,
        // nor is the start of a character it printed.
        *self.result.lock().unwrap() = None;
        self.console.forget();
        *self.guest.lock().unwrap() = Guest::default();
        // The kernel's copy of the environment is the snapshot's.
        self.env_version
            .store(next_env_version(), std::sync::atomic::Ordering::Relaxed);
    }

    /// Whether anything can make the guest runnable again: a pending
    /// timer, or a host socket that can still produce an event.  False
    /// means the guest is blocked for good: nothing the host watches, or
    /// could watch, will ever change its state.
    fn can_wake(&self) -> bool {
        self.next_wakeup_at().is_some() || self.net.has_waitable() || self.net.has_reactor_work()
    }

    /// True iff zero `HostFs` handles/in-flight ops, zero `SocketTable`
    /// descriptors/waiters, and zero pending asynchronous host calls exist.
    pub(crate) fn is_quiesced(&self) -> bool {
        self.hostfs.is_quiesced()
            && self.net.is_quiesced()
            && !self
                .async_inbox
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_pending()
    }

    /// Build the external-resource quiescence guard wired into `hyperlight_host::SandboxBuilder`.
    #[cfg_attr(
        not(any(
            all(test, not(loom)),
            all(
                feature = "smp",
                any(
                    all(target_os = "linux", target_arch = "x86_64"),
                    all(target_os = "windows", target_arch = "x86_64"),
                    all(target_os = "macos", target_arch = "aarch64")
                )
            )
        )),
        allow(dead_code)
    )]
    pub(crate) fn quiescence_guard(&self) -> Arc<dyn Fn() -> bool + Send + Sync> {
        let hostfs = self.hostfs.clone();
        let net = self.net.clone();
        let inbox = self.async_inbox.clone();
        Arc::new(move || {
            hostfs.is_quiesced()
                && net.is_quiesced()
                && !inbox.lock().unwrap_or_else(|e| e.into_inner()).is_pending()
        })
    }
}

// ── CPIO helpers (private) ─────────────────────────────────────────────

/// Scan a newc-format CPIO archive for a Hyperlight driver binary.
///
/// The initrd is a CPIO archive containing the guest's root filesystem.
/// This function walks entries looking for `usr/local/bin/hl_*` or
/// `usr/bin/hl_*` — the conventional path for Hyperlight driver binaries
/// (e.g. `hl_pydriver`, `hl_nodedriver`) — and returns the first match
/// as a guest-absolute path.
///
/// Used internally by [`SandboxBuilder::boot`] to auto-detect the entry
/// point so callers don't need to set one manually.
fn find_cpio_entry(path: &Path) -> Option<String> {
    scan_cpio_with(path, false).entry
}

/// The runtime driver a rootfs CPIO carries (`/usr/local/bin/hl_pydriver`,
/// …), the guest's entry point when none is named; `None` for an image
/// that runs a program of its own.
pub fn driver_entry(initrd: &Path) -> Option<String> {
    find_cpio_entry(initrd)
}

/// Read-ahead buffer size for [`scan_cpio_reader`]: skips directory entries and
/// small files in userspace via [`std::io::BufReader::seek_relative`] while
/// jumping over multi-megabyte binaries with a single OS seek.
const CPIO_SCAN_BUF_LEN: usize = 256 * 1024;
#[cfg(not(loom))]
const CPIO_CACHE_MIN_BYTES: u64 = 64 * 1024;
#[cfg(not(loom))]
const CPIO_CACHE_CAP: usize = 8;

/// What a single pass over a CPIO archive found.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct CpioScan {
    /// The driver entry point (`/usr/local/bin/hl_pydriver`), if any.
    entry: Option<String>,
    /// The runtime name from `etc/hluk-runtime`, if the image carries
    /// one.  Images that share a driver binary (the `agent` image and
    /// `python-shell` both use `hl_pywarmdriver`) write this file so
    /// [`default_scratch_mb`] sizes them correctly; without it, the
    /// driver-based fallback applies and the scratch hint fires when
    /// the rootfs outgrows that.
    runtime: Option<String>,
}

#[cfg(not(loom))]
#[derive(Clone, PartialEq, Eq)]
struct CpioCacheKey {
    path: PathBuf,
    len: u64,
    modified: std::time::SystemTime,
    #[cfg(unix)]
    dev_ino: (u64, u64),
}

#[cfg(not(loom))]
struct CachedCpioScan {
    key: CpioCacheKey,
    scan: CpioScan,
    scanned_runtime: bool,
}

#[cfg(not(loom))]
fn cpio_cache_key(path: &Path) -> Option<CpioCacheKey> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() < CPIO_CACHE_MIN_BYTES {
        return None;
    }
    let modified = meta.modified().ok()?;
    let path = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    #[cfg(unix)]
    let dev_ino = {
        use std::os::unix::fs::MetadataExt;
        (meta.dev(), meta.ino())
    };
    Some(CpioCacheKey {
        path,
        len: meta.len(),
        modified,
        #[cfg(unix)]
        dev_ino,
    })
}

/// Scan a CPIO archive in one pass for the driver entry point and (when
/// `need_runtime` is true) an optional `etc/hluk-runtime` marker file.
#[cfg(all(test, not(any(loom, hluk_loom))))]
fn scan_cpio(path: &Path) -> CpioScan {
    scan_cpio_with(path, true)
}

fn scan_cpio_with(path: &Path, need_runtime: bool) -> CpioScan {
    #[cfg(not(loom))]
    let cache_key = cpio_cache_key(path);
    #[cfg(not(loom))]
    if let Some(ref key) = cache_key {
        static CACHE: std::sync::OnceLock<Mutex<Vec<CachedCpioScan>>> = std::sync::OnceLock::new();
        let cache = CACHE.get_or_init(|| Mutex::new(Vec::with_capacity(CPIO_CACHE_CAP)));
        let mut entries = cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = entries
            .iter()
            .position(|e| e.key == *key && (e.scanned_runtime || !need_runtime))
        {
            let hit = entries.remove(pos);
            let out = hit.scan.clone();
            entries.push(hit);
            return out;
        }
        drop(entries);

        let Some(file) = File::open(path).ok() else {
            return CpioScan::default();
        };
        let mut reader = std::io::BufReader::with_capacity(CPIO_SCAN_BUF_LEN, file);
        let Some(scan) = scan_cpio_reader(&mut reader, need_runtime) else {
            return CpioScan::default();
        };
        let mut entries = cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = entries.iter().position(|e| e.key == *key) {
            let prev = entries.remove(pos);
            entries.push(CachedCpioScan {
                key: key.clone(),
                scan: CpioScan {
                    entry: scan.entry.clone().or(prev.scan.entry),
                    runtime: scan.runtime.clone().or(prev.scan.runtime),
                },
                scanned_runtime: prev.scanned_runtime || need_runtime,
            });
        } else {
            if entries.len() == CPIO_CACHE_CAP {
                entries.remove(0);
            }
            entries.push(CachedCpioScan {
                key: key.clone(),
                scan: scan.clone(),
                scanned_runtime: need_runtime,
            });
        }
        return scan;
    }

    let Some(file) = File::open(path).ok() else {
        return CpioScan::default();
    };
    let mut reader = std::io::BufReader::with_capacity(CPIO_SCAN_BUF_LEN, file);
    scan_cpio_reader(&mut reader, need_runtime).unwrap_or_default()
}

fn scan_cpio_reader<R: std::io::Read + Seek>(
    reader: &mut std::io::BufReader<R>,
    need_runtime: bool,
) -> Option<CpioScan> {
    let mut header = [0u8; 110];
    let mut stack_buf = [0u8; 512];
    let mut entry = None;
    let mut runtime = None;

    loop {
        if reader.read_exact(&mut header).is_err() {
            break;
        }

        let magic = std::str::from_utf8(&header[0..6]).ok()?;
        if magic != "070701" && magic != "070702" {
            break;
        }

        let namesize =
            u32::from_str_radix(std::str::from_utf8(&header[94..102]).ok()?, 16).ok()? as usize;
        if namesize == 0 || namesize > 4096 {
            return None;
        }
        let filesize = u64::from_str_radix(std::str::from_utf8(&header[54..62]).ok()?, 16).ok()?;

        let name_padding = (4 - ((110 + namesize) % 4)) % 4;
        let name_total = namesize.checked_add(name_padding)?;
        let mut heap_name = Vec::new();
        let name_slice: &mut [u8] = if name_total <= stack_buf.len() {
            &mut stack_buf[..name_total]
        } else {
            heap_name.resize(name_total, 0);
            &mut heap_name[..]
        };
        reader.read_exact(name_slice).ok()?;
        let name = std::str::from_utf8(&name_slice[..namesize])
            .ok()?
            .trim_end_matches('\0');

        if name == "TRAILER!!!" {
            break;
        }

        if entry.is_none()
            && (name.starts_with("usr/local/bin/hl_") || name.starts_with("usr/bin/hl_"))
        {
            entry = Some(format!("/{name}"));
            if !need_runtime {
                break;
            }
        }

        let data_padding = (4 - (filesize % 4)) % 4;

        // A rootfs may carry its runtime name so scratch memory can be
        // sized even when the driver binary is shared between images.
        if need_runtime && runtime.is_none() && name == "etc/hluk-runtime" && filesize < 64 {
            let total = (filesize + data_padding) as usize;
            if reader.read_exact(&mut stack_buf[..total]).is_ok() {
                if let Ok(s) = std::str::from_utf8(&stack_buf[..filesize as usize]) {
                    let s = s.trim();
                    if !s.is_empty() {
                        runtime = Some(s.to_string());
                    }
                }
                if entry.is_some() {
                    break;
                }
                continue;
            }
            break;
        }

        let skip = filesize.checked_add(data_padding)?;
        if skip > 0 {
            reader.seek_relative(i64::try_from(skip).ok()?).ok()?;
        }

        if entry.is_some() && (!need_runtime || runtime.is_some()) {
            break;
        }
    }

    Some(CpioScan { entry, runtime })
}

/// Resolve the entry point: explicit value → auto-detected from initrd → None.
#[cfg(all(test, not(any(loom, hluk_loom))))]
fn resolve_entry(entry: &Option<String>, initrd: &Option<PathBuf>) -> Option<String> {
    if let Some(e) = entry {
        return Some(e.clone());
    }
    if let Some(path) = initrd
        && let Some(detected) = find_cpio_entry(path)
    {
        info!(entry = %detected, "auto-detected driver entry point");
        return Some(detected);
    }
    None
}

// ── Public API ─────────────────────────────────────────────────────────

/// Mounts the kernel takes: its resume-time reconcile keeps this many
/// (`HOSTFS_RESUME_MOUNTS_MAX` in lib/hostfs).
pub const MOUNTS_MAX: usize = 32;

/// Bytes of `vfs.fstab` entries the kernel takes: its cmdline buffer holds
/// 4 KiB, less the program name, the entry point and the parameter's own
/// syntax; its resume-time list buffer is larger.
pub const FSTAB_ENTRIES_MAX: usize = 3584;

/// The guest's mount table for `mounts`, as `vfs.fstab` entries: one
/// hostfs entry per mount, whose source-device field is the mount's index
/// (hostfs routes host calls by it) and whose options make the mount
/// point and say whether the mount answers at once (a host directory's
/// does, a backend's may not).  A fresh guest reads them off its cmdline ([`fstab_arg`]); a
/// restored guest fetches them through `GetMounts` on its `resume` entry.
/// The list is unquoted: entries are separated by spaces and fields by
/// colons, so a guest path holding either is refused here, where the
/// error can say why.
fn fstab_entries(mounts: &[Mount]) -> Result<String> {
    let mut entries = String::new();
    for (i, m) in mounts.iter().enumerate() {
        let unfit = |c: char| c.is_whitespace() || matches!(c, ':' | '[' | ']');
        if !m.guest_path.starts_with('/') || m.guest_path.contains(unfit) {
            return Err(Error::MountPath {
                guest_path: m.guest_path.clone(),
            });
        }
        if i > 0 {
            entries.push(' ');
        }
        // Format: sdev:path:drv:flags:opts:ukopts.  flags: MNT_RDONLY is
        // 0x1.  ukopts: mkmp creates the mount point if missing.  No
        // quotes: uk_libparam does not strip them.
        let flags = if m.readonly { "0x1" } else { "0x0" };
        // opts: a host directory answers every call at once, so the guest
        // makes its calls for the mount without parking the calling thread
        // (hostfs_call_int() in the kernel says what parking would risk).
        // A backend may take its time: its mount's calls park.
        let opts = if m.backend.is_none() { "immediate" } else { "" };
        // Without trailing slashes, as the kernel keeps a mount point:
        // one with them would not match its own mount on a restore.
        let path = match m.guest_path.trim_end_matches('/') {
            "" => "/",
            path => path,
        };
        write!(entries, "{i}:{path}:hostfs:{flags}:{opts}:mkmp").unwrap();
    }
    if mounts.len() > MOUNTS_MAX || entries.len() > FSTAB_ENTRIES_MAX {
        return Err(Error::MountTable {
            mounts: mounts.len(),
            bytes: entries.len(),
        });
    }
    Ok(entries)
}

/// The kernel's `vfs.fstab` cmdline parameter for `mounts` (empty for
/// none): [`fstab_entries`] in the brackets uk_libparam expects.
fn fstab_arg(mounts: &[Mount]) -> Result<String> {
    let entries = fstab_entries(mounts)?;
    if entries.is_empty() {
        return Ok(entries);
    }
    Ok(format!(" vfs.fstab=[{entries}]"))
}

/// MiB to bytes, saturating: a size that overflows is larger than any
/// hyperlight accepts, so it is rejected as too big, against the maximum
/// memory size.
fn mb_to_bytes(mb: usize) -> usize {
    mb.saturating_mul(MIB)
}

/// The guest's command line and the state its host functions share.
#[allow(clippy::too_many_arguments)]
fn make_guest_config(
    entry: Option<&str>,
    scratch_size: usize,
    initrd_base: u64,
    initrd_size: u64,
    mounts: Vec<Mount>,
    network: Option<NetworkPolicy>,
    listen_ports: Option<ListenPorts>,
    listen_redirect: Option<IpAddr>,
    host_functions: HostFunctionTable,
    console: Console,
) -> Result<GuestConfig> {
    // Build the kernel command line.
    //
    // Unikraft's uklibparam parser requires a `--` separator between
    // kernel parameters (like vfs.fstab) and application arguments
    // (like the entry point path).  Without `--`, uklibparam skips
    // parsing entirely and cmdline parameters are silently ignored.
    //
    // Layout: <progname> [kernel params...] -- [entry point]
    let mut cmdline = "unikraft-hyperlight".to_string();

    cmdline.push_str(&fstab_arg(&mounts)?);

    // The `--` separator is needed whenever there are kernel params (like
    // vfs.fstab) before it, with or without an entry point: uklibparam
    // strips everything up to `--` and adjusts argv so the elfloader sees
    // the driver path at argv[1].  Without kernel params, skip `--` so
    // argv[1] is the path directly (uklibparam's scan returns 0 for a
    // leading `--` and skips adjustment).
    if !mounts.is_empty() {
        cmdline.push_str(" --");
    }
    if let Some(e) = entry {
        write!(cmdline, " {e}").unwrap();
    }

    Ok(GuestConfig::new(
        cmdline,
        Some(scratch_size),
        initrd_base,
        initrd_size,
        mounts,
        network,
        listen_ports,
        listen_redirect,
    )
    .with_host_functions(host_functions)
    .with_console(console))
}

#[cfg(all(
    feature = "smp",
    any(
        all(target_os = "linux", target_arch = "x86_64"),
        all(target_os = "windows", target_arch = "x86_64"),
        all(target_os = "macos", target_arch = "aarch64")
    )
))]
type SealedInitrdSlot = Option<SealedSmpInitrd>;
#[cfg(not(all(
    feature = "smp",
    any(
        all(target_os = "linux", target_arch = "x86_64"),
        all(target_os = "windows", target_arch = "x86_64"),
        all(target_os = "macos", target_arch = "aarch64")
    )
)))]
type SealedInitrdSlot = Option<std::convert::Infallible>;

fn sealed_initrd_orig_len(slot: &SealedInitrdSlot) -> Option<u64> {
    #[cfg(all(
        feature = "smp",
        any(
            all(target_os = "linux", target_arch = "x86_64"),
            all(target_os = "windows", target_arch = "x86_64"),
            all(target_os = "macos", target_arch = "aarch64")
        )
    ))]
    {
        slot.as_ref().map(|s| s.orig_len() as u64)
    }
    #[cfg(not(all(
        feature = "smp",
        any(
            all(target_os = "linux", target_arch = "x86_64"),
            all(target_os = "windows", target_arch = "x86_64"),
            all(target_os = "macos", target_arch = "aarch64")
        )
    )))]
    {
        match *slot {
            Some(never) => match never {},
            None => None,
        }
    }
}

fn apply_debug_options(
    builder: VmBuilder,
    guest_core_dump: Option<bool>,
    guest_debug_port: Option<u16>,
) -> VmBuilder {
    #[cfg(all(
        feature = "crashdump",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    let builder = match guest_core_dump {
        Some(enabled) => builder.guest_core_dump(enabled),
        None => builder,
    };
    #[cfg(not(all(
        feature = "crashdump",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )))]
    let _ = guest_core_dump;

    #[cfg(all(
        feature = "gdb",
        debug_assertions,
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    let builder = match guest_debug_port {
        Some(port) => {
            builder.guest_debug_info(hyperlight_host::sandbox::config::DebugInfo { port })
        }
        None => builder,
    };
    #[cfg(not(all(
        feature = "gdb",
        debug_assertions,
        any(target_arch = "x86_64", target_arch = "aarch64")
    )))]
    let _ = guest_debug_port;

    builder
}

#[cfg_attr(
    not(all(
        feature = "smp",
        any(
            all(target_os = "linux", target_arch = "x86_64"),
            all(target_os = "windows", target_arch = "x86_64"),
            all(target_os = "macos", target_arch = "aarch64")
        )
    )),
    allow(dead_code)
)]
struct SmpBuildSpec<'a> {
    kernel: &'a Option<PathBuf>,
    embedded_cpl0: bool,
    initrd: &'a Option<PathBuf>,
    expected_initrd_len: Option<u64>,
    sealed_initrd: SealedInitrdSlot,
    entry: &'a Option<String>,
    scratch_mb: usize,
    vcpus: u32,
    timeout: Duration,
    cpl0_syscalls: bool,
    stopped_move_profile: Option<StoppedMoveGuestProfile>,
    mounts: Vec<Mount>,
    network: Option<NetworkPolicy>,
    listen_ports: Option<ListenPorts>,
    listen_redirect: Option<IpAddr>,
    host_functions: HostFunctionTable,
    guest_log_level: Option<tracing::level_filters::LevelFilter>,
    guest_core_dump: Option<bool>,
    guest_debug_port: Option<u16>,
    console: Console,
}

#[cfg_attr(
    not(all(
        feature = "smp",
        any(
            all(target_os = "linux", target_arch = "x86_64"),
            all(target_os = "windows", target_arch = "x86_64"),
            all(target_os = "macos", target_arch = "aarch64")
        )
    )),
    allow(dead_code)
)]
enum SmpBuildMode {
    FreshBoot,
    RestorePaused {
        paused: hyperlight_host::PausedMachine,
        kvm_only: bool,
    },
}

#[cfg(all(
    feature = "smp",
    any(
        all(target_os = "linux", target_arch = "x86_64"),
        all(target_os = "windows", target_arch = "x86_64"),
        all(target_os = "macos", target_arch = "aarch64")
    )
))]
fn into_host_sealed_initrd(sealed: SealedSmpInitrd) -> hyperlight_host::SealedSmpInitrd {
    #[cfg(all(feature = "mshv", target_os = "linux", target_arch = "x86_64"))]
    match sealed {
        SealedSmpInitrd::Mshv(s) => hyperlight_host::SealedSmpInitrd::from(s),
        SealedSmpInitrd::Kvm(s) => hyperlight_host::SealedSmpInitrd::from(s),
    }
    #[cfg(not(all(feature = "mshv", target_os = "linux", target_arch = "x86_64")))]
    hyperlight_host::SealedSmpInitrd::from(sealed)
}

#[cfg(all(
    feature = "smp",
    any(
        all(target_os = "linux", target_arch = "x86_64"),
        all(target_os = "windows", target_arch = "x86_64"),
        all(target_os = "macos", target_arch = "aarch64")
    )
))]
fn build_or_restore_kvm_smp(
    spec: SmpBuildSpec<'_>,
    mode: SmpBuildMode,
    prepare: impl FnOnce(&GuestConfig),
) -> Result<(Sandbox, GuestConfig)> {
    match &mode {
        SmpBuildMode::RestorePaused { kvm_only: true, .. } if !kvm_stopped_move_supported() => {
            return Err(HyperlightError::NotSupported {
                reason: "stopped-machine live move requires x86-64 KVM split-irqchip SMP",
            }
            .into());
        }
        SmpBuildMode::RestorePaused {
            kvm_only: false, ..
        } => {
            let _ = expected_paused_backend_kind()?;
        }
        _ => {}
    }
    let scratch_size = mb_to_bytes(spec.scratch_mb);
    if matches!(mode, SmpBuildMode::FreshBoot) {
        info!(
            scratch_mb = spec.scratch_mb,
            vcpus = spec.vcpus,
            "guest memory"
        );
    }
    let sealed = match (spec.sealed_initrd, spec.initrd.as_deref()) {
        (Some(_), Some(_)) => {
            return Err(vcpus_error(
                spec.vcpus,
                "cannot combine initrd with sealed_smp_initrd",
            ));
        }
        (Some(sealed), None) => {
            check_smp_initrd_bounds(sealed.orig_len() as u64, spec.vcpus, SMP_INITRD_MAX)?;
            Some(sealed)
        }
        (None, Some(path)) => Some(seal_smp_initrd_file(
            path,
            spec.expected_initrd_len,
            spec.vcpus,
            SMP_INITRD_MAX,
        )?),
        (None, None) => None,
    };
    let (initrd_base, initrd_size) = match &sealed {
        Some(s) => {
            let len = s.orig_len() as u64;
            let base = smp_initrd_base(len)
                .ok_or_else(|| vcpus_error(spec.vcpus, "the initrd fits no SMP window"))?;
            (base, len)
        }
        None => (0, 0),
    };
    let config = make_guest_config(
        spec.entry.as_deref(),
        scratch_size,
        initrd_base,
        initrd_size,
        spec.mounts,
        spec.network,
        spec.listen_ports,
        spec.listen_redirect,
        spec.host_functions,
        spec.console,
    )?;
    prepare(&config);
    let mut functions = hyperlight_host::HostFunctions::default();
    config.register(&mut functions)?;
    let mut builder = match spec.kernel {
        Some(path) => VmBuilder::from_file(path),
        #[cfg(feature = "smp-embedded-guest")]
        None if spec.embedded_cpl0 => VmBuilder::from_bytes(SMP_CPL0_ELF),
        None => VmBuilder::from_bytes(KERNEL),
    };
    #[cfg(not(feature = "smp-embedded-guest"))]
    let _ = spec.embedded_cpl0;
    builder = apply_transport(builder.scratch_size(scratch_size));
    if let Some(level) = spec.guest_log_level {
        builder = builder.guest_log_level(level);
    }
    builder = apply_debug_options(builder, spec.guest_core_dump, spec.guest_debug_port);
    let builder = builder
        .host_functions(functions)
        .stopped_move_profile(
            spec.stopped_move_profile
                .unwrap_or_else(default_stopped_move_profile),
        )
        .external_resources_quiesced_guard(config.quiescence_guard())
        .num_vcpus(spec.vcpus)?;
    let initrd_arg = sealed.map(|s| (initrd_base, s));
    let sandbox = match mode {
        #[cfg(all(not(feature = "mshv"), target_os = "linux", target_arch = "x86_64"))]
        SmpBuildMode::RestorePaused {
            paused,
            kvm_only: true,
        } => builder.restore_paused_kvm_smp_with_sealed_initrd(
            paused,
            spec.timeout,
            initrd_arg,
            spec.cpl0_syscalls,
        )?,
        #[cfg(all(feature = "mshv", target_os = "linux", target_arch = "x86_64"))]
        SmpBuildMode::RestorePaused {
            paused,
            kvm_only: true,
        } => {
            let kvm_initrd = match initrd_arg {
                Some((_, SealedSmpInitrd::Mshv(_))) => {
                    return Err(HyperlightError::NotSupported {
                        reason: "stopped-machine live move requires x86-64 KVM split-irqchip SMP",
                    }
                    .into());
                }
                Some((base, SealedSmpInitrd::Kvm(s))) => Some((base, s)),
                None => None,
            };
            builder.restore_paused_kvm_smp_with_sealed_initrd(
                paused,
                spec.timeout,
                kvm_initrd,
                spec.cpl0_syscalls,
            )?
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        SmpBuildMode::RestorePaused { kvm_only: true, .. } => unreachable!("checked above"),
        SmpBuildMode::RestorePaused {
            paused,
            kvm_only: false,
        } => {
            let host_initrd = initrd_arg.map(|(base, s)| (base, into_host_sealed_initrd(s)));
            let host_cpl0 = if cfg!(target_arch = "aarch64") {
                false
            } else {
                spec.cpl0_syscalls
            };
            builder.restore_paused_smp_with_sealed_initrd(
                paused,
                spec.timeout,
                host_initrd,
                host_cpl0,
            )?
        }
        SmpBuildMode::FreshBoot => {
            #[cfg(all(not(feature = "mshv"), target_os = "linux", target_arch = "x86_64"))]
            let built = builder.build_kvm_smp_with_sealed_initrd(
                spec.timeout,
                initrd_arg,
                spec.cpl0_syscalls,
            );
            #[cfg(all(feature = "mshv", target_os = "linux", target_arch = "x86_64"))]
            let built = match initrd_arg {
                Some((base, SealedSmpInitrd::Mshv(s))) => builder
                    .build_mshv_smp_with_sealed_initrd(
                        spec.timeout,
                        Some((base, s)),
                        spec.cpl0_syscalls,
                    ),
                Some((base, SealedSmpInitrd::Kvm(s))) => builder.build_kvm_smp_with_sealed_initrd(
                    spec.timeout,
                    Some((base, s)),
                    spec.cpl0_syscalls,
                ),
                None if linux_mshv_active() => builder.build_mshv_smp_with_sealed_initrd(
                    spec.timeout,
                    None,
                    spec.cpl0_syscalls,
                ),
                None => {
                    builder.build_kvm_smp_with_sealed_initrd(spec.timeout, None, spec.cpl0_syscalls)
                }
            };
            #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
            let built = builder.build_whp_smp_with_sealed_initrd(
                spec.timeout,
                initrd_arg,
                spec.cpl0_syscalls,
            );
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            let built = {
                let _ = spec.cpl0_syscalls;
                builder.build_hvf_smp_with_sealed_initrd(spec.timeout, initrd_arg)
            };
            match built {
                Ok(sandbox) => {
                    debug!(cmdline = %config.cmdline, "SMP sandbox created");
                    sandbox
                }
                Err(e) => {
                    config.console.finish();
                    let output = config.take_output();
                    if !output.text.is_empty() || output.truncated() {
                        tracing::error!(
                            output = %output.text,
                            omitted = output.omitted,
                            "guest console output before the boot failure"
                        );
                    }
                    return Err(e.into());
                }
            }
        }
    };
    Ok((sandbox, config))
}

#[cfg(not(all(
    feature = "smp",
    any(
        all(target_os = "linux", target_arch = "x86_64"),
        all(target_os = "windows", target_arch = "x86_64"),
        all(target_os = "macos", target_arch = "aarch64")
    )
)))]
fn build_or_restore_kvm_smp(
    spec: SmpBuildSpec<'_>,
    mode: SmpBuildMode,
    _prepare: impl FnOnce(&GuestConfig),
) -> Result<(Sandbox, GuestConfig)> {
    match mode {
        SmpBuildMode::FreshBoot => Err(vcpus_error(spec.vcpus, "this build has no SMP backend")),
        SmpBuildMode::RestorePaused { kvm_only: true, .. } => Err(HyperlightError::NotSupported {
            reason: "stopped-machine live move requires x86-64 KVM split-irqchip SMP",
        }
        .into()),
        SmpBuildMode::RestorePaused {
            kvm_only: false, ..
        } => expected_paused_backend_kind().map(|_| unreachable!("non-SMP build")),
    }
}

/// Assemble the uninitialized sandbox and its [`GuestConfig`] from the
/// pieces a [`SandboxBuilder`] gathered.  `kernel` is `None` for the
/// embedded [`KERNEL`], `Some` for an external one; `initrd` is `None`
/// for a self-contained kernel that carries its own workload.
#[allow(clippy::too_many_arguments)]
fn assemble_sandbox(
    kernel: &Option<PathBuf>,
    initrd: &Option<PathBuf>,
    entry: &Option<String>,
    scratch_mb: usize,
    mounts: Vec<Mount>,
    network: Option<NetworkPolicy>,
    listen_ports: Option<ListenPorts>,
    listen_redirect: Option<IpAddr>,
    host_functions: HostFunctionTable,
    guest_log_level: Option<tracing::level_filters::LevelFilter>,
    guest_core_dump: Option<bool>,
    guest_debug_port: Option<u16>,
    console: Console,
) -> Result<(VmBuilder, GuestConfig)> {
    let scratch_size = mb_to_bytes(scratch_mb);
    info!(scratch_mb, "guest memory");
    let mut builder = match kernel {
        Some(path) => {
            info!(path = %path.display(), "booting external kernel (advanced)");
            VmBuilder::from_file(path)
        }
        None => VmBuilder::from_bytes(KERNEL),
    };
    builder = apply_transport(builder.scratch_size(scratch_size));
    if let Some(level) = guest_log_level {
        builder = builder.guest_log_level(level);
    }
    builder = apply_debug_options(builder, guest_core_dump, guest_debug_port);

    // Permit the guest to touch the MSRs the Unikraft kernel programs
    builder = apply_guest_msrs(builder)?;

    let (initrd_base, initrd_size) = if let Some(path) = initrd {
        // The builder maps the file when it builds the sandbox, and the
        // guest is told the size now: the file's, in host pages, as the
        // mapping covers it.  A file it cannot map fails the build, as
        // mapping it here did.
        builder = builder.mapped_file_cow(path, INITRD_MAP_BASE);
        let page = page_size::get() as u64;
        let size = std::fs::metadata(path).map_or(0, |m| m.len().div_ceil(page) * page);
        info!(
            path = %path.display(),
            size,
            gpa = format_args!("{INITRD_MAP_BASE:#x}"),
            "initrd to map at boot",
        );
        (INITRD_MAP_BASE, size)
    } else {
        (0, 0)
    };

    let config = make_guest_config(
        entry.as_deref(),
        scratch_size,
        initrd_base,
        initrd_size,
        mounts,
        network,
        listen_ports,
        listen_redirect,
        host_functions,
        console,
    )?;

    let mut host_funcs = HostFunctions::default();
    config.register(&mut host_funcs)?;
    let builder = builder.host_functions(host_funcs);

    debug!(cmdline = %config.cmdline, "sandbox created");

    Ok((builder, config))
}

/// Builds and boots a sandbox.
///
/// Pick a source — [`from_initrd`](Self::from_initrd) (a CPIO rootfs on the
/// embedded kernel, the usual case), [`from_kernel`](Self::from_kernel) (a
/// self-contained external kernel), or [`from_snapshot`](Self::from_snapshot)
/// (resume a saved guest) — chain the settings you need, then
/// [`boot`](Self::boot).  Everything but the source has a default, so
/// `SandboxBuilder::from_initrd(path).boot()` is a complete call.
///
/// [`boot`](Self::boot) brings the guest to a running state (evolving a fresh
/// guest, or restoring a snapshot) and hands back a [`AppSandbox`].
///
/// ```no_run
/// use hyperlight_unikraft::{SandboxBuilder, Mount, NetworkPolicy};
///
/// # #[tokio::main(flavor = "current_thread")]
/// # async fn main() -> hyperlight_unikraft::Result<()> {
/// let mut sandbox = SandboxBuilder::from_initrd("rootfs/python.cpio")
///     .scratch_mb(256)
///     .mount(Mount::ro("/data", "/mnt/data"))
///     .network(NetworkPolicy::AllowAll)
///     .env("GREETING", "hi")
///     .boot()?;
/// sandbox.run("import os; print(os.environ['GREETING'])").await?;
/// # Ok(())
/// # }
/// ```
pub struct SandboxBuilder {
    kernel: Option<PathBuf>,
    initrd: Option<PathBuf>,
    sealed_initrd: SealedInitrdSlot,
    entry: Option<String>,
    scratch_mb: Option<usize>,
    /// When set, [`boot`](Self::boot) restores this snapshot instead of
    /// booting a fresh guest; `kernel`/`initrd`/`entry`/`scratch_mb` are
    /// then an error (the snapshot carries them).
    snapshot: Option<Arc<Snapshot>>,
    mounts: Vec<Mount>,
    network: Option<NetworkPolicy>,
    listen_ports: Option<ListenPorts>,
    listen_redirect: Option<IpAddr>,
    env_vars: Vec<(String, String)>,
    resolv_conf: Option<String>,
    host_functions: std::collections::BTreeMap<String, RegisteredHostFunction>,
    profile: Option<bool>,
    output_limit: usize,
    echo_output: bool,
    console_terminal: bool,
    guest_log_level: Option<tracing::level_filters::LevelFilter>,
    guest_core_dump: Option<bool>,
    guest_debug_port: Option<u16>,
    on_interrupt_handle: Option<InterruptHandleHook>,
    vcpus: u32,
    smp_timeout: Duration,
    cpl0_syscalls: bool,
    stopped_move_profile: Option<StoppedMoveGuestProfile>,
    embedded_cpl0: bool,
}

// A builder is made on one thread and booted on another, or shared before
// the boot.
const _: () = {
    fn send_sync<T: Send + Sync>() {}
    let _ = send_sync::<SandboxBuilder>;
};

impl SandboxBuilder {
    /// A builder with no source and every setting at its default.
    fn empty() -> Self {
        Self {
            kernel: None,
            initrd: None,
            sealed_initrd: None,
            entry: None,
            scratch_mb: None,
            snapshot: None,
            mounts: Vec::new(),
            network: None,
            listen_ports: None,
            listen_redirect: None,
            env_vars: Vec::new(),
            resolv_conf: None,
            host_functions: std::collections::BTreeMap::new(),
            profile: None,
            output_limit: usize::MAX,
            echo_output: true,
            console_terminal: false,
            guest_log_level: None,
            guest_core_dump: None,
            guest_debug_port: None,
            on_interrupt_handle: None,
            vcpus: 1,
            smp_timeout: DEFAULT_SMP_TIMEOUT,
            cpl0_syscalls: false,
            stopped_move_profile: None,
            embedded_cpl0: false,
        }
    }

    /// Boot the embedded kernel with `path` — a CPIO archive — as the guest
    /// rootfs.  The usual entry point: the workload lives in the rootfs.
    pub fn from_initrd(path: impl Into<PathBuf>) -> Self {
        Self {
            initrd: Some(path.into()),
            ..Self::empty()
        }
    }

    /// Boot an external kernel that carries its own workload — a native
    /// app-in-kernel build, or a locally built `elfloader_hyperlight-<arch>`
    /// for kernel development.
    ///
    /// **Advanced.** The embedded kernel is the only combination this crate is
    /// tested against; an external kernel must match the ABI the host expects
    /// (entry ABI, load/base address, and the host-function set the drivers
    /// rely on) or the guest faults at boot.  Add an [`initrd`](Self::initrd)
    /// if the external kernel also wants a rootfs.
    pub fn from_kernel(path: impl Into<PathBuf>) -> Self {
        Self {
            kernel: Some(path.into()),
            ..Self::empty()
        }
    }

    /// Resume a guest from a saved snapshot instead of booting a fresh one.
    /// The snapshot carries the guest's cmdline/initrd/layout, so the
    /// kernel/initrd/entry/scratch settings do not apply here.
    ///
    /// The guest re-establishes its own host sockets on its first step: a
    /// listener is bound again (its port must be in this sandbox's
    /// [`listen_ports`](Self::listen_ports); under
    /// [`redirect_listeners`](Self::redirect_listeners), on a new port of
    /// the host's), and connections whose peers
    /// died with the old host read as closed.  Nothing needs to be saved
    /// beside the snapshot.
    ///
    /// The [`mount`](Self::mount)s given here are the restored guest's: on
    /// its `resume` entry the kernel makes its mount table match them, so a
    /// snapshot saved without mounts serves any mount set.
    ///
    /// The sandbox gets the snapshot's scratch size: `mb` for a snapshot
    /// from [`AppSandbox::snapshot_with_scratch_mb`].
    pub fn from_snapshot(snapshot: Arc<Snapshot>) -> Self {
        Self {
            snapshot: Some(snapshot),
            ..Self::empty()
        }
    }

    /// [`from_snapshot`](Self::from_snapshot) with the snapshot read from
    /// `dir`, where [`AppSandbox::snapshot_to`] or [`save_snapshot`] wrote it.
    pub fn from_snapshot_dir(dir: impl AsRef<Path>) -> Result<Self> {
        Ok(Self::from_snapshot(load_snapshot(dir)?))
    }

    /// CPIO rootfs to map for the guest (see [`from_initrd`](Self::from_initrd)).
    pub fn initrd(mut self, path: impl Into<PathBuf>) -> Self {
        self.initrd = Some(path.into());
        self
    }

    /// Attach a pre-sealed [`SealedSmpInitrd`] (`1..=268,435,456` bytes) for
    /// zero-copy reuse across Linux x86-64 (KVM and MSHV), Windows x86-64 WHP,
    /// and macOS Apple Silicon HVF SMP boots (and Linux x86-64 KVM
    /// [`restore_paused_kvm_smp`](Self::restore_paused_kvm_smp)).
    /// Mutually exclusive with [`initrd`](Self::initrd) and snapshots, and
    /// requires at least 2 [`vcpus`](Self::vcpus); invalid combinations fail
    /// with [`Error::Vcpus`].  When booting a runtime rootfs without an `initrd`
    /// path, pass [`entry`](Self::entry) (for example via [`driver_entry`]) and
    /// [`scratch_mb`](Self::scratch_mb) (via [`default_scratch_mb`]).
    #[cfg(all(
        feature = "smp",
        any(
            all(target_os = "linux", target_arch = "x86_64"),
            all(target_os = "windows", target_arch = "x86_64"),
            all(target_os = "macos", target_arch = "aarch64")
        )
    ))]
    pub fn sealed_smp_initrd(mut self, initrd: SealedSmpInitrd) -> Self {
        self.sealed_initrd = Some(initrd);
        self
    }

    /// Swap in an external kernel (see [`from_kernel`](Self::from_kernel) for
    /// the ABI caveats).
    pub fn kernel(mut self, path: impl Into<PathBuf>) -> Self {
        self.kernel = Some(path.into());
        self
    }

    /// The number of vCPUs, 1 by default.  More than one needs the `smp`
    /// feature on Linux x86-64 (KVM or MSHV), Windows x86-64 WHP, or macOS
    /// Apple Silicon HVF (at most [`SMP_MAX_VCPUS`]) and a self-contained or
    /// embedded SMP kernel; [`boot`](Self::boot) fails with [`Error::Vcpus`]
    /// otherwise, never running on one vCPU.
    pub fn vcpus(mut self, count: u32) -> Self {
        self.vcpus = count;
        self
    }

    /// Boot the SMP kernel in Linux ELF syscall mode (same-privilege CPL0
    /// `syscall` on x86-64; native `svc #0` via `VBAR_EL1` on arm64).
    /// Explicit opt-in: it needs the `smp` feature on Linux x86-64, Windows
    /// x86-64, or macOS Apple Silicon, at least 2 vCPUs, and an explicit or
    /// embedded SMP kernel; [`boot`](Self::boot) fails with [`Error::Vcpus`]
    /// otherwise.  Fresh boot only (no snapshot, restore or warm start).
    pub fn smp_cpl0_syscalls(mut self, on: bool) -> Self {
        self.cpl0_syscalls = on;
        self
    }

    /// Boot the SMP guest this build embeds (`elfloader` verified at build time
    /// against [`SMP_CPL0_ELF_SHA256`] on Linux/Windows x86-64 or
    /// [`SMP_ARM64_ELF_SHA256`] on macOS Apple Silicon), so no kernel path is
    /// taken.  Requires at least 2 [`vcpus`](Self::vcpus), fresh boot, and no
    /// [`kernel`](Self::kernel).
    #[cfg(all(
        feature = "smp-embedded-guest",
        any(
            all(target_os = "linux", target_arch = "x86_64"),
            all(target_os = "windows", target_arch = "x86_64"),
            all(target_os = "macos", target_arch = "aarch64")
        )
    ))]
    pub fn from_embedded_smp_cpl0() -> Self {
        Self {
            cpl0_syscalls: true,
            embedded_cpl0: true,
            ..Self::empty()
        }
    }

    /// Architecture-neutral alias for [`from_embedded_smp_cpl0`](Self::from_embedded_smp_cpl0).
    #[cfg(all(
        feature = "smp-embedded-guest",
        any(
            all(target_os = "linux", target_arch = "x86_64"),
            all(target_os = "windows", target_arch = "x86_64"),
            all(target_os = "macos", target_arch = "aarch64")
        )
    ))]
    pub fn from_embedded_smp_elf() -> Self {
        Self::from_embedded_smp_cpl0()
    }

    /// How long one guest entry may run on the SMP backend (default
    /// [`DEFAULT_SMP_TIMEOUT`]).  One vCPU ignores it.
    pub fn smp_timeout(mut self, timeout: Duration) -> Self {
        self.smp_timeout = timeout;
        self
    }

    /// Approve a verified guest ELF SHA-256 profile for 1-to-1 stopped-machine
    /// live moves (defaults to [`SMP_CPL0_STOPPED_MOVE_PROFILE`]; 1-to-N
    /// snapshot refusal stays unchanged).
    pub fn stopped_move_profile(mut self, profile: StoppedMoveGuestProfile) -> Self {
        self.stopped_move_profile = Some(profile);
        self
    }

    /// Override the auto-detected guest entry point.
    pub fn entry(mut self, entry: impl Into<String>) -> Self {
        self.entry = Some(entry.into());
        self
    }

    /// Scratch memory in MiB.  Without it, [`default_scratch_mb`] of the
    /// initrd, or [`DEFAULT_SCRATCH_MB`] for a kernel with none.
    pub fn scratch_mb(mut self, mb: usize) -> Self {
        self.scratch_mb = Some(mb);
        self
    }

    /// Add one host-directory mount.
    pub fn mount(mut self, mount: Mount) -> Self {
        self.mounts.push(mount);
        self
    }

    /// Add several host-directory mounts.
    pub fn mounts(mut self, mounts: impl IntoIterator<Item = Mount>) -> Self {
        self.mounts.extend(mounts);
        self
    }

    /// Enable host networking under the given policy.
    pub fn network(mut self, policy: NetworkPolicy) -> Self {
        self.network = Some(policy);
        self
    }

    /// Ports the guest may bind for inbound connections.  Without a
    /// [`network`](Self::network) policy the guest can only serve on them:
    /// it may open no connection of its own.
    pub fn listen_ports(mut self, ports: ListenPorts) -> Self {
        self.listen_ports = Some(ports);
        self
    }

    /// Bind the guest's TCP listeners at `ip`, on ports the host picks,
    /// whatever address and port the guest asks for: a guest that binds
    /// `0.0.0.0:80` is reachable at `ip` only, and two sandboxes restored
    /// from one snapshot each get a port of their own.
    /// [`AppSandbox::listen_addr`] says where the guest's port is.  The
    /// guest still sees the address it bound (`getsockname`), for the
    /// listener and the connections it accepts, and its port must still
    /// be in [`listen_ports`](Self::listen_ports).  Applies only with a
    /// [`network`](Self::network) policy or listen ports.
    ///
    /// The host cannot tell a listener from a client choosing its source
    /// address before `listen` or `connect`, so a stream socket bound to a
    /// port of the guest's choosing is bound at `listen` (at `ip`) or at
    /// `connect` (where the guest asked); two may not have one guest port
    /// (`EADDRINUSE`).  One bound to port 0 is bound at `ip` at once, so
    /// the guest can ask which port it got before it listens, and is known
    /// by that port; a connect from it comes from `ip`.  Datagram sockets
    /// are bound where the guest asks.
    ///
    /// An IPv4 `ip` serves the guest's IPv6 sockets as its IPv4-mapped
    /// form; an IPv6 one serves IPv4 sockets only if it has an IPv4
    /// counterpart (IPv4-mapped, `::1` or `::`), and their `listen` fails
    /// with `EAFNOSUPPORT` otherwise.
    ///
    /// ```no_run
    /// # use std::net::Ipv4Addr;
    /// # use hyperlight_unikraft::{ListenPorts, SandboxBuilder};
    /// let mut sandbox = SandboxBuilder::from_initrd("rootfs/python.cpio")
    ///     .listen_ports(ListenPorts::from_ports([8080]))
    ///     .redirect_listeners(Ipv4Addr::LOCALHOST)
    ///     .boot()?;
    /// sandbox.submit("import socket; s = socket.socket(); s.bind(('0.0.0.0', 8080)); s.listen(); s.accept()")?;
    /// // 127.0.0.1 and a port of the host's.
    /// let addr = sandbox.listen_addr(8080).expect("the guest listens on 8080");
    /// # Ok::<(), hyperlight_unikraft::Error>(())
    /// ```
    pub fn redirect_listeners(mut self, ip: impl Into<IpAddr>) -> Self {
        self.listen_redirect = Some(ip.into());
        self
    }

    /// Set a guest environment variable (repeatable).
    pub fn env(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.env_vars.push((key.into(), value.into()));
        self
    }

    /// The guest's `/etc/resolv.conf`: the kernel writes `content` there at
    /// boot, and again on a restore, so a snapshot resolves names where it
    /// now runs rather than where it was taken.  Without this the rootfs's
    /// own file stands.  `options single-request` is added unless present,
    /// since parallel A and AAAA queries do not work through the socket
    /// layer.
    pub fn resolv_conf(mut self, content: impl Into<String>) -> Self {
        self.resolv_conf = Some(content.into());
        self
    }

    /// Profile where this sandbox's time goes, host side: each VM entry
    /// split into guest and host function time, each host function, and
    /// Hyperlight's boot and restore.  [`AppSandbox::profile`] reports it.
    /// Also on with `HLUK_PROFILE=1`; `profile(false)` overrides that.
    pub fn profile(mut self, on: bool) -> Self {
        self.profile = Some(on);
        self
    }

    /// Offer the guest a function of the host's, by name: the way to give
    /// code in the sandbox one capability rather than a directory or the
    /// network.  It takes the guest's argument text and returns its result
    /// text, or an error message the guest raises; the drivers pass JSON.
    /// JavaScript calls it as `host.call(name, ...args)` (quickjs, node),
    /// and in quickjs `a.b` is also the export `b` of the module `host:a`;
    /// Python as `hyperlight.call(name, *args)` or `hyperlight.host.a.b()`
    /// (python, python-shell, agent); C# as `Host.Call(name, args)`
    /// (dotnet-jit); Java as `Host.call(name, args)` (java); PHP as
    /// `Hyperlight\call($name, ...$args)` (php); the wasmtime image
    /// satisfies a module's or a component's import `a.b` with it.
    ///
    /// ```no_run
    /// # use hyperlight_unikraft::SandboxBuilder;
    /// # #[tokio::main(flavor = "current_thread")]
    /// # async fn main() -> hyperlight_unikraft::Result<()> {
    /// let mut sandbox = SandboxBuilder::from_initrd("rootfs/quickjs.cpio")
    ///     .host_function("math.add", |args| {
    ///         let [a, b]: [f64; 2] = serde_json::from_str(args).map_err(|e| e.to_string())?;
    ///         Ok((a + b).to_string())
    ///     })
    ///     .boot()?;
    /// sandbox.run("import { add } from 'host:math'; console.log(add(2, 3))").await?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// Registered with the sandbox, not the guest, so a guest restored from
    /// a snapshot calls the functions of the builder that restores it.
    /// Calls use the same batching and completion path as async handlers.
    /// The callback runs lazily on the driving executor, outside VM entry;
    /// keep it short and nonblocking. For blocking work, register an async
    /// handler that explicitly offloads to a blocking pool.
    pub fn host_function<F>(mut self, name: impl Into<String>, function: F) -> Self
    where
        F: Fn(&str) -> std::result::Result<String, String> + Send + Sync + 'static,
    {
        self.host_functions.insert(
            name.into(),
            RegisteredHostFunction::Sync(Arc::new(function)),
        );
        self
    }

    /// Register a host function whose work runs outside the VM entry.
    ///
    /// Arguments and results have the same JSON convention as
    /// [`host_function`](Self::host_function). Only the calling guest
    /// thread parks. Await [`AppSandbox::run`] or
    /// [`AppSandbox::step`] to drive its future. The factory is
    /// invoked lazily by the executor, so it may construct Tokio timers.
    /// Sync and async registrations share a namespace; the last wins.
    /// Restoring a pending-call snapshot interrupts unfinished calls with
    /// EINTR; the host never invokes their factories again automatically.
    ///
    /// ```no_run
    /// use hyperlight_unikraft::SandboxBuilder;
    /// #[tokio::main(flavor = "current_thread")]
    /// async fn main() -> hyperlight_unikraft::Result<()> {
    ///     let mut sandbox = SandboxBuilder::from_initrd("rootfs/python.cpio")
    ///         .async_host_function("later", |args| async move {
    ///             tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    ///             Ok(args)
    ///         })
    ///         .boot()?;
    ///     sandbox.run("import hyperlight; hyperlight.call('later', 42)").await
    /// }
    /// ```
    pub fn async_host_function<F, Fut>(mut self, name: impl Into<String>, function: F) -> Self
    where
        F: Fn(String) -> Fut + Send + Sync + 'static,
        Fut: std::future::Future<Output = std::result::Result<String, String>> + Send + 'static,
    {
        self.host_functions.insert(
            name.into(),
            RegisteredHostFunction::Async(closure_handler(function)),
        );
        self
    }

    /// Keep at most `bytes` of the guest's output for
    /// [`drain_output`](AppSandbox::drain_output) between drains, and at
    /// most `bytes` of its standard error for
    /// [`drain_stderr`](AppSandbox::drain_stderr).  The host keeps the
    /// beginning, cut between characters, and counts what it leaves out
    /// ([`take_output`](AppSandbox::take_output)); the guest carries on,
    /// told its writes succeeded.  Unlimited by default; `0` keeps nothing.
    ///
    /// Enforced on the host, so no guest code gets past it, and the same
    /// for a fresh guest and a restored one.  What the guest prints while it
    /// boots counts toward the first drain; drain after every call to give
    /// each its own budget.  It bounds what the host keeps, not the echo:
    /// all of it still reaches this process's stdout and stderr unless
    /// [`echo_output(false)`](Self::echo_output).
    ///
    /// ```no_run
    /// # use hyperlight_unikraft::SandboxBuilder;
    /// # #[tokio::main(flavor = "current_thread")]
    /// # async fn main() -> hyperlight_unikraft::Result<()> {
    /// let mut sandbox = SandboxBuilder::from_initrd("rootfs/python.cpio")
    ///     .output_limit(1 << 20)
    ///     .echo_output(false)
    ///     .boot()?;
    /// sandbox.drain_output(); // the boot's
    /// sandbox.run("print('x' * (2 << 20))").await?;
    /// let output = sandbox.take_output();
    /// assert_eq!(output.text.len(), 1 << 20);
    /// assert!(output.truncated());
    /// # Ok(())
    /// # }
    /// ```
    pub fn output_limit(mut self, bytes: usize) -> Self {
        self.output_limit = bytes;
        self
    }

    /// Whether the guest's output also goes to this process's stdout, and
    /// its standard error to this process's stderr, as it is written.  On by
    /// default; off, the output is only captured, up to
    /// [`output_limit`](Self::output_limit).
    pub fn echo_output(mut self, on: bool) -> Self {
        self.echo_output = on;
        self
    }

    /// Whether the guest may see its console as a terminal from the start
    /// (see [`AppSandbox::console_terminal`]); off by default.
    pub fn console_terminal(mut self, on: bool) -> Self {
        self.console_terminal = on;
        self
    }

    /// The most verbose of the guest kernel's messages it sends to the
    /// host's log: Hyperlight's guest log, which the host logs through
    /// `tracing` as target `hyperlight_guest`, apart from the guest's
    /// output.  Unset, a fresh guest takes Hyperlight's default (from
    /// `RUST_LOG`, else errors), and a restored one keeps its snapshot's.
    pub fn guest_log_level(mut self, level: tracing::level_filters::LevelFilter) -> Self {
        self.guest_log_level = Some(level);
        self
    }

    /// Enable or disable ELF64 `ET_CORE` guest core dump generation on
    /// unexpected guest faults and explicit
    /// [`AppSandbox::generate_crashdump`] calls.
    #[cfg(all(
        feature = "crashdump",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    pub fn guest_core_dump(mut self, enabled: bool) -> Self {
        self.guest_core_dump = Some(enabled);
        self
    }

    /// Bind Hyperlight's all-stop GDB Remote Serial Protocol stub to
    /// `localhost:port` for this fresh-boot sandbox (single-vCPU or `2..=8`
    /// vCPUs).  Refused with [`Error::SnapshotSettings`] when restoring a
    /// snapshot.
    #[cfg(all(
        feature = "gdb",
        debug_assertions,
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    pub fn guest_debug_port(mut self, port: u16) -> Self {
        self.guest_debug_port = Some(port);
        self
    }

    /// Hand `f` the sandbox's interrupt handle (the one
    /// [`AppSandbox::interrupt_handle`] returns) as soon as the sandbox
    /// exists, before [`boot`](Self::boot) returns.  From a snapshot, that
    /// is before the `resume` entry, so a guest that spins there can be
    /// stopped: a kill that cancels the entry fails `boot` with
    /// `Error::Hyperlight(ExecutionCanceledByHost)` and frees the sandbox.
    /// A kill that races the end of the entry can lose: the guest halts as
    /// the kill lands, whatever `kill` returned, and `boot` succeeds.  A
    /// fresh guest boots inside Hyperlight's `evolve`, before there is a
    /// handle, so there `f` gets it after the boot, with no entry left to
    /// come; `boot` can still fail after it ([`Error::GuestSilent`], say),
    /// and the handle then belongs to a sandbox that is gone, where `kill`
    /// does nothing and returns `false`.  If `boot` fails before the
    /// sandbox exists ([`Error::HostFunctionName`] or
    /// [`Error::SnapshotSettings`], say, or a snapshot Hyperlight cannot
    /// make a sandbox from, or a fresh guest whose `evolve` fails), `f` is
    /// never called, only dropped: a channel it would send on disconnects.
    ///
    /// `f` runs on `boot`'s thread, before any entry still to come: it
    /// should not block, as `boot` waits for it, and a panic in it unwinds
    /// out of `boot`.  Kill from another thread.  A kill counts only once
    /// Hyperlight has started the guest call, which clears earlier kills
    /// as it begins, so one made earlier, in `f` say, is dropped.  A kill
    /// after the call has started but while the vCPU is not running
    /// (before it enters the guest, or during a host function call) has
    /// nothing to signal, so `kill` returns `false`, yet the call is
    /// cancelled when the vCPU next runs, if it does.  So keep killing
    /// until `kill` returns `true` or `boot` returns, then stop the killer,
    /// and wait for it, before the sandbox's next guest call: a late kill
    /// would cancel that call.
    pub fn on_interrupt_handle<F>(mut self, f: F) -> Self
    where
        F: FnOnce(Arc<dyn hyperlight_host::hypervisor::InterruptHandle>) + Send + 'static,
    {
        self.on_interrupt_handle = Some(Mutex::new(Box::new(f)));
        self
    }

    /// Register the host functions, bring the guest to a running state, and
    /// return it as a [`AppSandbox`].
    ///
    /// A fresh guest ([`from_initrd`](Self::from_initrd) /
    /// [`from_kernel`](Self::from_kernel)) is evolved (booted); a
    /// [`from_snapshot`](Self::from_snapshot) source is restored.
    /// The entry itself needs no executor. Host calls queued during boot
    /// or resume are driven by subsequent async driving methods.
    pub fn boot(self) -> Result<AppSandbox> {
        let Self {
            kernel,
            initrd,
            sealed_initrd,
            entry,
            scratch_mb,
            snapshot,
            mounts,
            network,
            listen_ports,
            listen_redirect,
            env_vars,
            resolv_conf,
            host_functions,
            profile,
            output_limit,
            echo_output,
            console_terminal,
            guest_log_level,
            guest_core_dump,
            guest_debug_port,
            on_interrupt_handle,
            vcpus,
            smp_timeout,
            cpl0_syscalls,
            stopped_move_profile,
            embedded_cpl0,
        } = self;
        validate_sealed_smp_initrd(
            vcpus,
            snapshot.is_some(),
            initrd.is_some(),
            sealed_initrd_orig_len(&sealed_initrd),
            SMP_INITRD_MAX,
        )?;
        // The embedded guest runs only under the CPL0 ABI, on its own bytes.
        if embedded_cpl0 && (kernel.is_some() || !cpl0_syscalls) {
            return Err(vcpus_error(
                vcpus,
                "the embedded SMP guest takes no other kernel and needs the CPL0 syscall ABI",
            ));
        }
        validate_vcpus(
            vcpus,
            snapshot.is_some(),
            guest_log_level.is_some(),
            scratch_mb,
            cpl0_syscalls.then(|| kernel.is_some() || embedded_cpl0),
        )?;
        let host_functions = validate_host_functions(host_functions)?;

        let restored = snapshot.is_some();
        if restored
            && (kernel.is_some()
                || initrd.is_some()
                || entry.is_some()
                || scratch_mb.is_some()
                || guest_debug_port.is_some())
        {
            return Err(Error::SnapshotSettings);
        }
        let env_refs: Vec<(&str, &str)> = env_vars
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        // A guest that may reach only some names must still be able to ask
        // the resolver it was given.
        if let (Some(rc), Some(policy)) = (&resolv_conf, &network) {
            policy.exempt_resolvers(net_policy::resolv_conf_nameservers(rc));
        }
        let (sandbox, cfg) = match snapshot {
            Some(snapshot) => {
                let started = Instant::now();
                let (sandbox, cfg) = restore_snapshot(
                    snapshot,
                    mounts,
                    network,
                    listen_ports,
                    listen_redirect,
                    host_functions,
                    guest_log_level,
                    guest_core_dump,
                    Console::new(output_limit, echo_output, console_terminal),
                )?;
                if let Some(on) = profile {
                    cfg.profile.set_enabled(on);
                }
                cfg.profile
                    .record("boot: sandbox from snapshot", started.elapsed());
                cfg.set_env_vars(&env_refs);
                // Read by the resume entry below, which rewrites the file.
                if let Some(rc) = &resolv_conf {
                    cfg.set_resolv_conf(rc);
                }
                (sandbox, cfg)
            }
            None => {
                // An SMP initrd must fit before the CPIO scan reads any of it.
                let expected_initrd_len = match (vcpus > 1, initrd.as_deref()) {
                    (true, Some(path)) => Some(smp_initrd_len(path, vcpus, SMP_INITRD_MAX)?),
                    _ => None,
                };
                let (scratch, entry) =
                    resolve_scratch_and_entry(initrd.as_deref(), scratch_mb, entry, true);
                if vcpus > 1 {
                    build_or_restore_kvm_smp(
                        SmpBuildSpec {
                            kernel: &kernel,
                            embedded_cpl0,
                            initrd: &initrd,
                            expected_initrd_len,
                            sealed_initrd,
                            entry: &entry,
                            scratch_mb: scratch,
                            vcpus,
                            timeout: smp_timeout,
                            cpl0_syscalls,
                            stopped_move_profile,
                            mounts,
                            network,
                            listen_ports,
                            listen_redirect,
                            host_functions,
                            guest_log_level,
                            guest_core_dump,
                            guest_debug_port,
                            console: Console::new(output_limit, echo_output, console_terminal),
                        },
                        SmpBuildMode::FreshBoot,
                        |cfg| {
                            cfg.set_env_vars(&env_refs);
                            if let Some(rc) = &resolv_conf {
                                cfg.set_resolv_conf(rc);
                            }
                            if let Some(on) = profile {
                                cfg.profile.set_enabled(on);
                            }
                        },
                    )?
                } else {
                    let (builder, cfg) = assemble_sandbox(
                        &kernel,
                        &initrd,
                        &entry,
                        scratch,
                        mounts,
                        network,
                        listen_ports,
                        listen_redirect,
                        host_functions,
                        guest_log_level,
                        guest_core_dump,
                        guest_debug_port,
                        Console::new(output_limit, echo_output, console_terminal),
                    )?;
                    // Before the boot: the kernel fetches the environment once
                    // on its way to main(), so an entry-point program starts
                    // with these; a driver refreshes them on every call anyway.
                    cfg.set_env_vars(&env_refs);
                    // Likewise fetched once the rootfs is mounted, before main().
                    if let Some(rc) = &resolv_conf {
                        cfg.set_resolv_conf(rc);
                    }
                    if let Some(on) = profile {
                        cfg.profile.set_enabled(on);
                    }
                    let sandbox = match cfg
                        .profile
                        .time("boot: evolve (cold boot)", || builder.build())
                    {
                        Ok(sandbox) => sandbox,
                        Err(e) => {
                            // The guest's output is the diagnosis: all of it, a
                            // character cut short included, or under a limit its
                            // beginning and how much is missing.  The kernel's
                            // own messages were logged as they came.
                            cfg.console.finish();
                            let output = cfg.take_output();
                            if !output.text.is_empty() || output.truncated() {
                                tracing::error!(
                                    output = %output.text,
                                    omitted = output.omitted,
                                    "guest console output before the boot failure"
                                );
                            }
                            return Err(e.into());
                        }
                    };
                    (sandbox, cfg)
                }
            }
        };
        // The earliest the handle exists.  No guest code has run in a
        // restored sandbox yet, and its resume entry below is the first; a
        // fresh guest booted inside evolve, and boot enters it no more.
        if let Some(f) = on_interrupt_handle {
            // Never poisoned: never locked.
            let f = f.into_inner().unwrap_or_else(|e| e.into_inner());
            f(sandbox.interrupt_handle());
        }

        // A fresh guest has spoken during boot: a step-model kernel reports
        // boot complete, and a process that ran to completion meanwhile (a
        // program as the entry point, a native kernel whose main()
        // returned) reports its exit status on the way down.  A restored
        // guest says nothing until its resume entry below.
        let exited = if restored {
            None
        } else {
            match cfg.absorb()? {
                exit @ Yield::Exited { .. } => Some(exit),
                _ => None,
            }
        };
        sandbox.bind_net_user_scratch(&cfg.net);
        #[cfg(not(loom))]
        let smp_reactor = build_smp_reactor(vcpus, &cfg)?;
        let async_calls = cfg.async_calls.clone();
        let mut app = AppSandbox {
            #[cfg(not(loom))]
            smp_reactor,
            sandbox,
            async_calls,
            config: cfg,
            exited,
            pending: None,
            clean_scratch_bytes: 0,
            async_poisoned: false,
            vcpus,
            cpl0_syscalls,
        };
        if restored {
            // Put the image right for this host before anyone can observe
            // it: the kernel reseeds its CSPRNG and re-establishes the
            // guest's host sockets (see `resume`).
            app.resume()?;
        } else {
            app.mark_clean()?;
        }
        app.check_async_support()?;
        Ok(app)
    }

    /// Consume a linear 1-to-1 [`PausedMachine`] into a fresh SMP [`AppSandbox`]
    /// (`HvfAarch64`, `KvmX86_64`, or `MshvX86_64`) without advancing
    /// `snapshot_generation` or running guest `hl_resume()`.  Wires the
    /// external-resource quiescence guard on the destination sandbox and
    /// rejects cross-backend payloads before allocating destination VM state.
    pub fn restore_paused_smp(self, paused: PausedMachine) -> Result<AppSandbox> {
        self.restore_paused_smp_inner(paused, false)
    }

    /// Consume a linear 1-to-1 [`PausedMachine`] into a fresh x86-64 KVM SMP
    /// [`AppSandbox`] without advancing `snapshot_generation` or running guest
    /// `hl_resume()`.  Wires the external-resource quiescence guard on the
    /// destination sandbox.
    pub fn restore_paused_kvm_smp(self, paused: PausedMachine) -> Result<AppSandbox> {
        self.restore_paused_smp_inner(paused, true)
    }

    fn restore_paused_smp_inner(self, paused: PausedMachine, kvm_only: bool) -> Result<AppSandbox> {
        let Self {
            kernel,
            initrd,
            sealed_initrd,
            entry,
            scratch_mb,
            snapshot,
            mounts,
            network,
            listen_ports,
            listen_redirect,
            env_vars,
            resolv_conf,
            host_functions,
            profile,
            output_limit,
            echo_output,
            console_terminal,
            guest_log_level,
            guest_core_dump,
            guest_debug_port,
            on_interrupt_handle,
            vcpus,
            smp_timeout,
            cpl0_syscalls,
            stopped_move_profile,
            embedded_cpl0,
        } = self;

        validate_sealed_smp_initrd(
            vcpus,
            snapshot.is_some(),
            initrd.is_some(),
            sealed_initrd_orig_len(&sealed_initrd),
            SMP_INITRD_MAX,
        )?;
        if snapshot.is_some() {
            return Err(Error::SnapshotSettings);
        }
        if embedded_cpl0 && (kernel.is_some() || !cpl0_syscalls) {
            return Err(vcpus_error(
                vcpus,
                "the embedded SMP guest takes no other kernel and needs the CPL0 syscall ABI",
            ));
        }
        if kvm_only {
            if !kvm_stopped_move_supported() {
                return Err(HyperlightError::NotSupported {
                    reason: "stopped-machine live move requires x86-64 KVM split-irqchip SMP",
                }
                .into());
            }
            validate_paused_backend_kind(
                &paused,
                PausedBackendKind::KvmX86_64,
                "paused machine backend does not match destination KVM hypervisor",
            )?;
        } else {
            let expected = expected_paused_backend_kind()?;
            validate_paused_backend_kind(
                &paused,
                expected,
                "paused machine backend does not match destination hypervisor",
            )?;
        }
        validate_vcpus(
            vcpus,
            false,
            guest_log_level.is_some(),
            scratch_mb,
            cpl0_syscalls.then(|| kernel.is_some() || embedded_cpl0),
        )?;
        if vcpus < 2 || vcpus != paused.vcpus {
            return Err(vcpus_error(
                vcpus,
                format!(
                    "paused machine carries {} vCPUs; builder requested {vcpus}",
                    paused.vcpus
                ),
            ));
        }
        if cpl0_syscalls != paused.cpl0_syscalls {
            return Err(vcpus_error(
                vcpus,
                "paused machine CPL0 syscall mode differs from builder",
            ));
        }
        let host_functions = validate_host_functions(host_functions)?;
        let env_refs: Vec<(&str, &str)> = env_vars
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        if let (Some(rc), Some(policy)) = (&resolv_conf, &network) {
            policy.exempt_resolvers(net_policy::resolv_conf_nameservers(rc));
        }
        let expected_initrd_len = initrd
            .as_deref()
            .map(|path| smp_initrd_len(path, vcpus, SMP_INITRD_MAX))
            .transpose()?;
        let (scratch, entry) =
            resolve_scratch_and_entry(initrd.as_deref(), scratch_mb, entry, false);
        let PausedMachine {
            inner,
            state,
            vcpus: _,
            cpl0_syscalls: _,
        } = paused;
        let (sandbox, cfg) = build_or_restore_kvm_smp(
            SmpBuildSpec {
                kernel: &kernel,
                embedded_cpl0,
                initrd: &initrd,
                expected_initrd_len,
                sealed_initrd,
                entry: &entry,
                scratch_mb: scratch,
                vcpus,
                timeout: smp_timeout,
                cpl0_syscalls,
                stopped_move_profile,
                mounts,
                network,
                listen_ports,
                listen_redirect,
                host_functions,
                guest_log_level,
                guest_core_dump,
                guest_debug_port,
                console: Console::new(output_limit, echo_output, console_terminal),
            },
            SmpBuildMode::RestorePaused {
                paused: inner,
                kvm_only,
            },
            |cfg| {
                cfg.set_env_vars(&env_refs);
                if let Some(rc) = &resolv_conf {
                    cfg.set_resolv_conf(rc);
                }
                if let Some(on) = profile {
                    cfg.profile.set_enabled(on);
                }
            },
        )?;
        if let Some(f) = on_interrupt_handle {
            let f = f.into_inner().unwrap_or_else(|e| e.into_inner());
            f(sandbox.interrupt_handle());
        }
        let pending = apply_restored_paused_state(&cfg, state);
        sandbox.bind_net_user_scratch(&cfg.net);
        #[cfg(not(loom))]
        let smp_reactor = build_smp_reactor(vcpus, &cfg)?;
        let async_calls = cfg.async_calls.clone();
        let mut app = AppSandbox {
            #[cfg(not(loom))]
            smp_reactor,
            sandbox,
            async_calls,
            config: cfg,
            exited: None,
            pending,
            clean_scratch_bytes: 0,
            async_poisoned: false,
            vcpus,
            cpl0_syscalls,
        };
        app.mark_clean()?;
        app.check_async_support()?;
        Ok(app)
    }
}

fn validate_host_functions(
    host_functions: std::collections::BTreeMap<String, RegisteredHostFunction>,
) -> Result<HostFunctionTable> {
    if let Some(name) = host_functions
        .keys()
        .find(|n| n.is_empty() || n.contains(['\n', '\r']))
    {
        return Err(Error::HostFunctionName { name: name.clone() });
    }
    Ok(Arc::new(host_functions))
}

fn resolve_scratch_and_entry(
    initrd: Option<&Path>,
    scratch_mb: Option<usize>,
    entry: Option<String>,
    log_auto: bool,
) -> (usize, Option<String>) {
    let scan = if scratch_mb.is_none() || entry.is_none() {
        initrd
            .map(|path| scan_cpio_with(path, scratch_mb.is_none()))
            .unwrap_or_default()
    } else {
        CpioScan::default()
    };
    let scratch = scratch_mb.unwrap_or_else(|| {
        scan.runtime
            .as_deref()
            .and_then(runtime_scratch_mb)
            .or_else(|| {
                scan.entry
                    .as_deref()
                    .and_then(|p| p.rsplit('/').next())
                    .and_then(driver_scratch_mb)
            })
            .unwrap_or(DEFAULT_SCRATCH_MB)
    });
    let entry = entry.or_else(|| {
        if log_auto && let Some(ref d) = scan.entry {
            info!(entry = %d, "auto-detected driver entry point");
        }
        scan.entry
    });
    (scratch, entry)
}

/// Whether a `resolv.conf` line is an `options` line carrying the
/// `single-request` option itself: as a token, so `single-request-reopen`
/// (another option) does not count, and not in a comment.
fn options_line_has_single_request(line: &str) -> bool {
    let line = line.trim_start();
    line.starts_with("options")
        && line
            .split_whitespace()
            .skip(1)
            .any(|t| t == "single-request")
}

/// `content` with `options single-request` in it: on its own options line if
/// it has one, else on a new line.  Empty content stays empty (the rootfs's
/// file stands).  glibc's parallel A and AAAA queries do not work through
/// the socket layer, and the option makes them sequential.
fn with_single_request(content: &str) -> String {
    let mut lines: Vec<String> = content.lines().map(str::to_string).collect();
    if !lines.is_empty() && !lines.iter().any(|l| options_line_has_single_request(l)) {
        match lines
            .iter_mut()
            .find(|l| l.trim_start().starts_with("options"))
        {
            Some(options) => options.push_str(" single-request"),
            None => lines.push("options single-request".into()),
        }
    }
    let mut s = lines.join("\n");
    if !s.is_empty() {
        s.push('\n');
    }
    s
}

/// What to execute in the guest.
#[derive(Debug, Clone)]
pub enum Exec {
    /// Inline code string — passed to the guest's dispatch callback.
    Code(String),
    /// Script file — read to string and passed to the guest's dispatch callback.
    File(PathBuf),
    /// Run a command that already lives in the guest filesystem: a path plus
    /// optional args (e.g. `"/app/server --port 8080"`). The driver runs the
    /// named guest file with that argv — the exec driver `execv`s it, the
    /// interpreters run it as a script with `sys.argv`/`process.argv` set.
    ///
    /// This is how a container runtime (urunc) drives the guest: the app is
    /// baked into the initrd and its command comes from the image, matching
    /// how every other urunc VMM passes the app's command line. An empty
    /// command means "run the conventional entrypoint" (`/entrypoint.py`,
    /// `/entrypoint`, …). Dispatched at the same point as any other `Exec`, so
    /// it works identically on a fresh boot or a restored snapshot.
    Guest(String),
    /// Call the function `function` the guest has defined, with `input`,
    /// for its result: in the quickjs and node images a global function,
    /// in the python ones a function of `__main__`, in dotnet-jit a public
    /// static method, in java a static method, in php a callable
    /// (`greet`, `Handlers::greet`), called with `input` parsed
    /// as JSON and its return
    /// value (awaited) serialized back; in the wasmtime image an export of
    /// the module or component the guest has loaded, `input` a JSON array
    /// of its arguments.  Other images fail the call.  [`AppSandbox::call`] waits for the result;
    /// [`AppSandbox::take_result`] collects it after a
    /// [`submit`](AppSandbox::submit).
    Call { function: String, input: String },
}

impl From<&str> for Exec {
    fn from(code: &str) -> Self {
        Exec::Code(code.to_string())
    }
}

impl From<String> for Exec {
    fn from(code: String) -> Self {
        Exec::Code(code)
    }
}

// ── PausedMachine & AppSandbox ──────────────────────────────────────────

#[derive(Debug, Default)]
struct PausedGuestState {
    guest: Guest,
    pending: Option<Yield>,
    result: Option<Vec<u8>>,
    async_negotiated: bool,
}

fn capture_paused_guest_state(
    config: &GuestConfig,
    pending: &mut Option<Yield>,
    guest: Guest,
    async_negotiated: bool,
) -> PausedGuestState {
    PausedGuestState {
        guest,
        pending: pending.take(),
        result: config.result.lock().unwrap().take(),
        async_negotiated,
    }
}

#[cfg(not(loom))]
struct HyperlightUserScratch(hyperlight_host::UserScratchHandle);

#[cfg(not(loom))]
impl hostnet::UserScratchAccess for HyperlightUserScratch {
    fn user_scratch_gpa_bounds(&self) -> Option<(u64, usize)> {
        self.0.gpa_bounds()
    }

    fn with_user_scratch(
        &self,
        offset: usize,
        len: usize,
        f: &mut hostnet::RingScratchCallback<'_>,
    ) -> std::result::Result<bool, i32> {
        let mut inner_res = Ok(());
        match self.0.with_user_scratch(offset, len, |mem, base| {
            let view = hostnet::HostSharedMemoryView::new(mem, base, len);
            inner_res = f(&view);
            Ok(())
        }) {
            Ok(Some(())) => inner_res.map(|()| true),
            Ok(None) => Ok(false),
            Err(_) => Err(errno::EFAULT),
        }
    }
}

trait SandboxUserScratchExt {
    #[cfg(not(loom))]
    fn bind_net_user_scratch(&self, net: &hostnet::Net);

    #[cfg(loom)]
    fn bind_net_user_scratch(&self, net: &hostnet::Net) {
        let _ = net;
    }

    fn pump_stopped_net_rings(
        &mut self,
        net: &hostnet::Net,
        post_step_recheck: bool,
    ) -> Result<bool>;
}

impl SandboxUserScratchExt for Sandbox {
    #[cfg(not(loom))]
    fn bind_net_user_scratch(&self, net: &hostnet::Net) {
        net.set_user_scratch(Some(Arc::new(HyperlightUserScratch(
            self.user_scratch_handle(),
        ))));
    }

    fn pump_stopped_net_rings(
        &mut self,
        net: &hostnet::Net,
        post_step_recheck: bool,
    ) -> Result<bool> {
        if !net.has_bound_rings() {
            return Ok(false);
        }
        #[cfg(not(loom))]
        {
            let sandbox = &mut *self;
            net.pump_stopped_rings_with(post_step_recheck, &mut |offset, len, f| {
                let mut inner_res = Ok(());
                sandbox
                    .with_stopped_user_scratch(offset, len, |mem, base| {
                        let view = hostnet::HostSharedMemoryView::new(mem, base, len);
                        inner_res = f(&view);
                        Ok(())
                    })
                    .map_err(|_| errno::EFAULT)?;
                inner_res
            })
            .map_err(|e| Error::Wait(std::io::Error::from_raw_os_error(e)))
        }
        #[cfg(loom)]
        {
            let _ = post_step_recheck;
            net.pump_rings_once()
                .map_err(|e| Error::Wait(std::io::Error::from_raw_os_error(e)))
        }
    }
}

#[cfg(not(loom))]
fn build_smp_reactor(vcpus: u32, cfg: &GuestConfig) -> Result<Option<async_calls::SmpReactor>> {
    if vcpus <= 1 {
        return Ok(None);
    }
    let reactor = async_calls::SmpReactor::with_net(cfg.async_calls.clone(), cfg.net.clone())
        .map_err(Error::Wait)?;
    Ok(Some(reactor))
}

#[cfg(not(loom))]
impl async_calls::PvIrqWaker for hyperlight_host::SmpWakeHandle {
    fn signal_pv_irq(&self, vcpu_id: usize, vector: u8) -> bool {
        Self::signal_pv_irq(self, vcpu_id, vector).unwrap_or(false)
    }
}

fn apply_restored_paused_state(config: &GuestConfig, state: PausedGuestState) -> Option<Yield> {
    config.async_inbox.lock().unwrap().negotiated = state.async_negotiated;
    *config.guest.lock().unwrap() = state.guest;
    *config.result.lock().unwrap() = state.result;
    state.pending
}

fn prepare_paused_resume(
    async_calls: &async_calls::PendingCalls,
    config: &GuestConfig,
    dead_timeline: bool,
) {
    if dead_timeline {
        use crate::async_calls::SharedInboxExt;
        async_calls.clear();
        config.async_inbox.clear_inbox();
        config.hostfs.reset();
        config.net.reset();
    }
}

fn apply_resumed_paused_state(
    async_calls: &async_calls::PendingCalls,
    config: &GuestConfig,
    exited: &mut Option<Yield>,
    pending: &mut Option<Yield>,
    async_poisoned: &mut bool,
    state: PausedGuestState,
) {
    async_calls.clear();
    config.async_inbox.lock().unwrap().negotiated = state.async_negotiated;
    config.events.lock().unwrap().clear();
    *config.result.lock().unwrap() = state.result;
    config.console.forget();
    *config.guest.lock().unwrap() = state.guest;
    config
        .halt_failed
        .store(false, std::sync::atomic::Ordering::Relaxed);
    config
        .env_version
        .store(next_env_version(), std::sync::atomic::Ordering::Relaxed);
    *exited = None;
    *pending = state.pending;
    *async_poisoned = false;
}

/// Linear, single-use 1-to-1 stopped-machine token (`PausedMachine` format
/// version 3).
///
/// Transfers one stopped SMP machine (`KvmX86_64`, `MshvX86_64`, or
/// `HvfAarch64`) and its host driver state to one fresh VM on the matching
/// hypervisor backend without advancing `snapshot_generation` or running guest
/// `hl_resume()`.  Intentionally omits [`Clone`] and [`Copy`].
#[must_use = "dropping a PausedMachine discards the stopped VM incarnation"]
#[derive(Debug)]
pub struct PausedMachine {
    inner: hyperlight_host::PausedMachine,
    state: PausedGuestState,
    vcpus: u32,
    cpl0_syscalls: bool,
}

impl PausedMachine {
    /// Versioned media type (`application/vnd.hyperlight.paused-machine.config.v1+json`).
    pub const fn media_type(&self) -> &'static str {
        self.inner.media_type()
    }

    /// Hypervisor/architecture backend carried in this stopped-machine cut.
    pub fn backend_kind(&self) -> Option<PausedBackendKind> {
        self.inner.backend_kind()
    }

    /// Return serialized `(config_json_bytes, rw_blob_bytes, scratch_blob_bytes)`
    /// sizes for this stopped-machine payload.
    pub fn serialized_byte_sizes(&self) -> Result<(usize, usize, usize)> {
        Ok(self.inner.serialized_byte_sizes()?)
    }

    /// Number of vCPUs carried in this stopped-machine cut.
    pub fn num_vcpus(&self) -> u32 {
        self.inner.num_vcpus()
    }

    /// Per-vCPU frozen host continuations carried in this stopped-machine cut.
    pub fn continuations(&self) -> &[FrozenContinuation] {
        self.inner.continuations()
    }

    /// Preserved `epoch.wakes` bitmask carried independently of LAPIC `IRR`.
    pub fn pending_wakes_mask(&self) -> u8 {
        self.inner.pending_wakes_mask()
    }

    /// Wrap a low-level [`hyperlight_host::PausedMachine`] for a self-contained native guest.
    pub fn from_host_paused_machine(
        inner: hyperlight_host::PausedMachine,
        cpl0_syscalls: bool,
    ) -> Self {
        let vcpus = inner.num_vcpus();
        Self {
            inner,
            state: PausedGuestState::default(),
            vcpus,
            cpl0_syscalls,
        }
    }

    /// Extract the underlying [`hyperlight_host::PausedMachine`].
    pub fn into_host_paused_machine(self) -> hyperlight_host::PausedMachine {
        self.inner
    }
}

/// A booted guest: the Hyperlight sandbox and the host-side state its host
/// functions share, as one handle.  Returned by [`SandboxBuilder::boot`].
///
/// Between calls the guest is always parked at a *boundary*: every guest
/// thread is blocked and the vCPU is halted.  Each method here enters the
/// VM, lets the guest scheduler run until it blocks again, and returns at
/// the next boundary.  A [`snapshot`](Self::snapshot) taken at any
/// boundary resumes exactly there.
///
/// Two kinds of workload:
///
/// * A *driver* image (the Python, Node, … rootfs) boots a runtime that
///   waits for calls.  [`run`](Self::run) dispatches one and waits for it;
///   [`submit`](Self::submit) dispatches one and hands the boundaries in
///   between to the caller through [`step`](Self::step).
/// * An *entry-point* image (`--entry /bin/server`) is the workload
///   itself.  There is nothing to dispatch; [`join`](Self::join) keeps it
///   going until it exits.
///
/// A guest restored from a snapshot is announced to the kernel with a
/// `resume` entry before [`SandboxBuilder::boot`] (or
/// [`restore`](Self::restore)) returns.  The kernel reseeds its CSPRNG
/// there, so two guests restored from the same image do not draw the same
/// random bytes, and re-establishes its host sockets, so a server keeps
/// its listener and sees its old connections as closed.
///
/// [`snapshot`](Self::snapshot) captures the guest at the current
/// boundary and [`snapshot_to`](Self::snapshot_to) writes it to disk;
/// [`SandboxBuilder::from_snapshot`] / [`from_snapshot_dir`](SandboxBuilder::from_snapshot_dir)
/// and [`restore`](Self::restore) / [`restore_from`](Self::restore_from)
/// bring it back.  Dropping the sandbox tears
/// the VM down and releases every host socket it held.
pub struct AppSandbox {
    /// Joined first on drop so background polling stops before the VM or
    /// host tables tear down.
    #[cfg(not(loom))]
    smp_reactor: Option<async_calls::SmpReactor>,
    sandbox: Sandbox,
    config: GuestConfig,
    /// The [`Yield::Exited`] the guest process ended with, once it has;
    /// every later step reports it again.
    exited: Option<Yield>,
    /// A terminal result produced while delivering a call, handed out by
    /// the next [`step`](Self::step).
    pending: Option<Yield>,
    /// hyperlight's scratch allocation count when the guest was last made
    /// clean ([`dirty_bytes`](Self::dirty_bytes)): after the resume entry,
    /// so that what the kernel writes to resume is not the guest's.
    clean_scratch_bytes: u64,
    async_calls: Arc<async_calls::PendingCalls>,
    async_poisoned: bool,
    vcpus: u32,
    cpl0_syscalls: bool,
}

struct AsyncDriveDropGuard<'a> {
    sandbox: &'a mut AppSandbox,
    finished: bool,
}

impl Drop for AsyncDriveDropGuard<'_> {
    fn drop(&mut self) {
        if !self.finished {
            self.sandbox.async_poisoned = true;
            self.sandbox.async_calls.clear();
            self.sandbox.config.console.finish();
            tracing::warn!("unfinished async drive dropped; sandbox poisoned (restore to recover)");
        }
    }
}

impl Drop for AppSandbox {
    /// Stops the background SMP reactor and releases any `ReadStdin` waiting
    /// on a vCPU before `sandbox` tears down.
    fn drop(&mut self) {
        #[cfg(not(loom))]
        drop(self.smp_reactor.take());
        self.config
            .stdin_cancel
            .0
            .0
            .fetch_or(STDIN_CLOSED, std::sync::atomic::Ordering::AcqRel);
    }
}

impl AppSandbox {
    fn check_ready(&self) -> Result<()> {
        if self.sandbox.status().is_unrecoverable() {
            return Err(HyperlightError::UnrecoverableSandbox.into());
        }
        if self.async_poisoned
            || self.sandbox.status().is_poisoned()
            || self
                .config
                .halt_failed
                .load(std::sync::atomic::Ordering::Relaxed)
        {
            return Err(HyperlightError::PoisonedSandbox.into());
        }

        Ok(())
    }

    fn check_async_support(&self) -> Result<()> {
        if !self.config.host_functions.is_empty()
            && !self.config.async_inbox.lock().unwrap().negotiated
        {
            return Err(Error::AsyncHostCallsUnsupported);
        }
        Ok(())
    }

    /// Execute a call while driving async host functions, timers and I/O.
    ///
    /// Accepts inline code, a script file or a guest command (see [`Exec`]).
    /// Submits the call and awaits [`step`](Self::step) until it finishes.
    /// Errors if the guest has no driver ([`Error::NoDriver`]), its call fails
    /// ([`Error::CallFailed`]), it exits before returning ([`Error::GuestExited`]),
    /// or nothing can wake a guest that still owes a result ([`Error::Deadlocked`]).
    ///
    /// Requires a Tokio runtime with time and I/O enabled. Dropping the future
    /// after it starts but before it completes poisons the sandbox and
    /// drops its pending host calls. Restore a snapshot to recover.
    /// VM entries remain synchronous; an executor timeout cannot interrupt
    /// a CPU-bound guest. Use [`interrupt_handle`](Self::interrupt_handle).
    pub async fn run(&mut self, exec: impl Into<Exec>) -> Result<()> {
        self.submit_inner(exec, true)?;
        loop {
            match self.step().await? {
                Yield::CallDone => return Ok(()),
                Yield::CallFailed { status } => return Err(Error::CallFailed { status }),
                Yield::Exited { status } => return Err(Error::GuestExited { status }),
                Yield::Blocked { .. } => tokio::task::yield_now().await,
            }
        }
    }

    /// Call a function the guest has defined and await its UTF-8 result.
    ///
    /// Load the handler with [`run`](Self::run) or from a warm snapshot.
    /// See [`Exec::Call`] for each image's function and input conventions.
    /// Runtime requirements, errors and cancellation are as for `run`;
    /// a non-UTF-8 result returns [`Error::ResultNotText`].
    ///
    /// ```no_run
    /// # use hyperlight_unikraft::SandboxBuilder;
    /// # #[tokio::main(flavor = "current_thread")]
    /// # async fn main() -> hyperlight_unikraft::Result<()> {
    /// let mut sandbox = SandboxBuilder::from_initrd("rootfs/quickjs.cpio").boot()?;
    /// sandbox.run("function greet(event) { return { message: 'Hello, ' + event.name } }").await?;
    /// let out = sandbox.call("greet", r#"{"name":"World"}"#).await?;
    /// assert_eq!(out, r#"{"message":"Hello, World"}"#);
    /// # Ok(())
    /// # }
    /// ```
    pub async fn call(&mut self, function: &str, input: &str) -> Result<String> {
        self.run(Exec::Call {
            function: function.to_string(),
            input: input.to_string(),
        })
        .await?;
        self.take_text_result()
    }

    /// Drive an entry-point image until it exits and return its status.
    ///
    /// An idle driver image returns [`Error::NothingToJoin`].
    /// Runtime requirements and cancellation are as for [`run`](Self::run).
    pub async fn join(&mut self) -> Result<i32> {
        self.check_ready()?;
        if self.exited.is_none() && self.has_driver() && !self.config.call_in_flight() {
            return Err(Error::NothingToJoin);
        }
        loop {
            match self.step().await? {
                Yield::Exited { status } => return Ok(status),
                Yield::CallDone | Yield::CallFailed { .. } if self.has_driver() => {
                    return Err(Error::NothingToJoin);
                }
                _ => {}
            }
        }
    }

    /// Wait asynchronously for work, then run the guest to its next boundary.
    ///
    /// Host-call completions, timers and socket readiness share one futures
    /// set. Ready events are coalesced with batched replies into one entry.
    /// Dropping the future during its wait poisons the sandbox and drops
    /// pending operations. An explicit restore is required to reuse it.
    /// An idle driver with nothing to wait for returns `Blocked` immediately.
    ///
    /// Requires Tokio's time and I/O drivers. This has no timeout argument.
    /// Cancelling it with `tokio::time::timeout` poisons the sandbox; it is not
    /// a bounded probe. Keep the future alive to wait again without cancellation.
    pub async fn step(&mut self) -> Result<Yield> {
        self.step_inner_guarded(None).await
    }

    /// [`step`](Self::step), but give up waiting at `deadline`.
    ///
    /// The wait for the guest to become runnable lasts at most until
    /// `deadline`: if nothing wakes the guest by then, this returns
    /// [`Yield::Blocked`] with `until` the guest's next timer, without
    /// entering the VM again for the wait (a guest with a network wait to
    /// submit may be entered once first, as [`step`](Self::step) does).
    /// Pending host calls, timers and socket waits are kept, so the sandbox
    /// can be stepped again or snapshotted: running out of time is not
    /// cancellation and does not poison it. This is the bounded probe
    /// `tokio::time::timeout` around [`step`](Self::step) is not, for an
    /// embedder that has work of its own between steps.
    ///
    /// The deadline bounds only the wait: a VM entry that has started runs
    /// to its next boundary (use [`interrupt_handle`](Self::interrupt_handle)
    /// to stop a guest that does not yield). Dropping the future before it
    /// completes poisons the sandbox, as for [`step`](Self::step).
    pub async fn step_until(&mut self, deadline: std::time::Instant) -> Result<Yield> {
        self.step_inner_guarded(Some(deadline)).await
    }

    async fn step_inner_guarded(&mut self, deadline: Option<std::time::Instant>) -> Result<Yield> {
        self.check_ready()?;
        let mut drive = AsyncDriveDropGuard {
            sandbox: self,
            finished: false,
        };
        let result = drive.sandbox.step_inner(deadline).await;
        drive.finished = result.is_ok();
        result
    }

    async fn step_inner(&mut self, deadline: Option<std::time::Instant>) -> Result<Yield> {
        use futures::future::poll_fn;

        if let Some(y) = self.pending.take() {
            return Ok(y);
        }
        if let Some(exit) = self.exited {
            return Ok(exit);
        }
        let _ = self
            .sandbox
            .pump_stopped_net_rings(&self.config.net, false)?;
        // Interest in a socket needs a wait the guest submits; an unrelated
        // call still pending must not keep that wait from being asked for.
        if self.config.net.needs_async_wait() {
            self.config.net.ack_all_ring_irqs();
            #[cfg(not(loom))]
            let yielded = self.config.enter_with_reactor(
                &mut self.sandbox,
                self.smp_reactor.as_ref(),
                "step",
                (),
            )?;
            #[cfg(loom)]
            let yielded = self.config.enter(&mut self.sandbox, "step", ())?;
            if let Some(err) = self.async_calls.take_error() {
                return Err(Error::Wait(err));
            }
            if !matches!(self.note(yielded), Yield::Blocked { .. }) {
                return Ok(yielded);
            }
            let _ = self
                .sandbox
                .pump_stopped_net_rings(&self.config.net, false)?;
            // With another call pending the guest may be parked on that
            // alone, having armed an interest it no longer waits on.
            if !self.async_calls.is_pending() && self.config.net.needs_async_wait() {
                return Err(Error::Wait(std::io::Error::other(
                    "the kernel did not submit an asynchronous network wait",
                )));
            }
        }
        self.async_calls.set_timer(self.config.next_wakeup_at());
        if !self.async_calls.is_pending() && !self.config.can_wake() {
            if self.config.call_in_flight() || !self.has_driver() {
                return Err(Error::Deadlocked);
            }
            return Ok(Yield::Blocked { until: None });
        }
        // Waiting holds no state outside `async_calls`: a completion is moved
        // into the batch only when poll_batch returns Ready, so giving up the
        // wait at `deadline` loses nothing and the sandbox stays usable.
        let completed = if !self.async_calls.is_pending()
            && self.config.net.pending_ring_irq_epoch().is_some()
        {
            false
        } else {
            #[cfg(not(loom))]
            let woke = if let Some(reactor) = &self.smp_reactor {
                reactor.wait_batch(deadline).await.map_err(Error::Wait)?
            } else {
                let mut wait_timer = timer::DeadlineTimer::default();
                poll_fn(|cx| match self.async_calls.poll_batch(cx) {
                    std::task::Poll::Ready(res) => std::task::Poll::Ready(res.map(Some)),
                    std::task::Poll::Pending => match self.config.net.poll_stream_rings(cx) {
                        Ok(Some(_ep)) => std::task::Poll::Ready(Ok(Some(async_calls::Wake::Timer))),
                        Ok(None) => match deadline {
                            Some(dl) if wait_timer.poll_until(dl, cx).is_ready() => {
                                std::task::Poll::Ready(Ok(None))
                            }
                            _ => std::task::Poll::Pending,
                        },
                        Err(err) => std::task::Poll::Ready(Err(err)),
                    },
                })
                .await
                .map_err(Error::Wait)?
            };
            #[cfg(loom)]
            let woke = {
                let mut wait_timer = timer::DeadlineTimer::default();
                poll_fn(|cx| match self.async_calls.poll_batch(cx) {
                    std::task::Poll::Ready(res) => std::task::Poll::Ready(res.map(Some)),
                    std::task::Poll::Pending => match deadline {
                        Some(dl) if wait_timer.poll_until(dl, cx).is_ready() => {
                            std::task::Poll::Ready(Ok(None))
                        }
                        _ => std::task::Poll::Pending,
                    },
                })
                .await
                .map_err(Error::Wait)?
            };
            let Some(woke) = woke else {
                return Ok(Yield::Blocked {
                    until: self.config.next_wakeup_at(),
                });
            };
            woke == async_calls::Wake::Calls
        };
        let _ = self
            .sandbox
            .pump_stopped_net_rings(&self.config.net, false)?;
        self.config.net.ack_all_ring_irqs();
        let result = if completed {
            #[cfg(not(loom))]
            let res = self.config.enter_with_reactor(
                &mut self.sandbox,
                self.smp_reactor.as_ref(),
                "step_async",
                (self.async_calls.take_batch(),),
            );
            #[cfg(loom)]
            let res = self.config.enter(
                &mut self.sandbox,
                "step_async",
                (self.async_calls.take_batch(),),
            );
            res
        } else {
            #[cfg(not(loom))]
            let res = self.config.enter_with_reactor(
                &mut self.sandbox,
                self.smp_reactor.as_ref(),
                "step",
                (),
            );
            #[cfg(loom)]
            let res = self.config.enter(&mut self.sandbox, "step", ());
            res
        };
        match result {
            Ok(yielded) => {
                if completed {
                    self.async_calls.delivered();
                }
                if let Some(err) = self.async_calls.take_error() {
                    return Err(Error::Wait(err));
                }
                Ok(self.note(yielded))
            }
            Err(error) => {
                if self.sandbox.status().is_poisoned() || self.sandbox.status().is_unrecoverable() {
                    self.async_calls.clear();
                }
                Err(error)
            }
        }
    }

    fn take_text_result(&self) -> Result<String> {
        let bytes = self.take_result().unwrap_or_default();
        String::from_utf8(bytes).map_err(|e| {
            // Put it back, so take_result hands it over as bytes.
            *self.config.result.lock().unwrap() = Some(e.into_bytes());
            Error::ResultNotText
        })
    }

    /// The result of the last call, if its driver sent one: for a call
    /// submitted with [`submit`](Self::submit) and driven with
    /// [`step`](Self::step) to [`Yield::CallDone`].  Taken, so a second
    /// take returns `None`.
    pub fn take_result(&self) -> Option<Vec<u8>> {
        self.config.result.lock().unwrap().take()
    }

    /// Hand the driver a call without waiting for it to finish.
    ///
    /// The call is delivered by one VM entry, so the guest runs until it
    /// blocks before this returns.  From then on drive it with
    /// [`step`](Self::step); [`Yield::CallDone`] marks the return.  This is
    /// how to keep the boundaries for yourself: to talk to a server the
    /// script started, or to checkpoint in the middle of the call.
    /// Queued host calls are not polled here, even outside a Tokio runtime;
    /// await [`step`](Self::step) to drive them. (Inside a runtime, a
    /// filesystem backend is asked once as the guest makes its call, and a
    /// result that is ready is the guest's at once.)
    /// Socket creation and listener setup can themselves queue host calls.
    /// Wait for an explicit guest readiness signal before connecting a peer;
    /// returning from `submit` does not mean the server is listening yet.
    ///
    /// ```no_run
    /// # use hyperlight_unikraft::{SandboxBuilder, Yield};
    /// # #[tokio::main(flavor = "current_thread")]
    /// # async fn main() -> hyperlight_unikraft::Result<()> {
    /// # let mut sandbox = SandboxBuilder::from_initrd("rootfs/python.cpio").boot()?;
    /// sandbox.submit("import select; print('a'); select.select([], [], [], 1); print('b')")?;
    /// // 'a' is printed and the script is parked on its one-second wait.
    /// let y = sandbox.step().await?;
    /// // Waited ~1 s (VM halted), re-entered, 'b' printed, script returned.
    /// assert_eq!(y, Yield::CallDone);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// Errors if the guest has exited ([`Error::GuestExited`]), has no
    /// driver ([`Error::NoDriver`]), or already has a call in flight
    /// ([`Error::CallInFlight`]: the kernel serves one at a time).
    pub fn submit(&mut self, exec: impl Into<Exec>) -> Result<()> {
        self.submit_inner(exec, false)
    }

    fn submit_inner(&mut self, exec: impl Into<Exec>, arm_reactor: bool) -> Result<()> {
        self.check_ready()?;
        self.ensure_running()?;
        // The kernel would reject it too (nothing reads /dev/hlcall);
        // refusing here is earlier and says why.
        if !self.has_driver() {
            return Err(Error::NoDriver);
        }
        if self.config.call_in_flight() {
            return Err(Error::CallInFlight);
        }
        // A finished outcome still waiting for a step (the call a restored
        // snapshot had in flight, finishing on its resume) is not this
        // call's: it must not end this call's wait.
        if matches!(
            self.pending,
            Some(Yield::CallDone | Yield::CallFailed { .. })
        ) {
            self.pending = None;
        }
        *self.config.result.lock().unwrap() = None;
        // Trailing on every call: the kernel answers the driver's
        // environment refresh from its copy while this matches.
        let env = self.config.env_version();
        // Refused here, whole and with the reason, rather than by the transport
        let fits = |bytes: usize| {
            if bytes > CALL_PAYLOAD_MAX {
                Err(Error::CallTooLarge { bytes })
            } else {
                Ok(())
            }
        };
        #[cfg(not(loom))]
        let reactor = arm_reactor.then_some(self.smp_reactor.as_ref()).flatten();
        #[cfg(loom)]
        let _ = arm_reactor;
        let yielded = match exec.into() {
            Exec::Code(code) => {
                fits(code.len())?;
                #[cfg(not(loom))]
                let y = self.config.enter_with_reactor(
                    &mut self.sandbox,
                    reactor,
                    "Exec",
                    (code, env),
                )?;
                #[cfg(loom)]
                let y = self.config.enter(&mut self.sandbox, "Exec", (code, env))?;
                y
            }
            Exec::File(path) => {
                let code = std::fs::read_to_string(&path).map_err(|source| Error::Script {
                    path: path.clone(),
                    source,
                })?;
                fits(code.len())?;
                #[cfg(not(loom))]
                let y = self.config.enter_with_reactor(
                    &mut self.sandbox,
                    reactor,
                    "Exec",
                    (code, env),
                )?;
                #[cfg(loom)]
                let y = self.config.enter(&mut self.sandbox, "Exec", (code, env))?;
                y
            }
            // Dispatched under its own name so the driver runs the named
            // guest file (empty command → its conventional entrypoint)
            // rather than treating the payload as inline code.
            Exec::Guest(cmd) => {
                fits(cmd.len())?;
                #[cfg(not(loom))]
                let y = self.config.enter_with_reactor(
                    &mut self.sandbox,
                    reactor,
                    "GuestExec",
                    (cmd, env),
                )?;
                #[cfg(loom)]
                let y = self
                    .config
                    .enter(&mut self.sandbox, "GuestExec", (cmd, env))?;
                y
            }
            Exec::Call { function, input } => {
                fits(function.len() + input.len())?;
                #[cfg(not(loom))]
                let y = self.config.enter_with_reactor(
                    &mut self.sandbox,
                    reactor,
                    "Call",
                    (function, input, env),
                )?;
                #[cfg(loom)]
                let y = self
                    .config
                    .enter(&mut self.sandbox, "Call", (function, input, env))?;
                y
            }
        };
        if arm_reactor && let Some(err) = self.async_calls.take_error() {
            return Err(Error::Wait(err));
        }
        match self.note(yielded) {
            Yield::Blocked { .. } => {}
            terminal => self.pending = Some(terminal),
        }
        Ok(())
    }

    /// Announce a restore to the kernel with one `resume` entry, on which
    /// it reseeds its CSPRNG and re-establishes the guest's host sockets.
    /// Like a step, it runs the scheduler to the next boundary, so a
    /// terminal outcome (a call in flight at snapshot time finishing, or
    /// the process exiting) is kept for the next [`step`](Self::step).
    fn resume(&mut self) -> Result<()> {
        let yielded = self.config.enter(&mut self.sandbox, "resume", ());
        // Count from here even when the entry failed: the last baseline
        // belongs to the guest state the restore discarded.
        let clean = self.mark_clean();
        match self.note(yielded?) {
            Yield::Blocked { .. } => {}
            terminal => self.pending = Some(terminal),
        }
        clean
    }

    /// Bytes of memory the guest has written since this sandbox was last
    /// restored ([`restore`](Self::restore), or a boot from a snapshot) or
    /// snapshotted.  What the kernel writes on a restore to resume the
    /// guest is not counted; after a snapshot, what it writes to pick up
    /// again on the next entry is.
    ///
    /// Every page the guest writes after a restore comes from its scratch
    /// page allocator, and this is how far that allocator has moved.  The
    /// kernel takes pages for its own frame allocator a chunk at a time, so
    /// this can be ahead of what the guest wrote by up to about 1 MiB, and
    /// by more around a large allocation, whose chunk is several times its
    /// size.  The guest controls the value: a malicious guest can make it
    /// report less or more than it wrote.
    ///
    /// A freshly booted sandbox writes into memory its kernel set aside at
    /// boot, so until its first snapshot or restore this stays near 0.
    pub fn dirty_bytes(&self) -> Result<u64> {
        let allocated = self.sandbox.scratch_allocated_bytes()?;
        Ok(allocated.saturating_sub(self.clean_scratch_bytes))
    }

    /// Count [`dirty_bytes`](Self::dirty_bytes) from here.
    fn mark_clean(&mut self) -> Result<()> {
        self.clean_scratch_bytes = match self.sandbox.scratch_allocated_bytes() {
            Ok(bytes) => bytes,
            // The SMP backend keeps no single allocator to measure.
            #[cfg(feature = "smp")]
            Err(HyperlightError::UnsupportedSmpOperation) => 0,
            Err(e) => return Err(e.into()),
        };
        Ok(())
    }

    /// Remember an exit.
    fn note(&mut self, yielded: Yield) -> Yield {
        if let Yield::Exited { .. } = yielded {
            self.async_calls.clear();
            self.exited = Some(yielded);
        }
        yielded
    }

    /// Capture the guest at the current boundary: every parked thread, the
    /// scheduler queues, the application heap.  A guest resumed from it
    /// (in this process with [`restore`](Self::restore), or anywhere with
    /// [`SandboxBuilder::from_snapshot`]) picks up exactly here, in the
    /// middle of a call or not, and re-establishes its host sockets by
    /// itself.
    ///
    /// Errors with [`Error::GuestExited`] once the guest process has
    /// exited: there is nothing left to resume.
    ///
    /// Pending host calls are allowed. Taking the snapshot does not cancel or
    /// poll the original calls. Unfinished calls in the restored
    /// branch return EINTR without invoking host handlers. Completed but undelivered host
    /// results are interrupted too. Already-delivered guest results are preserved.
    /// This does not undo external effects or make arbitrary retries safe.
    pub fn snapshot(&mut self) -> Result<Arc<Snapshot>> {
        self.check_snapshot()?;
        let snapshot = self.sandbox.snapshot()?;
        self.sandbox.bind_net_user_scratch(&self.config.net);
        self.mark_clean()?;
        record_scratch_mb(snapshot, self.config.scratch_size.map(|size| size / MIB))
    }

    fn check_snapshot(&self) -> Result<()> {
        refuse_smp_snapshot(self.vcpus, "snapshot")?;
        self.check_ready()?;
        self.ensure_running()?;
        Ok(())
    }

    /// [`snapshot`](Self::snapshot), but with `mb` MiB of scratch: this
    /// sandbox continues on `mb` MiB, and so does a sandbox restored from
    /// the snapshot.  Booting needs room to unpack the rootfs; guest
    /// function calls need far less, so restores of a smaller snapshot cost
    /// less.  A larger one gives guest function calls more room than the
    /// sandbox booted with.  The snapshot records `mb`
    /// ([`snapshot_scratch_mb`]), as do later plain snapshots of this
    /// sandbox.
    ///
    /// - `mb` above hyperlight's maximum memory size errors with
    ///   `Error::Hyperlight(MemoryRequestTooBig)`.
    /// - A size too small for the transport errors with
    ///   `Error::Hyperlight(MemoryRequestTooSmall)` before the guest is
    ///   entered.  Room for the page tables is checked when the snapshot is
    ///   built, after any pending transport checkpoint has run in the guest;
    ///   that error, the same variant, leaves the sandbox usable.  So does
    ///   the error for a larger size whose scratch would cover a guest
    ///   mapping, which the kernel does not make.
    /// - Whether the kernel fits is not checked.  If it does not, this
    ///   sandbox's next entry, and [`restore`](Self::restore) of the
    ///   snapshot, fail with `Error::Hyperlight(GuestAborted)`; until a
    ///   restore of a snapshot that fits recovers the sandbox, a snapshot
    ///   fails with `Error::Hyperlight(PoisonedSandbox)`, as does a guest
    ///   function call after a failed restore.  A
    ///   new sandbox booted from the snapshot fails to boot, with
    ///   `Error::Hyperlight(GuestAborted)`.
    /// - Scratch also holds the transport, page tables and the kernel's own
    ///   state, so a guest function call gets less than `mb`.  One that
    ///   runs out either gets its process killed when the kernel's memory
    ///   budget runs out ([`Error::GuestExited`], status 137, with a
    ///   single-process driver such as python's), or aborts the guest
    ///   (`Error::Hyperlight(GuestAborted)`) when scratch itself runs out,
    ///   which copies of the snapshot's pages also draw on.  A restore
    ///   recovers the sandbox from either.
    /// - At the sandbox's own size this is [`snapshot`](Self::snapshot).
    ///   Any other size captures a new snapshot and moves the sandbox to
    ///   it.
    /// - Errors with [`Error::GuestExited`] once the guest process has
    ///   exited.
    pub fn snapshot_with_scratch_mb(&mut self, mb: usize) -> Result<Arc<Snapshot>> {
        self.check_snapshot()?;
        let options = SnapshotOptions::default().scratch_size(mb_to_bytes(mb));
        let snapshot = self.sandbox.snapshot_with_options(&options)?;
        // The sandbox continues from the capture, on its scratch size.
        self.sandbox.bind_net_user_scratch(&self.config.net);
        self.config.scratch_size = Some(mb_to_bytes(mb));
        self.mark_clean()?;
        record_scratch_mb(snapshot, Some(mb))
    }

    /// A guest that has exited cannot serve a guest function call or be
    /// snapshotted.
    fn ensure_running(&self) -> Result<()> {
        match self.exited {
            Some(Yield::Exited { status }) => Err(Error::GuestExited { status }),
            _ => Ok(()),
        }
    }

    /// [`snapshot`](Self::snapshot), then [`save_snapshot`] it to `dir`.
    /// The snapshot is also returned, for use in this process.
    pub fn snapshot_to(&mut self, dir: impl AsRef<Path>) -> Result<Arc<Snapshot>> {
        let snapshot = self.snapshot()?;
        save_snapshot(&snapshot, dir)?;
        Ok(snapshot)
    }

    /// Restore a snapshot into this sandbox in place and put the restored
    /// guest right for this host with a `resume` entry, as
    /// [`SandboxBuilder::boot`] does, with this sandbox's mounts.
    ///
    /// The guest's network goes back to the policy the sandbox was booted
    /// with, with every DNS answer recorded since boot forgotten, those
    /// given before the snapshot was taken too: the restored guest starts
    /// as one booted from the snapshot in another process would, and an
    /// address it kept in memory (a runtime's DNS cache) must be asked for
    /// again under an allow list or a filter.  A policy
    /// [`set_network_policy`](Self::set_network_policy) gave lasts until
    /// here.  Every connection the guest held ends.
    ///
    /// The sandbox takes the snapshot's scratch size.  If a resized
    /// snapshot is too small for the kernel, the restore fails, and until a
    /// restore of a snapshot that fits succeeds, guest function calls,
    /// snapshots and driving fail with `Error::Hyperlight(PoisonedSandbox)`.
    pub fn restore(&mut self, snapshot: Arc<Snapshot>) -> Result<()> {
        refuse_smp_snapshot(self.vcpus, "restore")?;
        let recorded = snapshot_scratch_mb(&snapshot);
        self.async_poisoned = true;
        let sandbox = &mut self.sandbox;
        self.config
            .profile
            .time("restore: hyperlight", || sandbox.restore(snapshot))?;
        // The sandbox takes the snapshot's scratch size, which can differ
        // from its own: known where the snapshot recorded it, unknown
        // where it did not.
        self.config.scratch_size = recorded.map(mb_to_bytes);
        // The host sockets and open handles belong to the guest state just
        // discarded; the restored guest re-creates the ones it holds on its resume entry.
        self.config.hostfs.reset();
        self.config.net.reset();
        self.sandbox.bind_net_user_scratch(&self.config.net);
        self.exited = None;
        self.pending = None;
        self.async_calls.clear();
        self.config
            .halt_failed
            .store(false, std::sync::atomic::Ordering::Relaxed);
        self.config.async_inbox.lock().unwrap().negotiated = false;
        self.config.forget();
        self.resume()?;
        self.check_async_support()?;
        self.async_poisoned = false;
        Ok(())
    }

    /// [`restore`](Self::restore) with the snapshot read from `dir`, where
    /// [`snapshot_to`](Self::snapshot_to) or [`save_snapshot`] wrote it.
    pub fn restore_from(&mut self, dir: impl AsRef<Path>) -> Result<()> {
        refuse_smp_snapshot(self.vcpus, "restore")?;
        self.restore(load_snapshot(dir)?)
    }

    /// Whether a runtime driver in the guest serves calls, so whether
    /// [`run`](Self::run) and [`submit`](Self::submit) can work.  False for
    /// an entry-point image, which is driven with [`join`](Self::join).
    /// Known once [`SandboxBuilder::boot`] returns, for a fresh and a
    /// restored guest alike.
    pub fn has_driver(&self) -> bool {
        self.config.has_driver()
    }

    /// Let the guest see its console as a terminal where this process's
    /// stdio is one and the output is echoed to it, or not.  Off until
    /// turned on ([`SandboxBuilder::console_terminal`]): what a runtime
    /// decides about its console at boot, in a call before a snapshot, and
    /// so in the snapshot, is then the same whatever process made it.  Turn
    /// it on for the workload whose output a person reads.
    pub fn console_terminal(&self, on: bool) {
        self.config
            .console
            .terminal
            .store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// Take the guest output captured so far: standard output and
    /// standard error, in the order the guest wrote them.  It also drops
    /// what [`take_stderr`](Self::take_stderr) would return, text and
    /// omitted count, so take that first.
    pub fn drain_output(&self) -> String {
        self.config.drain_output()
    }

    /// Take the guest standard error captured so far, apart from standard
    /// output.  [`drain_output`](Self::drain_output) has it too, in place.
    pub fn drain_stderr(&self) -> String {
        self.config.take_stderr().text
    }

    /// [`drain_output`](Self::drain_output), and how many bytes
    /// [`SandboxBuilder::output_limit`] left out of it.
    pub fn take_output(&self) -> CapturedOutput {
        self.config.take_output()
    }

    /// [`drain_stderr`](Self::drain_stderr), and how many bytes
    /// [`SandboxBuilder::output_limit`] left out of it.
    pub fn take_stderr(&self) -> CapturedOutput {
        self.config.take_stderr()
    }

    /// This sandbox's profile ([`SandboxBuilder::profile`]): print its
    /// [`report`](Profile::report), or [`reset`](Profile::reset) it after a
    /// warm-up.  Empty unless profiling is on.
    pub fn profile(&self) -> &Profile {
        &self.config.profile
    }

    /// Set guest environment variables for the next call.
    pub fn set_env_vars(&self, vars: &[(&str, &str)]) {
        self.config.set_env_vars(vars)
    }

    /// Give the guest an outbound network policy of its own until the next
    /// [`restore`](Self::restore), in place of the one
    /// [`SandboxBuilder::network`] set: for a sandbox reused across runs,
    /// set each run's after the restore that starts it.  The restore puts
    /// the boot policy back, so a run's policy never reaches the next run;
    /// boot with an empty [`AllowList`] for a sandbox that reaches nothing
    /// between runs.
    ///
    /// The sandbox takes `policy` with nothing learned: the DNS answers
    /// recorded under the old policy, or by another sandbox `policy` was
    /// cloned for, allow nothing under it.  An [`AllowList`] built for the
    /// run with [`AllowList::from_hosts`] resolves its hosts then, and fails
    /// for one that no longer resolves, so an address a host had before is
    /// refused unless it still has it.  The nameservers of the guest's
    /// [`resolv_conf`](SandboxBuilder::resolv_conf) stay exempt, as at boot.
    ///
    /// The policy decides every check from now on: each TCP connect, UDP
    /// send and DNS question, on sockets old and new.  A TCP connection
    /// already made is not checked again; a restore ends every one the
    /// guest held, so a policy set between a restore and the next run
    /// governs all of that run's traffic.  A DNS answer to a question that
    /// went out before teaches the new policy nothing, and a check still
    /// waiting on a block-list lookup refuses.  Questions are tracked per
    /// socket: an answer that arrives late on a new socket the host gave the
    /// same port can still teach, though only for a name the new policy
    /// allows, from a resolver it trusts.
    ///
    /// Fails with [`Error::NetworkDisabled`] if the sandbox was booted
    /// without a network ([`SandboxBuilder::network`] or
    /// [`SandboxBuilder::listen_ports`]).  The listen ports stay as they were.
    pub fn set_network_policy(&mut self, policy: NetworkPolicy) -> Result<()> {
        if !self.config.net.is_enabled() {
            return Err(Error::NetworkDisabled);
        }
        let policy = policy.detached();
        let resolv_conf = self.config.resolv_conf.lock().unwrap().clone();
        if !resolv_conf.is_empty() {
            policy.exempt_resolvers(net_policy::resolv_conf_nameservers(&resolv_conf));
        }
        // A sandbox with a `Net` was booted with a policy to replace.
        let replaced = self.config.net.set_policy(policy);
        debug_assert!(replaced);
        Ok(())
    }

    /// A handle that can break an entry in progress from another thread
    /// (see [`hyperlight_host::hypervisor::InterruptHandle`]), the way out
    /// of a step that will not come back, at the cost of the guest, which
    /// serves nothing more until a restore.  It stays the sandbox's across
    /// [`restore`](Self::restore) and [`restore_from`](Self::restore_from),
    /// so it also stops their `resume` entry, which then fails with
    /// `Error::Hyperlight(ExecutionCanceledByHost)`; a later restore
    /// recovers the sandbox.  For a boot, see
    /// [`SandboxBuilder::on_interrupt_handle`].
    pub fn interrupt_handle(&self) -> Arc<dyn hyperlight_host::hypervisor::InterruptHandle> {
        self.sandbox.interrupt_handle()
    }

    /// A handle that ends a guest's synchronous wait for this process's
    /// stdin from another thread.  The interrupt handle cannot do that: the
    /// wait is a host call, which it has no way to observe.  Call
    /// [`StdinCanceller::cancel`] before or with the interrupt handle's
    /// `kill`; the guest sees end of input.
    pub fn stdin_canceller(&self) -> StdinCanceller {
        self.config.stdin_cancel.0.clone()
    }

    /// Where the host listens for the guest's TCP listener on `port`, the
    /// port the guest bound: under
    /// [`SandboxBuilder::redirect_listeners`], the redirect address and the
    /// port the host picked; otherwise the address the guest bound.  A
    /// listener the guest bound to port 0 is known by the port it was
    /// given.  `None` if the guest does not listen on `port`.  A restore
    /// binds the listeners again ([`restore`](Self::restore) and
    /// [`restore_from`](Self::restore_from) return once they are), under a
    /// redirect on new ports; one the guest bound to port 0 is given a new
    /// guest port too.
    pub fn listen_addr(&self, port: u16) -> Option<SocketAddr> {
        self.config.net.listen_addr(port)
    }

    /// True iff zero `HostFs` handles/in-flight ops, zero `SocketTable`
    /// descriptors/waiters, and zero pending asynchronous host calls exist.
    pub fn is_external_resources_quiesced(&self) -> bool {
        self.config.is_quiesced()
    }

    /// Update the guest ELF SHA-256 profile approved for 1-to-1 stopped-machine
    /// live moves (1-to-N snapshot refusal stays unchanged).
    pub fn approve_stopped_move_profile(
        &mut self,
        profile: Option<StoppedMoveGuestProfile>,
    ) -> Result<()> {
        Ok(self.sandbox.approve_stopped_move_profile(profile)?)
    }

    /// Capture a linear, single-use 1-to-1 [`PausedMachine`] (`HvfAarch64`,
    /// `KvmX86_64`, or `MshvX86_64`) and revoke this source VM instance without
    /// advancing `snapshot_generation`.  Refuses deterministically before
    /// mutating the source VM when any `HostFs` handle/op, `SocketTable`
    /// socket/waiter, or pending async host call is active.
    pub fn pause_smp(&mut self) -> Result<PausedMachine> {
        let _ = expected_paused_backend_kind()?;
        self.check_ready()?;
        self.ensure_running()?;
        let guest = *self.config.guest.lock().unwrap();
        let async_negotiated = self.config.async_inbox.lock().unwrap().negotiated;
        let inner = self.sandbox.pause_smp()?;
        let state =
            capture_paused_guest_state(&self.config, &mut self.pending, guest, async_negotiated);
        self.async_calls.clear();
        Ok(PausedMachine {
            inner,
            state,
            vcpus: self.vcpus,
            cpl0_syscalls: self.cpl0_syscalls,
        })
    }

    /// Consume a linear 1-to-1 [`PausedMachine`] into this SMP sandbox
    /// (`HvfAarch64`, `KvmX86_64`, or `MshvX86_64`), preserving its persistent
    /// [`InterruptHandle`](hyperlight_host::hypervisor::InterruptHandle) and
    /// `snapshot_generation`.  Rejects cross-backend mismatches before mutating
    /// destination state, and recovers a cancelled SMP sandbox by clearing
    /// dead-timeline `async_calls`, `async_inbox`, `HostFs`, and `SocketTable`
    /// state before running the destination quiescence check.
    pub fn resume_paused_smp(&mut self, paused: PausedMachine) -> Result<()> {
        let expected = expected_paused_backend_kind()?;
        if self.vcpus < 2 {
            return Err(HyperlightError::NotSupported {
                reason: "stopped-machine live move requires an SMP sandbox",
            }
            .into());
        }
        validate_paused_backend_kind(
            &paused,
            expected,
            "paused machine backend does not match destination hypervisor",
        )?;
        if self.vcpus != paused.vcpus {
            return Err(vcpus_error(
                self.vcpus,
                format!(
                    "paused machine carries {} vCPUs; this sandbox has {}",
                    paused.vcpus, self.vcpus
                ),
            ));
        }
        if self.cpl0_syscalls != paused.cpl0_syscalls {
            return Err(vcpus_error(
                self.vcpus,
                "paused machine CPL0 syscall mode differs from this sandbox",
            ));
        }
        let dead_timeline = self.sandbox.status().is_unrecoverable()
            || self.sandbox.status().is_poisoned()
            || self.async_poisoned
            || self
                .config
                .halt_failed
                .load(std::sync::atomic::Ordering::Relaxed);
        prepare_paused_resume(&self.async_calls, &self.config, dead_timeline);
        let PausedMachine {
            inner,
            state,
            vcpus: _,
            cpl0_syscalls: _,
        } = paused;
        self.sandbox.resume_paused_smp(inner)?;
        self.sandbox.bind_net_user_scratch(&self.config.net);
        apply_resumed_paused_state(
            &self.async_calls,
            &self.config,
            &mut self.exited,
            &mut self.pending,
            &mut self.async_poisoned,
            state,
        );
        self.mark_clean()?;
        self.check_async_support()?;
        Ok(())
    }

    /// Atomically move this stopped SMP sandbox (`HvfAarch64`, `KvmX86_64`, or
    /// `MshvX86_64`) to an independent VM under its persistent
    /// [`InterruptHandle`](hyperlight_host::hypervisor::InterruptHandle)
    /// without advancing `snapshot_generation`.  Refuses deterministically when
    /// any `HostFs` handle/op, `SocketTable` socket/waiter, or pending async
    /// host call is active.
    pub fn move_smp(&mut self) -> Result<()> {
        let _ = expected_paused_backend_kind()?;
        self.check_ready()?;
        self.ensure_running()?;
        self.sandbox.move_smp()?;
        self.sandbox.bind_net_user_scratch(&self.config.net);
        Ok(())
    }

    /// Capture a linear, single-use 1-to-1 [`PausedMachine`] and revoke this
    /// source VM instance without advancing `snapshot_generation`.  Linux
    /// x86-64 KVM SMP only; refuses deterministically when any `HostFs`
    /// handle/op, `SocketTable` socket/waiter, or pending async host call is
    /// active.
    pub fn pause_kvm_smp(&mut self) -> Result<PausedMachine> {
        if !kvm_stopped_move_supported() {
            return Err(HyperlightError::NotSupported {
                reason: "stopped-machine live move requires x86-64 KVM split-irqchip SMP",
            }
            .into());
        }
        self.check_ready()?;
        self.ensure_running()?;
        let guest = *self.config.guest.lock().unwrap();
        let async_negotiated = self.config.async_inbox.lock().unwrap().negotiated;
        let inner = self.sandbox.pause_kvm_smp()?;
        let state =
            capture_paused_guest_state(&self.config, &mut self.pending, guest, async_negotiated);
        self.async_calls.clear();
        Ok(PausedMachine {
            inner,
            state,
            vcpus: self.vcpus,
            cpl0_syscalls: self.cpl0_syscalls,
        })
    }

    /// Consume a linear 1-to-1 [`PausedMachine`] into this sandbox, preserving
    /// its persistent [`InterruptHandle`](hyperlight_host::hypervisor::InterruptHandle)
    /// and `snapshot_generation`.  Linux x86-64 KVM SMP only; recovers a
    /// cancelled SMP sandbox by clearing dead-timeline `async_calls`,
    /// `async_inbox`, `HostFs`, and `SocketTable` state before running the
    /// destination quiescence check.
    pub fn resume_paused_kvm_smp(&mut self, paused: PausedMachine) -> Result<()> {
        if !kvm_stopped_move_supported() {
            return Err(HyperlightError::NotSupported {
                reason: "stopped-machine live move requires x86-64 KVM split-irqchip SMP",
            }
            .into());
        }
        validate_paused_backend_kind(
            &paused,
            PausedBackendKind::KvmX86_64,
            "paused machine backend does not match destination KVM hypervisor",
        )?;
        if self.vcpus != paused.vcpus {
            return Err(vcpus_error(
                self.vcpus,
                format!(
                    "paused machine carries {} vCPUs; this sandbox has {}",
                    paused.vcpus, self.vcpus
                ),
            ));
        }
        if self.cpl0_syscalls != paused.cpl0_syscalls {
            return Err(vcpus_error(
                self.vcpus,
                "paused machine CPL0 syscall mode differs from this sandbox",
            ));
        }
        let dead_timeline = self.sandbox.status().is_unrecoverable()
            || self.sandbox.status().is_poisoned()
            || self.async_poisoned
            || self
                .config
                .halt_failed
                .load(std::sync::atomic::Ordering::Relaxed);
        prepare_paused_resume(&self.async_calls, &self.config, dead_timeline);
        let PausedMachine {
            inner,
            state,
            vcpus: _,
            cpl0_syscalls: _,
        } = paused;
        self.sandbox.resume_paused_kvm_smp(inner)?;
        self.sandbox.bind_net_user_scratch(&self.config.net);
        apply_resumed_paused_state(
            &self.async_calls,
            &self.config,
            &mut self.exited,
            &mut self.pending,
            &mut self.async_poisoned,
            state,
        );
        self.mark_clean()?;
        self.check_async_support()?;
        Ok(())
    }

    /// Atomically move this stopped x86-64 KVM SMP sandbox to an independent
    /// KVM VM under its persistent [`InterruptHandle`](hyperlight_host::hypervisor::InterruptHandle)
    /// without advancing `snapshot_generation`.  Linux x86-64 KVM SMP only;
    /// refuses deterministically when any `HostFs` handle/op, `SocketTable`
    /// socket/waiter, or pending async host call is active.
    pub fn move_kvm_smp(&mut self) -> Result<()> {
        if !kvm_stopped_move_supported() {
            return Err(HyperlightError::NotSupported {
                reason: "stopped-machine live move requires x86-64 KVM split-irqchip SMP",
            }
            .into());
        }
        self.check_ready()?;
        self.ensure_running()?;
        self.sandbox.move_kvm_smp()?;
        self.sandbox.bind_net_user_scratch(&self.config.net);
        Ok(())
    }

    /// Return cumulative host call, per-port VM exit, MSI, and dormant-AP
    /// counters for this Linux x86-64 KVM SMP sandbox.
    #[cfg(all(feature = "smp", target_os = "linux", target_arch = "x86_64"))]
    pub fn kvm_smp_exit_stats(&self) -> Result<KvmSmpExitStats> {
        Ok(self.sandbox.kvm_smp_exit_stats()?)
    }

    /// Return cumulative host call, per-port VM exit, IPI, and dormant-AP
    /// counters for this Linux x86-64 MSHV SMP sandbox.
    #[cfg(all(
        feature = "smp",
        feature = "mshv",
        target_os = "linux",
        target_arch = "x86_64"
    ))]
    pub fn mshv_smp_exit_stats(&self) -> Result<KvmSmpExitStats> {
        Ok(self.sandbox.mshv_smp_exit_stats()?)
    }

    /// Return cumulative host call, per-port VM exit, IPI, and dormant-AP
    /// counters for this Windows x86-64 WHP SMP sandbox.
    #[cfg(all(feature = "smp", target_os = "windows", target_arch = "x86_64"))]
    pub fn whp_smp_exit_stats(&self) -> Result<KvmSmpExitStats> {
        Ok(self.sandbox.whp_smp_exit_stats()?)
    }

    /// Return cumulative host call, VM exit, SGI, and dormant-AP counters for
    /// this macOS Apple Silicon HVF SMP sandbox.
    #[cfg(all(feature = "smp", target_os = "macos", target_arch = "aarch64"))]
    pub fn hvf_smp_exit_stats(&self) -> Result<KvmSmpExitStats> {
        Ok(self.sandbox.hvf_smp_exit_stats()?)
    }

    /// Return cumulative SMP exit counters for this sandbox on the active
    /// platform backend (`kvm_smp_exit_stats` / `mshv_smp_exit_stats` on Linux
    /// x86-64; `whp_smp_exit_stats` on Windows x86-64; `hvf_smp_exit_stats` on
    /// macOS Apple Silicon).
    #[cfg(all(
        feature = "smp",
        any(
            all(target_os = "linux", target_arch = "x86_64"),
            all(target_os = "windows", target_arch = "x86_64"),
            all(target_os = "macos", target_arch = "aarch64")
        )
    ))]
    pub fn smp_exit_stats(&self) -> Result<KvmSmpExitStats> {
        self.sandbox.smp_exit_stats().ok_or_else(|| {
            HyperlightError::NotSupported {
                reason: "SMP exit counters require a multi-vCPU sandbox",
            }
            .into()
        })
    }

    /// Write an ELF64 `ET_CORE` crash dump of all initialized vCPUs (`tid = 1..=N`)
    /// to `HYPERLIGHT_CORE_DUMP_DIR` (or the system temporary directory when unset).
    #[cfg(all(
        feature = "crashdump",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    pub fn generate_crashdump(&mut self) -> Result<()> {
        Ok(self.sandbox.generate_crashdump()?)
    }

    /// Write an ELF64 `ET_CORE` crash dump of all initialized vCPUs (`tid = 1..=N`)
    /// to `dir`.
    #[cfg(all(
        feature = "crashdump",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    pub fn generate_crashdump_to_dir(&mut self, dir: impl Into<PathBuf>) -> Result<()> {
        Ok(self.sandbox.generate_crashdump_to_dir(dir)?)
    }
}

/// Restore a sandbox from a saved snapshot — the [`SandboxBuilder::from_snapshot`]
/// path.
///
/// Creates a default [`GuestConfig`] (the snapshot already has the guest's
/// cmdline/initrd), registers host functions, and rebuilds a
/// [`Sandbox`] from the snapshot.  `mounts` are the restored
/// guest's: the kernel reads them through `GetMounts` on its `resume`
/// entry and makes its mount table match.
#[allow(clippy::too_many_arguments)]
fn restore_snapshot(
    snapshot: Arc<Snapshot>,
    mounts: Vec<Mount>,
    network: Option<NetworkPolicy>,
    listen_ports: Option<ListenPorts>,
    listen_redirect: Option<IpAddr>,
    host_functions: HostFunctionTable,
    guest_log_level: Option<tracing::level_filters::LevelFilter>,
    guest_core_dump: Option<bool>,
    console: Console,
) -> Result<(Sandbox, GuestConfig)> {
    // The snapshot's own layout sizes the guest; the config carries the
    // size the snapshot recorded, if it did.
    let config = GuestConfig::new(
        String::new(),
        snapshot_scratch_mb(&snapshot).map(mb_to_bytes),
        0,
        0,
        mounts,
        network,
        listen_ports,
        listen_redirect,
    )
    .with_host_functions(host_functions)
    .with_console(console);
    let mut hf = HostFunctions::default();
    config.register(&mut hf)?;

    // The restoring VM must declare the same MSRs as the saving VM: the
    // snapshot persists exactly those MSRs and restore validates them
    // against this set (see [`GUEST_MSRS`]).  from_snapshot takes the
    // layout sizes from the snapshot itself, so we only set the ones we
    // know to match (avoiding a spurious layout-override warning) and let
    // it override scratch.
    let mut builder = apply_guest_msrs(apply_transport(
        VmBuilder::from_snapshot(snapshot).host_functions(hf),
    ))?;
    if let Some(level) = guest_log_level {
        builder = builder.guest_log_level(level);
    }
    builder = apply_debug_options(builder, guest_core_dump, None);

    let sandbox = builder.build()?;
    Ok((sandbox, config))
}

// ── Tests ───────────────────────────────────────────────────────────────

#[cfg(all(test, not(loom)))]
mod tests {
    use std::io::Write;

    use super::*;

    #[tokio::test]
    #[ignore = "requires a hypervisor and build-elfloader/python-rootfs.cpio"]
    async fn pending_network_calls_are_interrupted_on_restore() {
        let rootfs =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("build-elfloader/python-rootfs.cpio");
        for (socket_type, setup, operation) in [
            ("SOCK_STREAM", "", "s.connect(('192.0.2.1', 9))"),
            ("SOCK_DGRAM", "", "s.sendto(b'data', ('192.0.2.1', 9))"),
            (
                "SOCK_DGRAM",
                "s.connect(('192.0.2.1', 9))\n",
                "s.send(b'data')",
            ),
        ] {
            let mut app = SandboxBuilder::from_initrd(&rootfs)
                .network(NetworkPolicy::BlockList(
                    BlockList::from_hosts(&["localhost"]).unwrap(),
                ))
                .echo_output(false)
                .boot()
                .unwrap();
            // Python retries interrupted sends; restored connected sockets are dead.
            let completion = if socket_type == "SOCK_STREAM" || !setup.is_empty() {
                let error = if setup.is_empty() { "EINTR" } else { "EPIPE" };
                format!(
                    "try:\n    {operation}\n    raise AssertionError('not interrupted')\n\
                     except OSError as e:\n    assert e.errno == errno.{error}, e\n"
                )
            } else {
                // Python may retry EINTR before restored writable readiness
                // has been published for this nonblocking datagram socket.
                format!(
                    "try:\n    assert {operation} == 4\n\
                     except BlockingIOError as e:\n    assert e.errno == errno.EAGAIN, e\n"
                )
            };
            app.run(format!(
                "import socket, errno\ns = socket.socket(socket.AF_INET, socket.{socket_type})\n\
                 s.setblocking(False)\n\
                 {setup}\n\
                 import select\n\
                 if s.type == socket.SOCK_DGRAM: assert select.select([], [s], [], 1)[1]"
            ))
            .await
            .unwrap();
            app.submit(format!("{completion}s.close()\nprint('resumed')"))
                .unwrap();
            assert!(app.async_calls.is_pending());
            let snapshot = app.snapshot().unwrap();
            app.restore(snapshot).unwrap();
            let result = tokio::time::timeout(std::time::Duration::from_secs(5), async {
                loop {
                    match app.step().await.unwrap() {
                        Yield::Blocked { .. } => {}
                        result => break result,
                    }
                }
            })
            .await
            .unwrap();
            assert_eq!(
                result,
                Yield::CallDone,
                "{operation}\n{}{}",
                app.drain_output(),
                app.drain_stderr()
            );
            assert!(app.drain_output().contains("resumed"));
            if app.async_calls.is_pending() {
                app.snapshot().unwrap();
                assert_eq!(app.step().await.unwrap(), Yield::Blocked { until: None });
            }
            assert!(!app.async_calls.is_pending());
            app.snapshot().unwrap();
        }
    }

    #[test]
    #[ignore = "requires a hypervisor and build-elfloader/python-rootfs.cpio"]
    fn restore_discards_prepared_replies() {
        use futures::{FutureExt, future::poll_fn};
        let rootfs =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("build-elfloader/python-rootfs.cpio");
        let mut app = SandboxBuilder::from_initrd(rootfs)
            .async_host_function("work", |_| async { Ok("7".into()) })
            .echo_output(false)
            .boot()
            .unwrap();
        app.submit(
            "import hyperlight\ntry:\n    hyperlight.call('work')\n    raise AssertionError('stale result')\n\
             except RuntimeError as e:\n    assert 'Interrupted system call' in str(e), e\n\
             print('interrupted')"
        ).unwrap();
        assert_eq!(
            poll_fn(|cx| app.async_calls.poll_batch(cx))
                .now_or_never()
                .unwrap()
                .unwrap(),
            async_calls::Wake::Calls
        );
        let snapshot = app.snapshot().unwrap();
        app.restore(snapshot).unwrap();
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async {
                loop {
                    match app.step().await.unwrap() {
                        Yield::CallDone => break,
                        Yield::Blocked { .. } => {}
                        other => panic!("{other:?}: {}", app.drain_output()),
                    }
                }
            });
        assert!(app.drain_output().contains("interrupted"));
        app.snapshot().unwrap();
    }

    #[test]
    #[ignore = "requires a hypervisor and build-elfloader/python-rootfs.cpio"]
    fn malformed_batches_do_not_partially_wake_waiters() {
        let rootfs =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("build-elfloader/python-rootfs.cpio");
        let mut app = SandboxBuilder::from_initrd(rootfs)
            .async_host_function("wait", |_| std::future::pending())
            .echo_output(false)
            .boot()
            .unwrap();
        app.submit("import hyperlight; assert hyperlight.call('wait') == 7")
            .unwrap();
        let mut valid = vec![
            1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, b'7',
        ];
        valid[8..16].copy_from_slice(&(async_calls::GUEST_ID_BIT + 1).to_le_bytes());
        let mut bad_version = valid.clone();
        bad_version[0] = 2;
        let mut unknown_id = valid.clone();
        unknown_id[8] = 2;
        let mut bad_length = valid.clone();
        bad_length[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
        let mut duplicate = valid.clone();
        duplicate[4] = 2;
        duplicate.extend_from_slice(&valid[8..]);
        let mut bad_tag = valid.clone();
        bad_tag[20] = 2;
        let mut bad_interrupt = valid.clone();
        bad_interrupt[20] = 3;
        let mut single_byte_interrupt = bad_interrupt.clone();
        single_byte_interrupt[16..20].copy_from_slice(&1u32.to_le_bytes());
        single_byte_interrupt.pop();
        let mut trailing = valid.clone();
        trailing.push(0);
        for batch in [
            vec![],
            bad_version,
            unknown_id,
            bad_length,
            duplicate,
            bad_tag,
            bad_interrupt,
            single_byte_interrupt,
            valid[..valid.len() - 1].to_vec(),
            trailing,
        ] {
            assert!(matches!(
                app.config.enter(&mut app.sandbox, "step_async", (batch,)),
                Err(Error::GuestSilent)
            ));
            assert!(app.config.call_in_flight());
        }
        assert_eq!(
            app.config
                .enter(&mut app.sandbox, "step_async", (valid,))
                .unwrap(),
            Yield::CallDone
        );
        app.async_calls.clear();
    }

    /// OCI tags forbid `+`, so a `+build` suffix on the crate version would
    /// make every snapshot save panic.
    #[test]
    fn snapshot_tag_is_the_release_and_the_key() {
        let tag = snapshot_tag().to_string();
        assert_eq!(tag, format!("{}-{SNAPSHOT_KEY}", env!("CARGO_PKG_VERSION")));
        assert_eq!(snapshot_tag_key(&tag), Some(SNAPSHOT_KEY));
        assert_eq!(
            describe_snapshot_tag(&tag),
            format!("{} ({SNAPSHOT_KEY})", env!("CARGO_PKG_VERSION"))
        );
    }

    #[cfg(unix)]
    #[test]
    fn stdin_wait_ends_on_cancel_and_later_reads_wait_again() {
        use std::io::Write;
        let (rx, mut tx) = std::io::pipe().unwrap();
        let canceller = StdinCanceller::default();
        let waiter = {
            let canceller = canceller.clone();
            let rx = rx.try_clone().unwrap();
            std::thread::spawn(move || read_fd(&rx, &canceller, 5_000_000))
        };
        std::thread::sleep(Duration::from_millis(30));
        canceller.cancel();
        assert_eq!(waiter.join().unwrap().unwrap(), Vec::<u8>::new());
        // A cancel is not sticky: data arriving afterwards is still read.
        tx.write_all(b"hi").unwrap();
        assert_eq!(read_fd(&rx, &canceller, 5_000_000).unwrap(), b"hi");
        // Dropping the owner ends every wait for good.
        drop(StdinCancel(canceller.clone()));
        assert!(read_fd(&rx, &canceller, 5_000_000).unwrap().is_empty());
    }

    /// The builder is `Sync` without the function being so: it may hold a
    /// `Cell`, or an `mpsc::Receiver`.
    #[test]
    fn the_interrupt_handle_hook_need_not_be_sync() {
        let cell = std::cell::Cell::new(false);
        let (_tx, rx) = std::sync::mpsc::channel::<()>();
        let builder = SandboxBuilder::from_initrd("rootfs.cpio").on_interrupt_handle(move |_| {
            cell.set(true);
            let _ = rx.try_recv();
        });
        fn sync<T: Sync>(_: &T) {}
        sync(&builder);
    }

    /// A boot that fails before the sandbox exists drops the function
    /// uncalled, so a channel it would send on disconnects.
    #[test]
    fn a_boot_that_fails_first_never_calls_the_interrupt_handle_hook() {
        let (tx, rx) = std::sync::mpsc::channel();
        let err = SandboxBuilder::from_initrd("rootfs.cpio")
            .host_function("", |_| Ok(String::new()))
            .on_interrupt_handle(move |h| tx.send(h).unwrap())
            .boot()
            .err()
            .expect("booted with an empty host function name");
        assert!(matches!(err, Error::HostFunctionName { .. }), "{err:?}");
        assert!(matches!(
            rx.try_recv(),
            Err(std::sync::mpsc::TryRecvError::Disconnected)
        ));
    }

    #[test]
    fn guest_output_push_owned_matches_push() {
        let writes: &[&[u8]] = &[
            b"plain",
            "olé".as_bytes(),
            b"ends mid \xe2\x82",
            b"\xac done",
            b"\xff bad",
            b"\xc3",
            b"A",
            b"\xf0\x9f",
            b"\x98\x80!",
            b"",
            b"tail \xe2",
        ];
        let (mut a, mut b) = (GuestOutput::default(), GuestOutput::default());
        let (mut ta, mut tb) = (String::new(), String::new());
        for w in writes {
            ta += &a.push(w);
            tb += &b.push_owned(w.to_vec());
            assert_eq!(ta, tb);
            assert_eq!(a.partial, b.partial);
        }
        assert_eq!(a.finish(), b.finish());
    }

    #[test]
    fn guest_output_joins_split_characters_and_replaces_bad_bytes() {
        let mut out = GuestOutput::default();
        let mut text = out.push(b"ol\xc3");
        assert_eq!(text, "ol");
        text += &out.push(b"\xa9 \xff!");
        assert_eq!(text, "olé \u{fffd}!");
        text += &out.push(b"\xe2\x82");
        text += &out.push(b"\xac");
        assert_eq!(text, "olé \u{fffd}!€");
        assert!(out.partial.is_empty());
        // Finished by the next write, even after the text so far is taken.
        text += &out.push(b"x\xf0\x9f");
        assert_eq!(std::mem::take(&mut text), "olé \u{fffd}!€x");
        text += &out.push(b"\x98");
        text += &out.push(b"\x80 ok");
        assert_eq!(text, "\u{1f600} ok");
        // A lead byte the next write does not continue.
        text += &out.push(b"\xc3");
        text += &out.push(b"A");
        assert_eq!(text, "\u{1f600} ok\u{fffd}A");
        assert!(out.partial.is_empty());

        // A stray lead byte, then a write that starts a character of its
        // own: the character survives, in order.
        let mut out = GuestOutput::default();
        let mut text = out.push(b"ol\xe9");
        text += &out.push("€5".as_bytes());
        text += &out.push(b"\n");
        assert_eq!(text, "ol\u{fffd}€5\n");
        // Ones that leave a new cut-short character behind each time.
        let mut out = GuestOutput::default();
        let mut text = out.push(b"\xc3");
        text += &out.push(b"\xe2a\xf0\x9f\x98");
        let tail = out.push(b"\x80");
        assert_eq!(tail, "\u{1f600}");
        text += &tail;
        assert_eq!(text, "\u{fffd}\u{fffd}a\u{1f600}");
        assert!(out.partial.is_empty());
        // The guest ends with half a character: it reads as U+FFFD.
        assert_eq!(out.push(b"!\xe2\x82"), "!");
        assert_eq!(out.finish(), "\u{fffd}");
        assert_eq!(out.finish(), "");
    }

    #[test]
    fn snapshot_tag_key_reads_only_a_keyed_tag() {
        assert_eq!(snapshot_tag_key("0.14.0"), None);
        assert_eq!(
            snapshot_tag_key("0.15.0-rc1-kdeadbeefdeadbeef-c2"),
            Some("kdeadbeefdeadbeef-c2")
        );
        assert_eq!(snapshot_tag_key("0.15.0-kappa-c2"), None);
        assert_eq!(
            snapshot_tag_key(snapshot_tag().as_ref()),
            Some(SNAPSHOT_KEY)
        );
        assert_eq!(describe_snapshot_tag("0.14.0"), "0.14.0");
    }

    /// A name given twice reaches the guest once, with the last value.
    #[test]
    fn env_names_given_twice_keep_the_last() {
        let config = GuestConfig::new(String::new(), None, 0, 0, Vec::new(), None, None, None);
        config.set_env_vars(&[("A", "1"), ("B", "2"), ("A", "3")]);
        assert_eq!(*config.env_str.lock().unwrap(), "B=2\0A=3\0");
    }

    /// Listen ports alone opt into networking, inbound only (see
    /// hostnet's empty_allow_list_serves_but_reaches_nothing); neither
    /// leaves it off.
    #[test]
    fn listen_ports_alone_enable_networking() {
        let config =
            |ports| GuestConfig::new(String::new(), None, 0, 0, Vec::new(), None, ports, None);
        assert!(!config(None).net.is_enabled());
        assert!(
            config(Some(ListenPorts::from_ports([8080])))
                .net
                .is_enabled()
        );
    }

    #[test]
    fn capture_keeps_everything_under_the_limit() {
        let mut c = Capture::default();
        c.push("hello ", 16);
        c.push("world", 16);
        assert_eq!(
            c.take(),
            CapturedOutput {
                text: "hello world".into(),
                omitted: 0
            }
        );
    }

    #[test]
    fn capture_keeps_the_beginning_and_counts_the_rest() {
        let mut c = Capture::default();
        c.push("abcdef", 4);
        // Room for one more byte later, but the stream has a hole now.
        c.push("g", 8);
        let out = c.take();
        assert_eq!(out.text, "abcd");
        assert_eq!(out.omitted, 3);
        assert!(out.truncated());
        // Drained: a new budget.
        c.push("xy", 4);
        assert_eq!(c.take().text, "xy");
    }

    #[test]
    fn capture_cuts_between_characters() {
        let mut c = Capture::default();
        // "é" is two bytes; the limit falls inside the second one.
        c.push("aéb", 2);
        let out = c.take();
        assert_eq!(out.text, "a");
        assert_eq!(out.omitted, 3);
    }

    #[test]
    fn capture_of_nothing() {
        let mut c = Capture::default();
        c.push("abc", 0);
        c.push("", 0);
        let out = c.take();
        assert_eq!(out.text, "");
        assert_eq!(out.omitted, 3);
    }

    #[test]
    fn capture_allocates_no_more_than_the_limit() {
        let mut c = Capture::default();
        for _ in 0..1000 {
            c.push(&"x".repeat(100), 10_000);
        }
        assert_eq!(c.text.len(), 10_000);
        assert_eq!(c.text.capacity(), 10_000);
        assert_eq!(c.omitted, 90_000);
    }

    #[test]
    fn paging_budget_is_75_percent() {
        let cfg = GuestConfig::new(
            String::new(),
            Some(256 * 1024 * 1024),
            0,
            0,
            Vec::new(),
            None,
            None,
            None,
        );
        assert_eq!(cfg.paging_budget(), 192 * 1024 * 1024);
    }

    #[test]
    fn resolve_entry_prefers_explicit() {
        let explicit = Some("/custom/bin/myapp".to_string());
        let initrd = Some(PathBuf::from("/nonexistent/initrd.cpio"));
        assert_eq!(
            resolve_entry(&explicit, &initrd),
            Some("/custom/bin/myapp".to_string())
        );
    }

    // -- CPIO parsing --
    //
    // These test the internal CPIO scanner against synthetic archives
    // to verify it correctly finds driver binaries and handles edge
    // cases (no driver, data-heavy entries, empty archives).

    /// Build a minimal newc-format CPIO entry.
    fn cpio_entry(name: &str, data: &[u8]) -> Vec<u8> {
        let namesize = name.len() + 1; // include NUL
        let filesize = data.len();
        let header = format!(
            "070701\
             00000000\
             00000000\
             00000000\
             00000000\
             00000001\
             00000000\
             {:08X}\
             00000000\
             00000000\
             00000000\
             00000000\
             {:08X}\
             00000000",
            filesize, namesize,
        );
        assert_eq!(header.len(), 110);

        let mut buf = Vec::new();
        buf.extend_from_slice(header.as_bytes());
        buf.extend_from_slice(name.as_bytes());
        buf.push(0);
        let name_pad = (4 - ((110 + namesize) % 4)) % 4;
        buf.extend(std::iter::repeat_n(0u8, name_pad));
        buf.extend_from_slice(data);
        let data_pad = (4 - (filesize % 4)) % 4;
        buf.extend(std::iter::repeat_n(0u8, data_pad));
        buf
    }

    fn cpio_trailer() -> Vec<u8> {
        cpio_entry("TRAILER!!!", &[])
    }

    fn write_cpio(dir: &Path, name: &str, entries: &[(&str, &[u8])]) -> PathBuf {
        let path = dir.join(name);
        let mut f = File::create(&path).unwrap();
        for (entry_name, data) in entries {
            f.write_all(&cpio_entry(entry_name, data)).unwrap();
        }
        f.write_all(&cpio_trailer()).unwrap();
        path
    }

    fn test_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("hl-test-{label}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn find_cpio_entry_detects_drivers() {
        let dir = test_dir("cpio-drivers");
        // pydriver in usr/local/bin
        let cpio = write_cpio(&dir, "py.cpio", &[("usr/local/bin/hl_pydriver", b"ELF")]);
        assert_eq!(
            find_cpio_entry(&cpio),
            Some("/usr/local/bin/hl_pydriver".to_string())
        );

        // nodedriver in usr/bin
        let cpio = write_cpio(&dir, "node.cpio", &[("usr/bin/hl_nodedriver", b"ELF")]);
        assert_eq!(
            find_cpio_entry(&cpio),
            Some("/usr/bin/hl_nodedriver".to_string())
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn find_cpio_entry_skips_non_drivers() {
        let dir = test_dir("cpio-nodriver");
        let big_data = vec![0xABu8; 1024];
        let cpio = write_cpio(
            &dir,
            "test.cpio",
            &[("etc/big_config", &big_data), ("usr/bin/python3", b"ELF")],
        );
        assert_eq!(find_cpio_entry(&cpio), None);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn find_cpio_entry_skips_data_to_find_driver() {
        let dir = test_dir("cpio-skip-data");
        let big_data = vec![0xABu8; 4096];
        let cpio = write_cpio(
            &dir,
            "test.cpio",
            &[
                ("etc/config", &big_data),
                ("usr/local/bin/hl_pydriver", b"ELF"),
            ],
        );
        assert_eq!(
            find_cpio_entry(&cpio),
            Some("/usr/local/bin/hl_pydriver".to_string())
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    // -- Mount / fstab tests --

    #[test]
    fn mount_rw_host_first() {
        let m = Mount::rw("/host/dir", "/guest/path");
        assert_eq!(m.host_path, PathBuf::from("/host/dir"));
        assert_eq!(m.guest_path, "/guest/path");
        assert!(!m.readonly);
    }

    #[test]
    fn mount_ro_host_first() {
        let m = Mount::ro("/host/dir", "/guest/path");
        assert_eq!(m.host_path, PathBuf::from("/host/dir"));
        assert_eq!(m.guest_path, "/guest/path");
        assert!(m.readonly);
    }

    /// An OCI layout directory whose index names one manifest per tag.
    fn layout_with_tags(tags: &[&str]) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("oci-layout"),
            r#"{"imageLayoutVersion":"1.0.0"}"#,
        )
        .unwrap();
        let manifests: Vec<String> = tags
            .iter()
            .map(|t| {
                format!(
                    r#"{{"mediaType":"application/vnd.oci.image.manifest.v1+json","digest":"sha256:0000000000000000000000000000000000000000000000000000000000000000","size":1,"annotations":{{"org.opencontainers.image.ref.name":"{t}"}}}}"#
                )
            })
            .collect();
        std::fs::write(
            dir.path().join("index.json"),
            format!(
                r#"{{"schemaVersion":2,"manifests":[{}]}}"#,
                manifests.join(",")
            ),
        )
        .unwrap();
        dir
    }

    fn load_error(dir: &Path) -> Error {
        match load_snapshot(dir) {
            Err(e) => e,
            Ok(_) => panic!("a snapshot with no blobs loaded"),
        }
    }

    #[test]
    fn a_snapshot_with_another_key_names_the_release_that_saved_it() {
        let dir = layout_with_tags(&["0.14.0", "0.0.1-k0000000000000000-c0"]);
        let err = load_error(dir.path());
        match &err {
            Error::SnapshotRelease { saved_by, this, .. } => {
                assert_eq!(saved_by, "0.14.0, 0.0.1 (k0000000000000000-c0)");
                assert_eq!(
                    *this,
                    format!("{} ({SNAPSHOT_KEY})", env!("CARGO_PKG_VERSION"))
                );
            }
            other => panic!("expected SnapshotRelease, got {other}"),
        }
        assert!(err.to_string().contains("save it again"));
    }

    #[test]
    fn a_snapshot_with_this_key_loads_whatever_release_saved_it() {
        // The tag matches on the key, so the load goes on to the layout
        // code, which fails on the missing blob rather than on the tag.
        let dir = layout_with_tags(&[&format!("0.0.1-{SNAPSHOT_KEY}")]);
        let err = load_error(dir.path());
        assert!(
            !matches!(err, Error::SnapshotRelease { .. }),
            "refused by key: {err}"
        );
        assert!(
            !err.to_string().contains("no manifest tagged"),
            "tag not matched: {err}"
        );
    }

    #[test]
    fn fstab_entries_are_the_arg_without_the_brackets() {
        let mounts = [Mount::rw("/a", "/mnt/a"), Mount::ro("/b", "/mnt/b")];
        let entries = fstab_entries(&mounts).unwrap();
        assert_eq!(
            entries,
            "0:/mnt/a:hostfs:0x0:immediate:mkmp 1:/mnt/b:hostfs:0x1:immediate:mkmp"
        );
        assert_eq!(
            fstab_arg(&mounts).unwrap(),
            format!(" vfs.fstab=[{entries}]")
        );
        assert_eq!(fstab_entries(&[]).unwrap(), "");
    }

    #[test]
    fn fstab_entries_stop_at_what_the_kernel_takes() {
        let many: Vec<Mount> = (0..=MOUNTS_MAX)
            .map(|i| Mount::rw("/tmp", format!("/mnt/{i}")))
            .collect();
        assert!(fstab_entries(&many[..MOUNTS_MAX]).is_ok());
        assert!(matches!(
            fstab_entries(&many),
            Err(Error::MountTable { mounts, .. }) if mounts == MOUNTS_MAX + 1
        ));
        let long = [Mount::rw(
            "/tmp",
            format!("/mnt/{}", "x".repeat(FSTAB_ENTRIES_MAX)),
        )];
        assert!(matches!(
            fstab_entries(&long),
            Err(Error::MountTable { .. })
        ));
    }

    #[test]
    fn fstab_single_rw_mount() {
        let arg = fstab_arg(&[Mount::rw("/tmp/share", "/mnt/host")]).unwrap();
        assert_eq!(arg, " vfs.fstab=[0:/mnt/host:hostfs:0x0:immediate:mkmp]");
    }

    #[test]
    fn fstab_mount_points_have_no_trailing_slash() {
        let arg = fstab_arg(&[Mount::rw("/tmp/share", "/mnt/host//")]).unwrap();
        assert_eq!(arg, " vfs.fstab=[0:/mnt/host:hostfs:0x0:immediate:mkmp]");
    }

    #[test]
    fn fstab_only_a_host_directory_is_immediate() {
        struct Never;
        impl FsBackend for Never {
            fn stat<'a>(&'a self, _: &'a str) -> FsFuture<'a, FileStat> {
                unimplemented!()
            }
            fn read<'a>(&'a self, _: &'a str, _: u64, _: &'a mut [u8]) -> FsFuture<'a, usize> {
                unimplemented!()
            }
            fn write<'a>(&'a self, _: &'a str, _: Option<u64>, _: &'a [u8]) -> FsFuture<'a, ()> {
                unimplemented!()
            }
            fn create_dir<'a>(&'a self, _: &'a str) -> FsFuture<'a, ()> {
                unimplemented!()
            }
            fn remove<'a>(&'a self, _: &'a str) -> FsFuture<'a, ()> {
                unimplemented!()
            }
            fn truncate<'a>(&'a self, _: &'a str, _: u64) -> FsFuture<'a, ()> {
                unimplemented!()
            }
            fn list<'a>(&'a self, _: &'a str) -> FsFuture<'a, Vec<DirEntry>> {
                unimplemented!()
            }
            fn rename<'a>(&'a self, _: &'a str, _: &'a str) -> FsFuture<'a, ()> {
                unimplemented!()
            }
        }
        let mounts = [
            Mount::ro("/a", "/mnt/a"),
            Mount::backend(Arc::new(Never), "/mnt/b", false),
        ];
        assert_eq!(
            fstab_entries(&mounts).unwrap(),
            "0:/mnt/a:hostfs:0x1:immediate:mkmp 1:/mnt/b:hostfs:0x0::mkmp"
        );
    }

    fn cmdline_of(entry: Option<&str>, mounts: Vec<Mount>) -> String {
        make_guest_config(
            entry,
            64 << 20,
            0,
            0,
            mounts,
            None,
            None,
            None,
            HostFunctionTable::default(),
            Console::default(),
        )
        .unwrap()
        .cmdline
    }

    #[test]
    fn cmdline_separator_follows_kernel_params() {
        let mount = || vec![Mount::rw("/tmp/share", "/mnt/host")];
        assert_eq!(
            cmdline_of(None, mount()),
            "unikraft-hyperlight vfs.fstab=[0:/mnt/host:hostfs:0x0:immediate:mkmp] --"
        );
        assert_eq!(
            cmdline_of(Some("/driver"), mount()),
            "unikraft-hyperlight vfs.fstab=[0:/mnt/host:hostfs:0x0:immediate:mkmp] -- /driver"
        );
        assert_eq!(
            cmdline_of(Some("/driver"), vec![]),
            "unikraft-hyperlight /driver"
        );
        assert_eq!(cmdline_of(None, vec![]), "unikraft-hyperlight");
    }

    #[test]
    fn vcpu_counts_are_checked_before_any_boot() {
        let check = |n, restored, scratch| validate_vcpus(n, restored, false, scratch, None);
        assert!(check(1, true, None).is_ok());
        for bad in [0, 65, 9] {
            assert!(matches!(check(bad, false, None), Err(Error::Vcpus { .. })));
        }
        assert!(matches!(check(2, true, None), Err(Error::Vcpus { .. })));
        assert!(matches!(check(2, false, Some(0)), Err(Error::Vcpus { .. })));
        let honest = check(2, false, Some(64));
        if cfg!(all(
            feature = "smp",
            any(
                all(target_os = "linux", target_arch = "x86_64"),
                all(target_os = "windows", target_arch = "x86_64"),
                all(target_os = "macos", target_arch = "aarch64")
            )
        )) {
            assert!(honest.is_ok());
        } else {
            assert!(matches!(honest, Err(Error::Vcpus { .. })));
        }
    }

    #[cfg(all(
        feature = "smp-embedded-guest",
        any(
            all(target_os = "linux", target_arch = "x86_64"),
            all(target_os = "windows", target_arch = "x86_64"),
            all(target_os = "macos", target_arch = "aarch64")
        )
    ))]
    #[test]
    fn the_embedded_smp_guest_never_boots_under_another_abi() {
        for builder in [
            SandboxBuilder::from_embedded_smp_cpl0()
                .smp_cpl0_syscalls(false)
                .vcpus(2),
            SandboxBuilder::from_embedded_smp_cpl0()
                .kernel("/nonexistent")
                .vcpus(2),
            SandboxBuilder::from_embedded_smp_cpl0(),
            SandboxBuilder::from_embedded_smp_elf(),
        ] {
            assert!(matches!(builder.boot(), Err(Error::Vcpus { .. })));
        }
    }

    #[test]
    fn smp_snapshot_operations_are_refused_and_one_vcpu_is_not() {
        assert!(refuse_smp_snapshot(1, "snapshot").is_ok());
        for n in [2, 4, 8] {
            assert!(matches!(
                refuse_smp_snapshot(n, "restore"),
                Err(Error::Vcpus { requested, .. }) if requested == n
            ));
        }
    }

    #[test]
    fn the_cpl0_syscall_boot_is_explicit_and_never_falls_back() {
        let check = |n, kernel| validate_vcpus(n, false, false, None, Some(kernel));
        assert!(matches!(check(1, true), Err(Error::Vcpus { .. })));
        assert!(matches!(check(2, false), Err(Error::Vcpus { .. })));
        let ok = check(2, true);
        if cfg!(all(
            feature = "smp",
            any(
                all(target_os = "linux", target_arch = "x86_64"),
                all(target_os = "windows", target_arch = "x86_64"),
                all(target_os = "macos", target_arch = "aarch64")
            )
        )) {
            assert!(ok.is_ok());
        } else {
            assert!(matches!(ok, Err(Error::Vcpus { .. })));
        }
    }

    #[test]
    fn an_smp_initrd_is_read_whole_or_refused() {
        let dir = std::env::temp_dir().join(format!("hluk-initrd-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = |name: &str, len: usize| {
            let path = dir.join(name);
            std::fs::write(&path, vec![7u8; len]).unwrap();
            path
        };
        assert_eq!(smp_initrd_len(&file("fits", 100), 2, 100).unwrap(), 100);
        for (name, len) in [("empty", 0), ("over", 101)] {
            let err = smp_initrd_len(&file(name, len), 2, 100).unwrap_err();
            assert!(matches!(err, Error::Vcpus { .. }));
            assert!(err.to_string().contains("never truncated"), "{err}");
        }
        assert!(matches!(
            smp_initrd_len(&dir, 2, 100),
            Err(Error::Vcpus { .. })
        ));
        assert!(matches!(
            smp_initrd_len(&dir.join("missing"), 2, 100),
            Err(Error::Vcpus { .. })
        ));
        assert_eq!(SMP_INITRD_LOW_MAX, 17_547_264);
        assert_eq!(SMP_INITRD_MAX, 268_435_456);
        assert_eq!(smp_initrd_base(0), None);
        assert_eq!(smp_initrd_base(1), Some(0xFEF0_0000));
        assert_eq!(smp_initrd_base(17_547_264), Some(0xFEF0_0000));
        assert_eq!(smp_initrd_base(17_547_265), Some(0x1_0000_0000));
        assert_eq!(smp_initrd_base(42_508_800), Some(0x1_0000_0000));
        assert_eq!(smp_initrd_base(42_512_384), Some(0x1_0000_0000));
        assert_eq!(smp_initrd_base(71_413_760), Some(0x1_0000_0000));
        assert_eq!(smp_initrd_base(268_435_456), Some(0x1_0000_0000));
        assert_eq!(smp_initrd_base(268_435_457), None);
        assert_eq!(smp_initrd_base(u64::MAX), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn sealed_smp_initrd_validation_enforces_bounds_and_exclusivity() {
        assert!(validate_sealed_smp_initrd(1, false, false, None, SMP_INITRD_MAX).is_ok());
        assert!(validate_sealed_smp_initrd(1, true, true, None, SMP_INITRD_MAX).is_ok());
        for vcpus in [2, 4, 8] {
            for len in [
                1,
                SMP_INITRD_LOW_MAX,
                SMP_INITRD_LOW_MAX + 1,
                SMP_INITRD_MAX,
            ] {
                assert!(
                    validate_sealed_smp_initrd(vcpus, false, false, Some(len), SMP_INITRD_MAX)
                        .is_ok()
                );
            }
        }
        for bad_len in [0, SMP_INITRD_MAX + 1] {
            let err = validate_sealed_smp_initrd(2, false, false, Some(bad_len), SMP_INITRD_MAX)
                .unwrap_err();
            assert!(matches!(err, Error::Vcpus { requested: 2, .. }));
            assert!(err.to_string().contains("never truncated"), "{err}");
        }
        for bad_vcpus in [0, 1] {
            assert!(matches!(
                validate_sealed_smp_initrd(bad_vcpus, false, false, Some(4096), SMP_INITRD_MAX),
                Err(Error::Vcpus { requested, .. }) if requested == bad_vcpus
            ));
        }
        assert!(matches!(
            validate_sealed_smp_initrd(2, false, true, Some(4096), SMP_INITRD_MAX),
            Err(Error::Vcpus { requested: 2, .. })
        ));
        for vcpus in [1, 2] {
            assert!(matches!(
                validate_sealed_smp_initrd(vcpus, true, false, Some(4096), SMP_INITRD_MAX),
                Err(Error::Vcpus { requested, .. }) if requested == vcpus
            ));
        }
    }

    #[cfg(all(
        feature = "smp",
        any(
            all(target_os = "linux", target_arch = "x86_64"),
            all(target_os = "windows", target_arch = "x86_64"),
            all(target_os = "macos", target_arch = "aarch64")
        )
    ))]
    #[test]
    fn sealed_smp_initrd_builder_and_file_sealing_checks() {
        let dir = std::env::temp_dir().join(format!("hluk-sealed-initrd-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = |name: &str, len: usize| {
            let path = dir.join(name);
            std::fs::write(&path, vec![0x5Au8; len]).unwrap();
            path
        };

        let sealed = SealedSmpInitrd::new(&[0x5Au8; 64]).unwrap();
        assert_eq!(sealed.orig_len(), 64);

        // Refused on vcpus == 1 (default) and when combined with initrd(path).
        assert!(matches!(
            SandboxBuilder::from_kernel("/nonexistent")
                .sealed_smp_initrd(sealed.clone())
                .boot(),
            Err(Error::Vcpus { requested: 1, .. })
        ));
        assert!(matches!(
            SandboxBuilder::from_initrd("/nonexistent.cpio")
                .vcpus(2)
                .sealed_smp_initrd(sealed.clone())
                .boot(),
            Err(Error::Vcpus { requested: 2, .. })
        ));
        assert!(matches!(
            SandboxBuilder::from_kernel("/nonexistent")
                .sealed_smp_initrd(sealed)
                .initrd("/nonexistent.cpio")
                .vcpus(2)
                .boot(),
            Err(Error::Vcpus { requested: 2, .. })
        ));

        let fits = file("fits", 100);
        let from_file = seal_smp_initrd_file(&fits, Some(100), 2, 100).unwrap();
        assert_eq!(from_file.orig_len(), 100);
        let changed = seal_smp_initrd_file(&fits, Some(99), 2, 100).unwrap_err();
        assert!(matches!(changed, Error::Vcpus { requested: 2, .. }));
        assert!(changed.to_string().contains("changed while it was read"));

        for (name, len) in [("empty", 0), ("over", 101)] {
            assert!(matches!(
                seal_smp_initrd_file(&file(name, len), None, 2, 100),
                Err(Error::Vcpus { requested: 2, .. })
            ));
        }
        assert!(matches!(
            seal_smp_initrd_file(&dir, None, 2, 100),
            Err(Error::Vcpus { requested: 2, .. })
        ));
        assert!(matches!(
            seal_smp_initrd_file(&dir.join("missing"), None, 2, 100),
            Err(Error::Vcpus { requested: 2, .. })
        ));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn fstab_no_mounts_is_empty() {
        assert_eq!(fstab_arg(&[]).unwrap(), "");
    }

    #[cfg(all(
        feature = "crashdump",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    #[test]
    fn builder_records_guest_core_dump_setting() {
        let off = SandboxBuilder::from_initrd("/nonexistent.cpio").guest_core_dump(false);
        assert_eq!(off.guest_core_dump, Some(false));
        let on = SandboxBuilder::from_initrd("/nonexistent.cpio").guest_core_dump(true);
        assert_eq!(on.guest_core_dump, Some(true));
    }

    #[cfg(all(
        feature = "gdb",
        debug_assertions,
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    #[test]
    fn builder_records_guest_debug_port() {
        let b = SandboxBuilder::from_initrd("/nonexistent.cpio").guest_debug_port(9123);
        assert_eq!(b.guest_debug_port, Some(9123));
    }

    #[test]
    fn fstab_rejects_a_path_the_kernel_would_misparse() {
        for bad in ["relative", "/mnt/a b", "/mnt/a:b", "/mnt/[a]"] {
            assert!(
                fstab_arg(&[Mount::rw("/tmp", bad)]).is_err(),
                "{bad:?} was accepted"
            );
        }
    }

    #[test]
    fn fstab_multiple_mixed_mounts() {
        let arg = fstab_arg(&[Mount::rw("/a", "/mnt/a"), Mount::ro("/b", "/mnt/b")]).unwrap();
        assert_eq!(
            arg,
            " vfs.fstab=[0:/mnt/a:hostfs:0x0:immediate:mkmp 1:/mnt/b:hostfs:0x1:immediate:mkmp]"
        );
    }

    #[test]
    fn single_request_is_added_as_a_token_on_the_options_line() {
        assert_eq!(with_single_request(""), "");
        assert_eq!(
            with_single_request("nameserver 10.0.0.1"),
            "nameserver 10.0.0.1\noptions single-request\n"
        );
        assert_eq!(
            with_single_request("nameserver 10.0.0.1\noptions ndots:5\n"),
            "nameserver 10.0.0.1\noptions ndots:5 single-request\n"
        );
        // Already there: left alone.
        assert_eq!(
            with_single_request("options ndots:5 single-request\n"),
            "options ndots:5 single-request\n"
        );
        // A different option, and a comment, are not the option.
        assert_eq!(
            with_single_request("options single-request-reopen\n"),
            "options single-request-reopen single-request\n"
        );
        assert_eq!(
            with_single_request("# single-request\nnameserver 10.0.0.1\n"),
            "# single-request\nnameserver 10.0.0.1\noptions single-request\n"
        );
    }

    #[test]
    fn default_scratch_follows_the_driver_in_the_initrd() {
        let dir = std::env::temp_dir().join(format!("hluk-scratch-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let node = write_cpio(
            &dir,
            "node.cpio",
            &[("usr/local/bin/hl_nodedriver", b"ELF")],
        );
        assert_eq!(default_scratch_mb(&node), 512);
        let plain = write_cpio(&dir, "plain.cpio", &[("bin/app", b"ELF")]);
        assert_eq!(default_scratch_mb(&plain), DEFAULT_SCRATCH_MB);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn runtime_marker_overrides_driver_detection() {
        let dir = test_dir("cpio-marker");
        // The agent image shares hl_pywarmdriver with python-shell but
        // carries etc/hluk-runtime naming the actual runtime.
        let agent = write_cpio(
            &dir,
            "agent.cpio",
            &[
                ("usr/local/bin/hl_pywarmdriver", b"ELF"),
                ("etc/hluk-runtime", b"agent\n"),
            ],
        );
        assert_eq!(default_scratch_mb(&agent), 1536, "marker wins over driver");
        let scan = scan_cpio(&agent);
        assert_eq!(scan.runtime.as_deref(), Some("agent"));
        assert_eq!(
            scan.entry.as_deref(),
            Some("/usr/local/bin/hl_pywarmdriver")
        );

        // Without the marker the same driver maps to python-shell.
        let shell = write_cpio(
            &dir,
            "shell.cpio",
            &[("usr/local/bin/hl_pywarmdriver", b"ELF")],
        );
        assert_eq!(default_scratch_mb(&shell), 256);
        assert!(scan_cpio(&shell).runtime.is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn scan_cpio_reader_buffers_small_entries_skips_large_blobs_and_stops_early() {
        struct CountingReader {
            inner: std::io::Cursor<Vec<u8>>,
            reads: usize,
            seeks: usize,
            bytes_read: usize,
        }

        impl std::io::Read for CountingReader {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                self.reads += 1;
                let n = self.inner.read(buf)?;
                self.bytes_read += n;
                Ok(n)
            }
        }

        impl std::io::Seek for CountingReader {
            fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
                self.seeks += 1;
                self.inner.seek(pos)
            }
        }

        let mut archive = Vec::new();
        for i in 0..300 {
            archive.extend_from_slice(&cpio_entry(&format!("usr/lib/py/m{i}.py"), b"x = 1\n"));
        }
        let big_blob = vec![0x7Fu8; 1024 * 1024];
        archive.extend_from_slice(&cpio_entry("usr/lib/libbig.so", &big_blob));
        archive.extend_from_slice(&cpio_entry("usr/local/bin/hl_pywarmdriver", b"ELF"));
        for i in 0..200 {
            archive.extend_from_slice(&cpio_entry(&format!("usr/share/doc/f{i}.txt"), &[0x41; 64]));
        }
        archive.extend_from_slice(&cpio_entry("etc/hluk-runtime", b"agent\n"));
        archive.extend_from_slice(&cpio_trailer());

        // Entry-only scan (`need_runtime = false`): buffers small entries, skips
        // the 1 MiB blob via one seek, and stops immediately at `hl_pywarmdriver`.
        let mut r_entry = std::io::BufReader::with_capacity(
            CPIO_SCAN_BUF_LEN,
            CountingReader {
                inner: std::io::Cursor::new(archive.clone()),
                reads: 0,
                seeks: 0,
                bytes_read: 0,
            },
        );
        let scan_fast = scan_cpio_reader(&mut r_entry, false).unwrap();
        assert_eq!(
            scan_fast.entry.as_deref(),
            Some("/usr/local/bin/hl_pywarmdriver")
        );
        assert_eq!(scan_fast.runtime, None);
        assert!(
            r_entry.get_ref().reads <= 4 && r_entry.get_ref().seeks == 1,
            "expected buffered reads + 1 large-blob seek, got reads={} seeks={}",
            r_entry.get_ref().reads,
            r_entry.get_ref().seeks
        );
        assert!(
            r_entry.get_ref().bytes_read <= 2 * CPIO_SCAN_BUF_LEN,
            "expected large blob to be skipped unread, read {} bytes",
            r_entry.get_ref().bytes_read
        );

        // Full scan (`need_runtime = true`): still skips the 1 MiB blob unread
        // and picks up the trailing `etc/hluk-runtime` marker.
        let mut r_full = std::io::BufReader::with_capacity(
            CPIO_SCAN_BUF_LEN,
            CountingReader {
                inner: std::io::Cursor::new(archive),
                reads: 0,
                seeks: 0,
                bytes_read: 0,
            },
        );
        let scan_full = scan_cpio_reader(&mut r_full, true).unwrap();
        assert_eq!(
            scan_full.entry.as_deref(),
            Some("/usr/local/bin/hl_pywarmdriver")
        );
        assert_eq!(scan_full.runtime.as_deref(), Some("agent"));
        assert!(
            r_full.get_ref().bytes_read <= 2 * CPIO_SCAN_BUF_LEN,
            "expected 1 MiB blob skipped unread, read {} bytes",
            r_full.get_ref().bytes_read
        );
    }

    #[test]
    fn cpio_scan_cache_upgrades_and_invalidates_when_archive_changes() {
        let dir = test_dir("cpio-cache");
        let filler_a = vec![0x55u8; 72 * 1024];
        let path = write_cpio(
            &dir,
            "rootfs.cpio",
            &[
                ("usr/lib/blob.bin", &filler_a),
                ("usr/local/bin/hl_pywarmdriver", b"ELF"),
            ],
        );

        // First call (`need_runtime = false`) populates entry-only cache; second
        // call (`need_runtime = true`) upgrades it without losing entry or marker.
        assert_eq!(
            driver_entry(&path).as_deref(),
            Some("/usr/local/bin/hl_pywarmdriver")
        );
        assert_eq!(default_scratch_mb(&path), 256);
        assert_eq!(
            resolve_scratch_and_entry(Some(&path), Some(128), None, false),
            (128, Some("/usr/local/bin/hl_pywarmdriver".to_string()))
        );

        // Replacing/modifying the archive invalidates the cached scan.
        let filler_b = vec![0xAAu8; 80 * 1024];
        let _ = write_cpio(
            &dir,
            "rootfs.cpio",
            &[
                ("usr/lib/blob.bin", &filler_b),
                ("usr/local/bin/hl_pywarmdriver", b"ELF"),
                ("etc/hluk-runtime", b"agent\n"),
            ],
        );
        assert_eq!(default_scratch_mb(&path), 1536);

        // `cpio_cache_key` normalizes relative paths to absolute paths so
        // identically-named relative paths in distinct directories cannot collide.
        let key_abs = cpio_cache_key(&path).unwrap();
        assert!(key_abs.path.is_absolute());
        let rel_name = format!("target/hl-rel-cache-{}.cpio", std::process::id());
        let rel_path = Path::new(&rel_name);
        if let Some(parent) = rel_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::copy(&path, rel_path).unwrap();
        let key_rel = cpio_cache_key(rel_path).unwrap();
        let _ = std::fs::remove_file(rel_path);
        assert!(key_rel.path.is_absolute());
        assert_eq!(key_rel.path, std::path::absolute(rel_path).unwrap());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn scan_cpio_reader_rejects_zero_and_oversized_namesize_without_allocating() {
        for bad_namesize in ["00000000", "00001001", "FFFFFFFF"] {
            let mut raw = Vec::with_capacity(128);
            raw.extend_from_slice(b"070701");
            for _ in 0..11 {
                raw.extend_from_slice(b"00000000");
            }
            raw.extend_from_slice(bad_namesize.as_bytes());
            raw.extend_from_slice(b"00000000");
            assert_eq!(raw.len(), 110);
            raw.extend_from_slice(b"usr/local/bin/hl_pydriver\0");

            let mut reader =
                std::io::BufReader::with_capacity(CPIO_SCAN_BUF_LEN, std::io::Cursor::new(raw));
            assert!(
                scan_cpio_reader(&mut reader, true).is_none(),
                "expected bad c_namesize={bad_namesize} to be rejected"
            );
        }
    }

    type CapturedHostFn = Box<
        dyn Fn(
                hyperlight_host::func::Values,
            ) -> hyperlight_host::Result<hyperlight_host::func::Value>
            + Send
            + Sync,
    >;

    #[derive(Default)]
    struct CallMap(std::collections::HashMap<String, CapturedHostFn>);

    impl hyperlight_host::func::Registerable for CallMap {
        fn register_host_function<Args, Output>(
            &mut self,
            name: &str,
            hf: impl Into<hyperlight_host::func::HostFunction<Output, Args>>,
        ) -> hyperlight_host::Result<()>
        where
            Args: hyperlight_host::func::ValueTuple,
            Output: hyperlight_host::func::ValueTuple,
        {
            let hf = hf.into();
            self.0.insert(
                name.to_string(),
                Box::new(move |args| {
                    let mut out = hf.call(Args::from_value(args)?)?.into_value();
                    Ok(out.pop().expect("single return value"))
                }),
            );
            Ok(())
        }
    }

    #[tokio::test]
    async fn quiescence_guard_tracks_hostfs_and_socket_table_handles() {
        use hyperlight_common::flatbuffer_wrappers::function_types::{Value, smallvec};

        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("note.txt"), b"quiesce").unwrap();
        std::fs::create_dir(dir.path().join("nested")).unwrap();

        let config = GuestConfig::new(
            "unikraft-hyperlight".into(),
            Some(64 * MIB),
            0,
            0,
            vec![Mount::rw(dir.path(), "/mnt/work")],
            Some(NetworkPolicy::AllowAll),
            None,
            None,
        );
        let mut calls = CallMap::default();
        config.register(&mut calls).unwrap();
        let guard = config.quiescence_guard();

        assert!(guard());
        assert!(config.is_quiesced());

        let file_fd = config
            .hostfs
            .open_file(0, "note.txt", false, false, false)
            .unwrap();
        assert!(!guard());
        config.hostfs.close(file_fd).unwrap();
        assert!(guard());

        let dir_fd = config.hostfs.open_dir(0, "nested").unwrap();
        assert!(!guard());
        config.hostfs.close(dir_fd).unwrap();
        assert!(guard());

        let Value::Int(sock_fd) = calls.0["net_socket"](smallvec![
            Value::Int(2), // AF_INET
            Value::Int(2), // SOCK_DGRAM
            Value::Int(0),
        ])
        .unwrap() else {
            panic!("net_socket must return Int");
        };
        assert!(sock_fd >= 3);
        assert!(!guard());
        assert_eq!(
            calls.0["net_close"](smallvec![Value::Int(sock_fd)]).unwrap(),
            Value::Int(0)
        );
        assert!(guard());

        let file_fd = config
            .hostfs
            .open_file(0, "note.txt", true, false, false)
            .unwrap();
        let Value::Int(sock_fd) = calls.0["net_socket"](smallvec![
            Value::Int(2),
            Value::Int(1), // SOCK_STREAM
            Value::Int(0),
        ])
        .unwrap() else {
            panic!("net_socket must return Int");
        };
        assert!(!guard());
        config.hostfs.close(file_fd).unwrap();
        assert!(!guard(), "open socket still blocks quiescence");
        assert_eq!(
            calls.0["net_close"](smallvec![Value::Int(sock_fd)]).unwrap(),
            Value::Int(0)
        );
        assert!(guard());

        calls.0["AsyncHostCallInit"](smallvec![Value::ULong(async_calls::VERSION)]).unwrap();
        let id = config
            .async_inbox
            .lock()
            .unwrap()
            .submit_reply(std::future::pending())
            .unwrap();
        assert!(!guard());
        {
            use crate::async_calls::SharedInboxExt;
            config.async_inbox.cancel_id(id);
        }
        assert!(guard());
    }

    #[test]
    fn stopped_move_profile_matches_pinned_smp_cpl0_elfloader() {
        assert_eq!(PAUSED_MACHINE_FORMAT_VERSION, 3);
        assert_eq!(
            SMP_CPL0_ELF_SHA256,
            "76e041cbc03e133ef041182e4d1c57036bb976d737b1025b2395c60a4a873ddf"
        );
        assert_eq!(SMP_CPL0_ELF_SIZE, 1_126_360);
        assert_eq!(
            SMP_ARM64_ELF_SHA256,
            "093302d567cf1d2ed9521e7a29e6935516cb9b50a85f773a0134938934c7421d"
        );
        assert_eq!(SMP_ARM64_ELF_SIZE, 1_286_368);
        let cpl0_hex: String = SMP_CPL0_STOPPED_MOVE_PROFILE
            .elf_sha256()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(cpl0_hex, SMP_CPL0_ELF_SHA256);
        let arm64_hex: String = SMP_ARM64_STOPPED_MOVE_PROFILE
            .elf_sha256()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(arm64_hex, SMP_ARM64_ELF_SHA256);
        let default_hex: String = default_stopped_move_profile()
            .elf_sha256()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        if cfg!(target_arch = "aarch64") {
            assert_eq!(default_hex, SMP_ARM64_ELF_SHA256);
        } else {
            assert_eq!(default_hex, SMP_CPL0_ELF_SHA256);
        }

        let before = KvmSmpExitStats {
            host_calls: 2,
            vm_exits: 10,
            dormant_ap_epochs: 3,
            ..KvmSmpExitStats::default()
        };
        let after = KvmSmpExitStats {
            host_calls: 5,
            vm_exits: 19,
            dormant_ap_epochs: 7,
            ..KvmSmpExitStats::default()
        };
        let delta = after - before;
        assert_eq!(delta.host_calls, 3);
        assert_eq!(delta.vm_exits, 9);
        assert_eq!(delta.dormant_ap_epochs, 4);
    }

    #[tokio::test]
    async fn killed_sandbox_clears_orphaned_async_hostfs_and_net_before_paused_resume() {
        use futures::{FutureExt, future::poll_fn};
        use hyperlight_common::flatbuffer_wrappers::function_types::{Value, smallvec};

        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("orphan.txt"), b"orphan").unwrap();
        std::fs::create_dir(dir.path().join("orphan_dir")).unwrap();

        let config = GuestConfig::new(
            "unikraft-hyperlight".into(),
            Some(64 * MIB),
            0,
            0,
            vec![Mount::rw(dir.path(), "/mnt/work")],
            Some(NetworkPolicy::AllowAll),
            None,
            None,
        );
        let mut calls = CallMap::default();
        config.register(&mut calls).unwrap();
        calls.0["AsyncHostCallInit"](smallvec![Value::ULong(async_calls::VERSION)]).unwrap();
        let guard = config.quiescence_guard();
        let async_calls = async_calls::PendingCalls::new(config.async_inbox.clone());

        let _ = config
            .async_inbox
            .lock()
            .unwrap()
            .submit_reply(std::future::pending())
            .unwrap();
        assert!(!guard());
        config.finish_entry_error(false);
        assert!(!guard(), "non-terminal entry refusal must not clear inbox");
        config.finish_entry_error(true);
        assert!(
            guard(),
            "killed/unrecoverable entry must clear orphaned async_inbox"
        );

        let _file_fd = config
            .hostfs
            .open_file(0, "orphan.txt", false, false, false)
            .unwrap();
        let _dir_fd = config.hostfs.open_dir(0, "orphan_dir").unwrap();
        let Value::Int(sock_fd) =
            calls.0["net_socket"](smallvec![Value::Int(2), Value::Int(2), Value::Int(0),]).unwrap()
        else {
            panic!("net_socket must return Int");
        };
        assert_eq!(
            calls.0["net_bind"](smallvec![
                Value::Int(sock_fd),
                Value::Int(2),
                Value::String("127.0.0.1".into()),
                Value::Int(0),
            ])
            .unwrap(),
            Value::Int(0)
        );
        let mut poll_arg = sock_fd.to_le_bytes().to_vec();
        poll_arg.extend_from_slice(&[1, 0, 0, 0]);
        calls.0["net_poll"](smallvec![Value::VecBytes(poll_arg), Value::Int(0)]).unwrap();
        calls.0["net_wait_async"](smallvec![]).unwrap();
        config
            .async_inbox
            .lock()
            .unwrap()
            .submit_reply(std::future::pending())
            .unwrap();
        assert!(
            poll_fn(|cx| async_calls.poll_batch(cx))
                .now_or_never()
                .is_none()
        );
        assert!(!guard());

        prepare_paused_resume(&async_calls, &config, false);
        assert!(!guard());

        prepare_paused_resume(&async_calls, &config, true);
        assert!(guard());
        assert!(!async_calls.is_pending());
    }

    #[test]
    fn paused_guest_state_preserves_call_result_across_resume_and_restore() {
        let src = GuestConfig::new(
            String::new(),
            Some(64 * MIB),
            0,
            0,
            vec![],
            None,
            None,
            None,
        );
        src.async_inbox.lock().unwrap().negotiated = true;
        *src.guest.lock().unwrap() = Guest {
            has_driver: true,
            call_in_flight: false,
            next_wakeup_at: None,
        };
        *src.result.lock().unwrap() = Some(br#"{"answer":42}"#.to_vec());
        let mut src_pending = Some(Yield::CallDone);

        let guest = *src.guest.lock().unwrap();
        let negotiated = src.async_inbox.lock().unwrap().negotiated;
        let captured = capture_paused_guest_state(&src, &mut src_pending, guest, negotiated);
        assert!(src_pending.is_none());
        assert!(src.result.lock().unwrap().is_none());

        let fresh = GuestConfig::new(
            String::new(),
            Some(64 * MIB),
            0,
            0,
            vec![],
            None,
            None,
            None,
        );
        let restored_state = PausedGuestState {
            guest: captured.guest,
            pending: captured.pending,
            result: captured.result.clone(),
            async_negotiated: captured.async_negotiated,
        };
        let fresh_pending = apply_restored_paused_state(&fresh, restored_state);
        assert_eq!(fresh_pending, Some(Yield::CallDone));
        assert_eq!(
            fresh.result.lock().unwrap().as_deref(),
            Some(&br#"{"answer":42}"#[..])
        );
        assert!(fresh.has_driver());
        assert!(fresh.async_inbox.lock().unwrap().negotiated);

        let existing = GuestConfig::new(
            String::new(),
            Some(64 * MIB),
            0,
            0,
            vec![],
            None,
            None,
            None,
        );
        *existing.result.lock().unwrap() = Some(b"stale-dead-timeline".to_vec());
        existing
            .halt_failed
            .store(true, std::sync::atomic::Ordering::Relaxed);
        let async_calls = async_calls::PendingCalls::new(existing.async_inbox.clone());
        let mut exited = Some(Yield::Exited { status: 9 });
        let mut pending = None;
        let mut async_poisoned = true;
        apply_resumed_paused_state(
            &async_calls,
            &existing,
            &mut exited,
            &mut pending,
            &mut async_poisoned,
            captured,
        );
        assert_eq!(exited, None);
        assert_eq!(pending, Some(Yield::CallDone));
        assert!(!async_poisoned);
        assert!(
            !existing
                .halt_failed
                .load(std::sync::atomic::Ordering::Relaxed)
        );
        assert_eq!(
            existing.result.lock().unwrap().as_deref(),
            Some(&br#"{"answer":42}"#[..])
        );
        assert!(existing.has_driver());
        assert!(existing.async_inbox.lock().unwrap().negotiated);
    }

    // ── Exhaustive finite-state quiescence & PausedMachine refinement ────

    #[test]
    fn exhaustive_quiescence_and_paused_move_state_machine_with_negative_controls() {
        use std::collections::{HashMap, HashSet, VecDeque};

        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        enum Timeline {
            Live,
            Paused,
            Killed,
        }

        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        struct ModelState {
            open_files: u8,
            open_dirs: u8,
            sync_fs: u8,
            blocking_workers: u8,
            aborted_blocking: u8,
            open_socks: u8,
            net_ops: u8,
            net_wait: bool,
            inbox: u8,
            timeline: Timeline,
            call_result: bool,
        }

        #[derive(Clone, Copy, Debug)]
        enum ModelOp {
            OpenFile,
            CloseFile,
            OpenDir,
            CloseDir,
            StartSyncFs,
            EndSyncFs,
            StartBlockingFs,
            AbortBlockingFsFuture,
            ExitBlockingWorker,
            OpenSock,
            CloseSock,
            StartNetOp,
            EndNetOp,
            ArmNetWait,
            DropNetWait,
            SubmitInbox,
            CancelInbox,
            ProduceResult,
            KillSandbox,
            PauseOrMove,
            ResumePaused,
        }

        #[derive(Clone, Copy)]
        struct ModelRules {
            /// Buggy control A: treat aborting a `spawn_blocking` future as
            /// retiring its still-running OS worker thread immediately.
            ignore_aborted_blocking: bool,
            /// Buggy control B: clear live handles when `dead_timeline == false`.
            clear_live_on_resume: bool,
        }

        impl ModelState {
            fn fs_in_flight(self, rules: ModelRules) -> u8 {
                self.sync_fs
                    + self.blocking_workers
                    + if rules.ignore_aborted_blocking {
                        0
                    } else {
                        self.aborted_blocking
                    }
            }

            fn guard_quiesced(self, rules: ModelRules) -> bool {
                self.open_files == 0
                    && self.open_dirs == 0
                    && self.fs_in_flight(rules) == 0
                    && self.open_socks == 0
                    && self.net_ops == 0
                    && !self.net_wait
                    && self.inbox == 0
            }

            /// Ground-truth safety oracle: no OS thread, descriptor, socket,
            /// waiter, or async call from the old timeline is active.
            fn truly_quiesced(self) -> bool {
                self.open_files == 0
                    && self.open_dirs == 0
                    && self.sync_fs == 0
                    && self.blocking_workers == 0
                    && self.aborted_blocking == 0
                    && self.open_socks == 0
                    && self.net_ops == 0
                    && !self.net_wait
                    && self.inbox == 0
            }
        }

        fn transitions(
            s: ModelState,
            bound: u8,
            rules: ModelRules,
        ) -> Result<Vec<(ModelOp, ModelState)>, &'static str> {
            let mut nexts = Vec::with_capacity(22);

            if s.timeline == Timeline::Live {
                if s.open_files < bound {
                    nexts.push((
                        ModelOp::OpenFile,
                        ModelState {
                            open_files: s.open_files + 1,
                            ..s
                        },
                    ));
                }
                if s.open_files > 0 {
                    nexts.push((
                        ModelOp::CloseFile,
                        ModelState {
                            open_files: s.open_files - 1,
                            ..s
                        },
                    ));
                }
                if s.open_dirs < bound {
                    nexts.push((
                        ModelOp::OpenDir,
                        ModelState {
                            open_dirs: s.open_dirs + 1,
                            ..s
                        },
                    ));
                }
                if s.open_dirs > 0 {
                    nexts.push((
                        ModelOp::CloseDir,
                        ModelState {
                            open_dirs: s.open_dirs - 1,
                            ..s
                        },
                    ));
                }
                if s.sync_fs < bound {
                    nexts.push((
                        ModelOp::StartSyncFs,
                        ModelState {
                            sync_fs: s.sync_fs + 1,
                            ..s
                        },
                    ));
                }
                if s.sync_fs > 0 {
                    nexts.push((
                        ModelOp::EndSyncFs,
                        ModelState {
                            sync_fs: s.sync_fs - 1,
                            ..s
                        },
                    ));
                }
                if s.blocking_workers + s.aborted_blocking < bound && s.inbox < bound {
                    nexts.push((
                        ModelOp::StartBlockingFs,
                        ModelState {
                            blocking_workers: s.blocking_workers + 1,
                            inbox: s.inbox + 1,
                            ..s
                        },
                    ));
                }
                if s.blocking_workers > 0 && s.inbox > 0 {
                    nexts.push((
                        ModelOp::AbortBlockingFsFuture,
                        ModelState {
                            blocking_workers: s.blocking_workers - 1,
                            aborted_blocking: s.aborted_blocking + 1,
                            inbox: s.inbox - 1,
                            ..s
                        },
                    ));
                }
                if s.open_socks < bound {
                    nexts.push((
                        ModelOp::OpenSock,
                        ModelState {
                            open_socks: s.open_socks + 1,
                            ..s
                        },
                    ));
                }
                if s.open_socks > 0 && !s.net_wait {
                    nexts.push((
                        ModelOp::CloseSock,
                        ModelState {
                            open_socks: s.open_socks - 1,
                            ..s
                        },
                    ));
                }
                if s.net_ops < bound {
                    nexts.push((
                        ModelOp::StartNetOp,
                        ModelState {
                            net_ops: s.net_ops + 1,
                            ..s
                        },
                    ));
                }
                if s.net_ops > 0 {
                    nexts.push((
                        ModelOp::EndNetOp,
                        ModelState {
                            net_ops: s.net_ops - 1,
                            ..s
                        },
                    ));
                }
                if !s.net_wait && s.open_socks > 0 {
                    nexts.push((
                        ModelOp::ArmNetWait,
                        ModelState {
                            net_wait: true,
                            ..s
                        },
                    ));
                }
                if s.net_wait {
                    nexts.push((
                        ModelOp::DropNetWait,
                        ModelState {
                            net_wait: false,
                            ..s
                        },
                    ));
                }
                if s.inbox < bound {
                    nexts.push((
                        ModelOp::SubmitInbox,
                        ModelState {
                            inbox: s.inbox + 1,
                            ..s
                        },
                    ));
                }
                if s.inbox > s.blocking_workers {
                    nexts.push((
                        ModelOp::CancelInbox,
                        ModelState {
                            inbox: s.inbox - 1,
                            ..s
                        },
                    ));
                }
                if !s.call_result {
                    nexts.push((
                        ModelOp::ProduceResult,
                        ModelState {
                            call_result: true,
                            ..s
                        },
                    ));
                }

                // Host `InterruptHandle::kill()` cancels VM entry: `finish_entry_error(true)`
                // clears `inbox` while any running `spawn_blocking` OS workers remain active.
                nexts.push((
                    ModelOp::KillSandbox,
                    ModelState {
                        aborted_blocking: s.aborted_blocking + s.blocking_workers,
                        blocking_workers: 0,
                        inbox: 0,
                        timeline: Timeline::Killed,
                        ..s
                    },
                ));

                if s.guard_quiesced(rules) {
                    if !s.truly_quiesced() {
                        return Err("pause_kvm_smp admitted while external work was active");
                    }
                    nexts.push((
                        ModelOp::PauseOrMove,
                        ModelState {
                            timeline: Timeline::Paused,
                            ..s
                        },
                    ));
                } else {
                    assert_eq!(s.timeline, Timeline::Live);
                }
            }

            if s.aborted_blocking > 0 {
                nexts.push((
                    ModelOp::ExitBlockingWorker,
                    ModelState {
                        aborted_blocking: s.aborted_blocking - 1,
                        ..s
                    },
                ));
            }

            if matches!(s.timeline, Timeline::Live | Timeline::Killed)
                && s.sync_fs == 0
                && s.net_ops == 0
            {
                let dead_timeline = s.timeline == Timeline::Killed;
                let prepped = if dead_timeline || rules.clear_live_on_resume {
                    ModelState {
                        open_files: 0,
                        open_dirs: 0,
                        aborted_blocking: s.aborted_blocking + s.blocking_workers,
                        blocking_workers: 0,
                        open_socks: 0,
                        net_wait: false,
                        inbox: 0,
                        ..s
                    }
                } else {
                    s
                };
                if prepped.guard_quiesced(rules) {
                    if !dead_timeline && !s.truly_quiesced() {
                        return Err("live resume silently discarded open handles");
                    }
                    if !prepped.truly_quiesced() {
                        return Err("paused resume admitted while OS blocking worker ran");
                    }
                    nexts.push((
                        ModelOp::ResumePaused,
                        ModelState {
                            timeline: Timeline::Live,
                            call_result: true,
                            ..prepped
                        },
                    ));
                }
            }

            Ok(nexts)
        }

        fn init_state() -> ModelState {
            ModelState {
                open_files: 0,
                open_dirs: 0,
                sync_fs: 0,
                blocking_workers: 0,
                aborted_blocking: 0,
                open_socks: 0,
                net_ops: 0,
                net_wait: false,
                inbox: 0,
                timeline: Timeline::Live,
                call_result: false,
            }
        }

        fn explore(
            bound: u8,
            rules: ModelRules,
        ) -> Result<HashMap<ModelState, Vec<ModelOp>>, &'static str> {
            let init = init_state();
            let mut traces = HashMap::new();
            let mut queue = VecDeque::new();
            traces.insert(init, Vec::new());
            queue.push_back(init);

            while let Some(s) = queue.pop_front() {
                let prefix = traces[&s].clone();
                for (op, n) in transitions(s, bound, rules)? {
                    if let std::collections::hash_map::Entry::Vacant(e) = traces.entry(n) {
                        let mut next_trace = prefix.clone();
                        next_trace.push(op);
                        e.insert(next_trace);
                        queue.push_back(n);
                    }
                }
            }
            Ok(traces)
        }

        /// Replay a concrete `ModelOp` trace against a real `(GuestConfig, PendingCalls)`
        /// (`HostFs`, `Net`/`SocketTable`, and `Inbox`) and assert refinement at every step.
        fn verify_real_trace(mount_dir: &Path, trace: &[ModelOp], expected_final: ModelState) {
            let rules = ModelRules {
                ignore_aborted_blocking: false,
                clear_live_on_resume: false,
            };
            let config = GuestConfig::new(
                "unikraft-hyperlight".into(),
                Some(64 * MIB),
                0,
                0,
                vec![Mount::rw(mount_dir, "/mnt/work")],
                Some(NetworkPolicy::AllowAll),
                None,
                None,
            );
            let mut hf = HostFunctions::default();
            hostfs::register(
                &config.hostfs,
                &mut hf,
                &config.mounts,
                &config.profile,
                &config.async_inbox,
            )
            .unwrap();
            config.async_inbox.lock().unwrap().negotiated = true;
            *config.guest.lock().unwrap() = Guest {
                has_driver: true,
                call_in_flight: false,
                next_wakeup_at: None,
            };
            let guard = config.quiescence_guard();
            let async_calls = async_calls::PendingCalls::new(config.async_inbox.clone());

            let mut file_fds = Vec::new();
            let mut dir_fds = Vec::new();
            let mut sync_fs_guards = Vec::new();
            let mut blocking_fs: Vec<(u64, Box<dyn std::any::Any>)> = Vec::new();
            let mut aborted_workers: Vec<Box<dyn std::any::Any>> = Vec::new();
            let mut sock_fds = Vec::new();
            let mut net_op_guards = Vec::new();
            let mut net_wait_guard: Option<Box<dyn std::any::Any>> = None;
            let mut plain_inbox_ids = Vec::new();
            let mut pending_yield = None;
            let mut exited = None;
            let mut async_poisoned = false;
            let mut cur = init_state();

            let check_agreement =
                |st: ModelState, cfg: &GuestConfig, grd: &Arc<dyn Fn() -> bool + Send + Sync>| {
                    let want = st.guard_quiesced(rules);
                    assert_eq!(
                        grd(),
                        want,
                        "quiescence_guard mismatch at {st:?} for {trace:?}"
                    );
                    assert_eq!(
                        cfg.is_quiesced(),
                        want,
                        "GuestConfig::is_quiesced mismatch at {st:?} for {trace:?}"
                    );
                    assert_eq!(
                        cfg.hostfs.open_handle_count(),
                        usize::from(st.open_files + st.open_dirs),
                        "HostFs handle count mismatch at {st:?}"
                    );
                    assert_eq!(
                        cfg.net.test_open_socket_count(),
                        usize::from(st.open_socks),
                        "SocketTable open count mismatch at {st:?}"
                    );
                    assert_eq!(
                        cfg.async_inbox.lock().unwrap().is_pending(),
                        st.inbox > 0,
                        "Inbox pending mismatch at {st:?}"
                    );
                };

            check_agreement(cur, &config, &guard);

            for &op in trace {
                let (_, next_model) = transitions(cur, 1, rules)
                    .unwrap()
                    .into_iter()
                    .find(|(cand, _)| std::mem::discriminant(cand) == std::mem::discriminant(&op))
                    .unwrap_or_else(|| panic!("op {op:?} not enabled at {cur:?}"));

                match op {
                    ModelOp::OpenFile => {
                        file_fds.push(
                            config
                                .hostfs
                                .open_file(0, "note.txt", false, false, false)
                                .unwrap(),
                        );
                    }
                    ModelOp::CloseFile => {
                        config.hostfs.close(file_fds.pop().unwrap()).unwrap();
                    }
                    ModelOp::OpenDir => {
                        dir_fds.push(config.hostfs.open_dir(0, "sub").unwrap());
                    }
                    ModelOp::CloseDir => {
                        config.hostfs.close(dir_fds.pop().unwrap()).unwrap();
                    }
                    ModelOp::StartSyncFs => {
                        sync_fs_guards.push(config.hostfs.test_in_flight_guard());
                    }
                    ModelOp::EndSyncFs => {
                        drop(sync_fs_guards.pop().unwrap());
                    }
                    ModelOp::StartBlockingFs => {
                        let id = config
                            .async_inbox
                            .lock()
                            .unwrap()
                            .submit_reply(std::future::pending())
                            .unwrap();
                        blocking_fs.push((id, Box::new(config.hostfs.test_in_flight_guard())));
                    }
                    ModelOp::AbortBlockingFsFuture => {
                        use crate::async_calls::SharedInboxExt;
                        let (id, worker_guard) = blocking_fs.pop().unwrap();
                        config.async_inbox.cancel_id(id);
                        aborted_workers.push(worker_guard);
                    }
                    ModelOp::ExitBlockingWorker => {
                        drop(aborted_workers.pop().unwrap());
                    }
                    ModelOp::OpenSock => {
                        sock_fds.push(config.net.test_open_udp());
                    }
                    ModelOp::CloseSock => {
                        config.net.test_close(sock_fds.pop().unwrap());
                    }
                    ModelOp::StartNetOp => {
                        net_op_guards.push(config.net.test_op_guard());
                    }
                    ModelOp::EndNetOp => {
                        drop(net_op_guards.pop().unwrap());
                    }
                    ModelOp::ArmNetWait => {
                        net_wait_guard = Some(Box::new(config.net.test_arm_wait()));
                    }
                    ModelOp::DropNetWait => {
                        drop(net_wait_guard.take().unwrap());
                    }
                    ModelOp::SubmitInbox => {
                        plain_inbox_ids.push(
                            config
                                .async_inbox
                                .lock()
                                .unwrap()
                                .submit_reply(std::future::pending())
                                .unwrap(),
                        );
                    }
                    ModelOp::CancelInbox => {
                        use crate::async_calls::SharedInboxExt;
                        let id = plain_inbox_ids.pop().unwrap();
                        config.async_inbox.cancel_id(id);
                    }
                    ModelOp::ProduceResult => {
                        *config.result.lock().unwrap() = Some(b"ok".to_vec());
                        pending_yield = Some(Yield::CallDone);
                    }
                    ModelOp::KillSandbox => {
                        config.finish_entry_error(true);
                        plain_inbox_ids.clear();
                        for (_, worker_guard) in blocking_fs.drain(..) {
                            aborted_workers.push(worker_guard);
                        }
                    }
                    ModelOp::PauseOrMove => {
                        assert!(guard());
                        let guest = *config.guest.lock().unwrap();
                        let negotiated = config.async_inbox.lock().unwrap().negotiated;
                        let captured = capture_paused_guest_state(
                            &config,
                            &mut pending_yield,
                            guest,
                            negotiated,
                        );
                        if cur.call_result {
                            assert_eq!(captured.result.as_deref(), Some(&b"ok"[..]));
                            assert_eq!(captured.pending, Some(Yield::CallDone));
                        }
                    }
                    ModelOp::ResumePaused => {
                        let dead_timeline = cur.timeline == Timeline::Killed;
                        let stale_probes: Vec<_> = sock_fds
                            .iter()
                            .filter_map(|&fd| config.net.test_revoked_probe(fd))
                            .collect();
                        for probe in &stale_probes {
                            assert!(!probe());
                        }
                        prepare_paused_resume(&async_calls, &config, dead_timeline);
                        if dead_timeline {
                            file_fds.clear();
                            dir_fds.clear();
                            sock_fds.clear();
                            net_wait_guard = None;
                            plain_inbox_ids.clear();
                            for probe in &stale_probes {
                                assert!(probe(), "dead-timeline socket must be revoked on reset");
                            }
                        }
                        assert!(
                            guard(),
                            "destination must be quiesced when ResumePaused fires"
                        );
                        apply_resumed_paused_state(
                            &async_calls,
                            &config,
                            &mut exited,
                            &mut pending_yield,
                            &mut async_poisoned,
                            PausedGuestState {
                                guest: Guest {
                                    has_driver: true,
                                    call_in_flight: false,
                                    next_wakeup_at: None,
                                },
                                pending: Some(Yield::CallDone),
                                result: Some(b"ok".to_vec()),
                                async_negotiated: true,
                            },
                        );
                        assert_eq!(config.result.lock().unwrap().as_deref(), Some(&b"ok"[..]));
                        assert_eq!(pending_yield, Some(Yield::CallDone));
                    }
                }

                // Also verify that non-dead `prepare_paused_resume(..., false)` never
                // discards active handles on a live unquiesced sandbox.
                if next_model.timeline == Timeline::Live && !next_model.truly_quiesced() {
                    prepare_paused_resume(&async_calls, &config, false);
                    assert!(!guard());
                }

                cur = next_model;
                check_agreement(cur, &config, &guard);
            }
            assert_eq!(cur, expected_final);
        }

        let sound_rules = ModelRules {
            ignore_aborted_blocking: false,
            clear_live_on_resume: false,
        };
        let bound2 = explore(2, sound_rules)
            .expect("production quiescence and paused-move transition rules must hold");
        assert!(
            bound2.len() >= 1_000,
            "expected comprehensive state exploration, visited {} states",
            bound2.len()
        );

        // Execute real `(GuestConfig, PendingCalls)` refinement across every reachable
        // state at `bound = 1`.
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("note.txt"), b"x").unwrap();
        std::fs::create_dir(dir.path().join("sub")).unwrap();
        let bound1 = explore(1, sound_rules).unwrap();
        assert!(bound1.len() >= 500);
        for (&state, trace) in &bound1 {
            verify_real_trace(dir.path(), trace, state);
        }

        let mut negative_checked = HashSet::new();
        negative_checked.insert(
            explore(
                2,
                ModelRules {
                    ignore_aborted_blocking: true,
                    clear_live_on_resume: false,
                },
            )
            .unwrap_err(),
        );
        negative_checked.insert(
            explore(
                2,
                ModelRules {
                    ignore_aborted_blocking: false,
                    clear_live_on_resume: true,
                },
            )
            .unwrap_err(),
        );
        assert!(negative_checked.contains("pause_kvm_smp admitted while external work was active"));
        assert!(negative_checked.contains("live resume silently discarded open handles"));
    }
}
