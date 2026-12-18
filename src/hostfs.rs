// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! Host filesystem — `fs_*` host functions backed by an [`FsBackend`].
//!
//! A mount of a host directory is a capability: a [`cap_std::fs::Dir`]
//! opened once on the host path, after which guest paths are resolved
//! *beneath* it by cap-std (no `..` escapes, no absolute symlink targets)
//! on every platform.  A mount made with [`Mount::backend`] is served by
//! the embedder's [`FsBackend`] instead, which sees each operation and
//! decides it; the wire format below is this module's either way.
//!
//! ## Mount indices
//!
//! Every host function takes `mount_idx: i32` as its first parameter,
//! selecting which mount point to operate on. Out-of-range indices
//! return `-EINVAL`.
//!
//! ## Read-only mounts
//!
//! Mounts may be marked read-only. Write operations (`fs_write_bytes`,
//! `fs_mkdir`, `fs_unlink`, `fs_truncate`, `fs_rename`, `fs_symlink`,
//! `fs_link`, `fs_chmod`, `fs_set_times`) return `-EROFS` on read-only mounts. Read
//! operations (`fs_stat`, `fs_read_bytes`, `fs_list`, `fs_readlink`)
//! work regardless.
//!
//! ## Return conventions
//!
//! - **`i32` returns**: 0 on success, `-errno` on error.
//! - **`Vec<u8>` returns**: first 4 bytes are `i32` status (0 or `-errno`),
//!   followed by operation-specific data on success.
//! - A reply is one host call, so at most [`HOST_CALL_MAX`] bytes: reads
//!   are chunked ([`CHUNK`]), and a directory listing that would not fit
//!   fails with `-EOVERFLOW` rather than break the call.  TODO: page
//!   `fs_list` so a large directory lists in several calls.

use std::collections::HashMap;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use cap_fs_ext::{DirExt, SystemTimeSpec};
use cap_std::ambient_authority;
use cap_std::fs::{Dir, File as CapFile, OpenOptions, ReadDir as CapReadDir};
use futures::{FutureExt, future::BoxFuture};
use hyperlight_host::func::Registerable;
use tracing::{debug, trace};

use crate::{HOST_CALL_MAX, Mount, errno};

#[cfg_attr(not(all(test, not(loom))), allow(dead_code))]
const MAX_OPEN_HANDLES: usize = 1024;

#[derive(Default)]
struct FsAccounting {
    open_files: Arc<AtomicUsize>,
    open_dirs: Arc<AtomicUsize>,
    in_flight: Arc<AtomicUsize>,
}

struct CountGuard(Arc<AtomicUsize>);

impl CountGuard {
    fn new(counter: &Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(counter.clone())
    }
}

impl Drop for CountGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// An open guest file or directory handle tracked by [`HostFs`].
///
/// Field order drops the OS descriptor before decrementing [`FsAccounting`].
#[allow(dead_code)]
enum OpenHandle {
    File(CapFile, CountGuard),
    Dir(Box<CapReadDir>, CountGuard),
}

#[cfg_attr(not(all(test, not(loom))), allow(dead_code))]
struct HandleTable {
    entries: HashMap<i32, OpenHandle>,
    next_fd: i32,
}

impl Default for HandleTable {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            next_fd: 3,
        }
    }
}

/// Host filesystem state and open-handle / in-flight quiescence accounting for one sandbox.
#[derive(Default)]
pub(crate) struct HostFs {
    accounting: Arc<FsAccounting>,
    handles: Mutex<HandleTable>,
    mounts: RwLock<Arc<Vec<(Backend, bool)>>>,
    batch: Mutex<Arc<BatchFunctions>>,
}

impl HostFs {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn batch_functions(&self) -> Arc<BatchFunctions> {
        self.batch.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// True iff zero guest file handles, zero guest directory handles, and zero
    /// synchronous or asynchronous `fs_*` operations are currently open or in flight.
    pub(crate) fn is_quiesced(&self) -> bool {
        self.accounting.open_files.load(Ordering::Acquire) == 0
            && self.accounting.open_dirs.load(Ordering::Acquire) == 0
            && self.accounting.in_flight.load(Ordering::Acquire) == 0
            && self
                .handles
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .entries
                .is_empty()
    }

    #[cfg_attr(not(all(test, not(loom))), allow(dead_code))]
    fn insert_handle(&self, handle: OpenHandle) -> Result<i32, i32> {
        let mut table = self.handles.lock().unwrap_or_else(|e| e.into_inner());
        if table.entries.len() >= MAX_OPEN_HANDLES {
            return Err(errno::EMFILE);
        }
        let mut fd = table.next_fd;
        while fd < 3 || table.entries.contains_key(&fd) {
            fd = fd.wrapping_add(1).max(3);
        }
        table.next_fd = fd.wrapping_add(1).max(3);
        table.entries.insert(fd, handle);
        Ok(fd)
    }

    /// Open and retain a guest file handle beneath mount `mount_idx`.
    #[cfg_attr(not(all(test, not(loom))), allow(dead_code))]
    pub(crate) fn open_file(
        &self,
        mount_idx: i32,
        path: &str,
        write: bool,
        append: bool,
        create: bool,
    ) -> Result<i32, i32> {
        let entries = self
            .mounts
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let idx = usize::try_from(mount_idx).map_err(|_| errno::EINVAL)?;
        let (backend, readonly) = entries.get(idx).ok_or(errno::EINVAL)?;
        if *readonly && (write || append || create) {
            return Err(errno::EROFS);
        }
        let Some(dir) = &backend.directory else {
            return Err(errno::EOPNOTSUPP);
        };
        let (file, guard) = dir
            .open_file_handle(path, write, append, create)
            .map_err(|e| errno::from_io(&e))?;
        self.insert_handle(OpenHandle::File(file, guard))
    }

    /// Open and retain a guest directory handle beneath mount `mount_idx`.
    #[cfg_attr(not(all(test, not(loom))), allow(dead_code))]
    pub(crate) fn open_dir(&self, mount_idx: i32, path: &str) -> Result<i32, i32> {
        let entries = self
            .mounts
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let idx = usize::try_from(mount_idx).map_err(|_| errno::EINVAL)?;
        let (backend, _) = entries.get(idx).ok_or(errno::EINVAL)?;
        let Some(dir) = &backend.directory else {
            return Err(errno::EOPNOTSUPP);
        };
        let (read_dir, guard) = dir.open_dir_handle(path).map_err(|e| errno::from_io(&e))?;
        self.insert_handle(OpenHandle::Dir(Box::new(read_dir), guard))
    }

    /// Close a previously opened guest file or directory handle.
    #[cfg_attr(not(all(test, not(loom))), allow(dead_code))]
    pub(crate) fn close(&self, fd: i32) -> Result<(), i32> {
        let removed = self
            .handles
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entries
            .remove(&fd);
        match removed {
            Some(handle) => {
                drop(handle);
                Ok(())
            }
            None => Err(errno::EBADF),
        }
    }

    /// Drop every open guest file or directory handle (used on 1-vCPU snapshot restore).
    pub(crate) fn reset(&self) {
        let dropped = {
            let mut table = self.handles.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut table.entries)
        };
        drop(dropped);
    }

    #[cfg(all(test, not(loom)))]
    pub(crate) fn open_handle_count(&self) -> usize {
        self.handles
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entries
            .len()
    }

    #[cfg(all(test, not(loom)))]
    pub(crate) fn test_in_flight_guard(&self) -> impl std::any::Any + use<> {
        CountGuard::new(&self.accounting.in_flight)
    }
}

pub(crate) type BatchOperation = BoxFuture<'static, io::Result<Vec<u8>>>;
type PrepareOperation =
    Arc<dyn Fn(hyperlight_host::func::Values) -> anyhow::Result<BatchOperation> + Send + Sync>;
pub(crate) type BatchFunctions = std::collections::BTreeMap<&'static str, PrepareOperation>;

/// What a filesystem function answers when it could not be run at all: its
/// status, and for a reply that carries more, nothing after it (`fs_list`
/// reads an entry count there).
trait Refusal {
    fn refusal(code: i32) -> Vec<u8>;
}

impl Refusal for i32 {
    fn refusal(code: i32) -> Vec<u8> {
        code.to_le_bytes().to_vec()
    }
}

impl Refusal for Vec<u8> {
    fn refusal(code: i32) -> Vec<u8> {
        let mut reply = code.to_le_bytes().to_vec();
        reply.extend_from_slice(&0u32.to_le_bytes());
        reply
    }
}

// Register the same typed implementation three ways. Preparing an
// operation validates and owns its arguments without accessing the
// filesystem. Under SMP, synchronous and `_try` handlers run concurrently
// across vCPUs without Hyperlight's per-function lock.
//
//   `name`      for a guest thread that cannot wait: polled once, a backend
//               that is not ready is `EAGAIN`.
//   `name_try`  for one that can: polled once here, and the reply is the
//               result when that was enough. Otherwise the operation is
//               kept running and the reply names the request the guest
//               thread then waits for. So a backend that is always ready
//               never makes the guest halt, and one that is not costs no
//               more than a batched submission would.
//   the batch   for a kernel that queues its filesystem calls.
macro_rules! register_fs {
    ($target:expr, $batch:expr, $profile:expr, $inbox:expr, $mounts:ident, $name:literal,
     move |$($arg:ident: $ty:ty),* $(,)?| -> hyperlight_host::Result<$ret:ty> $body:block $(,)?) => {{
        let sync_in_flight = $mounts.accounting.in_flight.clone();
        let async_in_flight = $mounts.accounting.in_flight.clone();
        let handler = Arc::new(move |immediate, $($arg: $ty),*| {
            let $mounts = Mounts {
                entries: $mounts.entries.clone(),
                accounting: $mounts.accounting.clone(),
                immediate,
            };
            async move {
                let result: hyperlight_host::Result<$ret> = async move { $body }.await;
                result
            }
        });
        let immediate = handler.clone();
        let prof = $profile.clone();
        $target.register_host_function($name, crate::concurrent_host_fn!(move |$($arg: $ty),*| -> hyperlight_host::Result<$ret> {
            let _profile = prof.host($name);
            let _inflight = CountGuard::new(&sync_in_flight);
            immediate(true, $($arg),*).now_or_never().ok_or_else(|| {
                hyperlight_host::HyperlightError::Error("immediate filesystem dispatcher yielded".into())
            })?
        }))?;
        // The reply of a call that may wait: a 0, then the typed result.
        let operation = Arc::new(move |$($arg: $ty),*| -> BatchOperation {
            let handler = handler.clone();
            let inflight = CountGuard::new(&async_in_flight);
            Box::pin(async move {
                let _inflight = inflight;
                let result = handler(false, $($arg),*).await.map_err(io::Error::other)?;
                let value = hyperlight_host::func::SupportedType::into_value(result);
                let bytes = match value {
                    hyperlight_host::func::Value::Int(value) => value.to_le_bytes().to_vec(),
                    hyperlight_host::func::Value::VecBytes(bytes) => bytes,
                    _ => return Err(io::Error::other("invalid filesystem return type")),
                };
                let mut reply = vec![0];
                if bytes.len() >= HOST_CALL_MAX {
                    // fs_list also requires an entry count on error.
                    reply.extend_from_slice(&(-errno::EOVERFLOW).to_le_bytes());
                    reply.extend_from_slice(&0u32.to_le_bytes());
                } else {
                    reply.extend_from_slice(&bytes);
                }
                Ok(reply)
            })
        });
        let prof = $profile.clone();
        let inbox = $inbox.clone();
        let attempt = operation.clone();
        $target.register_host_function(concat!($name, "_try"), crate::concurrent_host_fn!(move |$($arg: $ty),*| -> hyperlight_host::Result<Vec<u8>> {
            let _profile = prof.host(concat!($name, "_try"));
            // Room for it first: an operation refused once it has run in
            // part would leave the guest an error for work half done.
            if let Err(error) = inbox.lock().unwrap().check_capacity(1) {
                tracing::warn!(%error, "hostfs: cannot keep a filesystem call waiting");
                let mut reply = vec![0];
                reply.extend(<$ret as Refusal>::refusal(-errno::ENOBUFS));
                return Ok(reply);
            }
            let mut operation = attempt($($arg),*);
            // The first poll is made here, during the VM entry, and only in
            // a Tokio runtime: a backend may need one to make a timer or a
            // socket, and `submit` enters the guest without. There the
            // operation is left for the driver, as a batched one is.
            // On SMP sandboxes, enter the dedicated reactor runtime so timers
            // or tasks created during the first poll bind to the live reactor.
            let reactor_rt = inbox.lock().unwrap().reactor_runtime_handle();
            let first = if let Some(handle) = reactor_rt {
                let _enter = handle.enter();
                let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
                operation.as_mut().poll(&mut cx)
            } else if tokio::runtime::Handle::try_current().is_ok() {
                let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
                operation.as_mut().poll(&mut cx)
            } else {
                std::task::Poll::Pending
            };
            match first {
                std::task::Poll::Ready(reply) => reply.map_err(|error| {
                    hyperlight_host::HyperlightError::Error(error.to_string())
                }),
                std::task::Poll::Pending => {
                    let prof = prof.clone();
                    inbox
                        .lock()
                        .unwrap()
                        .submit_fallible_reply(std::future::poll_fn(move |cx| {
                            prof.time(concat!("async ", $name), || operation.as_mut().poll(cx))
                        }))
                        .map(crate::async_calls::pending_reply)
                        .map_err(hyperlight_host::HyperlightError::Error)
                }
            }
        }))?;
        let prof = $profile.clone();
        $batch.insert($name, Arc::new(move |params| {
            let ($($arg,)*) = <($($ty,)*) as hyperlight_host::func::ValueTuple>::from_value(params)?;
            let mut operation = operation($($arg),*);
            let prof = prof.clone();
            Ok(Box::pin(std::future::poll_fn(move |cx| {
                prof.time(concat!("async ", $name), || operation.as_mut().poll(cx))
            })) as BatchOperation)
        }) as PrepareOperation);
    }};
}

/// Maximum bytes per read/write host call.  The guest queries this
/// value via `GetHostFsChunkSize` at mount time — changing it here
/// does not require a kernel rebuild.  64 KiB: over the virtqueues a
/// 64 KiB chunk reads and writes about 40% faster than a 32 KiB one,
/// and larger ones gain little for the pool memory they cost.
pub(crate) const CHUNK: usize = 64 * 1024;

/// A listing's status and count, before its entries.
const LIST_HDR: usize = 8;

/// An entry's is-directory byte and name length, before its name.
const LIST_ENTRY_HDR: usize = 3;

/// The longest name a listing hands the kernel.
const NAME_MAX: usize = 255;

/// The longest link target `fs_readlink` replies with, NUL excluded.
const PATH_MAX: usize = 4095;

// The chunk and its 4-byte status are one host call's reply.
const _: () = assert!(CHUNK + 4 <= HOST_CALL_MAX);

/// The type bits of a [`FileStat`] mode, as in `st_mode`.
pub const S_IFMT: u32 = 0o170000;
/// A directory's type bits.
pub const S_IFDIR: u32 = 0o040000;
/// A regular file's type bits.
pub const S_IFREG: u32 = 0o100000;
/// A symbolic link's type bits, which only a directory mount reports.
const S_IFLNK: u32 = 0o120000;

/// What `stat` tells the guest about a path: a file or a directory, as
/// the kernel makes no other kind of node on a hostfs mount.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct FileStat {
    /// Size in bytes.
    pub size: u64,
    /// Type and permission bits, as in `st_mode` ([`S_IFDIR`] or
    /// [`S_IFREG`], and `0o7777`).
    pub mode: u32,
    /// Last access, modification and status change: the epoch unless set
    /// ([`times`](Self::times)).
    pub accessed: SystemTime,
    pub modified: SystemTime,
    pub changed: SystemTime,
}

impl FileStat {
    /// A regular file of `size` bytes, with permission bits `perm`.
    pub fn file(size: u64, perm: u32) -> Self {
        Self {
            size,
            mode: S_IFREG | (perm & 0o7777),
            accessed: UNIX_EPOCH,
            modified: UNIX_EPOCH,
            changed: UNIX_EPOCH,
        }
    }

    /// A directory, with permission bits `perm`.
    pub fn dir(perm: u32) -> Self {
        Self {
            size: 0,
            mode: S_IFDIR | (perm & 0o7777),
            accessed: UNIX_EPOCH,
            modified: UNIX_EPOCH,
            changed: UNIX_EPOCH,
        }
    }

    /// The same, with these access, modification and status change times.
    pub fn times(self, accessed: SystemTime, modified: SystemTime, changed: SystemTime) -> Self {
        Self {
            accessed,
            modified,
            changed,
            ..self
        }
    }
}

/// An entry of a directory listing.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct DirEntry {
    /// The entry's name: one path component, at most 255 bytes.
    pub name: String,
    /// Whether it is a directory.
    pub is_dir: bool,
}

impl DirEntry {
    /// An entry named `name`, a directory if `is_dir`.
    pub fn new(name: impl Into<String>, is_dir: bool) -> Self {
        Self {
            name: name.into(),
            is_dir,
        }
    }
}

/// What serves a guest mount's file operations: the host side of the
/// guest kernel's hostfs.
///
/// Every argument comes from the guest and is untrusted. A guest program
/// goes through the kernel's VFS, which hands over clean paths (relative
/// to the mount, `/`-separated, the empty path being the mount's root, at
/// most 1023 bytes), but native code in the guest can make the host calls
/// itself with any string: absolute, with `..` or empty components, a few
/// tens of KiB long. Confining paths to the backend's own files is the
/// backend's to do, as is bounding a write's `offset`, which may be any
/// `u64`.
///
/// Errors reach the guest as errno: give them an [`io::ErrorKind`] such
/// as `QuotaExceeded` (`EDQUOT`), `FileTooLarge` (`EFBIG`) or
/// `PermissionDenied` (`EACCES`), or a raw OS error of the host's OS. A
/// panic in a method is caught (unless the host is built with
/// `panic = "abort"`), and the guest told `EIO`.
///
/// Methods return [`FsFuture`]s. One is polled a first time as the guest
/// makes the call, and its result returned at once if that completes it, so
/// a backend that is always ready never makes the guest wait. Otherwise it
/// is polled by the sandbox's driver, outside VM entry, while the calling
/// guest thread waits and the rest of the guest runs. (Entered outside a
/// Tokio runtime, as by [`submit`](crate::Sandbox::submit), the guest's
/// call does not poll at all.) Methods must not block the executor. Independent guest
/// threads can issue concurrent operations. Dropping a wait drops its future,
/// but cannot undo effects the backend has already performed.
///
/// Boot and non-parkable kernel paths cannot await: their futures are polled
/// once and must be immediately ready. A pending future is dropped and the
/// guest receives `EAGAIN`, with a host warning. No executor is blocked or
/// created to wait for it. A host directory's mount is served inline, and
/// the guest makes every call for one that way: a guest thread that waits
/// for the host holds its file's lock meanwhile, which a mount that answers
/// at once has no need to risk (the guest is told which do, see
/// `fstab_entries`).
///
/// The guest has no handles: every read and write names its path and offset, and a
/// large transfer is many calls of at most 64 KiB. A directory is read by
/// calling [`list`](Self::list) once per entry, taking the next entry of
/// each listing by its position, so a listing must come back in the same
/// order while the directory is unchanged, and a large directory costs
/// that many listings. On a read-only mount the writing methods are not
/// called; the guest is told `EROFS`.
///
/// Methods added to this trait will come with defaults.
pub trait FsBackend: Send + Sync {
    fn stat<'a>(&'a self, path: &'a str) -> FsFuture<'a, FileStat>;
    /// Read into `buf` from `offset`; fewer bytes than asked means the end.
    fn read<'a>(&'a self, path: &'a str, offset: u64, buf: &'a mut [u8]) -> FsFuture<'a, usize>;
    /// Write `data` at `offset`, or at the end for `None`, creating the
    /// file if it does not exist.
    fn write<'a>(&'a self, path: &'a str, offset: Option<u64>, data: &'a [u8]) -> FsFuture<'a, ()>;
    fn create_dir<'a>(&'a self, path: &'a str) -> FsFuture<'a, ()>;
    /// Remove a file or an empty directory.
    fn remove<'a>(&'a self, path: &'a str) -> FsFuture<'a, ()>;
    fn truncate<'a>(&'a self, path: &'a str, len: u64) -> FsFuture<'a, ()>;
    fn list<'a>(&'a self, path: &'a str) -> FsFuture<'a, Vec<DirEntry>>;
    fn rename<'a>(&'a self, from: &'a str, to: &'a str) -> FsFuture<'a, ()>;
    /// Make `link` a symbolic link to `target`.  Refused by default.
    fn symlink<'a>(&'a self, _link: &'a str, _target: &'a str) -> FsFuture<'a, ()> {
        Box::pin(async { Err(io::ErrorKind::PermissionDenied.into()) })
    }
    /// The target of a symbolic link.  Reserved: the kernel makes no
    /// link nodes on a hostfs mount yet, so a guest program never asks.
    fn read_link<'a>(&'a self, _path: &'a str) -> FsFuture<'a, String> {
        Box::pin(async { Err(io::ErrorKind::InvalidInput.into()) })
    }
    /// Make `dst` a hard link to `src`.  Refused by default.
    fn hard_link<'a>(&'a self, _src: &'a str, _dst: &'a str) -> FsFuture<'a, ()> {
        Box::pin(async { Err(io::ErrorKind::PermissionDenied.into()) })
    }
    /// Set the permission bits.  Ignored by default.
    fn chmod<'a>(&'a self, _path: &'a str, _mode: u32) -> FsFuture<'a, ()> {
        Box::pin(async { Ok(()) })
    }
    /// Set the access and modification times, those that are `Some`, at
    /// or after the epoch.  Ignored by default.
    fn set_times<'a>(
        &'a self,
        _path: &'a str,
        _accessed: Option<SystemTime>,
        _modified: Option<SystemTime>,
    ) -> FsFuture<'a, ()> {
        Box::pin(async { Ok(()) })
    }
}

/// An object-safe, sendable filesystem operation that may borrow its buffers.
pub type FsFuture<'a, T> = BoxFuture<'a, io::Result<T>>;

/// A host directory, the backend of a mount made with [`Mount::rw`] or
/// [`Mount::ro`].
struct DirBackend {
    dir: Dir,
    accounting: Arc<FsAccounting>,
}

impl DirBackend {
    fn open_file_handle(
        &self,
        path: &str,
        write: bool,
        append: bool,
        create: bool,
    ) -> io::Result<(CapFile, CountGuard)> {
        let guard = CountGuard::new(&self.accounting.open_files);
        let file = if !write && !append && !create {
            self.dir.open(path)?
        } else {
            let mut opts = OpenOptions::new();
            opts.read(!append && !write);
            opts.write(write);
            opts.append(append);
            opts.create(create);
            self.dir.open_with(path, &opts)?
        };
        Ok((file, guard))
    }

    fn open_dir_handle(&self, path: &str) -> io::Result<(CapReadDir, CountGuard)> {
        let guard = CountGuard::new(&self.accounting.open_dirs);
        let dir = self.dir.read_dir(beneath(path))?;
        Ok((dir, guard))
    }

    fn stat(&self, path: &str) -> io::Result<FileStat> {
        // Empty path = stat the mount root itself.
        let m = if path.is_empty() {
            self.dir.dir_metadata()?
        } else {
            self.dir.metadata(path)?
        };
        let [accessed, modified, changed] = times(&m);
        Ok(FileStat {
            size: m.len(),
            mode: synth_mode(&m),
            accessed,
            modified,
            changed,
        })
    }

    fn read(&self, path: &str, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
        // TODO: the protocol is stateless, so every chunk (here and in
        // write) reopens the file; a handle-based open/read/close would
        // make a large transfer one open.
        let (mut file, _guard) = self.open_file_handle(path, false, false, false)?;
        if offset > 0 {
            file.seek(SeekFrom::Start(offset))?;
        }
        file.read(buf)
    }

    fn write(&self, path: &str, offset: Option<u64>, data: &[u8]) -> io::Result<()> {
        match offset {
            None => {
                let (mut f, _guard) = self.open_file_handle(path, false, true, true)?;
                f.write_all(data)
            }
            Some(offset) => {
                let (mut f, _guard) = self.open_file_handle(path, true, false, true)?;
                if offset > 0 {
                    f.seek(SeekFrom::Start(offset))?;
                }
                f.write_all(data)
            }
        }
    }

    fn create_dir(&self, path: &str) -> io::Result<()> {
        self.dir.create_dir(path)
    }

    fn remove(&self, path: &str) -> io::Result<()> {
        // Try file first, then directory.
        // TODO: removes a file or an empty directory alike; POSIX unlink
        // refuses a directory with EISDIR and rmdir a file with ENOTDIR,
        // which needs the call to say which it is.
        self.dir
            .remove_file(path)
            .or_else(|_| self.dir.remove_dir(path))
    }

    fn truncate(&self, path: &str, len: u64) -> io::Result<()> {
        let (f, _guard) = self.open_file_handle(path, true, false, false)?;
        f.set_len(len)
    }

    fn list(&self, path: &str) -> io::Result<Vec<DirEntry>> {
        // TODO: an entry that cannot be read is skipped and a non-UTF-8
        // name is decoded lossily, neither reported to the guest.
        let mut entries = Vec::new();
        // What `fs_list` would send so far: stop one entry past what a
        // reply holds, which it refuses with EOVERFLOW, rather than read
        // (and keep, on the host) a directory of any size first.
        let mut size = LIST_HDR;
        let (read_dir, _guard) = self.open_dir_handle(path)?;
        for entry in read_dir.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            size += LIST_ENTRY_HDR + name.len();
            entries.push(DirEntry {
                is_dir: entry.metadata().map(|m| m.is_dir()).unwrap_or(false),
                name,
            });
            if size > HOST_CALL_MAX {
                break;
            }
        }
        Ok(entries)
    }

    fn rename(&self, from: &str, to: &str) -> io::Result<()> {
        self.dir.rename(from, &self.dir, to)
    }

    fn symlink(&self, link: &str, target: &str) -> io::Result<()> {
        #[cfg(unix)]
        return self.dir.symlink(target, link);
        #[cfg(windows)]
        return self
            .dir
            .symlink_file(target, link)
            .or_else(|_| self.dir.symlink_dir(target, link));
    }

    fn read_link(&self, path: &str) -> io::Result<String> {
        Ok(self.dir.read_link(path)?.to_string_lossy().into_owned())
    }

    fn hard_link(&self, src: &str, dst: &str) -> io::Result<()> {
        self.dir.hard_link(src, &self.dir, dst)
    }

    fn chmod(&self, path: &str, mode: u32) -> io::Result<()> {
        #[cfg(unix)]
        {
            use cap_std::fs::PermissionsExt;
            self.dir
                .set_permissions(beneath(path), cap_std::fs::Permissions::from_mode(mode))
        }
        #[cfg(windows)]
        {
            // On Windows only the readonly bit matters.
            let mut perms = self.dir.metadata(beneath(path))?.permissions();
            perms.set_readonly(mode & 0o222 == 0);
            self.dir.set_permissions(beneath(path), perms)
        }
    }

    fn set_times(
        &self,
        path: &str,
        accessed: Option<SystemTime>,
        modified: Option<SystemTime>,
    ) -> io::Result<()> {
        let spec = |t: Option<SystemTime>| {
            t.map(|t| SystemTimeSpec::Absolute(cap_std::time::SystemTime::from_std(t)))
        };
        self.dir
            .set_times(beneath(path), spec(accessed), spec(modified))
    }
}

struct BlockingOperation<T>(tokio::task::JoinHandle<io::Result<T>>);

impl<T> Drop for BlockingOperation<T> {
    fn drop(&mut self) {
        // Aborting a queued job cannot stop an OS operation already running.
        self.0.abort();
    }
}

struct AsyncDirBackend {
    directory: Arc<DirBackend>,
    immediate: bool,
}

impl AsyncDirBackend {
    async fn run<T: Send + 'static>(
        &self,
        operation: impl FnOnce(&DirBackend) -> io::Result<T> + Send + 'static,
    ) -> io::Result<T> {
        let directory = self.directory.clone();
        let mut job = BlockingOperation(tokio::task::spawn_blocking(move || {
            let _worker_op = CountGuard::new(&directory.accounting.in_flight);
            operation(&directory)
        }));
        (&mut job.0).await.map_err(io::Error::other)?
    }
}

macro_rules! directory_operation {
    ($name:ident($($path:ident),+) $(, $arg:ident: $ty:ty)* => $ret:ty) => {
        fn $name<'a>(&'a self, $($path: &'a str,)+ $($arg: $ty),*) -> FsFuture<'a, $ret> {
            Box::pin(async move {
                // Inline, the borrowed paths do: only a job needs its own.
                if self.immediate {
                    return self.directory.$name($($path,)+ $($arg),*);
                }
                $(let $path = $path.to_owned();)+
                self.run(move |directory| directory.$name($(&$path,)+ $($arg),*)).await
            })
        }
    };
}

impl FsBackend for AsyncDirBackend {
    directory_operation!(stat(path) => FileStat);
    directory_operation!(create_dir(path) => ());
    directory_operation!(remove(path) => ());
    directory_operation!(truncate(path), len: u64 => ());
    directory_operation!(list(path) => Vec<DirEntry>);
    directory_operation!(rename(from, to) => ());
    directory_operation!(symlink(link, target) => ());
    directory_operation!(read_link(path) => String);
    directory_operation!(hard_link(src, dst) => ());
    directory_operation!(chmod(path), mode: u32 => ());
    directory_operation!(set_times(path), accessed: Option<SystemTime>, modified: Option<SystemTime> => ());

    fn read<'a>(&'a self, path: &'a str, offset: u64, buf: &'a mut [u8]) -> FsFuture<'a, usize> {
        Box::pin(async move {
            if self.immediate {
                return self.directory.read(path, offset, buf);
            }
            let path = path.to_owned();
            let len = buf.len();
            let (data, n) = self
                .run(move |directory| {
                    let mut data = vec![0; len];
                    let n = directory.read(&path, offset, &mut data)?;
                    Ok((data, n))
                })
                .await?;
            buf[..n].copy_from_slice(&data[..n]);
            Ok(n)
        })
    }

    fn write<'a>(&'a self, path: &'a str, offset: Option<u64>, data: &'a [u8]) -> FsFuture<'a, ()> {
        Box::pin(async move {
            if self.immediate {
                return self.directory.write(path, offset, data);
            }
            let path = path.to_owned();
            let data = data.to_vec();
            self.run(move |directory| directory.write(&path, offset, &data))
                .await
        })
    }
}

#[cfg_attr(not(all(test, not(loom))), allow(dead_code))]
struct Backend {
    asynchronous: Arc<dyn FsBackend>,
    immediate: Arc<dyn FsBackend>,
    directory: Option<Arc<DirBackend>>,
}

/// The backend serving `mount`: its own, or its host directory's.
fn open_backend(mount: &Mount, accounting: &Arc<FsAccounting>) -> crate::Result<Backend> {
    if let Some(backend) = &mount.backend {
        return Ok(Backend {
            asynchronous: backend.clone(),
            immediate: backend.clone(),
            directory: None,
        });
    }
    let d = Dir::open_ambient_dir(&mount.host_path, ambient_authority()).map_err(|source| {
        crate::Error::Mount {
            host_path: mount.host_path.clone(),
            guest_path: mount.guest_path.clone(),
            source,
        }
    })?;
    let directory = Arc::new(DirBackend {
        dir: d,
        accounting: accounting.clone(),
    });
    Ok(Backend {
        asynchronous: Arc::new(AsyncDirBackend {
            directory: directory.clone(),
            immediate: false,
        }),
        immediate: Arc::new(AsyncDirBackend {
            directory: directory.clone(),
            immediate: true,
        }),
        directory: Some(directory),
    })
}

/// The mounts a guest's `fs_*` calls name by index.
struct Mounts {
    entries: Arc<Vec<(Backend, bool)>>,
    accounting: Arc<FsAccounting>,
    immediate: bool,
}

impl Mounts {
    /// The backend of mount `idx`, or `EINVAL`.
    fn get(&self, idx: i32) -> Result<Guarded<'_>, i32> {
        usize::try_from(idx)
            .ok()
            .and_then(|i| self.entries.get(i))
            .map(|(b, _)| Guarded {
                backend: if self.immediate {
                    &*b.immediate
                } else {
                    &*b.asynchronous
                },
                immediate: self.immediate,
            })
            .ok_or(errno::EINVAL)
    }

    /// The backend of mount `idx` for a write: `EROFS` if it is read-only.
    fn writable(&self, idx: i32) -> Result<Guarded<'_>, i32> {
        let backend = self.get(idx)?;
        if self.entries[idx as usize].1 {
            return Err(errno::EROFS);
        }
        Ok(backend)
    }
}

/// A backend whose panics are the guest's `EIO`, not the host's: the
/// embedder's code must not take the sandbox down with it.
struct Guarded<'a> {
    backend: &'a dyn FsBackend,
    immediate: bool,
}

impl Guarded<'_> {
    async fn ask<'a, T>(
        &'a self,
        op: impl FnOnce(&'a dyn FsBackend) -> FsFuture<'a, T>,
    ) -> io::Result<T> {
        // Catch both construction and polling panics, including after a yield.
        let future = std::panic::AssertUnwindSafe(async { op(self.backend).await }).catch_unwind();
        let result = if self.immediate {
            match future.now_or_never() {
                Some(result) => result,
                None => {
                    tracing::warn!("hostfs: backend yielded in a non-parkable host call");
                    return Err(io::ErrorKind::WouldBlock.into());
                }
            }
        } else {
            future.await
        };
        result.unwrap_or_else(|_| Err(io::Error::other("the mount's backend panicked")))
    }
}

impl Guarded<'_> {
    async fn stat(&self, path: &str) -> io::Result<FileStat> {
        self.ask(|b| b.stat(path)).await
    }
    async fn read(&self, path: &str, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
        self.ask(|b| b.read(path, offset, buf)).await
    }
    async fn write(&self, path: &str, offset: Option<u64>, data: &[u8]) -> io::Result<()> {
        self.ask(|b| b.write(path, offset, data)).await
    }
    async fn create_dir(&self, path: &str) -> io::Result<()> {
        self.ask(|b| b.create_dir(path)).await
    }
    async fn remove(&self, path: &str) -> io::Result<()> {
        self.ask(|b| b.remove(path)).await
    }
    async fn truncate(&self, path: &str, len: u64) -> io::Result<()> {
        self.ask(|b| b.truncate(path, len)).await
    }
    async fn list(&self, path: &str) -> io::Result<Vec<DirEntry>> {
        self.ask(|b| b.list(path)).await
    }
    async fn rename(&self, from: &str, to: &str) -> io::Result<()> {
        self.ask(|b| b.rename(from, to)).await
    }
    async fn symlink(&self, link: &str, target: &str) -> io::Result<()> {
        self.ask(|b| b.symlink(link, target)).await
    }
    async fn read_link(&self, path: &str) -> io::Result<String> {
        self.ask(|b| b.read_link(path)).await
    }
    async fn hard_link(&self, src: &str, dst: &str) -> io::Result<()> {
        self.ask(|b| b.hard_link(src, dst)).await
    }
    async fn chmod(&self, path: &str, mode: u32) -> io::Result<()> {
        self.ask(|b| b.chmod(path, mode)).await
    }
    async fn set_times(
        &self,
        path: &str,
        accessed: Option<SystemTime>,
        modified: Option<SystemTime>,
    ) -> io::Result<()> {
        self.ask(|b| b.set_times(path, accessed, modified)).await
    }
}

/// Register all `fs_*` host functions.
///
/// Opens the backend of each mount in `mounts`. Each host function
/// takes `mount_idx` as its first parameter to select the mount; a
/// read-only mount refuses writes with `EROFS`.  With no mounts the
/// functions are still registered and answer `EINVAL` for any index, so
/// a restore offers every host function the snapshot's guest can call.
pub(crate) fn register(
    hostfs: &Arc<HostFs>,
    target: &mut impl Registerable,
    mounts: &[Mount],
    profile: &std::sync::Arc<crate::profile::Profile>,
    inbox: &Arc<crate::async_calls::InboxMutex>,
) -> crate::Result<Arc<BatchFunctions>> {
    let accounting = hostfs.accounting.clone();
    let mut batch = BatchFunctions::new();
    let mut opened = Vec::with_capacity(mounts.len());
    for (i, m) in mounts.iter().enumerate() {
        opened.push((open_backend(m, &accounting)?, m.readonly));
        debug!(
            idx = i,
            host = %m.host_path.display(),
            guest = %m.guest_path,
            mode = if m.readonly { "ro" } else { "rw" },
            backend = m.backend.is_some(),
            "hostfs: opened mount",
        );
    }
    let entries = Arc::new(opened);
    *hostfs.mounts.write().unwrap_or_else(|e| e.into_inner()) = entries.clone();
    let mounts = Arc::new(Mounts {
        entries,
        accounting,
        immediate: false,
    });

    // ── fs_stat ─────────────────────────────────────────────────
    //
    // Returns Vec<u8>:
    //   [0..4]   i32  status (0 or -errno)
    //   [4..12]  u64  size
    //   [12..16] u32  mode
    //   [16]     u8   is_dir
    //   [17]     u8   is_file
    //   [18..54] atime, mtime, ctime: each i64 seconds since the epoch, u32 nanoseconds
    {
        let mounts = mounts.clone();
        register_fs!(
            target,
            batch,
            profile,
            inbox,
            mounts,
            "fs_stat",
            move |mount_idx: i32, path: String| -> hyperlight_host::Result<Vec<u8>> {
                let stat = match mounts.get(mount_idx) {
                    Ok(b) => b.stat(&path).await,
                    Err(code) => return Ok(status_vec(code)),
                };
                Ok(match stat {
                    Ok(st) => {
                        let mut buf = Vec::with_capacity(STAT_LEN);
                        buf.extend(0i32.to_le_bytes());
                        buf.extend(st.size.to_le_bytes());
                        buf.extend(st.mode.to_le_bytes());
                        buf.push((st.mode & S_IFMT == S_IFDIR) as u8);
                        buf.push((st.mode & S_IFMT == S_IFREG) as u8);
                        for t in [st.accessed, st.modified, st.changed] {
                            let (secs, nanos) = split_time(t);
                            buf.extend(secs.to_le_bytes());
                            buf.extend(nanos.to_le_bytes());
                        }
                        debug_assert_eq!(buf.len(), STAT_LEN);
                        buf
                    }
                    Err(e) => errno_vec(e),
                })
            },
        );
    }

    // ── fs_read_bytes ───────────────────────────────────────────
    //
    // Returns Vec<u8>:
    //   [0..4]  i32   status (0 or -errno)
    //   [4..]   bytes data (length = returned_len - 4)
    //
    // EOF is implicit: data shorter than requested → at end.
    {
        let mounts = mounts.clone();
        register_fs!(
            target,
            batch,
            profile,
            inbox,
            mounts,
            "fs_read_bytes",
            move |mount_idx: i32,
                  path: String,
                  offset: u64,
                  len: u64|
                  -> hyperlight_host::Result<Vec<u8>> {
                let backend = match mounts.get(mount_idx) {
                    Ok(b) => b,
                    Err(code) => return Ok(status_vec(code)),
                };
                let len = (len.min(CHUNK as u64) as usize).max(1);
                let mut buf = vec![0u8; 4 + len];
                Ok(match backend.read(&path, offset, &mut buf[4..]).await {
                    Ok(n) => {
                        // A backend that says it read more than it was given
                        // room for is cut to the room.
                        buf.truncate(4 + n.min(len));
                        buf
                    }
                    Err(e) => errno_vec(e),
                })
            },
        );
    }

    // ── fs_write_bytes ──────────────────────────────────────────
    //
    // `append`: 0 = write at offset, nonzero = append (O_APPEND).
    // Returns i32: 0 or -errno.
    {
        let mounts = mounts.clone();
        register_fs!(
            target,
            batch,
            profile,
            inbox,
            mounts,
            "fs_write_bytes",
            move |mount_idx: i32,
                  path: String,
                  offset: u64,
                  append: i32,
                  data: Vec<u8>|
                  -> hyperlight_host::Result<i32> {
                let offset = (append == 0).then_some(offset);
                Ok(status(
                    mounts
                        .writable(mount_idx)
                        .map(|b| async move { b.write(&path, offset, &data).await }),
                )
                .await)
            },
        );
    }

    // ── fs_mkdir ────────────────────────────────────────────────
    {
        let mounts = mounts.clone();
        register_fs!(
            target,
            batch,
            profile,
            inbox,
            mounts,
            "fs_mkdir",
            move |mount_idx: i32, path: String| -> hyperlight_host::Result<i32> {
                Ok(status(
                    mounts
                        .writable(mount_idx)
                        .map(|b| async move { b.create_dir(&path).await }),
                )
                .await)
            },
        );
    }

    // ── fs_unlink ───────────────────────────────────────────────
    {
        let mounts = mounts.clone();
        register_fs!(
            target,
            batch,
            profile,
            inbox,
            mounts,
            "fs_unlink",
            move |mount_idx: i32, path: String| -> hyperlight_host::Result<i32> {
                Ok(status(
                    mounts
                        .writable(mount_idx)
                        .map(|b| async move { b.remove(&path).await }),
                )
                .await)
            },
        );
    }

    // ── fs_truncate ─────────────────────────────────────────────
    {
        let mounts = mounts.clone();
        register_fs!(
            target,
            batch,
            profile,
            inbox,
            mounts,
            "fs_truncate",
            move |mount_idx: i32, path: String, length: u64| -> hyperlight_host::Result<i32> {
                Ok(status(
                    mounts
                        .writable(mount_idx)
                        .map(|b| async move { b.truncate(&path, length).await }),
                )
                .await)
            },
        );
    }

    // ── fs_list ─────────────────────────────────────────────────
    //
    // Returns Vec<u8>:
    //   [0..4]  i32  status (0 or -errno)
    //   [4..8]  u32  entry_count
    //   [8..]   entries, each:
    //     u8   is_dir
    //     u16  name_len (LE)
    //     [name_len bytes] name (UTF-8, no NUL)
    //
    // An error reply carries a zero count too: the kernel's readdir wants
    // the eight bytes before it looks at the status.
    {
        let mounts = mounts.clone();
        let list_error = |code: i32| {
            let mut buf = Vec::with_capacity(8);
            buf.extend((-code).to_le_bytes());
            buf.extend(0u32.to_le_bytes());
            buf
        };
        register_fs!(
            target,
            batch,
            profile,
            inbox,
            mounts,
            "fs_list",
            move |mount_idx: i32, path: String| -> hyperlight_host::Result<Vec<u8>> {
                let entries = match mounts.get(mount_idx) {
                    Ok(b) => b.list(&path).await,
                    Err(code) => return Ok(list_error(code)),
                };
                let entries = match entries {
                    Ok(entries) => entries,
                    Err(e) => return Ok(list_error(errno::from_io(&e))),
                };
                let mut buf = Vec::with_capacity(256);
                buf.extend(0i32.to_le_bytes()); // status
                buf.extend(0u32.to_le_bytes()); // count placeholder
                let mut count = 0u32;
                for entry in &entries {
                    let name_bytes = entry.name.as_bytes();
                    // A name the kernel could not take as one component
                    // (and whose length would not fit its u16) is left
                    // out; a host directory never has one.
                    if name_bytes.is_empty()
                        || name_bytes.len() > NAME_MAX
                        || entry.name.contains(['/', '\0'])
                        || entry.name == "."
                        || entry.name == ".."
                    {
                        debug!(name = %entry.name.escape_debug(), "hostfs: listing skips a name");
                        continue;
                    }
                    // One host call carries HOST_CALL_MAX bytes; a listing
                    // past that would fail the call itself (and with it the
                    // sandbox), so refuse it here.
                    if buf.len() + LIST_ENTRY_HDR + name_bytes.len() > HOST_CALL_MAX {
                        return Ok(list_error(errno::EOVERFLOW));
                    }
                    buf.push(entry.is_dir as u8);
                    // At most NAME_MAX, checked above.
                    buf.extend((name_bytes.len() as u16).to_le_bytes());
                    buf.extend_from_slice(name_bytes);
                    count += 1;
                }
                buf[4..8].copy_from_slice(&count.to_le_bytes());
                Ok(buf)
            },
        );
    }

    // ── fs_rename ───────────────────────────────────────────────
    {
        let mounts = mounts.clone();
        register_fs!(
            target,
            batch,
            profile,
            inbox,
            mounts,
            "fs_rename",
            move |mount_idx: i32, from: String, to: String| -> hyperlight_host::Result<i32> {
                Ok(status(
                    mounts
                        .writable(mount_idx)
                        .map(|b| async move { b.rename(&from, &to).await }),
                )
                .await)
            },
        );
    }

    // ── fs_symlink ──────────────────────────────────────────────
    {
        let mounts = mounts.clone();
        register_fs!(
            target,
            batch,
            profile,
            inbox,
            mounts,
            "fs_symlink",
            move |mount_idx: i32,
                  link_path: String,
                  target_path: String|
                  -> hyperlight_host::Result<i32> {
                Ok(status(
                    mounts
                        .writable(mount_idx)
                        .map(|b| async move { b.symlink(&link_path, &target_path).await }),
                )
                .await)
            },
        );
    }

    // ── fs_readlink ─────────────────────────────────────────────
    //
    // Returns Vec<u8>:
    //   [0..4]  i32   status (0 or -errno)
    //   [4..]   bytes target path (UTF-8)
    {
        let mounts = mounts.clone();
        register_fs!(
            target,
            batch,
            profile,
            inbox,
            mounts,
            "fs_readlink",
            move |mount_idx: i32, path: String| -> hyperlight_host::Result<Vec<u8>> {
                let target_path = match mounts.get(mount_idx) {
                    Ok(b) => b.read_link(&path).await,
                    Err(code) => return Ok(status_vec(code)),
                };
                Ok(match target_path {
                    Ok(target_path) if target_path.len() > PATH_MAX => {
                        status_vec(errno::ENAMETOOLONG)
                    }
                    Ok(target_path) => {
                        let mut buf = Vec::with_capacity(4 + target_path.len());
                        buf.extend(0i32.to_le_bytes());
                        buf.extend_from_slice(target_path.as_bytes());
                        buf
                    }
                    Err(e) => errno_vec(e),
                })
            },
        );
    }

    // ── fs_link ─────────────────────────────────────────────────
    {
        let mounts = mounts.clone();
        register_fs!(
            target,
            batch,
            profile,
            inbox,
            mounts,
            "fs_link",
            move |mount_idx: i32, src: String, dst: String| -> hyperlight_host::Result<i32> {
                Ok(status(
                    mounts
                        .writable(mount_idx)
                        .map(|b| async move { b.hard_link(&src, &dst).await }),
                )
                .await)
            },
        );
    }

    // ── fs_chmod ────────────────────────────────────────────────
    {
        let mounts = mounts.clone();
        register_fs!(
            target,
            batch,
            profile,
            inbox,
            mounts,
            "fs_chmod",
            move |mount_idx: i32, path: String, mode: i32| -> hyperlight_host::Result<i32> {
                // The kernel sends the mode as a C int.  Only the
                // permission bits, for any backend: setuid, setgid and
                // sticky would let a guest plant a setuid program on the
                // host.
                let mode = mode as u32 & 0o777;
                Ok(status(
                    mounts
                        .writable(mount_idx)
                        .map(|b| async move { b.chmod(&path, mode).await }),
                )
                .await)
            },
        );
    }

    // ── fs_set_times ────────────────────────────────────────────
    //
    // `which` says which times to set: bit 0 the access time, bit 1 the
    // modification time, each from its seconds since the epoch and
    // nanoseconds.  A time the guest asked to be now arrives resolved, by
    // the guest's clock.
    {
        let mounts = mounts.clone();
        register_fs!(
            target,
            batch,
            profile,
            inbox,
            mounts,
            "fs_set_times",
            move |mount_idx: i32,
                  path: String,
                  which: i32,
                  atime_secs: i64,
                  atime_nanos: i32,
                  mtime_secs: i64,
                  mtime_nanos: i32|
                  -> hyperlight_host::Result<i32> {
                let backend = match mounts.writable(mount_idx) {
                    Ok(b) => b,
                    Err(code) => return Ok(-code),
                };
                let (Some(accessed), Some(modified)) = (
                    time_arg(which & 1 != 0, atime_secs, atime_nanos),
                    time_arg(which & 2 != 0, mtime_secs, mtime_nanos),
                ) else {
                    return Ok(-errno::EINVAL);
                };
                Ok(status(Ok(backend.set_times(&path, accessed, modified))).await)
            },
        );
    }

    let batch = Arc::new(batch);
    *hostfs.batch.lock().unwrap_or_else(|e| e.into_inner()) = batch.clone();
    Ok(batch)
}

// ── Helpers ──────────────────────────────────────────────────────────

/// The length of a successful `fs_stat` reply.
const STAT_LEN: usize = 18 + 3 * 12;

/// A guest path as cap-std takes it: the empty path the mount root goes
/// by is `.` to cap-std.
fn beneath(path: &str) -> &str {
    if path.is_empty() { "." } else { path }
}

/// The access, modification and status change times of `m`.  Windows
/// keeps no status change time: the modification time stands in for it.
fn times(m: &cap_std::fs::Metadata) -> [SystemTime; 3] {
    let std = |t: io::Result<cap_std::time::SystemTime>| t.map_or(UNIX_EPOCH, |t| t.into_std());
    let modified = std(m.modified());
    #[cfg(unix)]
    let changed = {
        use cap_std::fs::MetadataExt;
        // Seconds and nanoseconds as the host's stat has them: a time
        // before the epoch is negative seconds and positive nanoseconds.
        let (secs, nanos) = (m.ctime(), m.ctime_nsec() as u32);
        if secs >= 0 {
            UNIX_EPOCH.checked_add(Duration::new(secs as u64, nanos))
        } else {
            UNIX_EPOCH
                .checked_sub(Duration::from_secs(secs.unsigned_abs()))
                .and_then(|t| t.checked_add(Duration::from_nanos(nanos.into())))
        }
        .unwrap_or(modified)
    };
    #[cfg(not(unix))]
    let changed = modified;
    [std(m.accessed()), modified, changed]
}

/// `t` as the guest's timespec has it: seconds since the epoch, negative
/// before it, and nanoseconds, never negative.
fn split_time(t: SystemTime) -> (i64, u32) {
    match t.duration_since(UNIX_EPOCH) {
        Ok(d) => (
            i64::try_from(d.as_secs()).unwrap_or(i64::MAX),
            d.subsec_nanos(),
        ),
        Err(e) => {
            let d = e.duration();
            let secs = i64::try_from(d.as_secs()).map_or(i64::MIN, |s| -s);
            match d.subsec_nanos() {
                0 => (secs, 0),
                n => (secs.saturating_sub(1), 1_000_000_000 - n),
            }
        }
    }
}

/// One time for `fs_set_times`: `None` for a time out of range, `Some(None)`
/// for one not to set.  Not before the epoch: the crates that set it
/// (`fs-set-times`, cap-primitives) panic on such a time.
fn time_arg(set: bool, secs: i64, nanos: i32) -> Option<Option<SystemTime>> {
    if !set {
        return Some(None);
    }
    let nanos = u32::try_from(nanos).ok().filter(|n| *n < 1_000_000_000)?;
    let secs = u64::try_from(secs).ok()?;
    UNIX_EPOCH.checked_add(Duration::new(secs, nanos)).map(Some)
}

/// Synthesize a POSIX-ish mode from cap_std metadata.
fn synth_mode(m: &cap_std::fs::Metadata) -> u32 {
    let kind = if m.is_dir() {
        S_IFDIR
    } else if m.is_symlink() {
        S_IFLNK
    } else {
        S_IFREG
    };
    // The host's permission bits; on Windows, from the read-only flag.
    #[cfg(unix)]
    let perm = {
        use cap_std::fs::PermissionsExt;
        m.permissions().mode() & 0o7777
    };
    #[cfg(not(unix))]
    let perm = if m.permissions().readonly() {
        0o555u32
    } else {
        0o755u32
    };
    kind | perm
}

/// The `i32` reply of a call that names a mount: 0, or `-errno` for the
/// mount it could not use or the operation's failure.
async fn status(r: Result<impl std::future::Future<Output = io::Result<()>>, i32>) -> i32 {
    match r {
        Ok(future) => match future.await {
            Ok(()) => 0,
            Err(e) => neg_errno(e),
        },
        Err(code) => -code,
    }
}

/// A 4-byte `-errno` Vec, for `code`.
fn status_vec(code: i32) -> Vec<u8> {
    (-code).to_le_bytes().to_vec()
}

/// Encode an I/O error as a 4-byte `-errno` Vec.
fn errno_vec(e: io::Error) -> Vec<u8> {
    neg_errno(e).to_le_bytes().to_vec()
}

/// Convert an I/O error to `-errno` as i32.
fn neg_errno(e: io::Error) -> i32 {
    let code = errno::from_io(&e);
    trace!(errno = code, err = %e, "hostfs: operation failed");
    -code
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;

    #[test]
    fn nonparkable_calls_complete_inline_or_drop_pending_futures() {
        use std::sync::atomic::{AtomicBool, Ordering};

        struct Dropped(Arc<AtomicBool>);
        impl Drop for Dropped {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let backend = AsyncDirBackend {
            directory: Arc::new(DirBackend {
                dir: Dir::open_ambient_dir(dir.path(), ambient_authority()).unwrap(),
                accounting: Arc::default(),
            }),
            immediate: true,
        };
        let guarded = Guarded {
            backend: &backend,
            immediate: true,
        };
        let stat = guarded.stat("").now_or_never().unwrap().unwrap();
        assert_eq!(stat.mode & S_IFMT, S_IFDIR);

        let dropped = Arc::new(AtomicBool::new(false));
        let guard = Dropped(dropped.clone());
        let result = guarded
            .ask(|_| {
                Box::pin(async move {
                    let _guard = guard;
                    std::future::pending::<io::Result<()>>().await
                })
            })
            .now_or_never()
            .expect("nonparkable call must not await");
        assert_eq!(result.unwrap_err().kind(), io::ErrorKind::WouldBlock);
        assert!(dropped.load(Ordering::SeqCst));
    }

    /// A directory listing stops just past what one reply holds, instead
    /// of reading the whole directory into host memory first.
    #[test]
    fn directory_listing_stops_at_the_reply_budget() {
        let dir = tempfile::tempdir().unwrap();
        // 100-byte names: about 670 fill a reply, so 2,000 overflow it.
        for i in 0..2000 {
            std::fs::write(dir.path().join(format!("{i:0100}")), "").unwrap();
        }
        let backend = DirBackend {
            dir: Dir::open_ambient_dir(dir.path(), ambient_authority()).unwrap(),
            accounting: Arc::default(),
        };
        let listed = backend.list("").unwrap();
        let size: usize = LIST_HDR
            + listed
                .iter()
                .map(|e| LIST_ENTRY_HDR + e.name.len())
                .sum::<usize>();
        assert!(size > HOST_CALL_MAX, "the listing must still overflow");
        assert!(listed.len() < 2000, "listed {} entries", listed.len());
        assert_eq!(
            listed.len(),
            HOST_CALL_MAX.saturating_sub(LIST_HDR) / 103 + 1
        );
    }

    #[tokio::test]
    async fn hostfs_quiescence_tracks_open_files_dirs_and_inflight_operations() {
        use hyperlight_common::flatbuffer_wrappers::function_types::{Value, smallvec};
        use hyperlight_host::HostFunctions;

        struct PendingStatBackend;
        impl FsBackend for PendingStatBackend {
            fn stat<'a>(&'a self, _path: &'a str) -> FsFuture<'a, FileStat> {
                Box::pin(std::future::pending())
            }
            fn read<'a>(&'a self, _: &'a str, _: u64, _: &'a mut [u8]) -> FsFuture<'a, usize> {
                Box::pin(std::future::pending())
            }
            fn write<'a>(&'a self, _: &'a str, _: Option<u64>, _: &'a [u8]) -> FsFuture<'a, ()> {
                Box::pin(std::future::pending())
            }
            fn create_dir<'a>(&'a self, _: &'a str) -> FsFuture<'a, ()> {
                Box::pin(std::future::pending())
            }
            fn remove<'a>(&'a self, _: &'a str) -> FsFuture<'a, ()> {
                Box::pin(std::future::pending())
            }
            fn truncate<'a>(&'a self, _: &'a str, _: u64) -> FsFuture<'a, ()> {
                Box::pin(std::future::pending())
            }
            fn list<'a>(&'a self, _: &'a str) -> FsFuture<'a, Vec<DirEntry>> {
                Box::pin(std::future::pending())
            }
            fn rename<'a>(&'a self, _: &'a str, _: &'a str) -> FsFuture<'a, ()> {
                Box::pin(std::future::pending())
            }
        }

        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("alpha.txt"), b"hello").unwrap();
        std::fs::create_dir(dir.path().join("sub")).unwrap();

        let hostfs = Arc::new(HostFs::new());
        assert!(hostfs.is_quiesced());
        let inbox = Arc::new(std::sync::Mutex::new(crate::async_calls::Inbox::default()));
        inbox.lock().unwrap().negotiated = true;
        let mut hf = HostFunctions::default();
        let batch = register(
            &hostfs,
            &mut hf,
            &[
                Mount::rw(dir.path(), "/mnt/rw"),
                Mount::ro(dir.path(), "/mnt/ro"),
                Mount::backend(Arc::new(PendingStatBackend), "/mnt/pending", false),
            ],
            &crate::profile::Profile::new(),
            &inbox,
        )
        .unwrap();
        assert!(hostfs.is_quiesced());

        // Read-only mount rejects writable handle open without leaking accounting.
        assert_eq!(
            hostfs.open_file(1, "alpha.txt", true, false, false),
            Err(errno::EROFS)
        );
        assert!(hostfs.is_quiesced());

        // File handle open -> unquiesced -> closed -> quiesced.
        let ffd = hostfs
            .open_file(0, "alpha.txt", false, false, false)
            .unwrap();
        assert!(!hostfs.is_quiesced());
        assert_eq!(hostfs.close(ffd + 99), Err(errno::EBADF));
        assert!(!hostfs.is_quiesced());
        hostfs.close(ffd).unwrap();
        assert!(hostfs.is_quiesced());

        // Directory handle open -> unquiesced -> closed -> quiesced.
        let dfd = hostfs.open_dir(0, "sub").unwrap();
        assert!(!hostfs.is_quiesced());
        hostfs.close(dfd).unwrap();
        assert!(hostfs.is_quiesced());

        // Prepared asynchronous batch operation holds in_flight until completed or dropped.
        let op =
            batch["fs_stat"](smallvec![Value::Int(0), Value::String("alpha.txt".into())]).unwrap();
        assert!(!hostfs.is_quiesced());
        let reply = op.await.unwrap();
        assert_eq!(reply[0], 0);
        assert!(hostfs.is_quiesced());

        let dropped_op =
            batch["fs_list"](smallvec![Value::Int(0), Value::String(String::new())]).unwrap();
        assert!(!hostfs.is_quiesced());
        drop(dropped_op);
        assert!(hostfs.is_quiesced());

        // `<name>_try` on a pending backend mount also keeps `in_flight > 0` while queued in `inbox`.
        type TryFn = Box<
            dyn Fn(
                    hyperlight_host::func::Values,
                ) -> hyperlight_host::Result<hyperlight_host::func::Value>
                + Send
                + Sync,
        >;
        #[derive(Default)]
        struct TestCalls(std::collections::HashMap<String, TryFn>);
        impl Registerable for TestCalls {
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
        let mut calls = TestCalls::default();
        register(
            &hostfs,
            &mut calls,
            &[Mount::backend(
                Arc::new(PendingStatBackend),
                "/mnt/pending",
                false,
            )],
            &crate::profile::Profile::new(),
            &inbox,
        )
        .unwrap();
        let Value::VecBytes(try_reply) =
            calls.0["fs_stat_try"](smallvec![Value::Int(0), Value::String("x".into()),]).unwrap()
        else {
            panic!("fs_stat_try must return VecBytes");
        };
        assert_eq!(try_reply[0], 2);
        let id = u64::from_le_bytes(try_reply[1..9].try_into().unwrap());
        assert!(!hostfs.is_quiesced());
        crate::async_calls::SharedInboxExt::cancel_id(&*inbox, id);
        assert!(hostfs.is_quiesced());
    }

    #[tokio::test]
    async fn aborted_async_dir_backend_op_stays_unquiesced_until_worker_exits() {
        let dir = tempfile::tempdir().unwrap();
        let hostfs = Arc::new(HostFs::new());
        let backend = AsyncDirBackend {
            directory: Arc::new(DirBackend {
                dir: Dir::open_ambient_dir(dir.path(), ambient_authority()).unwrap(),
                accounting: hostfs.accounting.clone(),
            }),
            immediate: false,
        };

        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel();

        let mut fut = Box::pin(backend.run(move |_| {
            started_tx.send(()).unwrap();
            release_rx.recv().unwrap();
            done_tx.send(()).unwrap();
            Ok(())
        }));

        // Drive the future until the spawn_blocking worker is actively running.
        tokio::select! {
            _ = &mut fut => panic!("worker completed before release"),
            _ = tokio::task::spawn_blocking(move || started_rx.recv().unwrap()) => {}
        }
        assert!(!hostfs.is_quiesced());

        // Aborting/dropping the outer future cannot stop the running OS thread:
        // HostFs must remain unquiesced until the blocking closure actually exits.
        drop(fut);
        assert!(
            !hostfs.is_quiesced(),
            "running spawn_blocking worker must keep HostFs unquiesced after outer future abort"
        );

        release_tx.send(()).unwrap();
        tokio::task::spawn_blocking(move || done_rx.recv().unwrap())
            .await
            .unwrap();
        // Yield briefly for _worker_op Drop right after done_tx.send(()).
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while !hostfs.is_quiesced() && std::time::Instant::now() < deadline {
            tokio::task::yield_now().await;
        }
        assert!(hostfs.is_quiesced());
    }
}
