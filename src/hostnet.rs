// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! Host networking — Tokio I/O with a [`rustix`] POSIX compatibility layer.
//!
//! The guest driver (`hostsock.c`) speaks the POSIX socket API, one host
//! call per syscall. Async driving uses Tokio for ordinary TCP/UDP transfers
//! and readiness. rustix handles socket setup, options, exact POSIX polling
//! and immediate setup I/O on Linux, Windows and macOS. Policy —
//! [`NetworkPolicy`] for outbound, [`ListenPorts`] for bind — is checked
//! before the corresponding syscall that transmits: TCP connect, and
//! every UDP send.  UDP connect only selects a peer and source address.
//!
//! Immediate host calls pause the guest until they return. Batched socket
//! operations run as futures outside VM entry, with only their caller parked.
//! Neither path may block on a peer that lives in the same guest.
//! Host sockets are therefore non-blocking: the guest
//! driver checks readiness with `net_poll(timeout=0)` first, and a call
//! that would block anyway returns `-EAGAIN`, which the guest's socket
//! layer already treats as "yield and retry". Connect returns EINPROGRESS
//! during the handshake. During async driving, live block-list DNS checks
//! and the kernel's readiness waiter use ordinary typed async host calls.
//! Both share request IDs, completions and restore-time interruption.
//!
//! ## Return conventions
//!
//! - **`i32` returns**: non-negative on success (value is op-specific),
//!   negative = `-errno` on error.
//! - **`Vec<u8>` returns**: first 4 bytes are `i32` status, followed by
//!   packed data on success.
//!
//! Errno values are Linux errnos (see [`crate::errno`]) — the guest is a
//! Linux-ABI unikernel whatever the host OS is.

use std::collections::{BTreeMap, VecDeque};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::num::NonZeroU32;
use std::sync::{Arc, Mutex, Weak};
#[cfg(not(loom))]
use std::task::ready;
use std::task::{Context, Poll};
use std::time::Duration;

#[cfg(not(loom))]
mod sync_prim {
    pub(super) use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering, fence};
    pub(super) use std::sync::{Arc, Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};
}

#[cfg(loom)]
mod sync_prim {
    pub(super) use loom::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering, fence};
    pub(super) use loom::sync::{
        Arc, Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard,
    };
}

use sync_prim::Ordering;

use hyperlight_host::func::Registerable;
use rustix::event::{PollFd, PollFlags, Timespec};
#[cfg(not(loom))]
use rustix::fd::AsFd;
use rustix::fd::OwnedFd;
use rustix::io::Errno;
use rustix::net::{
    self, AddressFamily, Protocol, RecvFlags, SendFlags, Shutdown, SocketFlags, SocketType, sockopt,
};

use crate::HOST_CALL_MAX;
use crate::errno::{self, from_rustix};
use crate::net_policy::{ListenPorts, NetworkPolicy};

const MAX_SOCKETS: usize = 1024;

type Accepted = (OwnedFd, Option<SocketAddr>);

#[cfg(not(loom))]
enum AsyncSocketIo {
    Stream(tokio::net::TcpStream),
    Datagram(tokio::net::UdpSocket),
    Listener {
        io: tokio::net::TcpListener,
        accepted: Option<std::io::Result<Accepted>>,
    },
}

#[cfg(loom)]
struct LoomUnavailableIo;

#[cfg(loom)]
impl LoomUnavailableIo {
    fn try_write(&self, _: &[u8]) -> std::io::Result<usize> {
        Err(std::io::ErrorKind::WouldBlock.into())
    }
    fn try_send(&self, _: &[u8]) -> std::io::Result<usize> {
        Err(std::io::ErrorKind::WouldBlock.into())
    }
    fn try_send_to(&self, _: &[u8], _: SocketAddr) -> std::io::Result<usize> {
        Err(std::io::ErrorKind::WouldBlock.into())
    }
    fn try_read(&self, _: &mut [u8]) -> std::io::Result<usize> {
        Err(std::io::ErrorKind::WouldBlock.into())
    }
    fn try_recv_from(&self, _: &mut [u8]) -> std::io::Result<(usize, SocketAddr)> {
        Err(std::io::ErrorKind::WouldBlock.into())
    }
}

#[cfg(loom)]
#[allow(dead_code)]
enum AsyncSocketIo {
    Stream(LoomUnavailableIo),
    Datagram(LoomUnavailableIo),
    Listener {
        accepted: Option<std::io::Result<Accepted>>,
    },
}

/// Keep the syscall handle separate from the lazily registered Tokio handle.
/// Duplicating once lets synchronous callers keep using the same socket before
/// and after async driving, without unsafe borrowed ownership conversions.
struct AsyncSocket {
    runtime: tokio::runtime::Id,
    io: AsyncSocketIo,
}

impl AsyncSocket {
    #[cfg(not(loom))]
    fn new(socket: &OwnedFd, meta: SockMeta, runtime: tokio::runtime::Id) -> std::io::Result<Self> {
        let owned = socket.try_clone()?;
        let io = if meta.listening {
            AsyncSocketIo::Listener {
                io: tokio::net::TcpListener::from_std(owned.into())?,
                accepted: None,
            }
        } else if meta.udp {
            AsyncSocketIo::Datagram(tokio::net::UdpSocket::from_std(owned.into())?)
        } else {
            AsyncSocketIo::Stream(tokio::net::TcpStream::from_std(owned.into())?)
        };
        Ok(Self { runtime, io })
    }

    #[cfg(loom)]
    fn new(_: &OwnedFd, _: SockMeta, _: tokio::runtime::Id) -> std::io::Result<Self> {
        Err(std::io::Error::other(
            "tokio::net is disabled under cfg(loom)",
        ))
    }

    fn has_accepted(&self) -> bool {
        match &self.io {
            AsyncSocketIo::Listener { accepted, .. } => accepted.is_some(),
            _ => false,
        }
    }

    fn take_accepted(&mut self) -> Option<std::io::Result<Accepted>> {
        match &mut self.io {
            AsyncSocketIo::Listener { accepted, .. } => accepted.take(),
            _ => None,
        }
    }

    #[cfg(not(loom))]
    fn poll_ready(
        &mut self,
        socket: &OwnedFd,
        cx: &mut Context<'_>,
        events: PollFlags,
    ) -> Poll<std::io::Result<()>> {
        let interest = if events == PollFlags::IN {
            tokio::io::Interest::READABLE
        } else {
            tokio::io::Interest::WRITABLE
        };
        // Guest syscalls can drain readiness outside Tokio. Only clear its
        // cached readiness after checking the actual OS state for this interest.
        // Check the setup handle, as guest poll does, not its Winsock duplicate.
        fn check(socket: &impl AsFd, events: PollFlags) -> std::io::Result<()> {
            // WSAPoll needs the write interest to report a failed connect,
            // including when Tokio first wakes the read side for that error.
            let mut fds = [PollFd::new(socket, PollFlags::IN | PollFlags::OUT)];
            rustix::event::poll(
                &mut fds,
                Some(&Timespec {
                    tv_sec: 0,
                    tv_nsec: 0,
                }),
            )
            .map_err(std::io::Error::from)?;
            if !fds[0]
                .revents()
                .intersects(events | PollFlags::ERR | PollFlags::HUP | PollFlags::NVAL)
            {
                Err(std::io::ErrorKind::WouldBlock.into())
            } else {
                Ok(())
            }
        }
        loop {
            let result = match &mut self.io {
                AsyncSocketIo::Stream(io) => {
                    if events == PollFlags::IN {
                        ready!(io.poll_read_ready(cx))?;
                    } else {
                        ready!(io.poll_write_ready(cx))?;
                    }
                    io.try_io(interest, || check(socket, events))
                }
                AsyncSocketIo::Datagram(io) => {
                    if events == PollFlags::IN {
                        ready!(io.poll_recv_ready(cx))?;
                    } else {
                        ready!(io.poll_send_ready(cx))?;
                    }
                    io.try_io(interest, || check(socket, events))
                }
                AsyncSocketIo::Listener { io, accepted } => {
                    if events != PollFlags::IN {
                        // The guest polls listeners for both directions, but a
                        // listening socket never becomes writable.
                        return Poll::Pending;
                    }
                    if accepted.is_none() {
                        let result = ready!(io.poll_accept(cx))
                            .and_then(|(stream, peer)| Ok((stream.into_std()?.into(), Some(peer))));
                        // Guest accept consumes errors as well as sockets.
                        *accepted = Some(result);
                    }
                    Ok(())
                }
            };
            match result {
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => continue,
                result => return Poll::Ready(result),
            }
        }
    }

    #[cfg(loom)]
    fn poll_ready(
        &mut self,
        _: &OwnedFd,
        _: &mut Context<'_>,
        _: PollFlags,
    ) -> Poll<std::io::Result<()>> {
        Poll::Pending
    }
}

struct NetworkWait(Weak<Net>, sync_prim::Arc<sync_prim::AtomicBool>);

impl NetworkWait {
    fn release_parts(net: &Weak<Net>, active: &sync_prim::AtomicBool) {
        if active.swap(false, Ordering::AcqRel)
            && let Some(net) = net.upgrade()
        {
            net.async_waiting.store(false, Ordering::Release);
        }
    }
}

impl Drop for NetworkWait {
    fn drop(&mut self) {
        Self::release_parts(&self.0, &self.1);
    }
}

/// What `net_recvfrom`'s reply carries besides the data: its length (4
/// bytes) and the packed source address (at most 7 + 16).  The kernel
/// keeps the same room (`HOSTSOCK_RECV_HDR` in lib/hostsock).
const RECVFROM_HDR: usize = 4 + 7 + 16;

/// Linux ABI constants the guest speaks.
mod abi {
    pub const AF_INET: i32 = 2;
    pub const AF_INET6: i32 = 10;
    pub const SOCK_STREAM: i32 = 1;
    pub const SOCK_DGRAM: i32 = 2;

    pub const SHUT_RD: i32 = 0;
    pub const SHUT_WR: i32 = 1;

    pub const POLLIN: i16 = 0x001;
    pub const POLLPRI: i16 = 0x002;
    pub const POLLOUT: i16 = 0x004;
    pub const POLLERR: i16 = 0x008;
    pub const POLLHUP: i16 = 0x010;
    pub const POLLNVAL: i16 = 0x020;

    pub const SOL_SOCKET: i32 = 1;
    pub const SO_REUSEADDR: i32 = 2;
    pub const SO_TYPE: i32 = 3;
    pub const SO_ERROR: i32 = 4;
    pub const SO_BROADCAST: i32 = 6;
    pub const SO_SNDBUF: i32 = 7;
    pub const SO_RCVBUF: i32 = 8;
    pub const SO_KEEPALIVE: i32 = 9;
    pub const SO_OOBINLINE: i32 = 10;
    pub const SO_LINGER: i32 = 13;
    #[cfg(not(windows))]
    pub const SO_REUSEPORT: i32 = 15;
    pub const SO_RCVTIMEO: i32 = 20;
    pub const SO_SNDTIMEO: i32 = 21;
    pub const SO_ACCEPTCONN: i32 = 30;
    #[cfg(target_os = "linux")]
    pub const SO_PROTOCOL: i32 = 38;
    #[cfg(target_os = "linux")]
    pub const SO_DOMAIN: i32 = 39;

    pub const IPPROTO_IP: i32 = 0;
    #[cfg(not(windows))]
    pub const IP_TOS: i32 = 1;
    pub const IP_TTL: i32 = 2;
    pub const IP_RECVERR: i32 = 11;
    pub const IP_MULTICAST_TTL: i32 = 33;
    pub const IP_MULTICAST_LOOP: i32 = 34;

    pub const IPPROTO_TCP: i32 = 6;
    pub const TCP_NODELAY: i32 = 1;
    pub const TCP_KEEPIDLE: i32 = 4;
    pub const TCP_KEEPINTVL: i32 = 5;
    pub const TCP_KEEPCNT: i32 = 6;

    pub const IPPROTO_IPV6: i32 = 41;
    pub const IPV6_UNICAST_HOPS: i32 = 16;
    pub const IPV6_MULTICAST_LOOP: i32 = 19;
    pub const IPV6_RECVERR: i32 = 25;
    pub const IPV6_V6ONLY: i32 = 26;
}
use abi::*;

/// `Err` carries the Linux errno number; it is negated on the wire.
type Res<T> = Result<T, i32>;

/// Flags for new and accepted sockets.  Close-on-exec keeps guest
/// sockets out of any child the host spawns; Windows has no such flag,
/// and macOS none at creation (see [`apple_socket_setup`]).
fn socket_flags() -> SocketFlags {
    #[cfg(any(windows, target_vendor = "apple"))]
    {
        SocketFlags::empty()
    }
    #[cfg(not(any(windows, target_vendor = "apple")))]
    {
        SocketFlags::CLOEXEC
    }
}

/// macOS has neither `SOCK_CLOEXEC` nor `MSG_NOSIGNAL`: set close-on-exec
/// and no-SIGPIPE on each new or accepted socket instead.
#[cfg(target_vendor = "apple")]
fn apple_socket_setup(sock: &OwnedFd) -> Res<()> {
    rustix::io::fcntl_setfd(sock, rustix::io::FdFlags::CLOEXEC).map_err(from_rustix)?;
    sockopt::set_socket_nosigpipe(sock, true).map_err(from_rustix)
}

/// The DNS message in a send to port 53: the datagram itself on UDP; on
/// TCP the message behind its two-byte length, provided the send holds
/// exactly one whole message.  Anything else is no message, and the
/// policy refuses it.
fn dns_message(data: &[u8], udp: bool) -> &[u8] {
    if udp {
        return data;
    }
    match data {
        [hi, lo, rest @ ..] if rest.len() == usize::from(u16::from_be_bytes([*hi, *lo])) => rest,
        _ => &[],
    }
}

/// The ID of a DNS message sent or read as one datagram.
fn dns_id(data: &[u8]) -> Option<u16> {
    data.first_chunk().map(|id| u16::from_be_bytes(*id))
}

/// Unanswered DNS questions remembered per socket.  musl and glibc ask a
/// few per lookup, on a socket of its own; c-ares and the like send every
/// lookup in flight over one socket, A and AAAA for each name.  An entry
/// is two bytes, so room for a burst costs little.
const MAX_QUESTIONS: usize = 256;

/// A set of DNS IDs: one bit each, allocated on first insert.
#[derive(Default)]
struct IdSet(Option<Box<[u64; 1024]>>);

impl IdSet {
    fn insert(&mut self, id: u16) {
        let bits = self.0.get_or_insert_with(|| Box::new([0; 1024]));
        bits[usize::from(id / 64)] |= 1 << (id % 64);
    }

    fn contains(&self, id: u16) -> bool {
        self.0
            .as_ref()
            .is_some_and(|bits| bits[usize::from(id / 64)] & (1 << (id % 64)) != 0)
    }

    fn absorb(&mut self, other: IdSet) {
        let Some(other) = other.0 else { return };
        match &mut self.0 {
            Some(bits) => bits.iter_mut().zip(other.iter()).for_each(|(a, b)| *a |= b),
            None => self.0 = Some(other),
        }
    }
}

/// The DNS questions a socket sent, so that an answer teaches only the
/// policy its question went out under, and only while it is in force: an
/// answer to a question asked before the policy was replaced must not
/// bring back an address the new one excludes.
///
/// An answer carries its question's ID and nothing else that ties the two,
/// and it may sit unread long after its question was answered, dropped or
/// forgotten.  So every ID asked under a replaced policy is tainted for the
/// socket's life: any answer with it may be a stale one.  The guest's
/// resolver picks a fresh ID when it asks again.
#[derive(Default)]
struct Questions {
    /// The policy the questions in `asked` and `waiting` went out under.
    under: Option<Arc<NetworkPolicy>>,
    /// Every ID asked under `under`, answered or not.
    asked: IdSet,
    /// The IDs asked under `under` and not yet answered, oldest first;
    /// past [`MAX_QUESTIONS`] the oldest is dropped and its answer lost.
    waiting: VecDeque<u16>,
    /// Every ID asked under an earlier policy.
    tainted: IdSet,
}

impl Questions {
    /// Starts over if the policy was replaced, tainting what was asked
    /// under the old one.
    fn roll_over(&mut self, current: &Arc<NetworkPolicy>) {
        if self
            .under
            .as_ref()
            .is_some_and(|u| !Arc::ptr_eq(u, current))
        {
            self.tainted.absorb(std::mem::take(&mut self.asked));
            self.waiting.clear();
            self.under = None;
        }
    }

    /// A question that went out under `policy`.
    fn ask(&mut self, id: u16, policy: Arc<NetworkPolicy>) {
        self.roll_over(&policy);
        self.under.get_or_insert(policy);
        self.asked.insert(id);
        if self.waiting.len() >= MAX_QUESTIONS {
            self.waiting.pop_front();
        }
        self.waiting.push_back(id);
    }

    /// An answer read while `current` is in force: the policy it may
    /// teach, if any.  It uses up the oldest question with its ID.
    fn answer(&mut self, id: u16, current: &Arc<NetworkPolicy>) -> Option<Arc<NetworkPolicy>> {
        self.roll_over(current);
        let i = self.waiting.iter().position(|q| *q == id)?;
        self.waiting.remove(i);
        if self.tainted.contains(id) {
            return None;
        }
        self.under.clone()
    }
}

/// Never let a dead peer raise SIGPIPE in the host process.
fn send_flags() -> SendFlags {
    #[cfg(target_os = "linux")]
    {
        SendFlags::NOSIGNAL
    }
    #[cfg(not(target_os = "linux"))]
    {
        SendFlags::empty()
    }
}

/// Tokio may report WouldBlock without a syscall when its reactor has not
/// observed readiness yet. The guest can already have seen OS readiness in
/// net_poll, so check the socket directly rather than make it spin until the
/// synchronous VM entry ends. Other Tokio errors must reach the guest unchanged.
fn immediate_io<T>(result: Option<std::io::Result<T>>, syscall: impl FnOnce() -> Res<T>) -> Res<T> {
    match result {
        Some(Ok(value)) => Ok(value),
        Some(Err(error)) if error.kind() != std::io::ErrorKind::WouldBlock => {
            Err(errno::from_io(&error))
        }
        _ => syscall(),
    }
}

// ── SocketTable ─────────────────────────────────────────────────────

/// What the policy needs to know about a socket beyond its address: a
/// UDP socket aimed at port 53 carries DNS questions, which are checked
/// by name where they are sent.
#[derive(Clone, Copy, Debug)]
struct SockMeta {
    udp: bool,
    /// Where a `send` on it goes, once the guest connected it.
    peer: Option<SocketAddr>,
    /// True while a non-blocking `connect` returned `EINPROGRESS` and has not
    /// yet been confirmed via `getsockopt(SO_ERROR) == 0` or completed I/O.
    connecting: bool,
    /// `listen` succeeded on it: `SO_ACCEPTCONN`, which macOS has but
    /// rustix does not expose there.
    listening: bool,
    /// What a datagram socket is made again from on macOS, which can
    /// neither dissolve its association nor connect it a second time (see
    /// [`SocketTable::renew`]): its family and protocol (`None` for an
    /// accepted socket), and the address the guest bound it to.
    origin: Option<(AddressFamily, Option<Protocol>)>,
    bound: Option<SocketAddr>,
    /// Under a listen redirect, the address the guest takes a stream
    /// socket to be bound to (see [`Net::bind`]).
    guest: Option<GuestBind>,
}

/// Where the guest takes a stream socket to be bound, under a listen
/// redirect: what `getsockname` tells it, and which guest port
/// [`Net::listen_addr`] knows the listener by.
#[derive(Clone, Copy, Debug)]
struct GuestBind {
    /// The address the guest bound, with the port the host gave a socket
    /// bound to port 0; for an accepted connection, its local address as
    /// the guest sees it.
    addr: SocketAddr,
    /// Whether the host socket is bound yet: at the redirect address, or,
    /// for an accepted connection, wherever the host accepted it.
    host_bound: bool,
}

struct Socket {
    handle: Arc<OwnedFd>,
    meta: SockMeta,
    registration: Option<AsyncSocket>,
    /// Optional per-socket `68 KiB` shared-memory stream ring (`HostSockRing`),
    /// owned exclusively under this socket's mutex.
    stream_ring: Option<StreamRing>,
    /// Deferred `Shutdown::Write` pending completion of queued ring TX bytes.
    linger_shut_wr: bool,
    /// Set if a bound stream ring was detached while unread RX or unsent TX
    /// bytes remained in the ring, preventing truncated fallback stream I/O on
    /// an open descriptor.
    abandoned_ring_stream: bool,
    /// What the guest is parked on, as learnt from its `net_poll` answers:
    /// a socket it asked about and was told "not readable" / "not
    /// writable".  The inter-step wait watches exactly these, for exactly
    /// that.  Cleared when the condition is delivered (by a poll answer or
    /// by the wait itself); a socket nobody in the guest is waiting on is
    /// not watched, or unread data on it would make every wait return at
    /// once and spin the step loop.
    interests: PollFlags,
    /// Bumped by every poll probe; an interest update from an older probe
    /// would overwrite what a newer one armed, so it is dropped.
    poll_seq: u64,
    /// Orders this socket's calls that wait on a policy verdict.
    turn: sync_prim::Arc<Turn>,
    /// The table's generation, and the one this socket was made in.  Clearing
    /// the table advances it, which revokes calls authorized earlier even on
    /// a socket the guest has since closed.
    epoch: sync_prim::Arc<sync_prim::AtomicU64>,
    born: u64,
    /// The DNS questions sent on it (UDP), for deciding which policy, if
    /// any, an answer read from it may teach.
    questions: Questions,
}

/// Submission order of one socket's pending calls.  Tickets are taken
/// while the batch function's lock orders submissions; each call's I/O
/// then waits for the ones before it, however long its own verdict took.
struct Turn {
    state: sync_prim::Mutex<TurnState>,
}

impl Default for Turn {
    fn default() -> Self {
        Self {
            state: sync_prim::Mutex::new(TurnState::default()),
        }
    }
}

#[derive(Default)]
struct TurnState {
    next: u64,
    served: u64,
    finished: std::collections::BTreeSet<u64>,
    waiting: Vec<std::task::Waker>,
}

impl Turn {
    fn state(&self) -> sync_prim::MutexGuard<'_, TurnState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn idle(&self) -> bool {
        let s = self.state();
        s.next == s.served
    }
}

/// One in-flight socket or table operation; decremented on drop.
pub(crate) struct SocketOpGuard(sync_prim::Arc<sync_prim::AtomicUsize>);

impl SocketOpGuard {
    fn new(in_flight: &sync_prim::Arc<sync_prim::AtomicUsize>) -> Self {
        in_flight.fetch_add(1, Ordering::AcqRel);
        Self(in_flight.clone())
    }
}

impl Drop for SocketOpGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Counts one lingering closed/unbound ring socket against `MAX_SOCKETS`.
#[cfg(not(loom))]
struct LingerSlotGuard(sync_prim::Arc<sync_prim::AtomicUsize>);

#[cfg(not(loom))]
impl LingerSlotGuard {
    fn new(slots: &sync_prim::Arc<sync_prim::AtomicUsize>) -> Self {
        slots.fetch_add(1, Ordering::AcqRel);
        Self(slots.clone())
    }
}

#[cfg(not(loom))]
impl Drop for LingerSlotGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

#[cfg(not(loom))]
struct LingerItem {
    handle: Arc<OwnedFd>,
    #[cfg(test)]
    test_io: Option<std::sync::Arc<dyn TestStreamIo>>,
    pending: Vec<u8>,
    off: usize,
    shut_wr: bool,
    deadline: std::time::Instant,
    epoch: sync_prim::Arc<sync_prim::AtomicU64>,
    born: u64,
    _op: SocketOpGuard,
    _slot: LingerSlotGuard,
}

#[cfg(not(loom))]
struct LingerState {
    items: Vec<LingerItem>,
    shutdown: bool,
}

#[cfg(not(loom))]
struct LingerShared {
    state: std::sync::Mutex<LingerState>,
    cv: std::sync::Condvar,
}

/// Single lazy per-`Net` worker draining residual backpressured `tx_buf` bytes
/// after `unbind`/`close`, polling all lingering fds in one batched `poll(2)`.
#[cfg(not(loom))]
struct LingerWorker {
    shared: Arc<LingerShared>,
    thread: std::sync::Mutex<Option<std::thread::JoinHandle<()>>>,
}

#[cfg(not(loom))]
impl LingerWorker {
    fn new() -> Self {
        Self {
            shared: Arc::new(LingerShared {
                state: std::sync::Mutex::new(LingerState {
                    items: Vec::new(),
                    shutdown: false,
                }),
                cv: std::sync::Condvar::new(),
            }),
            thread: std::sync::Mutex::new(None),
        }
    }

    fn enqueue(&self, item: LingerItem) {
        {
            let mut guard = self.thread.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                let shared = Arc::clone(&self.shared);
                match std::thread::Builder::new()
                    .name("hl-ring-linger".into())
                    .spawn(move || linger_worker_main(shared))
                {
                    Ok(handle) => *guard = Some(handle),
                    Err(_) => return,
                }
            }
        }
        let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if !st.shutdown {
            st.items.push(item);
            self.shared.cv.notify_one();
        }
    }

    fn clear(&self) {
        let dropped = {
            let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut st.items)
        };
        drop(dropped);
    }

    fn shutdown(&self) {
        let dropped = {
            let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            st.shutdown = true;
            self.shared.cv.notify_all();
            std::mem::take(&mut st.items)
        };
        drop(dropped);
        if let Some(join) = self.thread.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = join.join();
        }
    }

    #[cfg(test)]
    fn is_thread_spawned(&self) -> bool {
        self.thread
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }
}

#[cfg(not(loom))]
fn linger_worker_main(shared: Arc<LingerShared>) {
    loop {
        let wait_handles: Vec<Arc<OwnedFd>> = {
            let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            while st.items.is_empty() && !st.shutdown {
                st = shared.cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            if st.shutdown {
                st.items.clear();
                return;
            }
            let now = std::time::Instant::now();
            let mut handles = Vec::with_capacity(st.items.len());
            let mut finished = Vec::new();
            let mut idx = 0usize;
            while idx < st.items.len() {
                let item = &mut st.items[idx];
                if now >= item.deadline || item.epoch.load(Ordering::Acquire) != item.born {
                    finished.push(st.items.swap_remove(idx));
                    continue;
                }
                let mut aborted = false;
                while item.off < item.pending.len() {
                    #[cfg(test)]
                    if let Some(io) = &item.test_io {
                        match io.try_write(&item.pending[item.off..]) {
                            Ok(0) => {
                                aborted = true;
                                break;
                            }
                            Ok(n) => item.off += n,
                            Err(e) if e == errno::EAGAIN => break,
                            Err(_) => {
                                aborted = true;
                                break;
                            }
                        }
                        continue;
                    }
                    match net::send(&item.handle, &item.pending[item.off..], send_flags()) {
                        Ok(0) => {
                            aborted = true;
                            break;
                        }
                        Ok(n) => item.off += n,
                        Err(Errno::AGAIN) => break,
                        Err(Errno::INTR) => continue,
                        Err(_) => {
                            aborted = true;
                            break;
                        }
                    }
                }
                if !aborted && item.off >= item.pending.len() {
                    if item.shut_wr && item.epoch.load(Ordering::Acquire) == item.born {
                        #[cfg(test)]
                        if let Some(io) = &item.test_io {
                            let _ = io.shutdown_write();
                        } else {
                            let _ = net::shutdown(&item.handle, Shutdown::Write);
                        }
                        #[cfg(not(test))]
                        {
                            let _ = net::shutdown(&item.handle, Shutdown::Write);
                        }
                    }
                    finished.push(st.items.swap_remove(idx));
                } else if aborted {
                    finished.push(st.items.swap_remove(idx));
                } else {
                    #[cfg(test)]
                    let skip_os_poll = item.test_io.is_some();
                    #[cfg(not(test))]
                    let skip_os_poll = false;
                    if !skip_os_poll {
                        handles.push(Arc::clone(&item.handle));
                    }
                    idx += 1;
                }
            }
            drop(st);
            drop(finished);
            handles
        };

        if wait_handles.is_empty() {
            let has_items = !shared
                .state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .items
                .is_empty();
            if has_items {
                std::thread::sleep(Duration::from_millis(2));
            }
            continue;
        }

        let mut fds: Vec<PollFd<'_>> = wait_handles
            .iter()
            .map(|h| PollFd::new(h.as_ref(), PollFlags::OUT))
            .collect();
        let _ = rustix::event::poll(
            &mut fds,
            Some(&Timespec {
                tv_sec: 0,
                tv_nsec: 20_000_000,
            }),
        );
    }
}

struct TurnTicket {
    turn: sync_prim::Arc<Turn>,
    n: u64,
    _op: SocketOpGuard,
}

impl TurnTicket {
    fn new(turn: sync_prim::Arc<Turn>, op: SocketOpGuard) -> Self {
        let n = {
            let mut s = turn.state();
            s.next += 1;
            s.next - 1
        };
        Self { turn, n, _op: op }
    }

    fn poll_ready(&self, waker: &std::task::Waker) -> Poll<()> {
        let mut s = self.turn.state();
        if s.served == self.n {
            return Poll::Ready(());
        }
        s.waiting.push(waker.clone());
        Poll::Pending
    }

    async fn wait(&self) {
        std::future::poll_fn(|cx| self.poll_ready(cx.waker())).await
    }
}

impl Drop for TurnTicket {
    fn drop(&mut self) {
        let waiting = {
            let mut guard = self.turn.state();
            let s = &mut *guard;
            s.finished.insert(self.n);
            while s.finished.remove(&s.served) {
                s.served += 1;
            }
            std::mem::take(&mut s.waiting)
        };
        for waker in waiting {
            waker.wake();
        }
    }
}

/// Apply a completed `net_poll` probe's readiness update only when no
/// newer probe has begun on this socket (`current_seq == probe_seq`).
fn apply_poll_interests(
    interests: &mut PollFlags,
    current_seq: u64,
    probe_seq: u64,
    events: i16,
    revents: i16,
) -> bool {
    if current_seq != probe_seq {
        return false;
    }
    let err = revents & (POLLERR | POLLHUP | POLLNVAL) != 0;
    if events & POLLIN != 0 {
        interests.set(PollFlags::IN, revents & POLLIN == 0 && !err);
    }
    if events & POLLOUT != 0 {
        interests.set(PollFlags::OUT, revents & POLLOUT == 0 && !err);
    }
    true
}

impl Socket {
    fn revoked(&self) -> bool {
        self.epoch.load(Ordering::Acquire) != self.born
    }

    fn register(&mut self, runtime: tokio::runtime::Id) -> std::io::Result<&mut AsyncSocket> {
        if self
            .registration
            .as_ref()
            .is_none_or(|s| s.runtime != runtime)
        {
            let mut registered = AsyncSocket::new(&self.handle, self.meta, runtime)?;
            if let AsyncSocketIo::Listener { accepted, .. } = &mut registered.io {
                *accepted = self
                    .registration
                    .as_mut()
                    .and_then(AsyncSocket::take_accepted);
            }
            self.registration = Some(registered);
        }
        Ok(self.registration.as_mut().unwrap())
    }

    fn has_accepted(&self) -> bool {
        self.registration
            .as_ref()
            .is_some_and(AsyncSocket::has_accepted)
    }
}

/// Guest fd → host socket.  The map lock is held only to find, add or
/// remove an entry; each socket has its own lock, so one vCPU's call on a
/// socket never waits for another's call on a different one.  An entry
/// dropped from the map lives on until the calls that already found it
/// return, and then its socket closes.
struct SocketTable {
    inner: sync_prim::RwLock<TableInner>,
    epoch: sync_prim::Arc<sync_prim::AtomicU64>,
    in_flight: sync_prim::Arc<sync_prim::AtomicUsize>,
    linger_slots: sync_prim::Arc<sync_prim::AtomicUsize>,
}

struct TableInner {
    sockets: BTreeMap<i32, sync_prim::Arc<sync_prim::Mutex<Socket>>>,
    next_fd: i32,
}

type SocketRef = sync_prim::Arc<sync_prim::Mutex<Socket>>;

/// A socket's state, locked.  A holder that panicked left nothing a
/// later call cannot read.
fn lock(socket: &sync_prim::Mutex<Socket>) -> sync_prim::MutexGuard<'_, Socket> {
    socket.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(not(loom))]
fn try_lock_socket(socket: &sync_prim::Mutex<Socket>) -> Option<sync_prim::MutexGuard<'_, Socket>> {
    match socket.try_lock() {
        Ok(guard) => Some(guard),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

impl SocketTable {
    fn new() -> Self {
        Self {
            epoch: sync_prim::Arc::new(sync_prim::AtomicU64::new(0)),
            in_flight: sync_prim::Arc::new(sync_prim::AtomicUsize::new(0)),
            linger_slots: sync_prim::Arc::new(sync_prim::AtomicUsize::new(0)),
            inner: sync_prim::RwLock::new(TableInner {
                sockets: BTreeMap::new(),
                next_fd: 3, // skip stdin/stdout/stderr
            }),
        }
    }

    fn op_guard(&self) -> SocketOpGuard {
        SocketOpGuard::new(&self.in_flight)
    }

    #[cfg(not(loom))]
    fn linger_slot_guard(&self) -> LingerSlotGuard {
        LingerSlotGuard::new(&self.linger_slots)
    }

    fn is_quiesced(&self) -> bool {
        self.in_flight.load(Ordering::Acquire) == 0
            && self.linger_slots.load(Ordering::Acquire) == 0
            && self.read().sockets.is_empty()
    }

    fn read(&self) -> sync_prim::RwLockReadGuard<'_, TableInner> {
        self.inner.read().unwrap_or_else(|e| e.into_inner())
    }

    fn write(&self) -> sync_prim::RwLockWriteGuard<'_, TableInner> {
        self.inner.write().unwrap_or_else(|e| e.into_inner())
    }

    fn insert(
        &self,
        sock: OwnedFd,
        udp: bool,
        origin: Option<(AddressFamily, Option<Protocol>)>,
    ) -> Res<i32> {
        let mut inner = self.write();
        if inner
            .sockets
            .len()
            .saturating_add(self.linger_slots.load(Ordering::Acquire))
            >= MAX_SOCKETS
        {
            return Err(errno::EMFILE);
        }
        // A number a live socket holds is never handed out again.
        let mut fd = inner.next_fd;
        while inner.sockets.contains_key(&fd) {
            fd = fd.wrapping_add(1);
        }
        inner.next_fd = fd.wrapping_add(1);
        inner.sockets.insert(
            fd,
            sync_prim::Arc::new(sync_prim::Mutex::new(Socket {
                handle: Arc::new(sock),
                meta: SockMeta {
                    udp,
                    peer: None,
                    connecting: false,
                    listening: false,
                    origin,
                    bound: None,
                    guest: None,
                },
                registration: None,
                stream_ring: None,
                linger_shut_wr: false,
                abandoned_ring_stream: false,
                interests: PollFlags::empty(),
                poll_seq: 0,
                turn: sync_prim::Arc::new(Turn::default()),
                epoch: self.epoch.clone(),
                born: self.epoch.load(Ordering::Acquire),
                questions: Questions::default(),
            })),
        );
        Ok(fd)
    }

    /// The socket `fd` names, to be locked by the caller.
    fn get(&self, fd: i32) -> Res<SocketRef> {
        self.read().sockets.get(&fd).cloned().ok_or(errno::EBADF)
    }

    fn meta(&self, fd: i32) -> Res<SockMeta> {
        let sock = self.get(fd)?;
        let meta = lock(&sock).meta;
        Ok(meta)
    }

    fn remove(&self, fd: i32) -> Res<SocketRef> {
        self.write().sockets.remove(&fd).ok_or(errno::EBADF)
    }

    /// Every socket, as of now.
    fn all(&self) -> Vec<(i32, SocketRef)> {
        self.read()
            .sockets
            .iter()
            .map(|(&fd, s)| (fd, s.clone()))
            .collect()
    }

    #[cfg(all(test, not(loom)))]
    fn len(&self) -> usize {
        self.read().sockets.len()
    }

    #[cfg(all(test, not(loom)))]
    fn contains_key(&self, fd: &i32) -> bool {
        self.read().sockets.contains_key(fd)
    }

    fn take_all(&self) -> BTreeMap<i32, SocketRef> {
        let mut inner = self.write();
        self.epoch.fetch_add(1, Ordering::AcqRel);
        std::mem::take(&mut inner.sockets)
    }

    #[cfg(all(test, not(loom)))]
    fn clear(&self) {
        // Dropped outside the map lock.
        let dropped = self.take_all();
        drop(dropped);
    }

    /// Whether a socket of the guest's other than `fd` is bound, under a
    /// listen redirect, to guest port `port`: two would leave
    /// [`Net::listen_addr`] unable to tell which one the port names.
    /// Accepted connections share their listener's port and do not count.
    /// The caller holds `Net::redirect_binds` and no per-socket lock.
    fn guest_port_taken(&self, fd: i32, port: u16) -> bool {
        self.all().into_iter().any(|(other, socket)| {
            other != fd && {
                let m = lock(&socket).meta;
                m.origin.is_some() && m.guest.is_some_and(|g| g.addr.port() == port)
            }
        })
    }

    /// The guest port of stream socket `fd`, which the host bound at the
    /// redirect address on `port`, a port it picked: `port`, unless another
    /// of the guest's sockets goes by it already (one bound to a port of
    /// the guest's choosing, which the host binds elsewhere, and so leaves
    /// free for the host to pick); then the next port up, wrapping around,
    /// that none goes by.  The host socket stays where it is: binding it
    /// again would take a new socket, without the options the guest set.
    /// The caller holds `Net::redirect_binds` and no per-socket lock.
    fn guest_port_for(&self, fd: i32, port: u16) -> u16 {
        (port..=u16::MAX)
            .chain(1..port)
            .find(|&p| !self.guest_port_taken(fd, p))
            .unwrap_or(port)
    }
}

impl Socket {
    /// Record the outcome of a send for the inter-step wait.
    fn note_send(&mut self, result: &Res<usize>) {
        match result {
            Err(e) if *e == errno::EAGAIN => {
                self.interests.insert(PollFlags::OUT);
            }
            Ok(_) => {
                self.interests.remove(PollFlags::OUT);
            }
            Err(_) => {}
        }
    }

    /// Bind the host socket of stream socket (of family `af`) at the
    /// redirect address, on a port the host picks, and return that port.
    fn bind_at_redirect(&self, af: AddressFamily, redirect: IpAddr) -> Res<u16> {
        let at = SocketAddr::new(redirect_ip(redirect, af)?, 0);
        net::bind(&self.handle, &at).map_err(from_rustix)?;
        Ok(local_port(&self.handle))
    }

    /// A fresh datagram socket like this one, with the options the guest can
    /// set: what [`renew`](Self::renew) and [`reconnect`](Self::reconnect)
    /// put in its place.
    #[cfg(target_vendor = "apple")]
    fn fresh_dgram(&self) -> Res<(OwnedFd, AddressFamily)> {
        let Some((af, proto)) = self.meta.origin else {
            return Err(errno::EOPNOTSUPP);
        };
        let sock =
            net::socket_with(af, SocketType::DGRAM, socket_flags(), proto).map_err(from_rustix)?;
        apple_socket_setup(&sock)?;
        rustix::io::ioctl_fionbio(&sock, true).map_err(from_rustix)?;
        copy_dgram_options(&self.handle, &sock, af);
        Ok((sock, af))
    }

    /// Dissolve a datagram socket's association on macOS, which refuses
    /// `connect(AF_UNSPEC)`: a fresh socket takes its place, bound where the
    /// guest bound the old one (as on Linux, a port the kernel picked is
    /// dropped).  Datagrams still queued are lost.
    #[cfg(target_vendor = "apple")]
    fn renew(&mut self) -> Res<()> {
        let bound = self.meta.bound;
        let (sock, _) = self.fresh_dgram()?;
        // Replacing the old socket closes it, which frees the port for the
        // new one: binding first would fail with EADDRINUSE.
        self.registration = None;
        self.handle = Arc::new(sock);
        self.meta.peer = None;
        if let Some(addr) = bound {
            net::bind(&self.handle, &addr).map_err(from_rustix)?;
        }
        Ok(())
    }

    /// Connect a connected datagram socket to a new peer on macOS, which
    /// answers a second `connect` with `EISCONN`.  A fresh socket on the
    /// same local address is connected while the old one still holds it
    /// (both share it through SO_REUSEPORT meanwhile), and replaces it only
    /// if that worked.  As on Linux, the source address and port stay, and
    /// a connect that fails leaves the old association.  Datagrams still
    /// queued on the old socket are lost.
    #[cfg(target_vendor = "apple")]
    fn reconnect(&mut self, addr: SocketAddr) -> Res<()> {
        // Already this peer: nothing to do (and a second socket with the
        // same four-tuple would be refused).
        if self.meta.peer == Some(addr) {
            return Ok(());
        }
        let local = net::getsockname(&self.handle).map_err(from_rustix)?;
        let local = SocketAddr::try_from(local).map_err(|_| errno::EAFNOSUPPORT)?;
        let (sock, _) = self.fresh_dgram()?;
        let old = &self.handle;
        let reuse = sockopt::socket_reuseport(old).unwrap_or(false);
        sockopt::set_socket_reuseport(old, true).map_err(from_rustix)?;
        let r = sockopt::set_socket_reuseport(&sock, true)
            .and_then(|()| net::bind(&sock, &local))
            .and_then(|()| net::connect(&sock, &addr))
            .map_err(from_rustix);
        if let Err(e) = r {
            let _ = sockopt::set_socket_reuseport(old, reuse);
            return Err(e);
        }
        let _ = sockopt::set_socket_reuseport(&sock, reuse);
        // Replacing the old socket closes it.
        self.registration = None;
        self.handle = Arc::new(sock);
        self.meta.peer = Some(addr);
        Ok(())
    }
}

/// Give `new` the options of `old` that the guest can set on a datagram
/// socket (see [`Net::setsockopt`]), before [`Socket::renew`] or
/// [`Socket::reconnect`] binds it: SO_REUSEADDR/SO_REUSEPORT decide
/// whether that bind succeeds.  An option the socket's family lacks fails
/// to read and is skipped.
#[cfg(target_vendor = "apple")]
fn copy_dgram_options(old: &OwnedFd, new: &OwnedFd, af: AddressFamily) {
    if let Ok(v) = sockopt::socket_reuseaddr(old) {
        let _ = sockopt::set_socket_reuseaddr(new, v);
    }
    if let Ok(v) = sockopt::socket_reuseport(old) {
        let _ = sockopt::set_socket_reuseport(new, v);
    }
    if let Ok(v) = sockopt::socket_broadcast(old) {
        let _ = sockopt::set_socket_broadcast(new, v);
    }
    if let Ok(v) = sockopt::socket_send_buffer_size(old) {
        let _ = sockopt::set_socket_send_buffer_size(new, v);
    }
    if let Ok(v) = sockopt::socket_recv_buffer_size(old) {
        let _ = sockopt::set_socket_recv_buffer_size(new, v);
    }
    if af == AddressFamily::INET6 {
        if let Ok(v) = sockopt::ipv6_v6only(old) {
            let _ = sockopt::set_ipv6_v6only(new, v);
        }
        if let Ok(v) = sockopt::ipv6_unicast_hops(old) {
            let _ = sockopt::set_ipv6_unicast_hops(new, Some(v));
        }
        if let Ok(v) = sockopt::ipv6_multicast_loop(old) {
            let _ = sockopt::set_ipv6_multicast_loop(new, v);
        }
    } else {
        if let Ok(v) = sockopt::ip_ttl(old) {
            let _ = sockopt::set_ip_ttl(new, v);
        }
        if let Ok(v) = sockopt::ip_tos(old) {
            let _ = sockopt::set_ip_tos(new, v);
        }
        if let Ok(v) = sockopt::ip_multicast_ttl(old) {
            let _ = sockopt::set_ip_multicast_ttl(new, v);
        }
        if let Ok(v) = sockopt::ip_multicast_loop(old) {
            let _ = sockopt::set_ip_multicast_loop(new, v);
        }
    }
}

/// The port the host socket `sock` is bound to: 0 while it is unbound,
/// where Linux and macOS give port 0 and Windows fails (`WSAEINVAL`).
fn local_port(sock: &OwnedFd) -> u16 {
    net::getsockname(sock)
        .ok()
        .and_then(|a| SocketAddr::try_from(a).ok())
        .map_or(0, |a| a.port())
}

/// The redirect address for a socket of family `af`: an IPv4 address
/// serves an IPv6 socket as its IPv4-mapped form, and an IPv6 one serves
/// an IPv4 socket only if it has an IPv4 counterpart (IPv4-mapped,
/// loopback or unspecified).
fn redirect_ip(redirect: IpAddr, af: AddressFamily) -> Res<IpAddr> {
    let v6 = af == AddressFamily::INET6;
    match redirect {
        IpAddr::V4(v4) if v6 => Ok(v4.to_ipv6_mapped().into()),
        IpAddr::V4(v4) => Ok(v4.into()),
        IpAddr::V6(v6addr) if v6 => Ok(v6addr.into()),
        IpAddr::V6(v6addr) => match v6addr.to_ipv4_mapped() {
            Some(v4) => Ok(v4.into()),
            None if v6addr.is_loopback() => Ok(Ipv4Addr::LOCALHOST.into()),
            None if v6addr.is_unspecified() => Ok(Ipv4Addr::UNSPECIFIED.into()),
            None => Err(errno::EAFNOSUPPORT),
        },
    }
}

// ── HostSockRing (per-socket 68 KiB shared TCP stream ring) ─────────

/// Total byte size of one per-socket shared TCP stream ring (`17 * 4 KiB`).
pub(crate) const HOSTSOCK_RING_BYTES: usize = 17 * 4096;
const RING_PAGE_ALIGN_MASK: u64 = 0xfff;
const RING_MAGIC: u32 = 0x4853_5247; // "HSRG"
const RING_VERSION: u32 = 1;
const RING_RX_CAP: u32 = 32_768;
const RING_RX_LOW_WATER: usize = (RING_RX_CAP as usize) / 2;
const RING_TX_CAP: u32 = 32_768;
const RING_BUF_MASK: usize = 0x7fff;
const RING_PUMP_BUDGET: usize = 64 * 1024;
const RING_STAGE_BYTES: usize = 8 * 1024;
const HOT_RING_WINDOW: Duration = Duration::from_micros(100);
#[cfg(not(loom))]
const HOT_RING_SPIN_BATCH: usize = 16;

// Canonical Page 0 (`0x0000..0x1000`) `struct hostsock_ring_hdr` offsets:
const OFF_MAGIC: usize = 0x000;
const OFF_VERSION: usize = 0x004;
const OFF_RX_CAP: usize = 0x008;
const OFF_TX_CAP: usize = 0x00c;

const OFF_RX_HEAD: usize = 0x040;
const OFF_GUEST_RX_NEED_WAKE: usize = 0x044;
const OFF_GUEST_TX_NEED_WAKE: usize = 0x048;

const OFF_RX_TAIL: usize = 0x080;
const OFF_RX_EOF: usize = 0x084;
const OFF_RX_ERR: usize = 0x088;
const OFF_RX_NOTIFY_SEQ: usize = 0x08c;
const OFF_HOST_RX_PARKED: usize = 0x090;

const OFF_TX_TAIL: usize = 0x0c0;
const OFF_TX_SHUTDOWN: usize = 0x0c4;

const OFF_TX_HEAD: usize = 0x100;
const OFF_HOST_TX_ACTIVE: usize = 0x104;
const OFF_TX_ERR: usize = 0x108;

// Data ring byte offsets (`32 KiB` each):
const OFF_RX_BUF: usize = 0x1000;
const OFF_TX_BUF: usize = 0x9000;

// Cached host-side ring status flags maintained under `Mutex<Socket>`:
const CACHED_RX_READY: u16 = 1 << 0;
const CACHED_RX_EOF: u16 = 1 << 1;
const CACHED_TX_SPACE: u16 = 1 << 2;
const CACHED_ERR: u16 = 1 << 3;
const CACHED_GUEST_RX_WAKE: u16 = 1 << 4;
const CACHED_GUEST_TX_WAKE: u16 = 1 << 5;
const CACHED_TX_PENDING: u16 = 1 << 6;
const CACHED_OS_IN: u16 = 1 << 7;
const CACHED_OS_OUT: u16 = 1 << 8;

/// Bounded view over a single `[0, HOSTSOCK_RING_BYTES)` ring slice in guest
/// user scratch memory.  All offsets are relative to the ring base.
pub(crate) trait RingScratchView {
    fn load_u32(&self, rel_off: usize, ordering: Ordering) -> Res<u32>;
    fn store_u32(&self, rel_off: usize, val: u32, ordering: Ordering) -> Res<()>;
    fn swap_zero_u32(&self, rel_off: usize, ordering: Ordering) -> Res<u32>;
    fn load_i32(&self, rel_off: usize, ordering: Ordering) -> Res<i32>;
    fn store_i32(&self, rel_off: usize, val: i32, ordering: Ordering) -> Res<()>;
    fn read_bytes(&self, rel_off: usize, dst: &mut [u8]) -> Res<()>;
    fn write_bytes(&self, rel_off: usize, src: &[u8]) -> Res<()>;
}

/// Thread-safe handle to the guest's user scratch region (`[0, arena_scratch_offset)`).
pub(crate) type RingScratchCallback<'a> = dyn FnMut(&dyn RingScratchView) -> Res<()> + 'a;

pub(crate) trait UserScratchAccess: Send + Sync {
    /// Returns `(scratch_base_gpa, arena_scratch_offset)` while the owning
    /// sandbox is live and ready, or `None` when revoked, paused, or dropped.
    fn user_scratch_gpa_bounds(&self) -> Option<(u64, usize)>;

    /// Run `f` against `[offset, offset + len)` if guest user scratch is
    /// currently accessible (`Ok(false)` when unavailable).
    fn with_user_scratch(
        &self,
        offset: usize,
        len: usize,
        f: &mut RingScratchCallback<'_>,
    ) -> Res<bool>;
}

#[cfg(not(loom))]
pub(crate) struct HostSharedMemoryView<'a> {
    mem: &'a hyperlight_host::mem::shared_mem::HostSharedMemory,
    base: usize,
    len: usize,
}

#[cfg(not(loom))]
impl<'a> HostSharedMemoryView<'a> {
    pub(crate) fn new(
        mem: &'a hyperlight_host::mem::shared_mem::HostSharedMemory,
        base: usize,
        len: usize,
    ) -> Self {
        Self { mem, base, len }
    }

    fn abs_offset(&self, rel_off: usize, size: usize) -> Res<usize> {
        let end = rel_off.checked_add(size).ok_or(errno::EFAULT)?;
        if end > self.len {
            return Err(errno::EFAULT);
        }
        self.base.checked_add(rel_off).ok_or(errno::EFAULT)
    }
}

#[cfg(not(loom))]
impl RingScratchView for HostSharedMemoryView<'_> {
    fn load_u32(&self, rel_off: usize, ordering: Ordering) -> Res<u32> {
        let off = self.abs_offset(rel_off, 4)?;
        self.mem
            .load_atomic::<std::sync::atomic::AtomicU32>(off, ordering)
            .map_err(|_| errno::EFAULT)
    }

    fn store_u32(&self, rel_off: usize, val: u32, ordering: Ordering) -> Res<()> {
        let off = self.abs_offset(rel_off, 4)?;
        self.mem
            .store_atomic::<std::sync::atomic::AtomicU32>(off, val, ordering)
            .map_err(|_| errno::EFAULT)
    }

    fn swap_zero_u32(&self, rel_off: usize, ordering: Ordering) -> Res<u32> {
        let off = self.abs_offset(rel_off, 4)?;
        self.mem
            .swap_atomic::<std::sync::atomic::AtomicU32>(off, 0, ordering)
            .map_err(|_| errno::EFAULT)
    }

    fn load_i32(&self, rel_off: usize, ordering: Ordering) -> Res<i32> {
        let off = self.abs_offset(rel_off, 4)?;
        self.mem
            .load_atomic::<std::sync::atomic::AtomicI32>(off, ordering)
            .map_err(|_| errno::EFAULT)
    }

    fn store_i32(&self, rel_off: usize, val: i32, ordering: Ordering) -> Res<()> {
        let off = self.abs_offset(rel_off, 4)?;
        self.mem
            .store_atomic::<std::sync::atomic::AtomicI32>(off, val, ordering)
            .map_err(|_| errno::EFAULT)
    }

    fn read_bytes(&self, rel_off: usize, dst: &mut [u8]) -> Res<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let off = self.abs_offset(rel_off, dst.len())?;
        self.mem.copy_to_slice(dst, off).map_err(|_| errno::EFAULT)
    }

    fn write_bytes(&self, rel_off: usize, src: &[u8]) -> Res<()> {
        if src.is_empty() {
            return Ok(());
        }
        let off = self.abs_offset(rel_off, src.len())?;
        self.mem
            .copy_from_slice(src, off)
            .map_err(|_| errno::EFAULT)
    }
}

#[cfg(test)]
pub(crate) trait TestStreamIo: Send + Sync {
    fn try_write(&self, buf: &[u8]) -> Res<usize>;
    fn try_read(&self, buf: &mut [u8]) -> Res<usize>;
    fn shutdown_write(&self) -> Res<()> {
        Ok(())
    }
}

#[derive(Clone, Copy, Default)]
struct RingPumpOutcome {
    signal_guest: bool,
    progressed: bool,
    more_work: bool,
}

enum TxFetchStep {
    Idle,
    Parked,
    NeedShutdown,
    YieldBudget,
    Chunk(usize),
    Poisoned(RingPumpOutcome),
}

enum RxPrepStep {
    DrainedStashed,
    ParkedFull,
    YieldBudget,
    CanRead(usize, bool),
    Poisoned(RingPumpOutcome),
}

/// Host-private per-socket stream ring state owned exclusively inside
/// `Mutex<Socket>`.
struct StreamRing {
    offset: usize,
    len: usize,
    #[cfg(test)]
    test_io: Option<std::sync::Arc<dyn TestStreamIo>>,
    poisoned: bool,
    rx_eof_sent: bool,
    rx_err_sent: bool,
    tx_err_sent: bool,
    tx_shutdown_done: bool,
    pending_tx_shutdown: bool,
    tx_active_flag: bool,
    rx_parked_flag: bool,
    rx_low_water_pending: bool,
    /// Monotonic deadline until which `hl-smp-reactor` keeps `OFF_HOST_TX_ACTIVE = 1`
    /// across empty `tx_buf` intervals during an active SMP step (`100 µs` after
    /// `stream_kick` or RX/TX byte progress).  Always `None` outside `ActiveStep`.
    hot_until: Option<std::time::Instant>,
    tx_head_unsynced: bool,
    pending_tx_err: Option<i32>,
    pending_rx: Vec<u8>,
    pending_rx_eof: bool,
    pending_rx_err: Option<i32>,
    rx_wake_unsynced: bool,
    notify_seq_unsynced: bool,
    clear_hdr_err_on_sync: bool,
    latched_so_error: i32,
    /// Authoritative host RX producer cursor (never read back from guest RAM).
    host_rx_tail: u32,
    /// Authoritative host TX consumer cursor (never read back from guest RAM).
    host_tx_head: u32,
    /// Last validated guest `rx_head` observed by the host.
    last_guest_rx_head: u32,
    /// Guest `rx_head` at which an `ActiveStep` pump consumed `OFF_GUEST_RX_NEED_WAKE`,
    /// cleared once the guest advances `rx_head` or re-arms `OFF_GUEST_RX_NEED_WAKE`.
    unconsumed_rx_wake_head: Option<u32>,
    /// Guest `tx_tail` at which an `ActiveStep` pump consumed `OFF_GUEST_TX_NEED_WAKE`,
    /// cleared once the guest advances `tx_tail` or re-arms `OFF_GUEST_TX_NEED_WAKE`.
    unconsumed_tx_wake_tail: Option<u32>,
    /// Host-authoritative notification sequence counter.
    host_notify_seq: u32,
    cached_flags: u16,
}

impl StreamRing {
    #[allow(clippy::too_many_arguments)]
    fn compute_cached_flags(
        rx_head: u32,
        rx_tail: u32,
        rx_eof: bool,
        has_err: bool,
        tx_head: u32,
        tx_tail: u32,
        tx_pending_extra: bool,
        tx_err: bool,
        guest_rx_wake: u32,
        guest_tx_wake: u32,
    ) -> u16 {
        let mut flags = 0u16;
        if rx_tail != rx_head || rx_eof {
            flags |= CACHED_RX_READY;
        }
        if rx_eof {
            flags |= CACHED_RX_EOF;
        }
        if tx_tail.wrapping_sub(tx_head) < RING_TX_CAP {
            flags |= CACHED_TX_SPACE;
        }
        if has_err {
            flags |= CACHED_ERR;
        }
        if guest_rx_wake != 0 {
            flags |= CACHED_GUEST_RX_WAKE;
        }
        if guest_tx_wake != 0 {
            flags |= CACHED_GUEST_TX_WAKE;
        }
        if (tx_tail != tx_head || tx_pending_extra) && !tx_err {
            flags |= CACHED_TX_PENDING;
        }
        flags
    }

    fn can_be_hot(&self) -> bool {
        !self.poisoned
            && !self.rx_eof_sent
            && !self.pending_rx_eof
            && !self.tx_shutdown_done
            && !self.pending_tx_shutdown
            && !self.tx_err_sent
            && !self.rx_err_sent
            && self.pending_tx_err.is_none()
            && self.pending_rx_err.is_none()
    }

    fn is_hot_at(&self, now: std::time::Instant) -> bool {
        self.can_be_hot() && self.hot_until.is_some_and(|dl| now < dl)
    }

    fn arm_hot(&mut self, now: std::time::Instant) {
        if self.can_be_hot() {
            self.hot_until = Some(now + HOT_RING_WINDOW);
        } else {
            self.hot_until = None;
        }
    }

    fn validate_and_create(
        offset: usize,
        #[cfg(test)] test_io: Option<std::sync::Arc<dyn TestStreamIo>>,
        mem: &dyn RingScratchView,
    ) -> Res<Self> {
        let magic = mem.load_u32(OFF_MAGIC, Ordering::Acquire)?;
        let version = mem.load_u32(OFF_VERSION, Ordering::Acquire)?;
        let rx_cap = mem.load_u32(OFF_RX_CAP, Ordering::Acquire)?;
        let tx_cap = mem.load_u32(OFF_TX_CAP, Ordering::Acquire)?;
        if magic != RING_MAGIC
            || version != RING_VERSION
            || rx_cap != RING_RX_CAP
            || tx_cap != RING_TX_CAP
        {
            return Err(errno::EINVAL);
        }
        let rx_head = mem.load_u32(OFF_RX_HEAD, Ordering::Acquire)?;
        let rx_tail = mem.load_u32(OFF_RX_TAIL, Ordering::Acquire)?;
        let tx_head = mem.load_u32(OFF_TX_HEAD, Ordering::Acquire)?;
        let tx_tail = mem.load_u32(OFF_TX_TAIL, Ordering::Acquire)?;
        if rx_tail.wrapping_sub(rx_head) > RING_RX_CAP
            || tx_tail.wrapping_sub(tx_head) > RING_TX_CAP
        {
            return Err(errno::EINVAL);
        }
        let rx_eof = mem.load_u32(OFF_RX_EOF, Ordering::Acquire)? != 0;
        let rx_err_val = mem.load_i32(OFF_RX_ERR, Ordering::Acquire)?;
        let tx_err_val = mem.load_i32(OFF_TX_ERR, Ordering::Acquire)?;
        let rx_err = rx_err_val != 0;
        let tx_err = tx_err_val != 0;
        let tx_shut = mem.load_u32(OFF_TX_SHUTDOWN, Ordering::Acquire)? != 0;
        let notify_seq = mem.load_u32(OFF_RX_NOTIFY_SEQ, Ordering::Acquire)?;
        let guest_rx_wake = mem.load_u32(OFF_GUEST_RX_NEED_WAKE, Ordering::Acquire)?;
        let guest_tx_wake = mem.load_u32(OFF_GUEST_TX_NEED_WAKE, Ordering::Acquire)?;
        mem.store_u32(OFF_HOST_TX_ACTIVE, 0, Ordering::Release)?;
        mem.store_u32(OFF_HOST_RX_PARKED, 0, Ordering::Release)?;
        let cached_flags = Self::compute_cached_flags(
            rx_head,
            rx_tail,
            rx_eof,
            rx_err || tx_err,
            tx_head,
            tx_tail,
            tx_shut,
            tx_err,
            guest_rx_wake,
            guest_tx_wake,
        );
        Ok(Self {
            offset,
            len: HOSTSOCK_RING_BYTES,
            #[cfg(test)]
            test_io,
            poisoned: false,
            rx_eof_sent: rx_eof,
            rx_err_sent: rx_err,
            tx_err_sent: tx_err,
            tx_shutdown_done: false,
            pending_tx_shutdown: false,
            tx_active_flag: false,
            rx_parked_flag: false,
            rx_low_water_pending: false,
            hot_until: None,
            tx_head_unsynced: false,
            pending_tx_err: None,
            pending_rx: Vec::new(),
            pending_rx_eof: false,
            pending_rx_err: None,
            rx_wake_unsynced: false,
            notify_seq_unsynced: false,
            clear_hdr_err_on_sync: false,
            latched_so_error: if tx_err_val > 0 {
                tx_err_val
            } else {
                rx_err_val.max(0)
            },
            host_rx_tail: rx_tail,
            host_tx_head: tx_head,
            last_guest_rx_head: rx_head,
            unconsumed_rx_wake_head: None,
            unconsumed_tx_wake_tail: None,
            host_notify_seq: notify_seq,
            cached_flags,
        })
    }

    fn poll_in_ready(&self) -> bool {
        self.cached_flags & (CACHED_RX_READY | CACHED_ERR | CACHED_OS_IN) != 0
            || !self.pending_rx.is_empty()
            || self.pending_rx_eof
            || self.pending_rx_err.is_some()
    }

    fn poll_out_ready(&self) -> bool {
        self.cached_flags & (CACHED_TX_SPACE | CACHED_ERR | CACHED_OS_OUT) != 0
            || self.pending_tx_err.is_some()
    }

    fn has_unconsumed_data(&self) -> bool {
        !self.poisoned
            && (self.host_rx_tail != self.last_guest_rx_head
                || !self.pending_rx.is_empty()
                || self.cached_flags & CACHED_TX_PENDING != 0
                || self.pending_tx_shutdown
                || self.tx_head_unsynced)
    }

    fn has_unsynced_state(&self) -> bool {
        self.tx_head_unsynced
            || self.pending_tx_err.is_some()
            || self.pending_tx_shutdown
            || !self.pending_rx.is_empty()
            || self.pending_rx_eof
            || self.pending_rx_err.is_some()
            || self.rx_wake_unsynced
            || self.notify_seq_unsynced
            || self.clear_hdr_err_on_sync
    }

    fn has_reactor_work(&self) -> bool {
        !self.poisoned
            && (self.has_unsynced_state()
                || self.cached_flags
                    & (CACHED_GUEST_RX_WAKE | CACHED_GUEST_TX_WAKE | CACHED_TX_PENDING)
                    != 0)
    }

    fn poll_revents(&self, events: i16) -> i16 {
        let f = self.cached_flags;
        let has_err =
            f & CACHED_ERR != 0 || self.pending_tx_err.is_some() || self.pending_rx_err.is_some();
        let rx_ready = f & CACHED_RX_READY != 0
            || !self.pending_rx.is_empty()
            || self.pending_rx_eof
            || has_err;
        let tx_ready = f & CACHED_TX_SPACE != 0 || has_err;
        let rx_eof = f & CACHED_RX_EOF != 0 || self.pending_rx_eof;
        let mut r = 0i16;
        if events & POLLIN != 0 && rx_ready {
            r |= POLLIN;
        }
        if events & POLLOUT != 0 && tx_ready {
            r |= POLLOUT;
        }
        if has_err {
            r |= POLLERR;
        }
        if rx_eof && self.tx_shutdown_done {
            r |= POLLHUP;
        }
        r
    }

    fn bump_notify_seq(&mut self, mem: &dyn RingScratchView) -> Res<()> {
        self.host_notify_seq = self.host_notify_seq.wrapping_add(1);
        mem.store_u32(OFF_RX_NOTIFY_SEQ, self.host_notify_seq, Ordering::SeqCst)?;
        self.notify_seq_unsynced = false;
        Ok(())
    }

    fn poison_in_mem(&mut self, mem: &dyn RingScratchView) -> RingPumpOutcome {
        self.poisoned = true;
        self.rx_err_sent = true;
        self.tx_err_sent = true;
        self.tx_active_flag = false;
        self.rx_parked_flag = false;
        self.rx_low_water_pending = false;
        self.hot_until = None;
        self.pending_tx_shutdown = false;
        self.tx_head_unsynced = false;
        self.pending_tx_err = None;
        self.pending_rx.clear();
        self.pending_rx_eof = false;
        self.pending_rx_err = None;
        self.rx_wake_unsynced = false;
        self.unconsumed_rx_wake_head = None;
        self.unconsumed_tx_wake_tail = None;
        self.clear_hdr_err_on_sync = false;
        self.latched_so_error = errno::EPROTO;
        let _ = mem.store_i32(OFF_RX_ERR, errno::EPROTO, Ordering::SeqCst);
        let _ = mem.store_i32(OFF_TX_ERR, errno::EPROTO, Ordering::SeqCst);
        let _ = mem.store_u32(OFF_HOST_TX_ACTIVE, 0, Ordering::SeqCst);
        let _ = mem.store_u32(OFF_HOST_RX_PARKED, 0, Ordering::SeqCst);
        sync_prim::fence(Ordering::SeqCst);
        let rx_w = mem
            .swap_zero_u32(OFF_GUEST_RX_NEED_WAKE, Ordering::SeqCst)
            .unwrap_or(0);
        let tx_w = mem
            .swap_zero_u32(OFF_GUEST_TX_NEED_WAKE, Ordering::SeqCst)
            .unwrap_or(0);
        let signal_guest = rx_w != 0 || tx_w != 0 || self.notify_seq_unsynced;
        if signal_guest {
            let _ = self.bump_notify_seq(mem);
        }
        self.cached_flags = CACHED_RX_READY | CACHED_TX_SPACE | CACHED_ERR;
        RingPumpOutcome {
            signal_guest,
            progressed: true,
            more_work: false,
        }
    }

    /// Flush any TX head / error updates committed to `StreamRing` before an
    /// earlier epoch boundary interrupted scratch writeback.
    fn sync_pending_tx_in_mem(
        &mut self,
        mem: &dyn RingScratchView,
        active_step: bool,
        outcome: &mut RingPumpOutcome,
    ) -> Res<()> {
        if self.clear_hdr_err_on_sync {
            mem.store_i32(OFF_TX_ERR, 0, Ordering::SeqCst)?;
            mem.store_i32(OFF_RX_ERR, 0, Ordering::SeqCst)?;
            self.clear_hdr_err_on_sync = false;
        }
        if self.pending_tx_shutdown {
            mem.store_u32(OFF_TX_SHUTDOWN, 1, Ordering::SeqCst)?;
            self.pending_tx_shutdown = false;
        }
        if self.tx_head_unsynced {
            mem.store_u32(OFF_TX_HEAD, self.host_tx_head, Ordering::SeqCst)?;
            self.tx_head_unsynced = false;
            outcome.progressed = true;
            sync_prim::fence(Ordering::SeqCst);
            if mem.swap_zero_u32(OFF_GUEST_TX_NEED_WAKE, Ordering::SeqCst)? != 0 {
                if active_step {
                    self.unconsumed_tx_wake_tail =
                        Some(mem.load_u32(OFF_TX_TAIL, Ordering::Acquire)?);
                }
                outcome.signal_guest = true;
                self.notify_seq_unsynced = true;
            }
        }
        if let Some(err) = self.pending_tx_err.take() {
            mem.store_i32(OFF_TX_ERR, err, Ordering::SeqCst)?;
            mem.store_u32(OFF_HOST_TX_ACTIVE, 0, Ordering::SeqCst)?;
            outcome.progressed = true;
            sync_prim::fence(Ordering::SeqCst);
            if mem.swap_zero_u32(OFF_GUEST_TX_NEED_WAKE, Ordering::SeqCst)? != 0 {
                if active_step {
                    self.unconsumed_tx_wake_tail =
                        Some(mem.load_u32(OFF_TX_TAIL, Ordering::Acquire)?);
                }
                outcome.signal_guest = true;
                self.notify_seq_unsynced = true;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn fetch_tx_step(
        &mut self,
        mem: &dyn RingScratchView,
        stage: &mut [u8],
        tx_budget: usize,
        flush_wait_ms: u64,
        keep_tx_active: bool,
        arm_hot_on_finish: bool,
        active_step: bool,
        now: std::time::Instant,
        outcome: &mut RingPumpOutcome,
    ) -> Res<TxFetchStep> {
        self.sync_pending_tx_in_mem(mem, active_step, outcome)?;
        if !keep_tx_active
            || !self.can_be_hot()
            || (!arm_hot_on_finish && self.hot_until.is_some_and(|dl| now >= dl))
        {
            self.hot_until = None;
        }
        let head = self.host_tx_head;
        let tail = mem.load_u32(OFF_TX_TAIL, Ordering::Acquire)?;
        let queued = tail.wrapping_sub(head);
        if queued > RING_TX_CAP {
            return Ok(TxFetchStep::Poisoned(self.poison_in_mem(mem)));
        }
        if self.tx_err_sent {
            self.hot_until = None;
            if !self.poisoned && queued > 0 && mem.load_i32(OFF_TX_ERR, Ordering::Acquire)? == 0 {
                // Guest consumed the previous `OFF_TX_ERR` (`MSG_NOSIGNAL` /
                // `SO_ERROR`) and queued a follow-up write: re-attempt OS send
                // so it observes a fresh `EPIPE`/`ECONNRESET`.
                self.tx_err_sent = false;
            } else {
                if self.tx_active_flag {
                    mem.store_u32(OFF_HOST_TX_ACTIVE, 0, Ordering::SeqCst)?;
                    self.tx_active_flag = false;
                }
                return Ok(TxFetchStep::Idle);
            }
        }
        if queued == 0 {
            let shut = mem.load_u32(OFF_TX_SHUTDOWN, Ordering::Acquire)?;
            if shut != 0 && !self.tx_shutdown_done {
                self.hot_until = None;
                return Ok(TxFetchStep::NeedShutdown);
            }
            if keep_tx_active
                && self.can_be_hot()
                && (arm_hot_on_finish || tx_budget > 0 || self.is_hot_at(now))
            {
                if !self.tx_active_flag {
                    mem.store_u32(OFF_HOST_TX_ACTIVE, 1, Ordering::SeqCst)?;
                    self.tx_active_flag = true;
                }
                return Ok(TxFetchStep::Idle);
            }
            self.hot_until = None;
            if !self.tx_active_flag {
                return Ok(TxFetchStep::Idle);
            }
            // Dekker park / cool-down: clear `host_tx_active = 0 (SeqCst)`,
            // fence, and re-read both `tx_tail` and `tx_shutdown` so a
            // concurrent guest write or shutdown that observed
            // `host_tx_active == 1` is never stranded.
            mem.store_u32(OFF_HOST_TX_ACTIVE, 0, Ordering::SeqCst)?;
            sync_prim::fence(Ordering::SeqCst);
            let tail2 = mem.load_u32(OFF_TX_TAIL, Ordering::SeqCst)?;
            let shut2 = mem.load_u32(OFF_TX_SHUTDOWN, Ordering::SeqCst)?;
            let queued2 = tail2.wrapping_sub(head);
            if queued2 > RING_TX_CAP {
                return Ok(TxFetchStep::Poisoned(self.poison_in_mem(mem)));
            }
            if queued2 == 0 && (shut2 == 0 || self.tx_shutdown_done) {
                self.tx_active_flag = false;
                return Ok(TxFetchStep::Parked);
            }
            mem.store_u32(OFF_HOST_TX_ACTIVE, 1, Ordering::SeqCst)?;
            if queued2 == 0 {
                return Ok(TxFetchStep::NeedShutdown);
            }
            let chunk_len = (queued2 as usize).min(stage.len());
            let pos = (head as usize) & RING_BUF_MASK;
            let first = chunk_len.min(RING_TX_CAP as usize - pos);
            mem.read_bytes(OFF_TX_BUF + pos, &mut stage[..first])?;
            if first < chunk_len {
                mem.read_bytes(OFF_TX_BUF, &mut stage[first..chunk_len])?;
            }
            return Ok(TxFetchStep::Chunk(chunk_len));
        }

        if flush_wait_ms == 0 && tx_budget >= RING_PUMP_BUDGET {
            if !keep_tx_active && self.tx_active_flag {
                mem.store_u32(OFF_HOST_TX_ACTIVE, 0, Ordering::SeqCst)?;
                self.tx_active_flag = false;
            } else if keep_tx_active && !self.tx_active_flag {
                mem.store_u32(OFF_HOST_TX_ACTIVE, 1, Ordering::SeqCst)?;
                self.tx_active_flag = true;
            }
            return Ok(TxFetchStep::YieldBudget);
        }

        if !self.tx_active_flag {
            mem.store_u32(OFF_HOST_TX_ACTIVE, 1, Ordering::SeqCst)?;
            self.tx_active_flag = true;
        }
        let chunk_len = (queued as usize).min(stage.len());
        let pos = (head as usize) & RING_BUF_MASK;
        let first = chunk_len.min(RING_TX_CAP as usize - pos);
        mem.read_bytes(OFF_TX_BUF + pos, &mut stage[..first])?;
        if first < chunk_len {
            mem.read_bytes(OFF_TX_BUF, &mut stage[first..chunk_len])?;
        }
        Ok(TxFetchStep::Chunk(chunk_len))
    }

    fn write_rx_slice_in_mem(
        &mut self,
        mem: &dyn RingScratchView,
        src: &[u8],
        keep_tx_active: bool,
    ) -> Res<()> {
        let n = src.len();
        let pos = (self.host_rx_tail as usize) & RING_BUF_MASK;
        let first = n.min(RING_RX_CAP as usize - pos);
        mem.write_bytes(OFF_RX_BUF + pos, &src[..first])?;
        if first < n {
            mem.write_bytes(OFF_RX_BUF, &src[first..n])?;
        }
        if n > 0 && keep_tx_active && self.can_be_hot() {
            self.arm_hot(std::time::Instant::now());
            if !self.tx_active_flag {
                mem.store_u32(OFF_HOST_TX_ACTIVE, 1, Ordering::SeqCst)?;
                self.tx_active_flag = true;
            }
        }
        self.host_rx_tail = self.host_rx_tail.wrapping_add(n as u32);
        mem.store_u32(OFF_RX_TAIL, self.host_rx_tail, Ordering::SeqCst)?;
        self.rx_wake_unsynced = true;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn prep_rx_step(
        &mut self,
        mem: &dyn RingScratchView,
        max_stage: usize,
        keep_tx_active: bool,
        hot_active: bool,
        now: std::time::Instant,
        rx_budget: &mut usize,
        outcome: &mut RingPumpOutcome,
    ) -> Res<RxPrepStep> {
        let head = mem.load_u32(OFF_RX_HEAD, Ordering::Acquire)?;
        let used = self.host_rx_tail.wrapping_sub(head);
        if used > RING_RX_CAP {
            return Ok(RxPrepStep::Poisoned(self.poison_in_mem(mem)));
        }
        self.last_guest_rx_head = head;
        let mut free = (RING_RX_CAP - used) as usize;

        if !self.pending_rx.is_empty() && free > 0 {
            let take = free.min(self.pending_rx.len());
            let chunk: Vec<u8> = self.pending_rx.drain(..take).collect();
            self.write_rx_slice_in_mem(mem, &chunk, keep_tx_active)?;
            *rx_budget += take;
            outcome.progressed = true;
            if self.rx_parked_flag {
                mem.store_u32(OFF_HOST_RX_PARKED, 0, Ordering::SeqCst)?;
                self.rx_parked_flag = false;
            }
            self.rx_low_water_pending = false;
            return Ok(RxPrepStep::DrainedStashed);
        }

        if self.pending_rx.is_empty() {
            if let Some(err) = self.pending_rx_err.take() {
                self.rx_err_sent = true;
                self.rx_low_water_pending = false;
                mem.store_i32(OFF_RX_ERR, err, Ordering::SeqCst)?;
                self.rx_wake_unsynced = true;
                outcome.progressed = true;
                return Ok(RxPrepStep::ParkedFull);
            }
            if self.pending_rx_eof {
                self.pending_rx_eof = false;
                self.rx_eof_sent = true;
                self.rx_low_water_pending = false;
                mem.store_u32(OFF_RX_EOF, 1, Ordering::SeqCst)?;
                self.rx_wake_unsynced = true;
                outcome.progressed = true;
                return Ok(RxPrepStep::ParkedFull);
            }
        }

        if self.rx_eof_sent || self.rx_err_sent {
            self.rx_low_water_pending = false;
            return Ok(RxPrepStep::ParkedFull);
        }

        let mut unparked_rx = false;
        if free == 0 {
            self.rx_low_water_pending = false;
            // Dekker full-RX park: set `host_rx_parked = 1 (SeqCst)`, fence,
            // and re-read `rx_head (SeqCst)` before pausing OS reads.
            mem.store_u32(OFF_HOST_RX_PARKED, 1, Ordering::SeqCst)?;
            sync_prim::fence(Ordering::SeqCst);
            let head2 = mem.load_u32(OFF_RX_HEAD, Ordering::SeqCst)?;
            let used2 = self.host_rx_tail.wrapping_sub(head2);
            if used2 > RING_RX_CAP {
                return Ok(RxPrepStep::Poisoned(self.poison_in_mem(mem)));
            }
            self.last_guest_rx_head = head2;
            if used2 == RING_RX_CAP {
                self.rx_parked_flag = true;
                return Ok(RxPrepStep::ParkedFull);
            }
            mem.store_u32(OFF_HOST_RX_PARKED, 0, Ordering::SeqCst)?;
            self.rx_parked_flag = false;
            free = (RING_RX_CAP - used2) as usize;
            if keep_tx_active
                && self.can_be_hot()
                && (hot_active || self.is_hot_at(now))
                && free < RING_RX_LOW_WATER
                && mem.load_u32(OFF_GUEST_RX_NEED_WAKE, Ordering::Acquire)? == 0
            {
                self.rx_low_water_pending = true;
                self.arm_hot(now);
                return Ok(RxPrepStep::ParkedFull);
            }
            unparked_rx = true;
        } else {
            if self.rx_parked_flag {
                mem.store_u32(OFF_HOST_RX_PARKED, 0, Ordering::SeqCst)?;
                self.rx_parked_flag = false;
                if keep_tx_active && self.can_be_hot() {
                    self.rx_low_water_pending = true;
                    self.arm_hot(now);
                } else {
                    unparked_rx = true;
                }
            }
            if self.rx_low_water_pending {
                if keep_tx_active
                    && self.can_be_hot()
                    && (hot_active || self.is_hot_at(now))
                    && free < RING_RX_LOW_WATER
                    && mem.load_u32(OFF_GUEST_RX_NEED_WAKE, Ordering::Acquire)? == 0
                {
                    return Ok(RxPrepStep::ParkedFull);
                }
                self.rx_low_water_pending = false;
                unparked_rx = true;
            }
        }
        if !self.pending_rx.is_empty() {
            return Ok(RxPrepStep::DrainedStashed);
        }
        if *rx_budget >= RING_PUMP_BUDGET {
            return Ok(RxPrepStep::YieldBudget);
        }
        Ok(RxPrepStep::CanRead(free.min(max_stage), unparked_rx))
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_pump_in_mem(
        &mut self,
        mem: &dyn RingScratchView,
        keep_tx_active: bool,
        arm_hot_on_finish: bool,
        tx_stopped_early: bool,
        active_step: bool,
        post_step_recheck: bool,
        now: std::time::Instant,
        outcome: &mut RingPumpOutcome,
    ) -> Res<bool> {
        self.sync_pending_tx_in_mem(mem, active_step, outcome)?;
        if self.pending_rx.is_empty() {
            if let Some(err) = self.pending_rx_err.take() {
                self.rx_err_sent = true;
                self.rx_low_water_pending = false;
                self.hot_until = None;
                mem.store_i32(OFF_RX_ERR, err, Ordering::SeqCst)?;
                self.rx_wake_unsynced = true;
                outcome.progressed = true;
            }
            if self.pending_rx_eof {
                self.pending_rx_eof = false;
                self.rx_eof_sent = true;
                self.rx_low_water_pending = false;
                self.hot_until = None;
                mem.store_u32(OFF_RX_EOF, 1, Ordering::SeqCst)?;
                self.rx_wake_unsynced = true;
                outcome.progressed = true;
            }
        }
        if self.rx_wake_unsynced {
            sync_prim::fence(Ordering::SeqCst);
            self.rx_wake_unsynced = false;
            if mem.swap_zero_u32(OFF_GUEST_RX_NEED_WAKE, Ordering::SeqCst)? != 0 {
                if active_step {
                    self.unconsumed_rx_wake_head =
                        Some(mem.load_u32(OFF_RX_HEAD, Ordering::Acquire)?);
                }
                outcome.signal_guest = true;
                self.notify_seq_unsynced = true;
            }
        }
        if outcome.signal_guest || self.notify_seq_unsynced {
            outcome.signal_guest = true;
            self.bump_notify_seq(mem)?;
        }
        let rx_head = mem.load_u32(OFF_RX_HEAD, Ordering::Acquire)?;
        let mut tx_tail = mem.load_u32(OFF_TX_TAIL, Ordering::Acquire)?;
        let mut tx_shut = mem.load_u32(OFF_TX_SHUTDOWN, Ordering::Acquire)?;
        if self.host_rx_tail.wrapping_sub(rx_head) > RING_RX_CAP
            || tx_tail.wrapping_sub(self.host_tx_head) > RING_TX_CAP
        {
            let out = self.poison_in_mem(mem);
            outcome.signal_guest |= out.signal_guest;
            outcome.progressed |= out.progressed;
            return Ok(false);
        }
        if keep_tx_active && arm_hot_on_finish {
            self.arm_hot(now);
        } else if !keep_tx_active
            || !self.can_be_hot()
            || self.hot_until.is_some_and(|dl| now >= dl)
        {
            self.hot_until = None;
        }
        let mut repump_tx = false;
        let has_pending_tx =
            tx_tail != self.host_tx_head || (tx_shut != 0 && !self.tx_shutdown_done);
        if has_pending_tx && !tx_stopped_early && !self.tx_err_sent && !self.poisoned {
            // Guest enqueued new TX bytes or `tx_shutdown` after `fetch_tx_step`
            // observed an empty ring (for example during RX fill right as
            // `hot_until` expired): loop back immediately so `socket_ring_io_write`
            // either drains the bytes or registers Tokio `WRITABLE`.
            if keep_tx_active && !self.tx_active_flag {
                mem.store_u32(OFF_HOST_TX_ACTIVE, 1, Ordering::SeqCst)?;
                self.tx_active_flag = true;
            }
            repump_tx = true;
        } else if keep_tx_active && self.is_hot_at(now) {
            if !self.tx_active_flag {
                mem.store_u32(OFF_HOST_TX_ACTIVE, 1, Ordering::SeqCst)?;
                self.tx_active_flag = true;
            }
        } else if self.tx_active_flag && self.hot_until.is_none() && !has_pending_tx {
            mem.store_u32(OFF_HOST_TX_ACTIVE, 0, Ordering::SeqCst)?;
            sync_prim::fence(Ordering::SeqCst);
            tx_tail = mem.load_u32(OFF_TX_TAIL, Ordering::SeqCst)?;
            tx_shut = mem.load_u32(OFF_TX_SHUTDOWN, Ordering::SeqCst)?;
            if tx_tail.wrapping_sub(self.host_tx_head) > RING_TX_CAP {
                let out = self.poison_in_mem(mem);
                outcome.signal_guest |= out.signal_guest;
                outcome.progressed |= out.progressed;
                return Ok(false);
            }
            if tx_tail == self.host_tx_head && (tx_shut == 0 || self.tx_shutdown_done) {
                self.tx_active_flag = false;
            } else {
                mem.store_u32(OFF_HOST_TX_ACTIVE, 1, Ordering::SeqCst)?;
                repump_tx = true;
            }
        }
        self.last_guest_rx_head = rx_head;
        let guest_rx_wake = mem.load_u32(OFF_GUEST_RX_NEED_WAKE, Ordering::Acquire)?;
        let guest_tx_wake = mem.load_u32(OFF_GUEST_TX_NEED_WAKE, Ordering::Acquire)?;
        if self
            .unconsumed_rx_wake_head
            .is_some_and(|h| rx_head != h || guest_rx_wake != 0)
        {
            self.unconsumed_rx_wake_head = None;
        }
        if self
            .unconsumed_tx_wake_tail
            .is_some_and(|t| tx_tail != t || guest_tx_wake != 0)
        {
            self.unconsumed_tx_wake_tail = None;
        }
        if post_step_recheck
            && (self.unconsumed_rx_wake_head.take().is_some()
                || self.unconsumed_tx_wake_tail.take().is_some())
        {
            // An `ActiveStep` `0xf4` fired right as CPU 0 masked IRQs in
            // `hl_emit_yield`, leaving the wakeup unconsumed and un-rearmed.
            // Re-latch one stopped ring wakeup so `WaitBatch` immediately
            // re-enters `"step"` instead of stranding the blocked guest thread.
            outcome.signal_guest = true;
        }
        self.cached_flags = Self::compute_cached_flags(
            rx_head,
            self.host_rx_tail,
            self.rx_eof_sent || self.pending_rx_eof,
            self.rx_err_sent
                || self.tx_err_sent
                || self.poisoned
                || self.pending_rx_err.is_some()
                || self.pending_tx_err.is_some(),
            self.host_tx_head,
            tx_tail,
            (tx_shut != 0 && !self.tx_shutdown_done) || self.pending_tx_shutdown,
            self.tx_err_sent || self.poisoned || self.pending_tx_err.is_some(),
            guest_rx_wake,
            guest_tx_wake,
        );
        if !self.pending_rx.is_empty() {
            self.cached_flags |= CACHED_RX_READY;
        }
        Ok(repump_tx)
    }
}

fn socket_ring_io_write(
    s: &mut Socket,
    buf: &[u8],
    #[cfg(not(loom))] cx: Option<&mut Context<'_>>,
    #[cfg(not(loom))] runtime: Option<tokio::runtime::Id>,
    flush_wait_ms: u64,
    flush_waited_ms: &mut u64,
) -> Res<Option<usize>> {
    #[cfg(test)]
    if let Some(io) = s
        .stream_ring
        .as_ref()
        .and_then(|ring| ring.test_io.as_ref())
        .cloned()
    {
        return match io.try_write(buf) {
            Ok(0) if !buf.is_empty() => Err(errno::EPIPE),
            Ok(n) => Ok(Some(n)),
            Err(e) if e == errno::EAGAIN => Ok(None),
            Err(e) => Err(e),
        };
    }

    #[cfg(not(loom))]
    if let (Some(cx_ref), Some(rt)) = (cx, runtime) {
        let handle = Arc::clone(&s.handle);
        let reg = s.register(rt).map_err(|err| errno::from_io(&err))?;
        let AsyncSocketIo::Stream(stream) = &mut reg.io else {
            return Err(errno::EINVAL);
        };
        loop {
            match stream.poll_write_ready(cx_ref) {
                Poll::Pending => return Ok(None),
                Poll::Ready(Err(err)) => return Err(errno::from_io(&err)),
                Poll::Ready(Ok(())) => {
                    match stream.try_io(tokio::io::Interest::WRITABLE, || {
                        net::send(&handle, buf, send_flags()).map_err(std::io::Error::from)
                    }) {
                        Ok(0) if !buf.is_empty() => return Err(errno::EPIPE),
                        Ok(n) => return Ok(Some(n)),
                        Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                            continue;
                        }
                        Err(err) => return Err(errno::from_io(&err)),
                    }
                }
            }
        }
    }

    loop {
        match net::send(&s.handle, buf, send_flags()).map_err(from_rustix) {
            Ok(0) if !buf.is_empty() => return Err(errno::EPIPE),
            Ok(n) => return Ok(Some(n)),
            Err(e) if e == errno::EAGAIN => {
                #[cfg(not(loom))]
                if flush_wait_ms > *flush_waited_ms {
                    let step_ms = (flush_wait_ms - *flush_waited_ms).min(5);
                    let mut pfd = [PollFd::new(&s.handle, PollFlags::OUT)];
                    let _ = rustix::event::poll(
                        &mut pfd,
                        Some(&Timespec {
                            tv_sec: 0,
                            tv_nsec: (step_ms * 1_000_000) as _,
                        }),
                    );
                    *flush_waited_ms += step_ms;
                    continue;
                } else {
                    return Ok(None);
                }
                #[cfg(loom)]
                {
                    let _ = (flush_wait_ms, flush_waited_ms);
                    return Ok(None);
                }
            }
            Err(e) => return Err(e),
        }
    }
}

fn socket_ring_io_read(
    s: &mut Socket,
    buf: &mut [u8],
    #[cfg(not(loom))] cx: Option<&mut Context<'_>>,
    #[cfg(not(loom))] runtime: Option<tokio::runtime::Id>,
    direct_probe_on_eagain: bool,
) -> Res<Option<usize>> {
    #[cfg(test)]
    if let Some(io) = s
        .stream_ring
        .as_ref()
        .and_then(|ring| ring.test_io.as_ref())
        .cloned()
    {
        let _ = direct_probe_on_eagain;
        return match io.try_read(buf) {
            Ok(n) => Ok(Some(n)),
            Err(e) if e == errno::EAGAIN => Ok(None),
            Err(e) => Err(e),
        };
    }

    #[cfg(not(loom))]
    if let (Some(cx_ref), Some(rt)) = (cx, runtime) {
        if direct_probe_on_eagain {
            match net::recv(&s.handle, &mut *buf, RecvFlags::empty()).map_err(from_rustix) {
                Ok((n, _)) => return Ok(Some(n)),
                Err(e) if e == errno::EAGAIN => {}
                Err(e) => return Err(e),
            }
        }
        let handle = Arc::clone(&s.handle);
        let reg = s.register(rt).map_err(|err| errno::from_io(&err))?;
        let AsyncSocketIo::Stream(stream) = &mut reg.io else {
            return Err(errno::EINVAL);
        };
        loop {
            match stream.poll_read_ready(cx_ref) {
                Poll::Pending => return Ok(None),
                Poll::Ready(Err(err)) => return Err(errno::from_io(&err)),
                Poll::Ready(Ok(())) => {
                    match stream.try_io(tokio::io::Interest::READABLE, || {
                        net::recv(&handle, &mut *buf, RecvFlags::empty())
                            .map(|(n, _)| n)
                            .map_err(std::io::Error::from)
                    }) {
                        Ok(n) => return Ok(Some(n)),
                        Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                            continue;
                        }
                        Err(err) => return Err(errno::from_io(&err)),
                    }
                }
            }
        }
    }

    #[cfg(loom)]
    let _ = direct_probe_on_eagain;
    match net::recv(&s.handle, &mut *buf, RecvFlags::empty()).map_err(from_rustix) {
        Ok((n, _)) => Ok(Some(n)),
        Err(e) if e == errno::EAGAIN => Ok(None),
        Err(e) => Err(e),
    }
}

fn socket_ring_shutdown_write(s: &Socket) -> Res<()> {
    #[cfg(test)]
    if let Some(io) = s
        .stream_ring
        .as_ref()
        .and_then(|ring| ring.test_io.as_ref())
    {
        return io.shutdown_write();
    }
    net::shutdown(&s.handle, Shutdown::Write).map_err(from_rustix)
}

#[cfg(not(loom))]
fn poll_socket_ring_between_epochs(
    s: &mut Socket,
    cx: &mut Context<'_>,
    runtime: tokio::runtime::Id,
    want_in: bool,
    want_out: bool,
) -> std::io::Result<bool> {
    #[cfg(test)]
    if s.stream_ring.as_ref().is_some_and(|r| r.test_io.is_some()) {
        return Ok(false);
    }
    let Some(ring) = s.stream_ring.as_ref() else {
        return Ok(false);
    };
    if ring.poisoned {
        return Ok(false);
    }
    let flags = ring.cached_flags;
    let check_in = want_in && flags & (CACHED_RX_READY | CACHED_ERR) == 0;
    let check_out = want_out && (flags & CACHED_TX_SPACE == 0 || flags & CACHED_TX_PENDING != 0);
    if !check_in && !check_out {
        return Ok(false);
    }
    let handle = Arc::clone(&s.handle);
    let reg = s.register(runtime)?;
    let AsyncSocketIo::Stream(stream) = &mut reg.io else {
        return Ok(false);
    };
    let mut woke_in = false;
    let mut woke_out = false;
    if check_in {
        loop {
            match stream.poll_read_ready(cx) {
                Poll::Pending => break,
                Poll::Ready(Err(e)) => return Err(e),
                Poll::Ready(Ok(())) => {
                    match stream.try_io(tokio::io::Interest::READABLE, || {
                        let mut pfd = [PollFd::new(&handle, PollFlags::IN)];
                        rustix::event::poll(
                            &mut pfd,
                            Some(&Timespec {
                                tv_sec: 0,
                                tv_nsec: 0,
                            }),
                        )
                        .map_err(std::io::Error::from)?;
                        if pfd[0].revents().intersects(
                            PollFlags::IN | PollFlags::ERR | PollFlags::HUP | PollFlags::NVAL,
                        ) {
                            Ok(())
                        } else {
                            Err(std::io::ErrorKind::WouldBlock.into())
                        }
                    }) {
                        Ok(()) => {
                            woke_in = true;
                            break;
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => continue,
                        Err(e) => return Err(e),
                    }
                }
            }
        }
    }
    if check_out {
        loop {
            match stream.poll_write_ready(cx) {
                Poll::Pending => break,
                Poll::Ready(Err(e)) => return Err(e),
                Poll::Ready(Ok(())) => {
                    match stream.try_io(tokio::io::Interest::WRITABLE, || {
                        let mut pfd = [PollFd::new(&handle, PollFlags::OUT)];
                        rustix::event::poll(
                            &mut pfd,
                            Some(&Timespec {
                                tv_sec: 0,
                                tv_nsec: 0,
                            }),
                        )
                        .map_err(std::io::Error::from)?;
                        if pfd[0].revents().intersects(
                            PollFlags::OUT | PollFlags::ERR | PollFlags::HUP | PollFlags::NVAL,
                        ) {
                            Ok(())
                        } else {
                            Err(std::io::ErrorKind::WouldBlock.into())
                        }
                    }) {
                        Ok(()) => {
                            woke_out = true;
                            break;
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => continue,
                        Err(e) => return Err(e),
                    }
                }
            }
        }
    }
    if let Some(ring) = s.stream_ring.as_mut() {
        if woke_in {
            ring.cached_flags |= CACHED_OS_IN;
        }
        if woke_out {
            ring.cached_flags |= CACHED_OS_OUT;
        }
    }
    Ok(woke_in || woke_out)
}

/// Pump one socket's `StreamRing` while holding `Mutex<Socket>`, keeping every
/// OS `TcpStream` syscall strictly outside `scratch_access` (`WindowMutex`).
/// Returns `(completed_all_scratch_steps, partial_or_final_outcome)`.
#[allow(clippy::too_many_arguments)]
fn pump_socket_ring_with_access(
    s: &mut Socket,
    scratch_access: &mut dyn FnMut(usize, usize, &mut RingScratchCallback<'_>) -> Res<bool>,
    #[cfg(not(loom))] mut cx: Option<&mut Context<'_>>,
    #[cfg(not(loom))] runtime: Option<tokio::runtime::Id>,
    keep_tx_active: bool,
    arm_hot_kick: bool,
    active_step: bool,
    post_step_recheck: bool,
    pump_rx: bool,
    flush_wait_ms: u64,
) -> Res<(bool, RingPumpOutcome)> {
    let Some((ring_off, ring_len, poisoned)) = s
        .stream_ring
        .as_ref()
        .map(|r| (r.offset, r.len, r.poisoned))
    else {
        return Ok((true, RingPumpOutcome::default()));
    };
    if poisoned {
        if let Some(ring) = s.stream_ring.as_mut() {
            ring.hot_until = None;
        }
        return Ok((true, RingPumpOutcome::default()));
    }
    if !keep_tx_active && let Some(ring) = s.stream_ring.as_mut() {
        ring.hot_until = None;
    }

    let mut stage = [0u8; RING_STAGE_BYTES];
    let mut outcome = RingPumpOutcome::default();
    let mut tx_budget = 0usize;
    let mut flush_waited_ms = 0u64;
    let mut run_rx = pump_rx;
    let mut hot_active = keep_tx_active && arm_hot_kick;

    loop {
        // ── 1. TX drain (`tx_buf` -> `stage` under `WindowMutex`; OS write outside) ──
        let mut attempted_write_err = false;
        let mut tx_would_block = false;
        loop {
            if s.stream_ring
                .as_ref()
                .is_none_or(|r| r.poisoned || attempted_write_err)
            {
                break;
            }
            let now = std::time::Instant::now();
            let mut step = TxFetchStep::Idle;
            let accessed = scratch_access(ring_off, ring_len, &mut |mem| {
                step = s.stream_ring.as_mut().unwrap().fetch_tx_step(
                    mem,
                    &mut stage,
                    tx_budget,
                    flush_wait_ms,
                    keep_tx_active,
                    hot_active,
                    active_step,
                    now,
                    &mut outcome,
                )?;
                Ok(())
            })?;
            if !accessed {
                return Ok((false, outcome));
            }
            match step {
                TxFetchStep::Idle | TxFetchStep::Parked => break,
                TxFetchStep::Poisoned(mut p) => {
                    p.signal_guest |= outcome.signal_guest;
                    p.progressed |= outcome.progressed;
                    return Ok((true, p));
                }
                TxFetchStep::YieldBudget => {
                    outcome.more_work = true;
                    break;
                }
                TxFetchStep::NeedShutdown => {
                    let _ = socket_ring_shutdown_write(s);
                    if let Some(ring) = s.stream_ring.as_mut() {
                        ring.tx_shutdown_done = true;
                        ring.hot_until = None;
                    }
                    hot_active = false;
                    s.linger_shut_wr = false;
                    outcome.progressed = true;
                }
                TxFetchStep::Chunk(chunk_len) => {
                    let write_res = socket_ring_io_write(
                        s,
                        &stage[..chunk_len],
                        #[cfg(not(loom))]
                        cx.as_deref_mut(),
                        #[cfg(not(loom))]
                        runtime,
                        flush_wait_ms,
                        &mut flush_waited_ms,
                    );
                    // Advance host-authoritative TX state immediately before
                    // re-entering `scratch_access` so an epoch boundary closing
                    // between the OS syscall and writeback can never re-send `n`
                    // bytes or lose a socket write error.
                    let mut should_break = false;
                    {
                        let ring = s.stream_ring.as_mut().unwrap();
                        match write_res {
                            Ok(Some(n)) => {
                                ring.host_tx_head = ring.host_tx_head.wrapping_add(n as u32);
                                ring.tx_head_unsynced = true;
                                ring.cached_flags |= CACHED_TX_SPACE;
                                if n > 0 && keep_tx_active {
                                    hot_active = true;
                                }
                                tx_budget += n;
                                outcome.progressed = true;
                            }
                            Ok(None) => {
                                tx_would_block = true;
                                #[cfg(not(loom))]
                                if cx.is_some()
                                    && !ring.rx_parked_flag
                                    && !ring.rx_low_water_pending
                                {
                                    ring.hot_until = None;
                                    hot_active = false;
                                }
                                if ring
                                    .hot_until
                                    .is_some_and(|dl| std::time::Instant::now() >= dl)
                                {
                                    ring.hot_until = None;
                                }
                                should_break = true;
                            }
                            Err(err) => {
                                attempted_write_err = true;
                                hot_active = false;
                                ring.tx_err_sent = true;
                                ring.tx_active_flag = false;
                                ring.hot_until = None;
                                ring.pending_tx_err = Some(err);
                                ring.latched_so_error = err;
                                ring.cached_flags |= CACHED_ERR | CACHED_TX_SPACE;
                                outcome.progressed = true;
                                should_break = true;
                            }
                        }
                    }
                    let accessed = scratch_access(ring_off, ring_len, &mut |mem| {
                        let ring = s.stream_ring.as_mut().unwrap();
                        ring.sync_pending_tx_in_mem(mem, active_step, &mut outcome)?;
                        if matches!(write_res, Ok(None)) && !keep_tx_active && ring.tx_active_flag {
                            mem.store_u32(OFF_HOST_TX_ACTIVE, 0, Ordering::SeqCst)?;
                            ring.tx_active_flag = false;
                        }
                        Ok(())
                    })?;
                    if !accessed {
                        return Ok((false, outcome));
                    }
                    if should_break {
                        break;
                    }
                }
            }
        }

        // ── 2. RX fill (OS read outside `WindowMutex`; `stage` -> `rx_buf` inside) ──
        let mut rx_budget = 0usize;
        while run_rx
            && s.stream_ring.as_ref().is_some_and(|r| {
                !r.poisoned
                    && (!r.pending_rx.is_empty()
                        || r.pending_rx_eof
                        || r.pending_rx_err.is_some()
                        || (!r.rx_eof_sent && !r.rx_err_sent))
            })
        {
            let rx_now = std::time::Instant::now();
            let mut prep = RxPrepStep::ParkedFull;
            let accessed = scratch_access(ring_off, ring_len, &mut |mem| {
                let ring = s.stream_ring.as_mut().unwrap();
                prep = ring.prep_rx_step(
                    mem,
                    stage.len(),
                    keep_tx_active,
                    hot_active,
                    rx_now,
                    &mut rx_budget,
                    &mut outcome,
                )?;
                Ok(())
            })?;
            if !accessed {
                return Ok((false, outcome));
            }
            match prep {
                RxPrepStep::DrainedStashed => continue,
                RxPrepStep::ParkedFull => break,
                RxPrepStep::Poisoned(mut p) => {
                    p.signal_guest |= outcome.signal_guest;
                    p.progressed |= outcome.progressed;
                    return Ok((true, p));
                }
                RxPrepStep::YieldBudget => {
                    outcome.more_work = true;
                    break;
                }
                RxPrepStep::CanRead(to_read, unparked_rx) => {
                    let read_res = socket_ring_io_read(
                        s,
                        &mut stage[..to_read],
                        #[cfg(not(loom))]
                        cx.as_deref_mut(),
                        #[cfg(not(loom))]
                        runtime,
                        unparked_rx,
                    );
                    let should_break = match read_res {
                        Ok(Some(0)) => {
                            let ring = s.stream_ring.as_mut().unwrap();
                            ring.pending_rx_eof = true;
                            ring.rx_low_water_pending = false;
                            ring.hot_until = None;
                            ring.cached_flags |= CACHED_RX_READY | CACHED_RX_EOF;
                            outcome.progressed = true;
                            true
                        }
                        Ok(Some(n)) => {
                            if n > 0
                                && keep_tx_active
                                && let Some(ring) = s.stream_ring.as_mut()
                            {
                                ring.arm_hot(std::time::Instant::now());
                            }
                            false
                        }
                        Ok(None) => true,
                        Err(err) => {
                            let ring = s.stream_ring.as_mut().unwrap();
                            ring.rx_err_sent = true;
                            ring.rx_low_water_pending = false;
                            ring.hot_until = None;
                            ring.pending_rx_err = Some(err);
                            ring.latched_so_error = err;
                            ring.cached_flags |= CACHED_ERR | CACHED_RX_READY;
                            outcome.progressed = true;
                            true
                        }
                    };
                    if !matches!(read_res, Ok(None)) {
                        let accessed = scratch_access(ring_off, ring_len, &mut |mem| {
                            let ring = s.stream_ring.as_mut().unwrap();
                            match read_res {
                                Ok(Some(0)) => {
                                    ring.pending_rx_eof = false;
                                    ring.rx_eof_sent = true;
                                    ring.hot_until = None;
                                    mem.store_u32(OFF_RX_EOF, 1, Ordering::SeqCst)?;
                                    ring.rx_wake_unsynced = true;
                                    outcome.progressed = true;
                                }
                                Ok(Some(n)) => {
                                    ring.write_rx_slice_in_mem(mem, &stage[..n], keep_tx_active)?;
                                    rx_budget += n;
                                    outcome.progressed = true;
                                }
                                Ok(None) => {}
                                Err(_) => {
                                    if let Some(err) = ring.pending_rx_err.take() {
                                        ring.rx_err_sent = true;
                                        ring.hot_until = None;
                                        mem.store_i32(OFF_RX_ERR, err, Ordering::SeqCst)?;
                                        ring.rx_wake_unsynced = true;
                                        outcome.progressed = true;
                                    }
                                }
                            }
                            Ok(())
                        })?;
                        if !accessed {
                            // Epoch closed after OS `recv` consumed bytes: stash in
                            // `pending_rx` so the next accessible pump commits them
                            // into `rx_buf` in exact stream order.
                            if let Ok(Some(n)) = read_res
                                && n > 0
                            {
                                let ring = s.stream_ring.as_mut().unwrap();
                                ring.pending_rx.extend_from_slice(&stage[..n]);
                                ring.cached_flags |= CACHED_RX_READY;
                                outcome.progressed = true;
                            }
                            return Ok((false, outcome));
                        }
                    }
                    if should_break {
                        break;
                    }
                }
            }
        }

        if rx_budget > 0 && keep_tx_active {
            hot_active = true;
        }
        #[cfg(not(loom))]
        let clear_hot_for_wb = tx_would_block
            && cx.is_some()
            && s.stream_ring
                .as_ref()
                .is_none_or(|r| !r.rx_parked_flag && !r.rx_low_water_pending);
        #[cfg(loom)]
        let clear_hot_for_wb = false;
        let arm_hot_on_finish = hot_active && !clear_hot_for_wb;

        let tx_stopped_early = tx_would_block || outcome.more_work || attempted_write_err;
        let now = std::time::Instant::now();
        let mut repump_tx = false;
        let accessed = scratch_access(ring_off, ring_len, &mut |mem| {
            repump_tx = s.stream_ring.as_mut().unwrap().finalize_pump_in_mem(
                mem,
                keep_tx_active,
                arm_hot_on_finish,
                tx_stopped_early,
                active_step,
                post_step_recheck,
                now,
                &mut outcome,
            )?;
            Ok(())
        })?;
        if !accessed {
            return Ok((false, outcome));
        }
        let low_water_expired = s
            .stream_ring
            .as_ref()
            .is_some_and(|r| r.rx_low_water_pending && r.hot_until.is_none());
        if repump_tx || low_water_expired {
            run_rx = low_water_expired;
            if low_water_expired {
                hot_active = false;
            }
            continue;
        }
        break;
    }
    #[cfg(not(loom))]
    if outcome.more_work
        && let Some(cx_ref) = cx
    {
        cx_ref.waker().wake_by_ref();
    }
    Ok((true, outcome))
}

// ── Net ─────────────────────────────────────────────────────────────

pub(crate) struct Net {
    /// The `net_*` closures share this state through an `Arc`.  Under SMP
    /// several vCPUs call at once, so the table locks only the map and each
    /// socket has its own lock, held across its non-blocking syscalls but
    /// never across a policy callback or a wait.  A call locks at most one
    /// socket (bar [`SocketTable::guest_port_taken`], serialized by
    /// `redirect_binds`).
    table: SocketTable,
    /// Serializes the check that guest listen ports are unique.
    redirect_binds: sync_prim::Mutex<()>,
    /// `None` when the guest has no network: `socket()` is refused, so
    /// nothing else can happen.  The `net_*` functions exist all the same,
    /// since a restore must offer every host function the snapshot's
    /// guest can call.  The policy itself can be replaced between steps
    /// ([`Self::set_policy`]); each check takes the one current then.
    policy: Option<sync_prim::Mutex<Arc<NetworkPolicy>>>,
    /// The policy the sandbox was booted with, which [`Self::reset`] puts
    /// back with nothing learned: one a run was given lasts for that run.
    boot_policy: Option<NetworkPolicy>,
    listen_ports: Option<ListenPorts>,
    /// Where the guest's TCP listeners are bound, whatever address it
    /// asks for (see [`Self::bind`]); `None` binds them where it asks.
    listen_redirect: Option<IpAddr>,
    async_waiting: sync_prim::AtomicBool,
    poll_epoch: sync_prim::AtomicU64,
    waiter: futures::task::AtomicWaker,
    ring_waker: futures::task::AtomicWaker,
    ring_irq_epoch: sync_prim::AtomicU64,
    ring_irq_acked: sync_prim::AtomicU64,
    reactor_step_active: sync_prim::AtomicBool,
    bound_ring_count: sync_prim::AtomicUsize,
    /// Disjointness registry mapping `ring_offset -> guest_fd` (leaf lock,
    /// acquired under `Mutex<Socket>` on bind/unbind/close).
    bound_rings: sync_prim::Mutex<BTreeMap<usize, i32>>,
    user_scratch: sync_prim::RwLock<Option<Arc<dyn UserScratchAccess>>>,
    #[cfg(not(loom))]
    linger_worker: LingerWorker,
    #[cfg(not(loom))]
    reactor_runtime: std::sync::OnceLock<tokio::runtime::Handle>,
}

impl Drop for Net {
    fn drop(&mut self) {
        self.table.epoch.fetch_add(1, Ordering::AcqRel);
        #[cfg(not(loom))]
        self.linger_worker.shutdown();
        self.waiter.wake();
        self.ring_waker.wake();
    }
}

impl Net {
    pub(crate) fn new(policy: NetworkPolicy, listen_ports: Option<ListenPorts>) -> Self {
        // WinSock must be initialised before any socket call; std does
        // this lazily for its own types but rustix calls it directly.
        #[cfg(windows)]
        {
            static WSA: std::sync::Once = std::sync::Once::new();
            WSA.call_once(|| {
                let _ = net::wsa_startup();
            });
        }
        Self {
            table: SocketTable::new(),
            redirect_binds: sync_prim::Mutex::new(()),
            // Detached, so the first run's learning and what the embedder
            // later does through a clone of `policy` (exempting resolvers)
            // never reach a restore.
            boot_policy: Some(policy.detached()),
            policy: Some(sync_prim::Mutex::new(Arc::new(policy))),
            listen_ports,
            listen_redirect: None,
            async_waiting: sync_prim::AtomicBool::new(false),
            poll_epoch: sync_prim::AtomicU64::new(0),
            waiter: futures::task::AtomicWaker::new(),
            ring_waker: futures::task::AtomicWaker::new(),
            ring_irq_epoch: sync_prim::AtomicU64::new(0),
            ring_irq_acked: sync_prim::AtomicU64::new(0),
            reactor_step_active: sync_prim::AtomicBool::new(false),
            bound_ring_count: sync_prim::AtomicUsize::new(0),
            bound_rings: sync_prim::Mutex::new(BTreeMap::new()),
            user_scratch: sync_prim::RwLock::new(None),
            #[cfg(not(loom))]
            linger_worker: LingerWorker::new(),
            #[cfg(not(loom))]
            reactor_runtime: std::sync::OnceLock::new(),
        }
    }

    /// Bind the guest's TCP listeners at `ip`, on ports the host picks
    /// (see [`Self::bind`]); `None` binds them where the guest asks.
    pub(crate) fn with_listen_redirect(mut self, ip: Option<IpAddr>) -> Self {
        self.listen_redirect = ip;
        self
    }

    /// The network of a guest with no policy: every `socket()` is refused
    /// with `EACCES`, as a policy refuses a destination.
    pub(crate) fn disabled() -> Self {
        Self {
            table: SocketTable::new(),
            redirect_binds: sync_prim::Mutex::new(()),
            policy: None,
            boot_policy: None,
            listen_ports: None,
            listen_redirect: None,
            async_waiting: sync_prim::AtomicBool::new(false),
            poll_epoch: sync_prim::AtomicU64::new(0),
            waiter: futures::task::AtomicWaker::new(),
            ring_waker: futures::task::AtomicWaker::new(),
            ring_irq_epoch: sync_prim::AtomicU64::new(0),
            ring_irq_acked: sync_prim::AtomicU64::new(0),
            reactor_step_active: sync_prim::AtomicBool::new(false),
            bound_ring_count: sync_prim::AtomicUsize::new(0),
            bound_rings: sync_prim::Mutex::new(BTreeMap::new()),
            user_scratch: sync_prim::RwLock::new(None),
            #[cfg(not(loom))]
            linger_worker: LingerWorker::new(),
            #[cfg(not(loom))]
            reactor_runtime: std::sync::OnceLock::new(),
        }
    }

    #[cfg(not(loom))]
    pub(crate) fn set_reactor_runtime(&self, handle: tokio::runtime::Handle) {
        let _ = self.reactor_runtime.set(handle);
    }

    /// The policy in force, `None` when the guest has no network.
    fn policy(&self) -> Option<Arc<NetworkPolicy>> {
        let policy = self.policy.as_ref()?;
        Some(policy.lock().unwrap_or_else(|e| e.into_inner()).clone())
    }

    /// Put `policy` in force from the next check on.  False, and nothing
    /// changes, when the guest has no network: its `net_*` functions were
    /// registered to refuse, and a policy cannot give it one.  A check
    /// deferred under the old policy ([`Self::authorized_reply`]) refuses
    /// when it completes, so nothing it allowed outlives it.
    pub(crate) fn set_policy(&self, policy: NetworkPolicy) -> bool {
        let Some(current) = &self.policy else {
            return false;
        };
        *current.lock().unwrap_or_else(|e| e.into_inner()) = Arc::new(policy);
        true
    }

    #[cfg_attr(all(loom, not(test)), allow(dead_code))]
    pub(crate) fn set_reactor_step_active(&self, active: bool) {
        self.reactor_step_active.store(active, Ordering::Release);
    }

    #[cfg(all(test, not(loom)))]
    pub(crate) fn is_reactor_step_active(&self) -> bool {
        self.reactor_step_active.load(Ordering::Acquire)
    }

    pub(crate) fn set_user_scratch(&self, scratch: Option<Arc<dyn UserScratchAccess>>) {
        *self.user_scratch.write().unwrap_or_else(|e| e.into_inner()) = scratch;
    }

    fn user_scratch(&self) -> Option<Arc<dyn UserScratchAccess>> {
        self.user_scratch
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub(crate) fn has_bound_rings(&self) -> bool {
        self.bound_ring_count.load(Ordering::Acquire) != 0
    }

    fn record_ring_wakeup(&self) -> u64 {
        self.ring_irq_epoch
            .fetch_add(1, Ordering::AcqRel)
            .wrapping_add(1)
    }

    pub(crate) fn pending_ring_irq_epoch(&self) -> Option<u64> {
        let ep = self.ring_irq_epoch.load(Ordering::Acquire);
        let acked = self.ring_irq_acked.load(Ordering::Acquire);
        (ep != acked).then_some(ep)
    }

    pub(crate) fn ack_ring_irq(&self, epoch: u64) {
        let mut cur = self.ring_irq_acked.load(Ordering::Acquire);
        while epoch > cur {
            match self.ring_irq_acked.compare_exchange_weak(
                cur,
                epoch,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }

    pub(crate) fn ack_all_ring_irqs(&self) {
        let ep = self.ring_irq_epoch.load(Ordering::Acquire);
        self.ack_ring_irq(ep);
    }

    /// True if any bound `StreamRing` has guest wake flags armed, queued TX
    /// bytes or unsynced state awaiting drain, or an unacknowledged ring wakeup.
    pub(crate) fn has_reactor_work(&self) -> bool {
        if self.pending_ring_irq_epoch().is_some() {
            return true;
        }
        if !self.has_bound_rings() {
            return false;
        }
        let fds = self.snapshot_bound_ring_fds();
        for fd in fds {
            if let Ok(sock) = self.table.get(fd)
                && lock(&sock)
                    .stream_ring
                    .as_ref()
                    .is_some_and(StreamRing::has_reactor_work)
            {
                return true;
            }
        }
        false
    }

    fn snapshot_bound_ring_fds(&self) -> Vec<i32> {
        if !self.has_bound_rings() {
            return Vec::new();
        }
        self.bound_rings
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .copied()
            .collect()
    }

    fn unregister_ring_offset(&self, offset: usize) {
        let mut active = self.bound_rings.lock().unwrap_or_else(|e| e.into_inner());
        active.remove(&offset);
        self.bound_ring_count.store(active.len(), Ordering::Release);
    }

    fn pump_socket_locked(
        &self,
        s: &mut Socket,
        #[cfg(not(loom))] cx: Option<&mut Context<'_>>,
        #[cfg(not(loom))] runtime: Option<tokio::runtime::Id>,
        pump_rx: bool,
        flush_wait_ms: u64,
    ) -> Res<Option<RingPumpOutcome>> {
        let active_step = self.reactor_step_active.load(Ordering::Acquire);
        #[cfg(not(loom))]
        let keep_tx_active = cx.is_some() && active_step;
        #[cfg(loom)]
        let keep_tx_active = false;
        self.pump_socket_locked_with_mode(
            s,
            #[cfg(not(loom))]
            cx,
            #[cfg(not(loom))]
            runtime,
            keep_tx_active,
            false,
            active_step,
            pump_rx,
            flush_wait_ms,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn pump_socket_locked_with_mode(
        &self,
        s: &mut Socket,
        #[cfg(not(loom))] cx: Option<&mut Context<'_>>,
        #[cfg(not(loom))] runtime: Option<tokio::runtime::Id>,
        keep_tx_active: bool,
        arm_hot_kick: bool,
        active_step: bool,
        pump_rx: bool,
        flush_wait_ms: u64,
    ) -> Res<Option<RingPumpOutcome>> {
        let Some(scratch) = self.user_scratch() else {
            return Ok(None);
        };
        let (completed, res) = pump_socket_ring_with_access(
            s,
            &mut |off, len, f| scratch.with_user_scratch(off, len, f),
            #[cfg(not(loom))]
            cx,
            #[cfg(not(loom))]
            runtime,
            keep_tx_active,
            arm_hot_kick,
            active_step,
            false,
            pump_rx,
            flush_wait_ms,
        )?;
        if res.signal_guest {
            self.record_ring_wakeup();
        }
        if res.progressed || res.signal_guest {
            self.waiter.wake();
        }
        Ok(completed.then_some(res))
    }

    #[cfg(not(loom))]
    pub(crate) fn flush_active_step_rings(&self) {
        let fds = self.snapshot_bound_ring_fds();
        for fd in fds {
            let Ok(sock) = self.table.get(fd) else {
                continue;
            };
            let mut s = lock(&sock);
            if s.revoked() || s.stream_ring.is_none() {
                continue;
            }
            let pump_rx = s
                .stream_ring
                .as_ref()
                .is_some_and(|r| r.rx_low_water_pending);
            let _ = self.pump_socket_locked(&mut s, None, None, pump_rx, 0);
        }
    }

    #[cfg(any(test, loom))]
    pub(crate) fn pump_rings_once(&self) -> Res<bool> {
        let fds = self.snapshot_bound_ring_fds();
        let mut woke_guest = false;
        for fd in fds {
            let Ok(sock) = self.table.get(fd) else {
                continue;
            };
            let mut s = lock(&sock);
            if s.revoked() || s.stream_ring.is_none() {
                continue;
            }
            let before = self.ring_irq_epoch.load(Ordering::Acquire);
            let _ = self.pump_socket_locked(
                &mut s,
                #[cfg(not(loom))]
                None,
                #[cfg(not(loom))]
                None,
                true,
                0,
            )?;
            if self.ring_irq_epoch.load(Ordering::Acquire) != before {
                woke_guest = true;
            }
        }
        Ok(woke_guest)
    }

    /// Stopped inter-step ring pump using direct exclusive sandbox scratch access.
    /// Preserves any unacknowledged ring wakeup epoch until the next VM entry.
    #[cfg_attr(loom, allow(dead_code))]
    pub(crate) fn pump_stopped_rings_with(
        &self,
        post_step_recheck: bool,
        access: &mut dyn FnMut(usize, usize, &mut RingScratchCallback<'_>) -> Res<()>,
    ) -> Res<bool> {
        let fds = self.snapshot_bound_ring_fds();
        let mut woke_guest = false;
        for fd in fds {
            let Ok(sock) = self.table.get(fd) else {
                continue;
            };
            let mut s = lock(&sock);
            if s.revoked() || s.stream_ring.is_none() {
                continue;
            }
            let (_completed, out) = pump_socket_ring_with_access(
                &mut s,
                &mut |off, len, f| access(off, len, f).map(|()| true),
                #[cfg(not(loom))]
                None,
                #[cfg(not(loom))]
                None,
                false,
                false,
                false,
                post_step_recheck,
                true,
                0,
            )?;
            if out.signal_guest {
                self.record_ring_wakeup();
                woke_guest = true;
            }
            if out.progressed || out.signal_guest {
                self.waiter.wake();
            }
        }
        Ok(woke_guest)
    }

    /// Poll all bound stream rings on the active Tokio runtime (`hl-smp-reactor`
    /// during `ActiveStep`/`WaitBatch`, or caller runtime on 1-vCPU `poll_batch`).
    /// Returns `Some(epoch)` when an unacknowledged ring wakeup needs delivery.
    #[cfg(not(loom))]
    pub(crate) fn poll_stream_rings(&self, cx: &mut Context<'_>) -> std::io::Result<Option<u64>> {
        let (ep, hot_yield) = self.poll_stream_rings_inner(cx, true)?;
        if ep.is_none() && hot_yield {
            cx.waker().wake_by_ref();
        }
        Ok(ep)
    }

    #[cfg(not(loom))]
    pub(crate) fn poll_stream_rings_for_reactor(
        &self,
        cx: &mut Context<'_>,
    ) -> std::io::Result<(Option<u64>, bool)> {
        self.poll_stream_rings_inner(cx, true)
    }

    #[cfg(not(loom))]
    fn poll_stream_rings_inner(
        &self,
        cx: &mut Context<'_>,
        is_reactor_root: bool,
    ) -> std::io::Result<(Option<u64>, bool)> {
        if is_reactor_root {
            self.ring_waker.register(cx.waker());
        }
        let fds = self.snapshot_bound_ring_fds();
        if fds.is_empty() {
            return Ok((self.pending_ring_irq_epoch(), false));
        }
        let runtime = tokio::runtime::Handle::try_current()
            .map_err(std::io::Error::other)?
            .id();
        let active_step = is_reactor_root && self.reactor_step_active.load(Ordering::Acquire);
        let mut any_hot_armed = false;
        let mut any_hot_spin = false;
        let mut any_awaiting_rx = false;
        struct HotPeekCandidate {
            sock: sync_prim::Arc<sync_prim::Mutex<Socket>>,
            ring_off: usize,
            ring_len: usize,
            host_tx_head: u32,
            tx_shut_done: bool,
            rx_parked: bool,
            rx_low_water: bool,
            host_rx_tail: u32,
            hot_until: std::time::Instant,
        }
        let mut hot_candidates: Vec<HotPeekCandidate> = Vec::new();

        for &fd in &fds {
            let Ok(sock) = self.table.get(fd) else {
                continue;
            };
            let mut s = if active_step {
                let Some(guard) = try_lock_socket(&sock) else {
                    any_hot_armed = true;
                    any_hot_spin = true;
                    continue;
                };
                guard
            } else {
                lock(&sock)
            };
            if s.revoked() || s.stream_ring.is_none() {
                continue;
            }
            match self.pump_socket_locked_with_mode(
                &mut s,
                Some(cx),
                Some(runtime),
                active_step,
                false,
                active_step,
                true,
                0,
            ) {
                Ok(Some(_)) => {
                    if active_step && let Some(ring) = s.stream_ring.as_ref() {
                        debug_assert!(!ring.rx_low_water_pending || ring.hot_until.is_some());
                        if ring.hot_until.is_some() || ring.rx_low_water_pending {
                            any_hot_armed = true;
                        }
                        if let Some(hot_until) = ring.hot_until
                            && (ring.cached_flags & CACHED_TX_PENDING == 0
                                || ring.rx_parked_flag
                                || ring.rx_low_water_pending)
                        {
                            any_hot_spin = true;
                            if ring.cached_flags & CACHED_GUEST_RX_WAKE != 0
                                && ring.cached_flags & CACHED_RX_READY == 0
                                && !ring.rx_parked_flag
                                && !ring.rx_low_water_pending
                            {
                                any_awaiting_rx = true;
                            }
                            hot_candidates.push(HotPeekCandidate {
                                sock: sync_prim::Arc::clone(&sock),
                                ring_off: ring.offset,
                                ring_len: ring.len,
                                host_tx_head: ring.host_tx_head,
                                tx_shut_done: ring.tx_shutdown_done,
                                rx_parked: ring.rx_parked_flag,
                                rx_low_water: ring.rx_low_water_pending,
                                host_rx_tail: ring.host_rx_tail,
                                hot_until,
                            });
                        }
                    }
                }
                Ok(None) => {
                    let (flags, has_unsynced) = s
                        .stream_ring
                        .as_ref()
                        .map_or((0, false), |r| (r.cached_flags, r.has_unsynced_state()));
                    let want_in =
                        s.interests.contains(PollFlags::IN) || flags & CACHED_GUEST_RX_WAKE != 0;
                    let want_out = s.interests.contains(PollFlags::OUT)
                        || flags & (CACHED_GUEST_TX_WAKE | CACHED_TX_PENDING) != 0;
                    if has_unsynced
                        || ((want_in || want_out)
                            && poll_socket_ring_between_epochs(
                                &mut s, cx, runtime, want_in, want_out,
                            )?)
                    {
                        if has_unsynced
                            || flags
                                & (CACHED_GUEST_RX_WAKE | CACHED_GUEST_TX_WAKE | CACHED_TX_PENDING)
                                != 0
                        {
                            self.record_ring_wakeup();
                        }
                        self.waiter.wake();
                    }
                }
                Err(e) => {
                    return Err(std::io::Error::from_raw_os_error(e));
                }
            }
        }

        if let Some(ep) = self.pending_ring_irq_epoch() {
            return Ok((Some(ep), false));
        }

        if active_step
            && any_hot_spin
            && !hot_candidates.is_empty()
            && let Some(scratch) = self.user_scratch()
        {
            let spin_iters = if any_awaiting_rx {
                4
            } else {
                HOT_RING_SPIN_BATCH
            };
            for _ in 0..spin_iters {
                std::hint::spin_loop();
                if !self.reactor_step_active.load(Ordering::Acquire) {
                    break;
                }
                let mut hit = false;
                let mut still_spin = false;
                let now = std::time::Instant::now();
                for cand in &hot_candidates {
                    if now >= cand.hot_until {
                        continue;
                    }
                    still_spin = true;
                    let mut needs_pump = false;
                    let accessed =
                        match scratch.with_user_scratch(cand.ring_off, cand.ring_len, &mut |mem| {
                            let tx_tail = mem.load_u32(OFF_TX_TAIL, Ordering::Acquire)?;
                            let tx_shut = mem.load_u32(OFF_TX_SHUTDOWN, Ordering::Acquire)?;
                            let rx_unpark = if cand.rx_parked {
                                let rx_head = mem.load_u32(OFF_RX_HEAD, Ordering::Acquire)?;
                                cand.host_rx_tail.wrapping_sub(rx_head) != RING_RX_CAP
                            } else if cand.rx_low_water {
                                let rx_head = mem.load_u32(OFF_RX_HEAD, Ordering::Acquire)?;
                                let used = cand.host_rx_tail.wrapping_sub(rx_head);
                                used > RING_RX_CAP
                                    || (RING_RX_CAP - used) as usize >= RING_RX_LOW_WATER
                                    || mem.load_u32(OFF_GUEST_RX_NEED_WAKE, Ordering::Acquire)? != 0
                            } else {
                                false
                            };
                            needs_pump = tx_tail != cand.host_tx_head
                                || (tx_shut != 0 && !cand.tx_shut_done)
                                || rx_unpark;
                            Ok(())
                        }) {
                            Ok(a) => a,
                            Err(e) => return Err(std::io::Error::from_raw_os_error(e)),
                        };
                    if !accessed {
                        still_spin = false;
                        break;
                    }
                    if needs_pump {
                        let Some(mut s) = try_lock_socket(&cand.sock) else {
                            any_hot_armed = true;
                            continue;
                        };
                        if s.revoked() || s.stream_ring.is_none() {
                            continue;
                        }
                        hit = true;
                        match self.pump_socket_locked_with_mode(
                            &mut s,
                            Some(cx),
                            Some(runtime),
                            true,
                            false,
                            true,
                            true,
                            0,
                        ) {
                            Ok(Some(_)) => {
                                if s.stream_ring.as_ref().is_some_and(|r| {
                                    r.hot_until.is_some() || r.rx_low_water_pending
                                }) {
                                    any_hot_armed = true;
                                }
                            }
                            Ok(None) => {
                                still_spin = false;
                            }
                            Err(e) => return Err(std::io::Error::from_raw_os_error(e)),
                        }
                        break;
                    }
                }
                if hit || !still_spin || self.pending_ring_irq_epoch().is_some() {
                    break;
                }
            }
        }

        if let Some(ep) = self.pending_ring_irq_epoch() {
            return Ok((Some(ep), false));
        }
        let hot_yield =
            active_step && any_hot_armed && self.reactor_step_active.load(Ordering::Acquire);
        Ok((None, hot_yield))
    }

    fn detach_socket_ring_locked(&self, s: &mut Socket, flush_tx: bool) {
        let mut linger_pending = Vec::new();
        let mut linger_shut_wr = false;
        #[cfg(test)]
        let mut linger_test_io: Option<std::sync::Arc<dyn TestStreamIo>> = None;
        if flush_tx && s.stream_ring.is_some() {
            let _ = self.pump_socket_locked(
                s,
                #[cfg(not(loom))]
                None,
                #[cfg(not(loom))]
                None,
                false,
                0,
            );
            #[cfg(test)]
            {
                linger_test_io = s.stream_ring.as_ref().and_then(|r| r.test_io.clone());
            }
            if let Some(scratch) = self.user_scratch()
                && let Some((ring_off, ring_len, can_extract)) = s
                    .stream_ring
                    .as_ref()
                    .map(|r| (r.offset, r.len, !r.poisoned && !r.tx_err_sent))
                && can_extract
            {
                let _ = scratch.with_user_scratch(ring_off, ring_len, &mut |mem| {
                    let ring = s.stream_ring.as_mut().unwrap();
                    let tx_tail = mem.load_u32(OFF_TX_TAIL, Ordering::Acquire)?;
                    let tx_shut = mem.load_u32(OFF_TX_SHUTDOWN, Ordering::Acquire)?;
                    let queued = tx_tail.wrapping_sub(ring.host_tx_head);
                    if queued > RING_TX_CAP {
                        let _ = ring.poison_in_mem(mem);
                        return Ok(());
                    }
                    if queued > 0 {
                        let n = queued as usize;
                        linger_pending.resize(n, 0);
                        let pos = (ring.host_tx_head as usize) & RING_BUF_MASK;
                        let first = n.min(RING_TX_CAP as usize - pos);
                        mem.read_bytes(OFF_TX_BUF + pos, &mut linger_pending[..first])?;
                        if first < n {
                            mem.read_bytes(OFF_TX_BUF, &mut linger_pending[first..n])?;
                        }
                        ring.host_tx_head = tx_tail;
                        ring.tx_head_unsynced = false;
                        ring.tx_active_flag = false;
                        ring.cached_flags &= !CACHED_TX_PENDING;
                        mem.store_u32(OFF_TX_HEAD, tx_tail, Ordering::SeqCst)?;
                        mem.store_u32(OFF_HOST_TX_ACTIVE, 0, Ordering::SeqCst)?;
                    }
                    if (tx_shut != 0 || ring.pending_tx_shutdown) && !ring.tx_shutdown_done {
                        linger_shut_wr = true;
                        ring.pending_tx_shutdown = false;
                    }
                    Ok(())
                });
            }
            if std::mem::replace(&mut s.linger_shut_wr, false) {
                linger_shut_wr = true;
            }
        } else if !flush_tx {
            s.linger_shut_wr = false;
        }
        if let Some(ring) = s.stream_ring.take() {
            if flush_tx && (ring.has_unconsumed_data() || !linger_pending.is_empty()) {
                s.abandoned_ring_stream = true;
            }
            self.unregister_ring_offset(ring.offset);
        }
        if flush_tx && (!linger_pending.is_empty() || linger_shut_wr) {
            let mut off = 0usize;
            while off < linger_pending.len() {
                #[cfg(test)]
                if let Some(io) = &linger_test_io {
                    match io.try_write(&linger_pending[off..]) {
                        Ok(0) => {
                            off = linger_pending.len();
                            linger_shut_wr = false;
                            break;
                        }
                        Ok(n) => off += n,
                        Err(e) if e == errno::EAGAIN => break,
                        Err(_) => {
                            off = linger_pending.len();
                            linger_shut_wr = false;
                            break;
                        }
                    }
                    continue;
                }
                match net::send(&s.handle, &linger_pending[off..], send_flags()) {
                    Ok(0) => {
                        off = linger_pending.len();
                        linger_shut_wr = false;
                        break;
                    }
                    Ok(n) => off += n,
                    Err(Errno::AGAIN) => break,
                    Err(Errno::INTR) => continue,
                    Err(_) => {
                        off = linger_pending.len();
                        linger_shut_wr = false;
                        break;
                    }
                }
            }
            if off < linger_pending.len() {
                #[cfg(not(loom))]
                self.linger_worker.enqueue(LingerItem {
                    handle: Arc::clone(&s.handle),
                    #[cfg(test)]
                    test_io: linger_test_io,
                    pending: linger_pending,
                    off,
                    shut_wr: linger_shut_wr,
                    deadline: std::time::Instant::now() + Duration::from_secs(30),
                    epoch: self.table.epoch.clone(),
                    born: s.born,
                    _op: self.table.op_guard(),
                    _slot: self.table.linger_slot_guard(),
                });
            } else if linger_shut_wr {
                #[cfg(test)]
                if let Some(io) = &linger_test_io {
                    let _ = io.shutdown_write();
                } else {
                    let _ = net::shutdown(&s.handle, Shutdown::Write);
                }
                #[cfg(not(test))]
                {
                    let _ = net::shutdown(&s.handle, Shutdown::Write);
                }
            }
        }
    }

    pub(crate) fn detach_all_rings(&self) {
        #[cfg(not(loom))]
        self.linger_worker.clear();
        for (_, sock) in self.table.all() {
            let mut s = lock(&sock);
            self.detach_socket_ring_locked(&mut s, false);
        }
        {
            let mut active = self.bound_rings.lock().unwrap_or_else(|e| e.into_inner());
            active.clear();
            self.bound_ring_count.store(0, Ordering::Release);
        }
        self.ack_all_ring_irqs();
        self.waiter.wake();
        self.ring_waker.wake();
    }

    fn stream_ring_bind_inner(
        &self,
        fd: i32,
        ring_gpa: u64,
        ring_len: u32,
        #[cfg(test)] test_io: Option<std::sync::Arc<dyn TestStreamIo>>,
    ) -> Res<()> {
        let _op = self.table.op_guard();
        if usize::try_from(ring_len) != Ok(HOSTSOCK_RING_BYTES)
            || ring_gpa & RING_PAGE_ALIGN_MASK != 0
        {
            return Err(errno::EINVAL);
        }
        let Some(scratch) = self.user_scratch() else {
            return Err(errno::EAGAIN);
        };
        let Some((scratch_base_gpa, arena_scratch_offset)) = scratch.user_scratch_gpa_bounds()
        else {
            return Err(errno::EAGAIN);
        };
        if arena_scratch_offset == 0 {
            return Err(errno::EOPNOTSUPP);
        }
        let rel_gpa = ring_gpa
            .checked_sub(scratch_base_gpa)
            .ok_or(errno::EINVAL)?;
        let offset = usize::try_from(rel_gpa).map_err(|_| errno::EINVAL)?;
        let end = offset
            .checked_add(HOSTSOCK_RING_BYTES)
            .ok_or(errno::EINVAL)?;
        if end > arena_scratch_offset {
            return Err(errno::EINVAL);
        }

        let sock = self.table.get(fd)?;
        let mut s = lock(&sock);
        if s.revoked() {
            return Err(errno::EBADF);
        }
        let standard_tcp = !s.meta.udp
            && !s.meta.listening
            && s.meta
                .origin
                .is_none_or(|(_, p)| p.is_none_or(|p| p == net::ipproto::TCP));
        if !standard_tcp {
            return Err(errno::EINVAL);
        }
        if s.abandoned_ring_stream {
            return Err(errno::EPROTO);
        }
        // Reject unconfirmed non-blocking `connect(-EINPROGRESS)`.
        if s.meta.connecting {
            return Err(errno::EINPROGRESS);
        }
        // Keep DNS-over-TCP connections to port 53 on `net_send` so per-message
        // `allows_query` inspection cannot be bypassed, including across
        // `set_network_policy`.
        if s.meta.peer.is_some_and(|p| p.port() == 53) {
            return Err(errno::EACCES);
        }
        #[cfg(test)]
        let connected =
            test_io.is_some() || net::getpeername(&s.handle).map_err(from_rustix)?.is_some();
        #[cfg(not(test))]
        let connected = net::getpeername(&s.handle).map_err(from_rustix)?.is_some();
        if !connected {
            return Err(errno::ENOTCONN);
        }
        if s.stream_ring.is_some() {
            return Err(errno::EBUSY);
        }

        {
            let mut active = self.bound_rings.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((&prev_off, _)) = active.range(..=offset).next_back()
                && prev_off + HOSTSOCK_RING_BYTES > offset
            {
                return Err(errno::EINVAL);
            }
            if let Some((&next_off, _)) = active
                .range((
                    std::ops::Bound::Excluded(offset),
                    std::ops::Bound::Unbounded,
                ))
                .next()
                && end > next_off
            {
                return Err(errno::EINVAL);
            }
            let mut created: Option<StreamRing> = None;
            let accessed = scratch.with_user_scratch(offset, HOSTSOCK_RING_BYTES, &mut |mem| {
                created = Some(StreamRing::validate_and_create(
                    offset,
                    #[cfg(test)]
                    test_io.clone(),
                    mem,
                )?);
                Ok(())
            })?;
            if !accessed {
                return Err(errno::EAGAIN);
            }
            let ring = created.ok_or(errno::EINVAL)?;
            active.insert(offset, fd);
            self.bound_ring_count.store(active.len(), Ordering::Release);
            s.stream_ring = Some(ring);
        }

        #[cfg(not(loom))]
        if let Some(handle) = self.reactor_runtime.get() {
            let _enter = handle.enter();
            let _ = s.register(handle.id());
        }

        let _ = self.pump_socket_locked(
            &mut s,
            #[cfg(not(loom))]
            None,
            #[cfg(not(loom))]
            None,
            true,
            0,
        );
        drop(s);
        self.ring_waker.wake();
        self.waiter.wake();
        Ok(())
    }

    pub(crate) fn stream_ring_bind(&self, fd: i32, ring_gpa: u64, ring_len: u32) -> Res<()> {
        self.stream_ring_bind_inner(
            fd,
            ring_gpa,
            ring_len,
            #[cfg(test)]
            None,
        )
    }

    pub(crate) fn stream_ring_unbind(&self, fd: i32) -> Res<()> {
        let _op = self.table.op_guard();
        let sock = self.table.get(fd)?;
        let mut s = lock(&sock);
        if s.revoked() {
            return Err(errno::EBADF);
        }
        if s.stream_ring.is_none() {
            return Err(errno::EINVAL);
        }
        self.detach_socket_ring_locked(&mut s, true);
        drop(s);
        self.waiter.wake();
        self.ring_waker.wake();
        Ok(())
    }

    pub(crate) fn stream_kick(&self, fd: i32) -> Res<()> {
        let _op = self.table.op_guard();
        let sock = self.table.get(fd)?;
        let mut s = lock(&sock);
        if s.revoked() {
            return Err(errno::EBADF);
        }
        if s.stream_ring.is_none() {
            return Err(errno::EINVAL);
        }
        // Perform a single immediate non-blocking TX/RX pump on the exiting
        // vCPU thread while `Mutex<Socket>` is already held.  When
        // `hl-smp-reactor` is actively polling (`reactor_step_active == true`),
        // also arm the `100 µs` hot-poll window and retain `OFF_HOST_TX_ACTIVE = 1`
        // so subsequent ping-pong request/response turns complete without VM exits.
        let active_step = self.reactor_step_active.load(Ordering::Acquire);
        if active_step {
            // Wake `hl-smp-reactor` before `net::send` so OS `kevent`/`epoll`
            // thread wakeup overlaps with the synchronous TX pump; by the time
            // `stream_kick` returns to the guest, the reactor is already awake
            // in its `100 µs` hot-poll loop.
            if let Some(ring) = s.stream_ring.as_mut() {
                ring.arm_hot(std::time::Instant::now());
            }
            self.ring_waker.wake();
        } else if let Some(ring) = s.stream_ring.as_mut() {
            ring.hot_until = None;
        }
        let _ = self.pump_socket_locked_with_mode(
            &mut s,
            #[cfg(not(loom))]
            None,
            #[cfg(not(loom))]
            None,
            active_step,
            active_step,
            active_step,
            true,
            0,
        )?;
        drop(s);
        self.ring_waker.wake();
        Ok(())
    }

    #[cfg(loom)]
    fn socket_io<'a>(&self, _entry: &'a mut Socket, _fd: i32) -> Res<Option<&'a AsyncSocketIo>> {
        Ok(None)
    }

    #[cfg(not(loom))]
    fn socket_io<'a>(&self, entry: &'a mut Socket, fd: i32) -> Res<Option<&'a AsyncSocketIo>> {
        // Boot, submit and restore can enter the guest outside a runtime.
        // They do immediate I/O only; queued futures wait for the next step.
        // On SMP sandboxes, bind every vCPU's non-blocking Tokio I/O to the
        // dedicated reactor runtime so APs clear cached readiness and BSP
        // never replaces the reactor's AsyncSocket registration.
        let (runtime_id, _enter_guard) = if let Some(handle) = self.reactor_runtime.get() {
            (handle.id(), Some(handle.enter()))
        } else {
            let Ok(runtime) = tokio::runtime::Handle::try_current() else {
                return Ok(None);
            };
            (runtime.id(), None)
        };
        let meta = entry.meta;
        let protocol = if meta.udp {
            net::ipproto::UDP
        } else {
            net::ipproto::TCP
        };
        let standard = meta
            .origin
            .is_none_or(|(_, p)| p.is_none_or(|p| p == protocol));
        // Keep fresh/unbound sockets and non-TCP/UDP protocols on the syscall
        // path. In particular, reactor registration must not precede UDP's
        // implicit bind on its first send.
        let established =
            meta.peer.is_some() || (meta.udp && meta.bound.is_some()) || meta.origin.is_none();
        if !standard || meta.listening || (!established && entry.registration.is_none()) {
            return Ok(None);
        }
        let socket = entry.register(runtime_id).map_err(|error| {
            tracing::warn!(%error, fd, "cannot register socket for asynchronous I/O");
            errno::from_io(&error)
        })?;
        Ok(Some(&socket.io))
    }

    /// Outbound policy (TCP connect, UDP send/sendto).
    fn allow_outbound(&self, addr: &SocketAddr, udp: bool) -> Res<()> {
        let Some(policy) = self.policy() else {
            return Err(errno::EACCES);
        };
        let allowed = match policy.allows_now(addr, udp) {
            Some(allowed) => allowed,
            None => {
                tracing::warn!("legacy network call cannot defer a block-list lookup");
                return Err(errno::EOPNOTSUPP);
            }
        };
        if allowed { Ok(()) } else { Err(errno::EACCES) }
    }

    /// Authorizes and performs one network call on `sock`, the exact
    /// socket the guest named, not whatever the number names later.
    ///
    /// `check` holds any further verdict (a DNS question's name) and `io`
    /// only the I/O.  When the policy's answer may take a while (an
    /// embedder's filter, or a name lookup), or an earlier call on this
    /// socket is still waiting on its own, the call becomes a pending
    /// reply: verdicts run off the batch function's lock and with no
    /// socket lock held; calls on one socket then do their I/O in the
    /// order they were submitted, and a call cancelled before then does
    /// none.  A call already submitted when the guest closes the number
    /// still runs, as it would have inline; the sandbox dropping or
    /// resetting revokes them all.
    fn authorized_reply<T: Send + 'static>(
        self: &Arc<Self>,
        sock: &SocketRef,
        dest: Option<(SocketAddr, bool)>,
        slow_check: bool,
        inbox: &Arc<crate::async_calls::InboxMutex>,
        check: impl FnOnce(&Self, &Arc<NetworkPolicy>) -> Res<T> + Send + 'static,
        io: impl FnOnce(&Self, &SocketRef, T) -> i32 + Send + 'static,
    ) -> Vec<u8> {
        let Some(policy) = self.policy() else {
            return int_reply(-errno::EACCES);
        };
        let turn = lock(sock).turn.clone();
        let filter = matches!(&*policy, NetworkPolicy::Filter(_));
        let immediate = match dest {
            None => Some(true),
            Some((addr, udp)) if !filter => policy.allows_now(&addr, udp),
            _ => None,
        };
        // A verdict that may ask the embedder is never taken inline.
        let slow = filter && (dest.is_some() || slow_check);
        if let (Some(allowed), true, false) = (immediate, turn.idle(), slow) {
            return int_reply(match allowed {
                false => -errno::EACCES,
                true => match check(self, &policy) {
                    Err(e) => -e,
                    Ok(ctx) => io(self, sock, ctx),
                },
            });
        }
        let ticket = TurnTicket::new(turn, self.table.op_guard());
        let net = self.clone();
        let sock = sock.clone();
        let reply = async move {
            let still_current = |net: &Self, p: &Arc<NetworkPolicy>| {
                net.policy().is_some_and(|cur| Arc::ptr_eq(&cur, p))
            };
            // A policy replaced before the lookup starts or while it runs
            // is not the one to obey: refuse, and let the guest try again
            // under the new one.  Checking first spares a resolver slot
            // (of the process-wide few) for a lookup bound to be refused.
            let verdict: Result<T, i32> = if !still_current(&net, &policy) {
                Err(-errno::EACCES)
            } else if slow {
                // An embedder's filter runs arbitrary code: neither this
                // task nor the batch function waits on it.
                let worker = net.clone();
                let worker_policy = policy.clone();
                tokio::task::spawn_blocking(move || {
                    let allowed = match dest {
                        Some((addr, udp)) => worker_policy.allows_now(&addr, udp),
                        None => Some(true),
                    };
                    match allowed {
                        Some(true) => check(&worker, &worker_policy).map_err(|e| -e),
                        _ => Err(-errno::EACCES),
                    }
                })
                .await
                .unwrap_or(Err(-errno::EIO))
            } else {
                let allowed = match (immediate, dest) {
                    (Some(allowed), _) => allowed,
                    (None, Some((addr, udp))) => policy.allows_async(&addr, udp).await,
                    (None, None) => false,
                };
                if allowed && still_current(&net, &policy) {
                    check(&net, &policy).map_err(|e| -e)
                } else {
                    Err(-errno::EACCES)
                }
            };
            ticket.wait().await;
            int_reply(match verdict {
                Ok(ctx) if still_current(&net, &policy) => io(&net, &sock, ctx),
                Ok(_) => -errno::EACCES,
                Err(e) => e,
            })
        };
        match inbox.lock().unwrap().submit_reply(reply) {
            Ok(id) => crate::async_calls::pending_reply(id),
            Err(error) => {
                tracing::warn!(%error, "cannot queue network policy check");
                int_reply(-errno::ENOBUFS)
            }
        }
    }

    fn connect_reply(
        self: &Arc<Self>,
        fd: i32,
        addr: SocketAddr,
        inbox: &Arc<crate::async_calls::InboxMutex>,
    ) -> Vec<u8> {
        let sock = match self.table.get(fd) {
            Ok(sock) => sock,
            Err(e) => return int_reply(-e),
        };
        let meta = lock(&sock).meta;
        if !meta.udp {
            return self.authorized_reply(
                &sock,
                Some((addr, false)),
                false,
                inbox,
                |_, _| Ok(()),
                move |net, sock, ()| ret(net.connect_on(fd, sock, addr), |()| 0),
            );
        }
        // UDP connect sends nothing and consults no policy: the
        // destination is checked at each send.
        int_reply(ret(self.connect_on(fd, &sock, addr), |()| 0))
    }

    fn send_reply(
        self: &Arc<Self>,
        fd: i32,
        data: Vec<u8>,
        inbox: &Arc<crate::async_calls::InboxMutex>,
    ) -> Vec<u8> {
        let sock = match self.table.get(fd) {
            Ok(sock) => sock,
            Err(e) => return int_reply(-e),
        };
        let meta = lock(&sock).meta;
        let data = Arc::new(data);
        let checked = data.clone();
        let dest = meta.peer.filter(|_| meta.udp).map(|peer| (peer, true));
        let to_dns = meta.peer.is_some_and(|p| p.port() == 53);
        let slow_check = dest.is_some() || to_dns;
        self.authorized_reply(
            &sock,
            dest,
            slow_check,
            inbox,
            move |_, policy| Self::question_policy_for(policy, to_dns, &checked, meta.udp),
            move |net, sock, asked| {
                ret(net.send_on(fd, sock, &data, meta, asked), |sent| {
                    sent as i32
                })
            },
        )
    }

    fn sendto_reply(
        self: &Arc<Self>,
        fd: i32,
        data: Vec<u8>,
        addr: SocketAddr,
        inbox: &Arc<crate::async_calls::InboxMutex>,
    ) -> Vec<u8> {
        let sock = match self.table.get(fd) {
            Ok(sock) => sock,
            Err(e) => return int_reply(-e),
        };
        let meta = lock(&sock).meta;
        if !meta.udp {
            return self.send_reply(fd, data, inbox);
        }
        let data = Arc::new(data);
        let checked = data.clone();
        self.authorized_reply(
            &sock,
            Some((addr, true)),
            true,
            inbox,
            move |_, policy| Self::question_policy_for(policy, addr.port() == 53, &checked, true),
            move |net, sock, asked| {
                ret(net.sendto_on(fd, sock, &data, addr, asked), |sent| {
                    sent as i32
                })
            },
        )
    }

    /// Inbound policy (bind).  Ephemeral binds (port 0) are always
    /// allowed; any other port must be listed, whether the guest means to
    /// listen on it or to connect from it, so a guest given no ports can
    /// serve only on a port the host picks, as `--port` and
    /// `SandboxBuilder::listen_ports` promise.
    fn allow_bind(&self, addr: &SocketAddr) -> Res<()> {
        if addr.port() == 0 {
            return Ok(());
        }
        match &self.listen_ports {
            Some(lp) if lp.allows(addr.port()) => Ok(()),
            _ => Err(errno::EACCES),
        }
    }

    fn socket(&self, family: i32, ty: i32, proto: i32) -> Res<i32> {
        if self.policy.is_none() {
            return Err(errno::EACCES);
        }
        let af = match family {
            AF_INET => AddressFamily::INET,
            AF_INET6 => AddressFamily::INET6,
            _ => return Err(errno::EAFNOSUPPORT),
        };
        // The low byte is the type; the upper bits (SOCK_NONBLOCK,
        // SOCK_CLOEXEC) are guest-side concerns.
        let ty = match ty & 0xff {
            SOCK_STREAM => SocketType::STREAM,
            SOCK_DGRAM => SocketType::DGRAM,
            _ => return Err(errno::EPROTONOSUPPORT),
        };
        // Forward the protocol so the OS validates the (type, protocol)
        // pair and e.g. ICMP datagram sockets stay ICMP.
        let proto = match u32::try_from(proto) {
            Ok(0) => None,
            Ok(p) => NonZeroU32::new(p).map(Protocol::from_raw),
            Err(_) => return Err(errno::EINVAL),
        };
        let sock = net::socket_with(af, ty, socket_flags(), proto).map_err(from_rustix)?;
        #[cfg(target_vendor = "apple")]
        apple_socket_setup(&sock)?;
        rustix::io::ioctl_fionbio(&sock, true).map_err(from_rustix)?;
        // Linux AF_INET6 sockets are dual-stack by default; Windows's are
        // v6-only.  Give the guest the Linux default (it can still opt in).
        #[cfg(windows)]
        if af == AddressFamily::INET6 {
            let _ = sockopt::set_ipv6_v6only(&sock, false);
        }
        self.table
            .insert(sock, ty == SocketType::DGRAM, Some((af, proto)))
    }

    /// Under a listen redirect, a stream socket is not bound where the
    /// guest asks: the host cannot tell a listener from a client choosing
    /// its source address until `listen` or `connect`, so the address is
    /// only recorded (and `ListenPorts` checked) here.  `listen` binds the
    /// host socket at the redirect address, on a port the host picks;
    /// `connect` binds it where the guest asked.  A bind to port 0 is how
    /// a server asks for any port, and the guest may ask which before it
    /// listens, so it is bound at the redirect address at once, and the
    /// guest is told the port the host got, or the next one if another of
    /// its sockets goes by that one ([`SocketTable::guest_port_for`]).
    /// `getsockname` gives the guest the address it bound, and
    /// [`Self::listen_addr`] the embedder the host's.  Datagram sockets are
    /// bound where the guest asks.
    fn bind(&self, fd: i32, addr: SocketAddr) -> Res<()> {
        self.allow_bind(&addr)?;
        let sock = self.table.get(fd)?;
        // Taken before any socket lock: `guest_port_taken` snapshots the map
        // and locks other sockets one at a time, with no socket lock nested
        // across `SocketTable::inner` or another socket.
        let unique = self.listen_redirect.map(|_| {
            self.redirect_binds
                .lock()
                .unwrap_or_else(|e| e.into_inner())
        });
        if let Some(redirect) = self.listen_redirect
            && !lock(&sock).meta.udp
        {
            let _unique = unique;
            return self.bind_redirected(&sock, fd, addr, redirect);
        }
        drop(unique);
        let mut s = lock(&sock);
        net::bind(&s.handle, &addr).map_err(from_rustix)?;
        s.meta.bound = Some(addr);
        s.registration = None;
        self.waiter.wake();
        Ok(())
    }

    /// [`Self::bind`] of a stream socket under a listen redirect.
    fn bind_redirected(
        &self,
        sock: &SocketRef,
        fd: i32,
        addr: SocketAddr,
        redirect: IpAddr,
    ) -> Res<()> {
        let s = lock(sock);
        if s.revoked() {
            return Err(errno::EBADF);
        }
        let meta = s.meta;
        // An accepted connection, or a socket bound already (by an earlier
        // bind, or by a connect): Linux refuses to bind it again.
        let Some((af, _)) = meta.origin else {
            return Err(errno::EINVAL);
        };
        if meta.guest.is_some() || local_port(&s.handle) != 0 {
            return Err(errno::EINVAL);
        }
        // What the host would refuse at a bind that is not made yet.
        match (af == AddressFamily::INET6, addr) {
            (false, SocketAddr::V6(_)) => return Err(errno::EAFNOSUPPORT),
            (true, SocketAddr::V4(_)) => return Err(errno::EINVAL),
            _ => {}
        }
        if addr.port() == 0 {
            let port = s.bind_at_redirect(af, redirect)?;
            drop(s);
            let guest_port = self.table.guest_port_for(fd, port);
            let mut s = lock(sock);
            if s.revoked() {
                return Err(errno::EBADF);
            }
            s.meta.guest = Some(GuestBind {
                addr: SocketAddr::new(addr.ip(), guest_port),
                host_bound: true,
            });
            return Ok(());
        }
        drop(s);
        if self.table.guest_port_taken(fd, addr.port()) {
            return Err(errno::EADDRINUSE);
        }
        let mut s = lock(sock);
        if s.revoked() {
            return Err(errno::EBADF);
        }
        if s.meta.guest.is_some() || local_port(&s.handle) != 0 {
            return Err(errno::EINVAL);
        }
        s.meta.guest = Some(GuestBind {
            addr,
            host_bound: false,
        });
        Ok(())
    }

    fn listen(&self, fd: i32, backlog: i32) -> Res<()> {
        let sock = self.table.get(fd)?;
        // Acquire `redirect_binds` before any per-socket lock so
        // `redirect_listener` can drop `s` across `guest_port_for` without
        // racing another redirected bind/listen or nesting socket locks.
        let _unique = self.listen_redirect.map(|_| {
            self.redirect_binds
                .lock()
                .unwrap_or_else(|e| e.into_inner())
        });
        if let Some(redirect) = self.listen_redirect {
            self.redirect_listener(&sock, fd, redirect)?;
        }
        let mut s = lock(&sock);
        if s.revoked() {
            return Err(errno::EBADF);
        }
        net::listen(&s.handle, backlog).map_err(from_rustix)?;
        if !s.meta.listening {
            s.registration = None;
            s.meta.listening = true;
            self.waiter.wake();
        }
        Ok(())
    }

    /// Under a listen redirect, bind a stream socket about to listen at
    /// the redirect address, if it is not bound yet: one the guest bound
    /// to a port of its choosing (which the guest keeps seeing), or one
    /// it never bound, which Linux gives a port of its own at `listen`
    /// (the port the host picks, named as for a bind to port 0).
    fn redirect_listener(&self, sock: &SocketRef, fd: i32, redirect: IpAddr) -> Res<()> {
        let mut s = lock(sock);
        if s.revoked() {
            return Err(errno::EBADF);
        }
        let meta = s.meta;
        // A datagram socket or an accepted connection: the host's listen
        // refuses it.
        let (false, Some((af, _))) = (meta.udp, meta.origin) else {
            return Ok(());
        };
        let guest = match meta.guest {
            Some(g) if g.host_bound => return Ok(()),
            Some(g) => {
                s.bind_at_redirect(af, redirect)?;
                g.addr
            }
            None => {
                // Bound by a connect, even one that failed, at the address
                // the guest chose for its source: not where a listener may
                // be, and not movable.
                if local_port(&s.handle) != 0 {
                    return Err(errno::EINVAL);
                }
                let port = s.bind_at_redirect(af, redirect)?;
                drop(s);
                let guest_port = self.table.guest_port_for(fd, port);
                let any: IpAddr = if af == AddressFamily::INET6 {
                    Ipv6Addr::UNSPECIFIED.into()
                } else {
                    Ipv4Addr::UNSPECIFIED.into()
                };
                s = lock(sock);
                if s.revoked() {
                    return Err(errno::EBADF);
                }
                SocketAddr::new(any, guest_port)
            }
        };
        s.meta.guest = Some(GuestBind {
            addr: guest,
            host_bound: true,
        });
        Ok(())
    }

    fn accept(&self, fd: i32) -> Res<(i32, Option<SocketAddr>)> {
        let sock = self.table.get(fd)?;
        let mut s = lock(&sock);
        let buffered = s.registration.as_mut().and_then(AsyncSocket::take_accepted);
        let (conn, peer) = match buffered {
            Some(accepted) => accepted.map_err(|e| errno::from_io(&e))?,
            None => {
                let (conn, peer) =
                    net::acceptfrom_with(&s.handle, socket_flags()).map_err(from_rustix)?;
                (conn, peer.and_then(|a| SocketAddr::try_from(a).ok()))
            }
        };
        #[cfg(target_vendor = "apple")]
        apple_socket_setup(&conn)?;
        rustix::io::ioctl_fionbio(&conn, true).map_err(from_rustix)?;
        // A connection to a redirected listener is on the guest's port, at
        // the address the guest bound, or, if it bound the unspecified
        // address, at the one the host accepted it on, as on Linux.
        let guest = match s.meta.guest {
            Some(g) => {
                let local = net::getsockname(&conn).map_err(from_rustix)?;
                let local = SocketAddr::try_from(local).map_err(|_| errno::EAFNOSUPPORT)?;
                let ip = if g.addr.ip().is_unspecified() {
                    local.ip()
                } else {
                    g.addr.ip()
                };
                Some(GuestBind {
                    addr: SocketAddr::new(ip, g.addr.port()),
                    host_bound: true,
                })
            }
            None => None,
        };
        // Drop the listener's per-socket lock before acquiring the map write
        // lock in `insert` so `SocketTable::inner` and `Mutex<Socket>` are
        // never nested in either direction.
        drop(s);
        // No peer is recorded: only a socket the guest itself aimed at port
        // 53 carries its DNS questions, and a remote client may pick any
        // source port, 53 included.
        let conn = self.table.insert(conn, false, None)?;
        let accepted = self.table.get(conn)?;
        lock(&accepted).meta.guest = guest;
        Ok((conn, peer))
    }

    /// Starts the handshake and returns at once: `EINPROGRESS` while it
    /// is under way, as a non-blocking connect(2) does.  The guest's
    /// socket layer then parks its thread on writability, which the
    /// inter-step wait watches (see [`Self::poll`]), and reads the outcome
    /// through `SO_ERROR`.  Waiting here instead held the vCPU and the
    /// embedder's thread for as long as the peer took: up to the OS's SYN
    /// retry timeout, about two minutes on Linux.
    fn connect(&self, fd: i32, addr: SocketAddr) -> Res<()> {
        let meta = self.table.meta(fd)?;
        // UDP connect sends nothing.  libc also uses it to discover address
        // families and source addresses; check its destination at each send.
        if !meta.udp {
            self.allow_outbound(&addr, false)?;
        }
        self.connect_allowed(fd, addr)
    }

    fn connect_allowed(&self, fd: i32, addr: SocketAddr) -> Res<()> {
        let sock = self.table.get(fd)?;
        self.connect_on(fd, &sock, addr)
    }

    fn connect_on(&self, _fd: i32, sock: &SocketRef, addr: SocketAddr) -> Res<()> {
        let mut s = lock(sock);
        if s.revoked() {
            return Err(errno::EBADF);
        }
        #[cfg(target_vendor = "apple")]
        let meta = s.meta;
        {
            let sock = &s.handle;
            // Linux answers a second connect on a connected stream socket
            // with EISCONN; say so here, since nothing calls connect(2)
            // again on the host socket to make the OS observe the
            // established state.
            if sockopt::socket_type(sock) == Ok(SocketType::STREAM)
                && net::getpeername(sock).is_ok_and(|p| p.is_some())
            {
                return Err(errno::EISCONN);
            }
        }
        // A client that chose its source address under a listen redirect
        // (see `bind`): it is bound now, where it asked.
        if let Some(g) = s.meta.guest
            && !g.host_bound
        {
            net::bind(&s.handle, &g.addr).map_err(from_rustix)?;
            s.meta.guest = None;
            s.meta.bound = Some(g.addr);
        }
        // Linux lets a datagram socket be connected again, to a new peer;
        // macOS answers EISCONN, so a fresh socket takes the new peer.
        #[cfg(target_vendor = "apple")]
        if meta.udp && meta.peer.is_some() {
            let result = s.reconnect(addr);
            self.waiter.wake();
            return result;
        }
        let r = match net::connect(&s.handle, &addr) {
            Ok(()) => Ok(()),
            Err(Errno::INPROGRESS) | Err(Errno::WOULDBLOCK) => Err(errno::EINPROGRESS),
            Err(e) => Err(from_rustix(e)),
        };
        // Later sends on this socket go to `addr`: for a UDP socket aimed
        // at port 53 they are DNS questions, checked by name in `send`.  A
        // connect that failed leaves the socket's association as it was.
        if r.is_ok() || r == Err(errno::EINPROGRESS) {
            s.meta.peer = Some(addr);
            s.meta.connecting = r == Err(errno::EINPROGRESS);
            // Winsock address context on a duplicated handle can predate
            // connect. Recreate the reactor handle after the state change.
            s.registration = None;
            self.waiter.wake();
            // An outbound connection's source address is the host's, not
            // the wildcard the guest bound before it.
            s.meta.guest = None;
        } else {
            s.meta.connecting = false;
        }
        r
    }

    /// `connect(2)` with `AF_UNSPEC`: dissolve a datagram socket's
    /// association, so a later `send` needs an address again and the next
    /// connect picks a source address of its destination's family.  glibc's
    /// `getaddrinfo` relies on it to probe every candidate through one IPv6
    /// socket.  A stream socket has no association to dissolve this way.
    fn disconnect(&self, fd: i32) -> Res<()> {
        let sock = self.table.get(fd)?;
        let mut s = lock(&sock);
        {
            let sock = &s.handle;
            if sockopt::socket_type(sock) != Ok(SocketType::DGRAM) {
                return Err(errno::EOPNOTSUPP);
            }
            #[cfg(not(target_vendor = "apple"))]
            net::connect_unspec(sock).map_err(from_rustix)?;
        }
        #[cfg(target_vendor = "apple")]
        {
            let result = s.renew();
            self.waiter.wake();
            result?;
        }
        s.meta.peer = None;
        s.registration = None;
        self.waiter.wake();
        Ok(())
    }

    fn send(&self, fd: i32, data: &[u8]) -> Res<usize> {
        // A DNS question on a socket connected to port 53: the name is
        // checked here, where it still is one (see `NetworkPolicy::allows_query`),
        // with the table unlocked, as the check may ask the embedder's filter.
        let meta = self.table.meta(fd)?;
        if meta.udp
            && let Some(peer) = meta.peer
        {
            self.allow_outbound(&peer, true)?;
        }
        self.send_allowed(fd, data, meta)
    }

    /// For a message bound for port 53, the policy that lets its DNS
    /// question out, or `EACCES`; `None` for anything else.  This may ask
    /// the embedder's filter, so it is never called under a lock.
    fn question_policy_for(
        policy: &Arc<NetworkPolicy>,
        to_dns: bool,
        data: &[u8],
        udp: bool,
    ) -> Res<Option<Arc<NetworkPolicy>>> {
        if !to_dns {
            return Ok(None);
        }
        if policy.allows_query(dns_message(data, udp)) {
            Ok(Some(policy.clone()))
        } else {
            Err(errno::EACCES)
        }
    }

    fn question_policy(
        &self,
        to_dns: bool,
        data: &[u8],
        udp: bool,
    ) -> Res<Option<Arc<NetworkPolicy>>> {
        if !to_dns {
            return Ok(None);
        }
        let policy = self.policy().ok_or(errno::EACCES)?;
        Self::question_policy_for(&policy, true, data, udp)
    }

    fn send_allowed(&self, fd: i32, data: &[u8], meta: SockMeta) -> Res<usize> {
        let asked =
            self.question_policy(meta.peer.is_some_and(|p| p.port() == 53), data, meta.udp)?;
        let sock = self.table.get(fd)?;
        self.send_on(fd, &sock, data, meta, asked)
    }

    fn send_on(
        &self,
        fd: i32,
        sock: &SocketRef,
        data: &[u8],
        meta: SockMeta,
        asked: Option<Arc<NetworkPolicy>>,
    ) -> Res<usize> {
        let mut s = lock(sock);
        if s.revoked() {
            return Err(errno::EBADF);
        }
        // Checked for the peer it had then; one connected since is not.
        if s.meta.peer != meta.peer {
            return Err(errno::EACCES);
        }
        if s.stream_ring.is_some() {
            return Err(errno::EBUSY);
        }
        if s.abandoned_ring_stream {
            return Err(errno::EPROTO);
        }
        let result = match self.socket_io(&mut s, fd)? {
            Some(AsyncSocketIo::Stream(io)) => Some(io.try_write(data)),
            Some(AsyncSocketIo::Datagram(io)) => Some(io.try_send(data)),
            _ => None,
        };
        let r = immediate_io(result, || {
            net::send(&s.handle, data, send_flags()).map_err(from_rustix)
        });
        if r.is_ok() {
            s.meta.connecting = false;
        }
        s.note_send(&r);
        // Only a question that went out: one that failed to send has no
        // answer coming.
        if let (Some(policy), Ok(_)) = (asked, &r)
            && meta.udp
            && let Some(id) = dns_id(data)
        {
            s.questions.ask(id, policy);
        }
        drop(s);
        self.waiter.wake();
        r
    }

    fn sendto(&self, fd: i32, data: &[u8], addr: SocketAddr) -> Res<usize> {
        let udp = self.table.meta(fd)?.udp;
        // A stream socket sends to its peer whatever address sendto names
        // (Linux and Windows ignore it), so checking `addr` would check the
        // wrong destination: a guest connected to a resolver on port 53
        // could name an allowed address and send anything there.  The peer
        // was checked at the TCP connect; `send` checks a DNS question to it.
        if !udp {
            return self.send(fd, data);
        }
        self.allow_outbound(&addr, udp)?;
        self.sendto_allowed(fd, data, addr)
    }

    fn sendto_allowed(&self, fd: i32, data: &[u8], addr: SocketAddr) -> Res<usize> {
        let sock = self.table.get(fd)?;
        let udp = lock(&sock).meta.udp;
        // A DNS question sent unconnected: the same name check as `send`.
        let asked = self.question_policy(addr.port() == 53, data, udp)?;
        self.sendto_on(fd, &sock, data, addr, asked)
    }

    fn sendto_on(
        &self,
        fd: i32,
        sock: &SocketRef,
        data: &[u8],
        addr: SocketAddr,
        asked: Option<Arc<NetworkPolicy>>,
    ) -> Res<usize> {
        let mut s = lock(sock);
        if s.revoked() {
            return Err(errno::EBADF);
        }
        let udp = s.meta.udp;
        // macOS refuses sendto() on a connected socket (EISCONN) even to its
        // own peer, which Linux accepts.
        #[cfg(target_vendor = "apple")]
        {
            let meta = s.meta;
            if udp && meta.peer == Some(addr) {
                drop(s);
                return self.send_on(fd, sock, data, meta, asked);
            }
        }
        let result = if udp {
            match self.socket_io(&mut s, fd)? {
                Some(AsyncSocketIo::Datagram(io)) => Some(io.try_send_to(data, addr)),
                _ => None,
            }
        } else {
            None
        };
        let r = immediate_io(result, || {
            net::sendto(&s.handle, data, send_flags(), &addr).map_err(from_rustix)
        });
        s.note_send(&r);
        if let (Some(policy), Ok(_)) = (asked, &r)
            && udp
            && let Some(id) = dns_id(data)
        {
            s.questions.ask(id, policy);
        }
        drop(s);
        self.waiter.wake();
        r
    }

    /// Receive up to `len` bytes plus the source address when the
    /// socket has one (datagrams).  `len` is capped at what one host
    /// call can carry back besides the reply's length and address
    /// ([`RECVFROM_HDR`]); the guest asks for at most that anyway.
    fn recvfrom(&self, fd: i32, len: usize) -> Res<(Vec<u8>, Option<SocketAddr>)> {
        let mut buf = vec![0u8; len.min(HOST_CALL_MAX - RECVFROM_HDR)];
        let sock = self.table.get(fd)?;
        let mut s = lock(&sock);
        if s.revoked() {
            return Err(errno::EBADF);
        }
        if s.stream_ring.is_some() {
            return Err(errno::EBUSY);
        }
        if s.abandoned_ring_stream {
            return Err(errno::EPROTO);
        }
        let result = match self.socket_io(&mut s, fd)? {
            Some(AsyncSocketIo::Stream(io)) => Some(io.try_read(&mut buf).map(|n| (n, None))),
            Some(AsyncSocketIo::Datagram(io)) => {
                Some(io.try_recv_from(&mut buf).map(|(n, from)| (n, Some(from))))
            }
            _ => None,
        };
        let handle = &s.handle;
        let result = immediate_io(result, || {
            net::recvfrom(handle, &mut buf[..], RecvFlags::empty())
                .map(|(n, _, from)| (n, from.and_then(|a| SocketAddr::try_from(a).ok())))
                .map_err(from_rustix)
        });
        let (n, from) = match result {
            Ok(r) => r,
            // Windows surfaces an earlier ICMP "port unreachable" on a UDP
            // socket as a reset.  Linux reports that as ECONNREFUSED on a
            // connected socket and not at all on an unconnected one.
            #[cfg(windows)]
            Err(errno::ECONNRESET)
                if sockopt::socket_type(handle).is_ok_and(|t| t == SocketType::DGRAM) =>
            {
                return Err(match net::getpeername(handle) {
                    Ok(Some(_)) => errno::ECONNREFUSED,
                    _ => errno::EAGAIN,
                });
            }
            Err(e) => return Err(e),
        };
        drop(s);
        buf.truncate(n);
        // Only questions to port 53 are recorded, so only a datagram from
        // there may use one up.
        if let Some(src) = from
            && src.port() == 53
            && let Some(id) = dns_id(&buf)
        {
            let asked = self.answered(fd, id);
            self.learn_answer(asked, src, &buf);
        }
        Ok((buf, from))
    }

    /// The policy an answer with this ID, read from `fd`, may teach: the
    /// current one, if a question with that ID went out under it and under
    /// no other.
    fn answered(&self, fd: i32, id: u16) -> Option<Arc<NetworkPolicy>> {
        // The policy first: neither the table nor the socket is locked while
        // waiting on it.
        let current = self.policy()?;
        let sock = self.table.get(fd).ok()?;
        let mut s = lock(&sock);
        if s.revoked() {
            return None;
        }
        s.questions.answer(id, &current)
    }

    /// A DNS answer: under an allow list, the addresses it gives for a
    /// listed name are recorded, so the connect that follows is known; only
    /// by `asked`, the policy its question went out under, if still in
    /// force.
    fn learn_answer(&self, asked: Option<Arc<NetworkPolicy>>, from: SocketAddr, data: &[u8]) {
        if let (Some(asked), Some(policy)) = (asked, self.policy())
            && Arc::ptr_eq(&asked, &policy)
        {
            policy.learn_from_dns_answer(from, data);
        }
    }

    fn shutdown(&self, fd: i32, how: i32) -> Res<()> {
        let _op = self.table.op_guard();
        let how = match how {
            SHUT_RD => Shutdown::Read,
            SHUT_WR => Shutdown::Write,
            _ => Shutdown::Both,
        };
        let sock = self.table.get(fd)?;
        let mut s = lock(&sock);
        if s.revoked() {
            return Err(errno::EBADF);
        }
        let res = if s.stream_ring.is_some() {
            if matches!(how, Shutdown::Read | Shutdown::Both)
                && let Some(ring) = s.stream_ring.as_mut()
                && !ring.rx_eof_sent
            {
                ring.pending_rx_eof = true;
                ring.cached_flags |= CACHED_RX_READY | CACHED_RX_EOF;
            }
            if matches!(how, Shutdown::Write | Shutdown::Both) {
                let mut wrote_shut = false;
                if let Some(scratch) = self.user_scratch()
                    && let Some((ring_off, ring_len)) =
                        s.stream_ring.as_ref().map(|r| (r.offset, r.len))
                    && let Ok(true) = scratch.with_user_scratch(ring_off, ring_len, &mut |mem| {
                        mem.store_u32(OFF_TX_SHUTDOWN, 1, Ordering::SeqCst)
                    })
                {
                    wrote_shut = true;
                }
                if !wrote_shut
                    && let Some(ring) = s.stream_ring.as_mut()
                    && !ring.tx_shutdown_done
                {
                    ring.pending_tx_shutdown = true;
                }
            }
            let pumped = self
                .pump_socket_locked(
                    &mut s,
                    #[cfg(not(loom))]
                    None,
                    #[cfg(not(loom))]
                    None,
                    false,
                    0,
                )?
                .is_some();
            if matches!(how, Shutdown::Write | Shutdown::Both)
                && !pumped
                && let Some(ring) = s.stream_ring.as_mut()
                && !ring.tx_shutdown_done
                && !ring.poisoned
                && !ring.tx_err_sent
            {
                ring.pending_tx_shutdown = true;
            }
            let (tx_already_shut, tx_still_pending) =
                s.stream_ring.as_ref().map_or((false, false), |ring| {
                    let unpumped_write = matches!(how, Shutdown::Write | Shutdown::Both)
                        && (!pumped || ring.pending_tx_shutdown)
                        && !ring.tx_shutdown_done;
                    (
                        ring.tx_shutdown_done,
                        !ring.poisoned
                            && !ring.tx_err_sent
                            && (unpumped_write || ring.cached_flags & CACHED_TX_PENDING != 0),
                    )
                });
            if matches!(how, Shutdown::Write | Shutdown::Both) && tx_still_pending {
                s.linger_shut_wr = true;
            }
            let r = match (how, tx_already_shut || tx_still_pending) {
                (Shutdown::Write, true) => Ok(()),
                (Shutdown::Both, true) => match net::shutdown(&s.handle, Shutdown::Read) {
                    Ok(()) => Ok(()),
                    #[cfg(target_vendor = "apple")]
                    Err(Errno::NOTCONN) => Ok(()),
                    Err(e) => Err(from_rustix(e)),
                },
                (Shutdown::Read, true) => match net::shutdown(&s.handle, Shutdown::Read) {
                    Ok(()) => Ok(()),
                    #[cfg(target_vendor = "apple")]
                    Err(Errno::NOTCONN) => Ok(()),
                    Err(e) => Err(from_rustix(e)),
                },
                (op, false) => net::shutdown(&s.handle, op).map_err(from_rustix),
            };
            if r.is_ok()
                && !tx_still_pending
                && matches!(how, Shutdown::Write | Shutdown::Both)
                && let Some(ring) = s.stream_ring.as_mut()
            {
                ring.tx_shutdown_done = true;
                s.linger_shut_wr = false;
            }
            r
        } else {
            net::shutdown(&s.handle, how).map_err(from_rustix)
        };
        drop(s);
        self.waiter.wake();
        self.ring_waker.wake();
        res
    }

    fn close(&self, fd: i32) -> Res<()> {
        let _op = self.table.op_guard();
        let sock = self.table.remove(fd)?;
        {
            let mut s = lock(&sock);
            self.detach_socket_ring_locked(&mut s, true);
        }
        drop(sock);
        self.waiter.wake();
        self.ring_waker.wake();
        Ok(())
    }

    fn peer_addr(&self, fd: i32) -> Res<SocketAddr> {
        let sock = self.table.get(fd)?;
        let s = lock(&sock);
        // Setup operations use this handle; a reactor duplicate may have
        // older Winsock address context even though it shares the transport.
        net::getpeername(&s.handle)
            .map_err(from_rustix)?
            .and_then(|a| SocketAddr::try_from(a).ok())
            .ok_or(errno::ENOTCONN)
    }

    /// The socket's address: under a listen redirect, the one the guest
    /// bound rather than the host's.
    fn local_addr(&self, fd: i32) -> Res<SocketAddr> {
        let sock = self.table.get(fd)?;
        let s = lock(&sock);
        if let Some(g) = s.meta.guest {
            return Ok(g.addr);
        }
        let addr = net::getsockname(&s.handle).map_err(from_rustix)?;
        SocketAddr::try_from(addr).map_err(|_| errno::EAFNOSUPPORT)
    }

    /// Where the host listens for the guest's TCP listener on guest port
    /// `port`: under a listen redirect, the redirect address and the port
    /// the host picked; otherwise the address the guest bound.  A socket
    /// the guest bound to port 0 is known by the port it was told (see
    /// [`Self::bind`]).  `None` if no socket of the guest's listens on
    /// `port`.  Of two that do (no redirect, `SO_REUSEPORT` or different
    /// addresses), the first made.
    pub(crate) fn listen_addr(&self, port: u16) -> Option<SocketAddr> {
        let (_, host) = self
            .table
            .all()
            .into_iter()
            .filter_map(|(fd, socket)| {
                let socket = lock(&socket);
                if !socket.meta.listening {
                    return None;
                }
                let host = net::getsockname(&socket.handle).ok()?;
                let host = SocketAddr::try_from(host).ok()?;
                let guest_port = socket.meta.guest.map_or(host.port(), |g| g.addr.port());
                (guest_port == port).then_some((fd, host))
            })
            .min_by_key(|&(fd, _)| fd)?;
        Some(SocketAddr::new(host.ip().to_canonical(), host.port()))
    }

    /// `getsockopt` for the int-valued options guests actually use.
    /// Anything else is `ENOPROTOOPT`.
    fn getsockopt(&self, fd: i32, level: i32, name: i32) -> Res<i32> {
        let sock = self.table.get(fd)?;
        let mut s = lock(&sock);
        let listening = s.meta.listening;
        let as_i32 = |v: usize| i32::try_from(v).unwrap_or(i32::MAX);
        let secs = |d: Duration| i32::try_from(d.as_secs()).unwrap_or(i32::MAX);
        if (level, name) == (SOL_SOCKET, SO_ERROR) {
            return match sockopt::socket_error(&s.handle) {
                Ok(Ok(())) => {
                    if s.meta.connecting && net::getpeername(&s.handle).is_ok_and(|p| p.is_some()) {
                        s.meta.connecting = false;
                    }
                    if let Some((ring_off, ring_len)) =
                        s.stream_ring.as_ref().map(|r| (r.offset, r.len))
                    {
                        if let Some(err) = s.stream_ring.as_mut().and_then(|r| {
                            let tx_e = r.pending_tx_err.take();
                            let rx_e = r.pending_rx_err.take();
                            tx_e.or(rx_e)
                        }) {
                            if let Some(ring) = s.stream_ring.as_mut() {
                                ring.latched_so_error = 0;
                                ring.clear_hdr_err_on_sync = true;
                            }
                            return Ok(err);
                        }
                        if let Some(scratch) = self.user_scratch() {
                            let mut hdr_err = 0i32;
                            if let Ok(true) =
                                scratch.with_user_scratch(ring_off, ring_len, &mut |mem| {
                                    let tx_e =
                                        mem.swap_zero_u32(OFF_TX_ERR, Ordering::AcqRel)? as i32;
                                    let rx_e =
                                        mem.swap_zero_u32(OFF_RX_ERR, Ordering::AcqRel)? as i32;
                                    hdr_err = if tx_e > 0 { tx_e } else { rx_e };
                                    Ok(())
                                })
                            {
                                if let Some(ring) = s.stream_ring.as_mut() {
                                    ring.latched_so_error = 0;
                                    ring.clear_hdr_err_on_sync = false;
                                }
                                return Ok(hdr_err.max(0));
                            }
                        }
                        if let Some(ring) = s.stream_ring.as_mut()
                            && ring.latched_so_error > 0
                        {
                            ring.clear_hdr_err_on_sync = true;
                            return Ok(std::mem::replace(&mut ring.latched_so_error, 0));
                        }
                    }
                    Ok(0)
                }
                Ok(Err(err)) => {
                    s.meta.connecting = false;
                    Ok(from_rustix(err))
                }
                Err(e) => Err(from_rustix(e)),
            };
        }
        let fd = &s.handle;
        let r: Result<i32, Errno> = match (level, name) {
            (SOL_SOCKET, SO_REUSEADDR) => sockopt::socket_reuseaddr(fd).map(i32::from),
            (SOL_SOCKET, SO_TYPE) => sockopt::socket_type(fd).map(|t| {
                if t == SocketType::STREAM {
                    SOCK_STREAM
                } else {
                    SOCK_DGRAM
                }
            }),
            (SOL_SOCKET, SO_BROADCAST) => sockopt::socket_broadcast(fd).map(i32::from),
            (SOL_SOCKET, SO_SNDBUF) => sockopt::socket_send_buffer_size(fd).map(as_i32),
            (SOL_SOCKET, SO_RCVBUF) => sockopt::socket_recv_buffer_size(fd).map(as_i32),
            (SOL_SOCKET, SO_KEEPALIVE) => sockopt::socket_keepalive(fd).map(i32::from),
            (SOL_SOCKET, SO_OOBINLINE) => sockopt::socket_oobinline(fd).map(i32::from),
            (SOL_SOCKET, SO_ACCEPTCONN) => Ok(i32::from(listening)),
            #[cfg(not(windows))]
            (SOL_SOCKET, SO_REUSEPORT) => sockopt::socket_reuseport(fd).map(i32::from),
            #[cfg(target_os = "linux")]
            (SOL_SOCKET, SO_DOMAIN) => sockopt::socket_domain(fd).map(|d| {
                if d == AddressFamily::INET6 {
                    AF_INET6
                } else {
                    AF_INET
                }
            }),
            #[cfg(target_os = "linux")]
            (SOL_SOCKET, SO_PROTOCOL) => sockopt::socket_protocol(fd)
                .map(|p| p.map_or(0, |p| i32::try_from(p.as_raw().get()).unwrap_or(0))),
            #[cfg(not(windows))]
            (IPPROTO_IP, IP_TOS) => sockopt::ip_tos(fd).map(i32::from),
            (IPPROTO_IP, IP_TTL) => sockopt::ip_ttl(fd).map(|v| v as i32),
            (IPPROTO_IP, IP_MULTICAST_TTL) => sockopt::ip_multicast_ttl(fd).map(|v| v as i32),
            (IPPROTO_IP, IP_MULTICAST_LOOP) => sockopt::ip_multicast_loop(fd).map(i32::from),
            (IPPROTO_IP, IP_RECVERR) | (IPPROTO_IPV6, IPV6_RECVERR) => Ok(0),
            (IPPROTO_TCP, TCP_NODELAY) => sockopt::tcp_nodelay(fd).map(i32::from),
            (IPPROTO_TCP, TCP_KEEPIDLE) => sockopt::tcp_keepidle(fd).map(secs),
            (IPPROTO_TCP, TCP_KEEPINTVL) => sockopt::tcp_keepintvl(fd).map(secs),
            (IPPROTO_TCP, TCP_KEEPCNT) => sockopt::tcp_keepcnt(fd).map(|v| v as i32),
            (IPPROTO_IPV6, IPV6_V6ONLY) => sockopt::ipv6_v6only(fd).map(i32::from),
            (IPPROTO_IPV6, IPV6_UNICAST_HOPS) => sockopt::ipv6_unicast_hops(fd).map(i32::from),
            // IPV6_MULTICAST_HOPS is deliberately absent: rustix 1.1 issues
            // it at level IPPROTO_IP, which on Linux is IP_PASSSEC.
            (IPPROTO_IPV6, IPV6_MULTICAST_LOOP) => sockopt::ipv6_multicast_loop(fd).map(i32::from),
            _ => return Err(errno::ENOPROTOOPT),
        };
        r.map_err(from_rustix)
    }

    /// `setsockopt` counterpart of [`Self::getsockopt`].
    fn setsockopt(&self, fd: i32, level: i32, name: i32, value: i32) -> Res<()> {
        let sock = self.table.get(fd)?;
        let s = lock(&sock);
        let fd = &s.handle;
        let on = value != 0;
        let size = usize::try_from(value).unwrap_or(0);
        let secs = Duration::from_secs(u64::try_from(value).unwrap_or(0));
        let r = match (level, name) {
            #[cfg(not(windows))]
            (SOL_SOCKET, SO_REUSEADDR) => sockopt::set_socket_reuseaddr(fd, on),
            // On Windows SO_REUSEADDR means "may bind a port another socket
            // is actively using" (port hijacking), while rebinding a
            // TIME_WAIT port — what Linux callers want — is already allowed.
            #[cfg(windows)]
            (SOL_SOCKET, SO_REUSEADDR) => Ok(()),
            (SOL_SOCKET, SO_BROADCAST) => sockopt::set_socket_broadcast(fd, on),
            (SOL_SOCKET, SO_SNDBUF) => sockopt::set_socket_send_buffer_size(fd, size),
            (SOL_SOCKET, SO_RCVBUF) => sockopt::set_socket_recv_buffer_size(fd, size),
            (SOL_SOCKET, SO_KEEPALIVE) => sockopt::set_socket_keepalive(fd, on),
            (SOL_SOCKET, SO_OOBINLINE) => sockopt::set_socket_oobinline(fd, on),
            #[cfg(not(windows))]
            (SOL_SOCKET, SO_REUSEPORT) => sockopt::set_socket_reuseport(fd, on),
            // Struct-valued options — the guest only forwards the first int.
            (SOL_SOCKET, SO_LINGER | SO_RCVTIMEO | SO_SNDTIMEO) => return Err(errno::EINVAL),
            #[cfg(not(windows))]
            (IPPROTO_IP, IP_TOS) => sockopt::set_ip_tos(fd, value as u8),
            (IPPROTO_IP, IP_TTL) => sockopt::set_ip_ttl(fd, value as u32),
            (IPPROTO_IP, IP_MULTICAST_TTL) => sockopt::set_ip_multicast_ttl(fd, value as u32),
            (IPPROTO_IP, IP_MULTICAST_LOOP) => sockopt::set_ip_multicast_loop(fd, on),
            // Linux-only extended ICMP error queueing.  glibc's resolver
            // enables it and treats failure as fatal, so accept it; the
            // errors it would queue are already surfaced through the
            // normal return values on connected sockets.
            (IPPROTO_IP, IP_RECVERR) | (IPPROTO_IPV6, IPV6_RECVERR) => Ok(()),
            (IPPROTO_TCP, TCP_NODELAY) => sockopt::set_tcp_nodelay(fd, on),
            (IPPROTO_TCP, TCP_KEEPIDLE) => sockopt::set_tcp_keepidle(fd, secs),
            (IPPROTO_TCP, TCP_KEEPINTVL) => sockopt::set_tcp_keepintvl(fd, secs),
            (IPPROTO_TCP, TCP_KEEPCNT) => sockopt::set_tcp_keepcnt(fd, value as u32),
            (IPPROTO_IPV6, IPV6_V6ONLY) => sockopt::set_ipv6_v6only(fd, on),
            (IPPROTO_IPV6, IPV6_UNICAST_HOPS) => {
                sockopt::set_ipv6_unicast_hops(fd, u8::try_from(value).ok())
            }
            (IPPROTO_IPV6, IPV6_MULTICAST_LOOP) => sockopt::set_ipv6_multicast_loop(fd, on),
            _ => return Err(errno::ENOPROTOOPT),
        };
        r.map_err(from_rustix)
    }

    /// `poll(2)` over guest fds.  Returns the ready count (or `-errno`)
    /// and one Linux-encoded `revents` per entry.
    /// Poll the guest's sockets on its behalf (`net_poll`): `entries` are
    /// (guest fd, events) pairs, `timeout_ms` as for poll(2) except that a
    /// negative one (forever) is refused with `EINVAL`.  Returns poll's
    /// count and the revents per entry; an fd the guest does not own
    /// reports `POLLNVAL`.
    fn poll(&self, entries: &[(i32, i16)], timeout_ms: i32) -> (i32, Vec<i16>) {
        let _poll_guard = self.table.op_guard();
        self.poll_epoch.fetch_add(1, Ordering::AcqRel);
        let mut revents = vec![0i16; entries.len()];
        // Each socket is locked alone and briefly: the wait itself runs on
        // cloned Arc<OwnedFd> references with no lock held, so a poll on one
        // vCPU neither calls dup/close nor stalls another's calls on the same
        // sockets.
        let mut handles = Vec::with_capacity(entries.len());
        let mut index = Vec::with_capacity(entries.len());
        let mut invalid = 0i32;
        let mut buffered = false;
        let mut seqs = vec![0u64; entries.len()];
        for (i, &(fd, events)) in entries.iter().enumerate() {
            let handle = match self.table.get(fd) {
                Ok(sock) => {
                    let mut s = lock(&sock);
                    if s.stream_ring.is_some() {
                        let _ = self.pump_socket_locked(
                            &mut s,
                            #[cfg(not(loom))]
                            None,
                            #[cfg(not(loom))]
                            None,
                            true,
                            0,
                        );
                    }
                    buffered |= events & POLLIN != 0 && s.has_accepted();
                    if let Some(ring) = &s.stream_ring {
                        buffered |= ring.poll_revents(events) != 0;
                    }
                    s.poll_seq += 1;
                    seqs[i] = s.poll_seq;
                    Some(Arc::clone(&s.handle))
                }
                Err(_) => None,
            };
            match handle {
                Some(h) => {
                    handles.push(h);
                    index.push(i);
                }
                None => {
                    revents[i] = POLLNVAL;
                    invalid += 1;
                }
            }
        }
        // An invalid entry counts as ready, so with one present poll must
        // return at once, whatever the timeout.  Otherwise a wait inside a
        // host call would freeze the vCPU and the embedder's thread with no
        // way to interrupt either; waiting is the host's job between
        // entries (see poll_ready), so an indefinite timeout is refused.
        let timeout_ms = if invalid > 0 {
            0
        } else {
            match u64::try_from(timeout_ms) {
                Ok(ms) => ms,
                Err(_) => return (-errno::EINVAL, revents),
            }
        };
        let timeout_ms = if buffered { 0 } else { timeout_ms };
        let timeout = Timespec {
            tv_sec: (timeout_ms / 1000) as _,
            tv_nsec: ((timeout_ms % 1000) * 1_000_000) as _,
        };
        if handles.is_empty() {
            // Nothing to poll: sleep for the timeout, as Linux does.
            std::thread::sleep(Duration::from_millis(timeout_ms));
            return (invalid, revents);
        }
        let mut fds: Vec<PollFd<'_>> = handles
            .iter()
            .zip(&index)
            .map(|(h, &i)| PollFd::new(h.as_ref(), poll_flags(entries[i].1)))
            .collect();
        let mut ready = match rustix::event::poll(&mut fds, Some(&timeout)) {
            Ok(ready) => {
                for (pfd, &i) in fds.iter().zip(&index) {
                    revents[i] = linux_revents(pfd.revents());
                }
                ready as i32 + invalid
            }
            Err(e) => -from_rustix(e),
        };
        drop(fds);
        // This is where the guest learns what it must wait for: hostsock
        // asks before every accept/recv/send and, told "not yet", parks
        // the thread on that condition.  Watch the socket for exactly
        // that in the inter-step wait; a condition reported ready (or an
        // error) needs no watching.
        for (i, &(fd, events)) in entries.iter().enumerate() {
            let Ok(sock) = self.table.get(fd) else {
                continue;
            };
            let mut socket = lock(&sock);
            if ready >= 0 {
                if events & POLLIN != 0 && socket.has_accepted() {
                    revents[i] |= POLLIN;
                }
                if socket.stream_ring.is_some() {
                    if revents[i] != 0 {
                        let _ = self.pump_socket_locked(
                            &mut socket,
                            #[cfg(not(loom))]
                            None,
                            #[cfg(not(loom))]
                            None,
                            true,
                            0,
                        );
                    }
                    if let Some(ring) = &socket.stream_ring {
                        // `rx_buf` holds data already drained from the OS
                        // `TcpStream`, and `POLLOUT` / `POLLHUP` reflect ring
                        // buffer state rather than premature OS `POLLHUP` while
                        // unread bytes remain in `rx_buf`.
                        let os_err = revents[i] & (POLLERR | POLLNVAL);
                        let mut ring_rev = ring.poll_revents(events) | os_err;
                        if os_err != 0 {
                            ring_rev |= events & (POLLIN | POLLOUT);
                        }
                        revents[i] = ring_rev;
                    }
                }
            }
            let current_seq = socket.poll_seq;
            apply_poll_interests(
                &mut socket.interests,
                current_seq,
                seqs[i],
                events,
                revents[i],
            );
        }
        if ready >= 0 {
            ready = revents.iter().filter(|&&r| r != 0).count() as i32;
        }
        self.waiter.wake();
        self.ring_waker.wake();
        (ready, revents)
    }

    /// Drop every host socket, and put back the boot policy with nothing
    /// learned.  Used when the guest state that owned them is discarded by
    /// an in-place restore; the restored guest re-creates the sockets it
    /// holds on its resume entry.  A policy set for a run
    /// ([`Self::set_policy`]) was for the run the restore ends, and the DNS
    /// answers recorded since boot, before the snapshot too, are dropped,
    /// so no run is allowed what an earlier one was told: the restored
    /// guest starts as one booted from the snapshot elsewhere would.
    pub(crate) fn reset(&self) {
        let dropped = self.table.take_all();
        #[cfg(not(loom))]
        self.linger_worker.clear();
        for sock in dropped.values() {
            let mut s = lock(sock);
            self.detach_socket_ring_locked(&mut s, false);
        }
        {
            let mut active = self.bound_rings.lock().unwrap_or_else(|e| e.into_inner());
            active.clear();
            self.bound_ring_count.store(0, Ordering::Release);
        }
        self.ack_all_ring_irqs();
        drop(dropped);
        if let (Some(boot), Some(current)) = (&self.boot_policy, &self.policy) {
            *current.lock().unwrap_or_else(|e| e.into_inner()) = Arc::new(boot.detached());
        }
        self.waiter.wake();
        self.ring_waker.wake();
    }

    /// Whether the guest is parked on any socket: something the
    /// inter-step wait could wake it for.
    pub(crate) fn has_waitable(&self) -> bool {
        self.table
            .all()
            .into_iter()
            .any(|(_, s)| !lock(&s).interests.is_empty())
    }

    #[cfg(all(test, not(hluk_loom)))]
    fn poll_ready(&self, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        self.poll_ready_inner(cx, true).map_ok(|_| ())
    }

    fn poll_ready_inner(
        &self,
        cx: &mut Context<'_>,
        clear_on_ready: bool,
    ) -> Poll<std::io::Result<Option<(i32, SocketRef, PollFlags)>>> {
        self.waiter.register(cx.waker());
        #[cfg(not(loom))]
        if self.has_bound_rings() && !self.reactor_step_active.load(Ordering::Acquire) {
            let _ = self.poll_stream_rings_inner(cx, false)?;
        }
        let sockets: Vec<_> = self
            .table
            .all()
            .into_iter()
            .filter(|(_, s)| !lock(s).interests.is_empty())
            .collect();
        if sockets.is_empty() {
            return Poll::Ready(Ok(None));
        }
        let runtime = tokio::runtime::Handle::try_current()
            .map_err(std::io::Error::other)?
            .id();
        // Every poll is non-blocking; registrations cannot outlive or race
        // replacement of their owning entry while its lock is held.
        for (fd, socket_ref) in sockets {
            let mut socket = lock(&socket_ref);
            if socket.interests.is_empty() {
                continue;
            }
            if let Some(ring) = &socket.stream_ring {
                let ready_in = socket.interests.contains(PollFlags::IN) && ring.poll_in_ready();
                let ready_out = socket.interests.contains(PollFlags::OUT) && ring.poll_out_ready();
                if let Some(events) = ready_in
                    .then_some(PollFlags::IN)
                    .or_else(|| ready_out.then_some(PollFlags::OUT))
                {
                    if clear_on_ready {
                        socket.interests.remove(events);
                    }
                    return Poll::Ready(Ok(Some((fd, socket_ref.clone(), events))));
                }
                continue;
            }
            socket.register(runtime)?;
            let socket = &mut *socket;
            let registration = socket
                .registration
                .as_mut()
                .expect("socket registered above");
            for events in [PollFlags::IN, PollFlags::OUT] {
                if socket.interests.contains(events)
                    && let Poll::Ready(result) = registration.poll_ready(&socket.handle, cx, events)
                {
                    return match result {
                        Ok(()) => {
                            if clear_on_ready {
                                socket.interests.remove(events);
                            }
                            Poll::Ready(Ok(Some((fd, socket_ref.clone(), events))))
                        }
                        Err(err) => Poll::Ready(Err(err)),
                    };
                }
            }
        }
        Poll::Pending
    }

    pub(crate) fn needs_async_wait(&self) -> bool {
        self.has_waitable() && !self.async_waiting.load(Ordering::Acquire)
    }

    /// True iff zero guest socket descriptors are open, zero stream rings are
    /// bound, zero socket operations are in flight, and zero asynchronous
    /// readiness waiters are active.
    pub(crate) fn is_quiesced(&self) -> bool {
        self.bound_ring_count.load(Ordering::Acquire) == 0
            && !self.async_waiting.load(Ordering::Acquire)
            && self.table.is_quiesced()
    }

    pub(crate) fn is_enabled(&self) -> bool {
        self.policy.is_some()
    }

    #[cfg(all(test, not(loom)))]
    pub(crate) fn test_open_udp(&self) -> i32 {
        self.socket(AF_INET, SOCK_DGRAM, 0).unwrap()
    }

    #[cfg(all(test, not(loom)))]
    pub(crate) fn test_close(&self, fd: i32) {
        self.close(fd).unwrap();
    }

    #[cfg(all(test, not(loom)))]
    pub(crate) fn test_op_guard(&self) -> SocketOpGuard {
        self.table.op_guard()
    }

    #[cfg(all(test, not(loom)))]
    pub(crate) fn test_arm_wait(self: &Arc<Self>) -> impl std::any::Any + use<> {
        self.try_arm_wait().expect("network wait must arm")
    }

    #[cfg(all(test, not(loom)))]
    pub(crate) fn test_open_socket_count(&self) -> usize {
        self.table.len()
    }

    #[cfg(all(test, not(loom)))]
    pub(crate) fn test_revoked_probe(&self, fd: i32) -> Option<impl Fn() -> bool + use<>> {
        let sock = self.table.get(fd).ok()?;
        Some(move || lock(&sock).revoked())
    }

    fn try_arm_wait(self: &Arc<Self>) -> Option<NetworkWait> {
        if self.async_waiting.swap(true, Ordering::AcqRel) {
            return None;
        }
        Some(NetworkWait(
            Arc::downgrade(self),
            sync_prim::Arc::new(sync_prim::AtomicBool::new(true)),
        ))
    }

    fn wait_reply(self: &Arc<Self>, inbox: &Arc<crate::async_calls::InboxMutex>) -> Vec<u8> {
        if !self.has_waitable() {
            return int_reply(0);
        }
        let Some(wait) = self.try_arm_wait() else {
            tracing::warn!("duplicate asynchronous network wait");
            return int_reply(-errno::EBUSY);
        };
        let submit_epoch = self.poll_epoch.load(Ordering::Acquire);
        let net_weak = wait.0.clone();
        let err_active = wait.1.clone();
        let cancel_net = wait.0.clone();
        let cancel_active = wait.1.clone();
        let consumed: sync_prim::Arc<sync_prim::Mutex<Option<(i32, SocketRef, PollFlags)>>> =
            sync_prim::Arc::new(sync_prim::Mutex::new(None));
        let consumed_fut = consumed.clone();
        let reply = async move {
            // Defer clearing `socket.interests` until `on_deliver`, gated on
            // `poll_epoch == submit_epoch`: if the guest cancelled this wait
            // (`on_cancel`) or already ran a newer `net_poll` before this
            // completion drained (`hl_async_deliver` skips `!w`), the newer
            // probe's interests stay intact for the successor `net_wait_async`.
            let res = futures::future::poll_fn(|cx| match net_weak.upgrade() {
                Some(net) => net.poll_ready_inner(cx, false),
                None => Poll::Ready(Ok(None)),
            })
            .await;
            match res {
                Ok(hit) => {
                    *consumed_fut.lock().unwrap_or_else(|e| e.into_inner()) = hit;
                    Ok(int_reply(1))
                }
                Err(err) => {
                    NetworkWait::release_parts(&net_weak, &err_active);
                    Err(err)
                }
            }
        };
        let on_deliver = move || {
            if let Some((fd, sock_ref, events)) =
                consumed.lock().unwrap_or_else(|e| e.into_inner()).take()
                && let Some(net) = wait.0.upgrade()
                && net.poll_epoch.load(Ordering::Acquire) == submit_epoch
                && let Ok(cur) = net.table.get(fd)
                && sync_prim::Arc::ptr_eq(&cur, &sock_ref)
            {
                let mut sock = lock(&sock_ref);
                if !sock.revoked() {
                    sock.interests.remove(events);
                }
            }
            drop(wait);
        };
        match inbox.lock().unwrap().submit_tracked_reply(
            reply,
            move || NetworkWait::release_parts(&cancel_net, &cancel_active),
            on_deliver,
        ) {
            Ok(id) => crate::async_calls::pending_reply(id),
            Err(error) => {
                tracing::warn!(%error, "cannot queue asynchronous network wait");
                int_reply(-errno::ENOBUFS)
            }
        }
    }
}

/// Guest `events` → platform poll flags.
fn poll_flags(events: i16) -> PollFlags {
    let mut f = PollFlags::empty();
    if events & POLLIN != 0 {
        f |= PollFlags::IN;
    }
    if events & POLLOUT != 0 {
        f |= PollFlags::OUT;
    }
    // WSAPoll rejects POLLPRI in `events`.
    #[cfg(not(windows))]
    if events & POLLPRI != 0 {
        f |= PollFlags::PRI;
    }
    f
}

/// Platform `revents` → guest encoding.
///
/// Be conservative here: the guest driver polls every socket for
/// `IN|OUT` right after creating it and caches the answer until an
/// operation returns `EAGAIN`, so readiness that isn't backed by data
/// makes a guest thread spin without yielding.  Changes must pass the
/// intra-guest loopback tests (`tcp_echo`, `tcp_bidir`,
/// `threaded_select`) on both host OSes.
fn linux_revents(f: PollFlags) -> i16 {
    let mut r = 0;
    // `IN`/`OUT` are unions on Windows (RDNORM|RDBAND, WRNORM) and the
    // kernel may set RDNORM/WRNORM alongside — test by intersection.
    if f.intersects(PollFlags::IN | PollFlags::RDNORM) {
        r |= POLLIN;
    }
    if f.intersects(PollFlags::OUT | PollFlags::WRNORM) {
        r |= POLLOUT;
    }
    if f.contains(PollFlags::PRI) {
        r |= POLLPRI;
    }
    // The guest only acts on IN/OUT.  An errored socket is readable and
    // writable (the operations return the error); Linux reports it that
    // way itself, WSAPoll reports ERR alone.
    if f.contains(PollFlags::ERR) {
        r |= POLLERR | POLLIN | POLLOUT;
    }
    // Hang-up: WSAPoll reports a peer's FIN as HUP alone, but a read must
    // be seen as ready so the guest observes EOF.  Linux already sets IN
    // for EOF and uses HUP for *unconnected* sockets, where adding IN
    // would make the guest spin on a socket that has nothing to read.
    if f.contains(PollFlags::HUP) {
        r |= POLLHUP;
        #[cfg(windows)]
        {
            r |= POLLIN;
        }
        // macOS reports a refused connect as HUP alone, where Linux adds OUT
        // (as it does for any stream socket not connected): a guest waits
        // for POLLOUT to see a connect through, then reads its error.
        #[cfg(target_vendor = "apple")]
        {
            r |= POLLOUT;
        }
    }
    if f.contains(PollFlags::NVAL) {
        r |= POLLNVAL;
    }
    r
}

// ── Registration ─────────────────────────────────────────────────────

/// `Ok(v)` → `ok(v)`, `Err(errno)` → `-errno`.
fn ret<T>(r: Res<T>, ok: impl FnOnce(T) -> i32) -> i32 {
    match r {
        Ok(v) => ok(v),
        Err(e) => -e,
    }
}

/// `Ok(body)` → `body` (which starts with its own status), `Err(errno)` → `-errno`.
fn ret_vec(r: Res<Vec<u8>>) -> Vec<u8> {
    r.unwrap_or_else(|e| (-e).to_le_bytes().to_vec())
}

fn int_reply(value: i32) -> Vec<u8> {
    let mut reply = vec![crate::HOST_CALL_OK];
    reply.extend_from_slice(&value.to_le_bytes());
    reply
}

pub(crate) enum AsyncRequest {
    Wait,
    Connect(i32, i32, String, i32),
    SendTo(i32, Vec<u8>, i32, String, i32),
    Send(i32, Vec<u8>),
    Socket(SocketRequest),
}

pub(crate) enum SocketRequest {
    Socket(i32, i32, i32),
    Bind(i32, i32, String, i32),
    Listen(i32, i32),
    Accept(i32),
    RecvFrom(i32, i32),
    Shutdown(i32, i32),
    Disconnect(i32),
    PeerName(i32),
    SockName(i32),
    GetSockOpt(i32, i32, i32),
    SetSockOpt(i32, i32, i32, i32),
    Close(i32),
    Poll(Vec<(i32, i16)>),
}

impl SocketRequest {
    fn decode(name: &str, params: hyperlight_host::func::Values) -> anyhow::Result<Self> {
        use hyperlight_host::func::ValueTuple;
        Ok(match name {
            "net_socket" => {
                let (family, ty, proto) = <(i32, i32, i32)>::from_value(params)?;
                Self::Socket(family, ty, proto)
            }
            "net_bind" => {
                let (fd, family, addr, port) = <(i32, i32, String, i32)>::from_value(params)?;
                Self::Bind(fd, family, addr, port)
            }
            "net_listen" | "net_recvfrom" | "net_shutdown" => {
                let (fd, arg) = <(i32, i32)>::from_value(params)?;
                match name {
                    "net_listen" => Self::Listen(fd, arg),
                    "net_recvfrom" => Self::RecvFrom(fd, arg),
                    _ => Self::Shutdown(fd, arg),
                }
            }
            "net_accept" | "net_disconnect" | "net_getpeername" | "net_getsockname"
            | "net_close" => {
                let (fd,) = <(i32,)>::from_value(params)?;
                match name {
                    "net_accept" => Self::Accept(fd),
                    "net_disconnect" => Self::Disconnect(fd),
                    "net_getpeername" => Self::PeerName(fd),
                    "net_close" => Self::Close(fd),
                    _ => Self::SockName(fd),
                }
            }
            "net_getsockopt" => {
                let (fd, level, option) = <(i32, i32, i32)>::from_value(params)?;
                Self::GetSockOpt(fd, level, option)
            }
            "net_setsockopt" => {
                let (fd, level, option, value) = <(i32, i32, i32, i32)>::from_value(params)?;
                Self::SetSockOpt(fd, level, option, value)
            }
            "net_poll" => {
                let (bytes, timeout) = <(Vec<u8>, i32)>::from_value(params)?;
                anyhow::ensure!(timeout == 0 && bytes.len() % 8 == 0, "invalid batched poll");
                Self::Poll(
                    bytes
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|entry| {
                            (
                                i32::from_le_bytes(entry[..4].try_into().unwrap()),
                                i16::from_le_bytes(entry[4..6].try_into().unwrap()),
                            )
                        })
                        .collect(),
                )
            }
            _ => anyhow::bail!("unsupported batched socket operation"),
        })
    }

    fn profile_label(&self) -> &'static str {
        match self {
            Self::Socket(..) => "batch net_socket",
            Self::Bind(..) => "batch net_bind",
            Self::Listen(..) => "batch net_listen",
            Self::Accept(..) => "batch net_accept",
            Self::RecvFrom(..) => "batch net_recvfrom",
            Self::Shutdown(..) => "batch net_shutdown",
            Self::Disconnect(..) => "batch net_disconnect",
            Self::PeerName(..) => "batch net_getpeername",
            Self::SockName(..) => "batch net_getsockname",
            Self::GetSockOpt(..) => "batch net_getsockopt",
            Self::SetSockOpt(..) => "batch net_setsockopt",
            Self::Close(..) => "batch net_close",
            Self::Poll(..) => "batch net_poll",
        }
    }

    fn execute(self, net: &Net) -> (Vec<u8>, Option<i32>) {
        let mut created = None;
        let bytes = match self {
            Self::Socket(family, ty, proto) => {
                let result = net.socket(family, ty, proto);
                created = result.as_ref().ok().copied();
                ret(result, |fd| fd).to_le_bytes().to_vec()
            }
            Self::Bind(fd, family, addr, port) => ret(
                parse_addr(family, &addr, port)
                    .ok_or(errno::EINVAL)
                    .and_then(|addr| net.bind(fd, addr)),
                |()| 0,
            )
            .to_le_bytes()
            .to_vec(),
            Self::Listen(fd, backlog) => {
                ret(net.listen(fd, backlog), |()| 0).to_le_bytes().to_vec()
            }
            Self::Accept(fd) => {
                let result = net.accept(fd);
                created = result.as_ref().ok().map(|(fd, _)| *fd);
                accept_result(result)
            }
            Self::RecvFrom(fd, len) => recv_result(
                net.recvfrom(
                    fd,
                    usize::try_from(len)
                        .unwrap_or(0)
                        .min(HOST_CALL_MAX - RECVFROM_HDR - 1),
                ),
            ),
            Self::Shutdown(fd, how) => ret(net.shutdown(fd, how), |()| 0).to_le_bytes().to_vec(),
            Self::Disconnect(fd) => ret(net.disconnect(fd), |()| 0).to_le_bytes().to_vec(),
            Self::PeerName(fd) => ret_vec(net.peer_addr(fd).map(|sa| addr_result(&sa))),
            Self::SockName(fd) => ret_vec(net.local_addr(fd).map(|sa| addr_result(&sa))),
            Self::GetSockOpt(fd, level, option) => ret(net.getsockopt(fd, level, option), |v| v)
                .to_le_bytes()
                .to_vec(),
            Self::SetSockOpt(fd, level, option, value) => {
                ret(net.setsockopt(fd, level, option, value), |()| 0)
                    .to_le_bytes()
                    .to_vec()
            }
            Self::Close(fd) => ret(net.close(fd), |()| 0).to_le_bytes().to_vec(),
            Self::Poll(entries) => {
                let (count, events) = net.poll(&entries, 0);
                let mut bytes = count.to_le_bytes().to_vec();
                for event in events {
                    bytes.extend_from_slice(&event.to_le_bytes());
                }
                bytes
            }
        };
        let mut reply = vec![crate::HOST_CALL_OK];
        reply.extend(bytes);
        (reply, created)
    }
}

fn accept_result(result: Res<(i32, Option<SocketAddr>)>) -> Vec<u8> {
    ret_vec(result.map(|(fd, peer)| {
        let mut buf = fd.to_le_bytes().to_vec();
        if let Some(peer) = peer {
            pack_addr(&mut buf, &peer);
        }
        buf
    }))
}

fn recv_result(result: Res<(Vec<u8>, Option<SocketAddr>)>) -> Vec<u8> {
    ret_vec(result.map(|(data, from)| {
        let mut buf = Vec::with_capacity(32 + data.len());
        buf.extend((data.len() as i32).to_le_bytes());
        match from {
            Some(sa) => pack_addr(&mut buf, &sa),
            None => pack_no_addr(&mut buf),
        }
        buf.extend_from_slice(&data);
        buf
    }))
}

impl AsyncRequest {
    pub(crate) fn profile_label(&self) -> &'static str {
        match self {
            Self::Wait => "batch net_wait_async",
            Self::Connect(..) => "batch net_connect_async",
            Self::SendTo(..) => "batch net_sendto_async",
            Self::Send(..) => "batch net_send_async",
            Self::Socket(request) => request.profile_label(),
        }
    }

    pub(crate) fn decode(
        name: &str,
        params: hyperlight_common::flatbuffer_wrappers::function_types::Values,
    ) -> anyhow::Result<Self> {
        use hyperlight_common::flatbuffer_wrappers::function_types::Value as P;
        if !name.ends_with("_async") {
            return SocketRequest::decode(name, params).map(Self::Socket);
        }
        let mut params = params.into_iter();
        let request = match name {
            "net_wait_async" => Self::Wait,
            "net_connect_async" => {
                match (params.next(), params.next(), params.next(), params.next()) {
                    (
                        Some(P::Int(fd)),
                        Some(P::Int(family)),
                        Some(P::String(addr)),
                        Some(P::Int(port)),
                    ) => Self::Connect(fd, family, addr, port),
                    _ => anyhow::bail!("invalid batched connect arguments"),
                }
            }
            "net_sendto_async" => match (
                params.next(),
                params.next(),
                params.next(),
                params.next(),
                params.next(),
            ) {
                (
                    Some(P::Int(fd)),
                    Some(P::VecBytes(data)),
                    Some(P::Int(family)),
                    Some(P::String(addr)),
                    Some(P::Int(port)),
                ) => Self::SendTo(fd, data, family, addr, port),
                _ => anyhow::bail!("invalid batched sendto arguments"),
            },
            "net_send_async" => match (params.next(), params.next()) {
                (Some(P::Int(fd)), Some(P::VecBytes(data))) => Self::Send(fd, data),
                _ => anyhow::bail!("invalid batched send arguments"),
            },
            _ => anyhow::bail!("unsupported batched host function"),
        };
        anyhow::ensure!(params.next().is_none(), "extra batched arguments");
        Ok(request)
    }
}

impl Net {
    pub(crate) fn async_reply(
        self: &Arc<Self>,
        request: AsyncRequest,
        inbox: &Arc<crate::async_calls::InboxMutex>,
        profile: &Arc<crate::profile::Profile>,
    ) -> Vec<u8> {
        match request {
            AsyncRequest::Wait => self.wait_reply(inbox),
            AsyncRequest::Connect(fd, family, addr, port) => {
                match parse_addr(family, &addr, port) {
                    Some(addr) => self.connect_reply(fd, addr, inbox),
                    None => int_reply(-errno::EINVAL),
                }
            }
            AsyncRequest::SendTo(fd, data, family, addr, port) => {
                match parse_addr(family, &addr, port) {
                    Some(addr) => self.sendto_reply(fd, data, addr, inbox),
                    None => int_reply(-errno::EINVAL),
                }
            }
            AsyncRequest::Send(fd, data) => self.send_reply(fd, data, inbox),
            AsyncRequest::Socket(SocketRequest::Close(fd)) => {
                let _op_guard = self.table.op_guard();
                let (reply, _) =
                    profile.time("batch net_close", || SocketRequest::Close(fd).execute(self));
                match inbox.lock().unwrap().submit_reply(async move { reply }) {
                    Ok(id) => crate::async_calls::pending_reply(id),
                    Err(error) => {
                        tracing::warn!(%error, "cannot queue socket close reply");
                        int_reply(-errno::ENOBUFS)
                    }
                }
            }
            AsyncRequest::Socket(request) => {
                let creates_socket = matches!(
                    request,
                    SocketRequest::Socket(..) | SocketRequest::Accept(..)
                );
                let socket = creates_socket.then(|| Arc::new(Mutex::new(None)));
                let owned = socket.clone();
                let net = self.clone();
                let cleanup_net = self.clone();
                let profile = profile.clone();
                let op_guard = self.table.op_guard();
                let reply = async move {
                    let _op_guard = op_guard;
                    let (reply, fd) =
                        profile.time(request.profile_label(), || request.execute(&net));
                    if let Some(owned) = owned {
                        *owned.lock().unwrap() = fd;
                    }
                    reply
                };
                let cleanup = move || {
                    if let Some(socket) = socket
                        && let Some(fd) = *socket.lock().unwrap()
                        && let Err(error) = cleanup_net.close(fd)
                        && error != errno::EBADF
                    {
                        tracing::warn!(fd, error, "failed to close an undelivered socket");
                    }
                };
                let id = if creates_socket {
                    inbox.lock().unwrap().submit_owned_reply(reply, cleanup)
                } else {
                    inbox.lock().unwrap().submit_reply(reply)
                };
                match id {
                    Ok(id) => crate::async_calls::pending_reply(id),
                    Err(error) => {
                        tracing::warn!(%error, "cannot queue socket operation");
                        int_reply(-errno::ENOBUFS)
                    }
                }
            }
        }
    }
}

/// Register all `net_*` host functions.
///
/// `net` carries the policy (which outbound destinations are allowed,
/// which ports `net_bind` accepts) and the socket table the closures
/// share; the caller keeps its own handle for the inter-step wait of the
/// cooperative step model.
/// Under SMP, several vCPUs call the quick, internally synchronized `net_*`
/// functions at once, so those are registered without Hyperlight's
/// per-function lock; otherwise registration is unchanged.
pub(crate) fn register(
    target: &mut impl Registerable,
    net: &Arc<Net>,
    profile: &Arc<crate::profile::Profile>,
    inbox: &Arc<crate::async_calls::InboxMutex>,
) -> hyperlight_host::Result<()> {
    let net = net.clone();
    let n = net.clone();
    let pending = inbox.clone();
    let prof = profile.clone();
    target.register_host_function(
        "net_wait_async",
        move || -> hyperlight_host::Result<Vec<u8>> {
            let _profile = prof.host("net_wait_async");
            Ok(n.async_reply(AsyncRequest::Wait, &pending, &prof))
        },
    )?;

    let n = net.clone();
    let pending = inbox.clone();
    let prof = profile.clone();
    target.register_host_function(
        "net_connect_async",
        move |fd: i32, family: i32, addr: String, port: i32| -> hyperlight_host::Result<Vec<u8>> {
            let _profile = prof.host("net_connect_async");
            Ok(n.async_reply(
                AsyncRequest::Connect(fd, family, addr, port),
                &pending,
                &prof,
            ))
        },
    )?;
    let n = net.clone();
    let pending = inbox.clone();
    let prof = profile.clone();
    target.register_host_function(
        "net_sendto_async",
        move |fd: i32,
              data: Vec<u8>,
              family: i32,
              addr: String,
              port: i32|
              -> hyperlight_host::Result<Vec<u8>> {
            let _profile = prof.host("net_sendto_async");
            Ok(n.async_reply(
                AsyncRequest::SendTo(fd, data, family, addr, port),
                &pending,
                &prof,
            ))
        },
    )?;

    let n = net.clone();
    let pending = inbox.clone();
    let prof = profile.clone();
    target.register_host_function(
        "net_send_async",
        move |fd: i32, data: Vec<u8>| -> hyperlight_host::Result<Vec<u8>> {
            let _profile = prof.host("net_send_async");
            Ok(n.async_reply(AsyncRequest::Send(fd, data), &pending, &prof))
        },
    )?;

    // net_socket(family, type, protocol) -> fd or -errno
    let n = net.clone();
    let prof = profile.clone();
    target.register_host_function(
        "net_socket",
        move |family: i32, ty: i32, proto: i32| -> hyperlight_host::Result<i32> {
            let _profile = prof.host("net_socket");
            Ok(ret(n.socket(family, ty, proto), |fd| fd))
        },
    )?;

    // net_bind(fd, family, addr, port) -> 0 or -errno
    let n = net.clone();
    let prof = profile.clone();
    target.register_host_function(
        "net_bind",
        move |fd: i32, family: i32, addr: String, port: i32| -> hyperlight_host::Result<i32> {
            let _profile = prof.host("net_bind");
            let Some(sa) = parse_addr(family, &addr, port) else {
                return Ok(-errno::EINVAL);
            };
            Ok(ret(n.bind(fd, sa), |()| 0))
        },
    )?;

    // net_listen(fd, backlog) -> 0 or -errno
    let n = net.clone();
    let prof = profile.clone();
    target.register_host_function(
        "net_listen",
        move |fd: i32, backlog: i32| -> hyperlight_host::Result<i32> {
            let _profile = prof.host("net_listen");
            Ok(ret(n.listen(fd, backlog), |()| 0))
        },
    )?;

    // net_accept(fd) -> [i32 new_fd | packed peer addr]
    let n = net.clone();
    let prof = profile.clone();
    target.register_host_function(
        "net_accept",
        move |fd: i32| -> hyperlight_host::Result<Vec<u8>> {
            let _profile = prof.host("net_accept");
            Ok(accept_result(n.accept(fd)))
        },
    )?;

    // net_connect(fd, family, addr, port) -> 0 or -errno
    let n = net.clone();
    let prof = profile.clone();
    target.register_host_function(
        "net_connect",
        move |fd: i32, family: i32, addr: String, port: i32| -> hyperlight_host::Result<i32> {
            let _profile = prof.host("net_connect");
            let Some(sa) = parse_addr(family, &addr, port) else {
                return Ok(-errno::EINVAL);
            };
            Ok(ret(n.connect(fd, sa), |()| 0))
        },
    )?;

    // net_send(fd, data) -> bytes_sent or -errno
    let n = net.clone();
    let prof = profile.clone();
    target.register_host_function(
        "net_send",
        crate::concurrent_host_fn!(
            move |fd: i32, data: Vec<u8>| -> hyperlight_host::Result<i32> {
                let _profile = prof.host("net_send");
                Ok(ret(n.send(fd, &data), |sent| sent as i32))
            }
        ),
    )?;

    // net_sendto(fd, data, family, addr, port) -> bytes_sent or -errno
    let n = net.clone();
    let prof = profile.clone();
    target.register_host_function(
        "net_sendto",
        crate::concurrent_host_fn!(move |fd: i32,
                                         data: Vec<u8>,
                                         family: i32,
                                         addr: String,
                                         port: i32|
              -> hyperlight_host::Result<i32> {
            let _profile = prof.host("net_sendto");
            let Some(sa) = parse_addr(family, &addr, port) else {
                return Ok(-errno::EINVAL);
            };
            Ok(ret(n.sendto(fd, &data, sa), |sent| sent as i32))
        }),
    )?;

    // net_recvfrom(fd, len) -> [i32 len | packed src addr | data]
    let n = net.clone();
    let prof = profile.clone();
    target.register_host_function(
        "net_recvfrom",
        crate::concurrent_host_fn!(
            move |fd: i32, len: i32| -> hyperlight_host::Result<Vec<u8>> {
                let _profile = prof.host("net_recvfrom");
                let len = usize::try_from(len).unwrap_or(0);
                Ok(recv_result(n.recvfrom(fd, len)))
            }
        ),
    )?;

    // net_shutdown(fd, how) -> 0 or -errno
    let n = net.clone();
    let prof = profile.clone();
    target.register_host_function(
        "net_shutdown",
        crate::concurrent_host_fn!(move |fd: i32, how: i32| -> hyperlight_host::Result<i32> {
            let _profile = prof.host("net_shutdown");
            Ok(ret(n.shutdown(fd, how), |()| 0))
        }),
    )?;

    // net_close(fd) -> 0 or -errno
    let n = net.clone();
    let prof = profile.clone();
    target.register_host_function(
        "net_close",
        crate::concurrent_host_fn!(move |fd: i32| -> hyperlight_host::Result<i32> {
            let _profile = prof.host("net_close");
            Ok(ret(n.close(fd), |()| 0))
        }),
    )?;

    // net_stream_ring_bind(fd, ring_gpa, ring_len) -> 0 or -errno
    let n = net.clone();
    let prof = profile.clone();
    target.register_host_function(
        "net_stream_ring_bind",
        crate::concurrent_host_fn!(move |fd: i32,
                                         ring_gpa: u64,
                                         ring_len: u32|
              -> hyperlight_host::Result<i32> {
            let _profile = prof.host("net_stream_ring_bind");
            Ok(ret(n.stream_ring_bind(fd, ring_gpa, ring_len), |()| 0))
        }),
    )?;

    // net_stream_ring_unbind(fd) -> 0 or -errno
    let n = net.clone();
    let prof = profile.clone();
    target.register_host_function(
        "net_stream_ring_unbind",
        crate::concurrent_host_fn!(move |fd: i32| -> hyperlight_host::Result<i32> {
            let _profile = prof.host("net_stream_ring_unbind");
            Ok(ret(n.stream_ring_unbind(fd), |()| 0))
        }),
    )?;

    // net_stream_kick(fd) -> 0 or -errno
    let n = net.clone();
    let prof = profile.clone();
    target.register_host_function(
        "net_stream_kick",
        crate::concurrent_host_fn!(move |fd: i32| -> hyperlight_host::Result<i32> {
            let _profile = prof.host("net_stream_kick");
            Ok(ret(n.stream_kick(fd), |()| 0))
        }),
    )?;

    // net_disconnect(fd) -> 0 or -errno: connect(AF_UNSPEC) on a datagram socket
    let n = net.clone();
    let prof = profile.clone();
    target.register_host_function(
        "net_disconnect",
        move |fd: i32| -> hyperlight_host::Result<i32> {
            let _profile = prof.host("net_disconnect");
            Ok(ret(n.disconnect(fd), |()| 0))
        },
    )?;

    // net_getpeername(fd) -> [i32 status | packed addr]
    let n = net.clone();
    let prof = profile.clone();
    target.register_host_function(
        "net_getpeername",
        move |fd: i32| -> hyperlight_host::Result<Vec<u8>> {
            let _profile = prof.host("net_getpeername");
            Ok(ret_vec(n.peer_addr(fd).map(|sa| addr_result(&sa))))
        },
    )?;

    // net_getsockname(fd) -> [i32 status | packed addr]
    let n = net.clone();
    let prof = profile.clone();
    target.register_host_function(
        "net_getsockname",
        move |fd: i32| -> hyperlight_host::Result<Vec<u8>> {
            let _profile = prof.host("net_getsockname");
            Ok(ret_vec(n.local_addr(fd).map(|sa| addr_result(&sa))))
        },
    )?;

    // net_getsockopt(fd, level, optname) -> value or -errno
    let n = net.clone();
    let prof = profile.clone();
    target.register_host_function(
        "net_getsockopt",
        move |fd: i32, level: i32, optname: i32| -> hyperlight_host::Result<i32> {
            let _profile = prof.host("net_getsockopt");
            Ok(ret(n.getsockopt(fd, level, optname), |v| v))
        },
    )?;

    // net_setsockopt(fd, level, optname, value) -> 0 or -errno
    let n = net.clone();
    let prof = profile.clone();
    target.register_host_function(
        "net_setsockopt",
        move |fd: i32, level: i32, optname: i32, value: i32| -> hyperlight_host::Result<i32> {
            let _profile = prof.host("net_setsockopt");
            Ok(ret(n.setsockopt(fd, level, optname, value), |()| 0))
        },
    )?;

    // net_poll(pollfds, timeout_ms) -> [i32 ready | i16 revents per fd]
    //
    // Input is 8 bytes per fd: i32 fd, i16 events, i16 pad.
    let n = net.clone();
    let prof = profile.clone();
    target.register_host_function(
        "net_poll",
        crate::concurrent_host_fn!(move |pollfds: Vec<u8>,
                                         timeout_ms: i32|
              -> hyperlight_host::Result<Vec<u8>> {
            let _profile = prof.host("net_poll");
            let entries: Vec<(i32, i16)> = pollfds
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| {
                    (
                        i32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                        i16::from_le_bytes([c[4], c[5]]),
                    )
                })
                .collect();
            // The guest kernel only ever asks with a zero timeout (it parks
            // its own thread and the host waits between entries); anything
            // else would stall the vCPU inside this call.
            let (ready, revents) = if timeout_ms == 0 {
                n.poll(&entries, 0)
            } else {
                (-errno::EINVAL, vec![0i16; entries.len()])
            };
            let mut buf = Vec::with_capacity(4 + revents.len() * 2);
            buf.extend(ready.to_le_bytes());
            for r in revents {
                buf.extend(r.to_le_bytes());
            }
            Ok(buf)
        }),
    )?;

    Ok(())
}

// ── Wire encoding ────────────────────────────────────────────────────

fn parse_addr(family: i32, addr: &str, port: i32) -> Option<SocketAddr> {
    let port = u16::try_from(port).ok()?;
    let ip: IpAddr = match family {
        AF_INET => addr.parse::<Ipv4Addr>().ok()?.into(),
        AF_INET6 => addr.parse::<Ipv6Addr>().ok()?.into(),
        _ => return None,
    };
    Some(SocketAddr::new(ip, port))
}

/// Pack an address: family(i32) + port(u16) + addr_len(u8) + addr bytes.
fn pack_addr(buf: &mut Vec<u8>, addr: &SocketAddr) {
    match addr {
        SocketAddr::V4(v4) => {
            buf.extend(AF_INET.to_le_bytes());
            buf.extend(v4.port().to_le_bytes());
            buf.push(4);
            buf.extend_from_slice(&v4.ip().octets());
        }
        SocketAddr::V6(v6) => {
            buf.extend(AF_INET6.to_le_bytes());
            buf.extend(v6.port().to_le_bytes());
            buf.push(16);
            buf.extend_from_slice(&v6.ip().octets());
        }
    }
}

/// Pack "no address": family 0, port 0, addr_len 0.
fn pack_no_addr(buf: &mut Vec<u8>) {
    buf.extend(0i32.to_le_bytes());
    buf.extend(0u16.to_le_bytes());
    buf.push(0);
}

/// Successful address result: status 0 + packed addr.
fn addr_result(sa: &SocketAddr) -> Vec<u8> {
    let mut buf = Vec::with_capacity(24);
    buf.extend(0i32.to_le_bytes());
    pack_addr(&mut buf, sa);
    buf
}

// ── Tests ────────────────────────────────────────────────────────────
//
// These drive the socket layer directly (no hypervisor) so they run on
// every host OS, which is where the portability bugs live.

#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;
    use crate::async_calls::{PendingCalls, Wake};
    use crate::net_policy::AllowList;
    use futures::{FutureExt, future::poll_fn};
    use rustix::fd::{AsFd, AsRawFd, RawFd};
    use std::collections::{HashMap, HashSet};
    use std::sync::atomic::{AtomicBool, AtomicUsize};

    #[derive(Default)]
    struct WakeCount(AtomicUsize);

    impl std::task::Wake for WakeCount {
        fn wake(self: Arc<Self>) {
            self.wake_by_ref();
        }

        fn wake_by_ref(self: &Arc<Self>) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn registrations(net: &Net) -> HashMap<i32, (tokio::runtime::Id, RawFd)> {
        net.table
            .all()
            .into_iter()
            .filter_map(|(fd, s)| {
                let s = lock(&s);
                let registered = s.registration.as_ref()?;
                let handle = match &registered.io {
                    AsyncSocketIo::Stream(io) => io.as_fd(),
                    AsyncSocketIo::Datagram(io) => io.as_fd(),
                    AsyncSocketIo::Listener { io, .. } => io.as_fd(),
                };
                Some((fd, (registered.runtime, handle.as_raw_fd())))
            })
            .collect()
    }

    fn cached_readable(net: &Net, fd: i32) -> Option<std::io::Result<()>> {
        let sock = net.table.get(fd).unwrap();
        let sock = lock(&sock);
        match &sock.registration.as_ref().unwrap().io {
            AsyncSocketIo::Stream(io) => io.readable().now_or_never(),
            AsyncSocketIo::Datagram(io) => io.readable().now_or_never(),
            AsyncSocketIo::Listener { .. } => panic!("expected a stream or datagram"),
        }
    }

    fn open_net() -> Arc<Net> {
        Arc::new(Net::new(NetworkPolicy::AllowAll, None))
    }

    fn loopback(port: u16) -> SocketAddr {
        SocketAddr::new(Ipv4Addr::LOCALHOST.into(), port)
    }

    fn tcp(net: &Net) -> i32 {
        net.socket(AF_INET, SOCK_STREAM, 0).unwrap()
    }

    /// `operation` run through the policy as a call on a fresh socket.
    fn reply_for(
        net: &Arc<Net>,
        addr: SocketAddr,
        inbox: &Arc<Mutex<crate::async_calls::Inbox>>,
        operation: impl FnOnce(&Net) -> i32 + Send + 'static,
    ) -> Vec<u8> {
        let sock = net.table.get(udp(net)).unwrap();
        net.authorized_reply(
            &sock,
            Some((addr, true)),
            true,
            inbox,
            |_, _| Ok(()),
            move |net, _, ()| operation(net),
        )
    }

    fn udp(net: &Net) -> i32 {
        net.socket(AF_INET, SOCK_DGRAM, 0).unwrap()
    }

    /// A wait in `net_poll` on one vCPU holds no lock, so calls on the same
    /// and other sockets from another vCPU proceed meanwhile; fds are never
    /// reused while live and closing during a wait is safe.
    #[test]
    fn a_poll_wait_does_not_block_other_calls() {
        let net = open_net();
        let idle = udp(&net);
        net.bind(idle, loopback(0)).unwrap();
        let waiter = {
            let net = net.clone();
            std::thread::spawn(move || net.poll(&[(idle, POLLIN)], 500))
        };
        std::thread::sleep(Duration::from_millis(50));
        let start = std::time::Instant::now();
        let other = udp(&net);
        net.bind(other, loopback(0)).unwrap();
        assert_ne!(other, idle);
        assert!(net.local_addr(idle).is_ok());
        net.close(idle).unwrap();
        net.close(other).unwrap();
        assert!(start.elapsed() < Duration::from_millis(300));
        let (ready, _) = waiter.join().unwrap();
        assert!(ready >= 0);
    }

    #[test]
    fn concurrent_sockets_get_distinct_fds_and_respect_the_limit() {
        let net = open_net();
        let fds: Vec<i32> = std::thread::scope(|scope| {
            (0..4)
                .map(|_| scope.spawn(|| (0..16).map(|_| udp(&net)).collect::<Vec<_>>()))
                .collect::<Vec<_>>()
                .into_iter()
                .flat_map(|h| h.join().unwrap())
                .collect()
        });
        let unique: std::collections::HashSet<_> = fds.iter().collect();
        assert_eq!(unique.len(), 64);
        assert_eq!(net.table.len(), 64);
    }

    #[tokio::test]
    async fn batched_socket_resources_are_owned_until_delivery() {
        for accept in [false, true] {
            for outcome in ["unpolled", "cancel", "clear", "drop", "deliver"] {
                let net = open_net();
                let listener = tcp(&net);
                net.bind(listener, loopback(0)).unwrap();
                net.listen(listener, 1).unwrap();
                let _peer =
                    std::net::TcpStream::connect(net.local_addr(listener).unwrap()).unwrap();
                // The batched accept takes what is queued and does not wait
                // for more, so wait for the listener first, as the other
                // tests do before they accept: on macOS, connect() can
                // return before the listener has the connection, and the
                // accept would then fail with EAGAIN.
                wait(&net, listener, POLLIN);
                let baseline = net.table.len();
                let engine = PendingCalls::default();
                engine.inbox.lock().unwrap().negotiated = true;
                let request = if accept {
                    SocketRequest::Accept(listener)
                } else {
                    SocketRequest::Socket(AF_INET, SOCK_STREAM, 0)
                };
                let reply = net.async_reply(
                    AsyncRequest::Socket(request),
                    &engine.inbox,
                    &crate::profile::Profile::new(),
                );
                assert_eq!(reply[0], 2);
                let id = u64::from_le_bytes(reply[1..].try_into().unwrap());
                assert_eq!(net.table.len(), baseline, "submission must be lazy");
                if outcome == "unpolled" {
                    crate::async_calls::SharedInboxExt::cancel_id(&*engine.inbox, id);
                    engine.clear();
                    assert_eq!(net.table.len(), baseline);
                    continue;
                }
                assert_eq!(
                    poll_fn(|cx| engine.poll_batch(cx)).await.unwrap(),
                    Wake::Calls
                );
                let staged = engine.batch();
                let fd = i32::from_le_bytes(staged[21..25].try_into().unwrap());
                assert!(fd >= 0);
                assert_eq!(net.table.len(), baseline + 1);
                match outcome {
                    "cancel" => {
                        crate::async_calls::SharedInboxExt::cancel_id(&*engine.inbox, id);
                    }
                    "clear" => {
                        engine.take_batch();
                        engine.clear();
                    }
                    "drop" => {
                        engine.take_batch();
                        drop(engine);
                    }
                    "deliver" => {
                        engine.take_batch();
                        engine.delivered();
                        engine.clear();
                        assert_eq!(net.table.len(), baseline + 1);
                        net.close(fd).unwrap();
                    }
                    _ => unreachable!(),
                }
                assert_eq!(net.table.len(), baseline, "{accept} {outcome}");
            }
        }
    }

    #[test]
    fn batched_socket_arguments_are_validated_before_execution() {
        use hyperlight_common::flatbuffer_wrappers::function_types::{Value as P, smallvec};
        for (name, params) in [
            (
                "net_socket",
                smallvec![P::Int(AF_INET), P::Int(SOCK_STREAM)],
            ),
            ("net_accept", smallvec![P::String("3".into())]),
            ("net_recvfrom", smallvec![P::Int(3), P::Int(10), P::Int(1)]),
            ("net_close", smallvec![P::String("3".into())]),
            ("net_poll", smallvec![P::VecBytes(vec![]), P::Int(1)]),
        ] {
            assert!(SocketRequest::decode(name, params).is_err(), "{name}");
        }
    }

    #[tokio::test]
    async fn batched_close_releases_even_when_cancelled_before_polling() {
        for polled in [false, true] {
            let net = open_net();
            let fd = tcp(&net);
            let engine = PendingCalls::default();
            engine.inbox.lock().unwrap().negotiated = true;
            let reply = net.async_reply(
                AsyncRequest::Socket(SocketRequest::Close(fd)),
                &engine.inbox,
                &crate::profile::Profile::new(),
            );
            let id = u64::from_le_bytes(reply[1..].try_into().unwrap());
            if polled {
                poll_fn(|cx| engine.poll_batch(cx)).await.unwrap();
            }
            crate::async_calls::SharedInboxExt::cancel_id(&*engine.inbox, id);
            assert!(!net.table.contains_key(&fd));
            engine.clear();
        }
    }

    #[tokio::test]
    async fn cancelled_readiness_can_be_replaced_before_aborted_future_is_polled() {
        let net = open_net();
        let fd = udp(&net);
        net.bind(fd, loopback(0)).unwrap();
        net.poll(&[(fd, POLLIN)], 0);
        let engine = PendingCalls::default();
        engine.inbox.lock().unwrap().negotiated = true;
        let first = net.wait_reply(&engine.inbox);
        let id = u64::from_le_bytes(first[1..].try_into().unwrap());
        assert!(poll_fn(|cx| engine.poll_batch(cx)).now_or_never().is_none());
        crate::async_calls::SharedInboxExt::cancel_id(&*engine.inbox, id);
        let next = net.wait_reply(&engine.inbox);
        assert_eq!(next[0], 2);
        assert!(poll_fn(|cx| engine.poll_batch(cx)).now_or_never().is_none());
        assert!(net.async_waiting.load(Ordering::Relaxed));
        engine.clear();
        assert!(!net.async_waiting.load(Ordering::Relaxed));
    }

    async fn wait_network(net: &Arc<Net>) -> std::io::Result<()> {
        poll_fn(|cx| net.poll_ready(cx)).await
    }

    fn queue_network(net: &Arc<Net>, engine: &PendingCalls) {
        engine.inbox.lock().unwrap().negotiated = true;

        assert_eq!(net.wait_reply(&engine.inbox)[0], 2);
        assert!(net.async_waiting.load(Ordering::Relaxed));
    }

    #[test]
    fn setup_defers_policy_checks_without_a_runtime() {
        use crate::net_policy::BlockList;

        let net = Arc::new(Net::new(
            NetworkPolicy::BlockList(BlockList::from_hosts(&["localhost"]).unwrap()),
            None,
        ));
        let engine = PendingCalls::default();
        engine.inbox.lock().unwrap().negotiated = true;
        let called = Arc::new(AtomicBool::new(false));
        let operation = called.clone();
        let reply = reply_for(
            &net,
            "192.0.2.1:9".parse().unwrap(),
            &engine.inbox,
            move |_| {
                operation.store(true, Ordering::Relaxed);
                7
            },
        );
        assert_eq!(reply[0], 2);
        assert!(!called.load(Ordering::Relaxed));
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async {
                assert_eq!(
                    poll_fn(|cx| engine.poll_batch(cx)).await.unwrap(),
                    Wake::Calls
                );
            });
        assert!(called.load(Ordering::Relaxed));
        assert_eq!(&engine.take_batch()[20..], int_reply(7));
        engine.delivered();
    }

    #[test]
    fn immediate_io_only_uses_syscalls_without_tokio_or_on_would_block() {
        use std::io::ErrorKind;
        for (result, expected, fallback) in [
            (Some(Ok(7)), Ok(7), false),
            (
                Some(Err(ErrorKind::PermissionDenied.into())),
                Err(errno::EACCES),
                false,
            ),
            (Some(Err(ErrorKind::WouldBlock.into())), Ok(9), true),
            (None, Ok(9), true),
        ] {
            let mut called = false;
            assert_eq!(
                immediate_io(result, || {
                    called = true;
                    Ok(9)
                }),
                expected
            );
            assert_eq!(called, fallback);
        }
        assert_eq!(
            immediate_io(Some(Err(std::io::ErrorKind::WouldBlock.into())), || {
                Err::<usize, _>(errno::EPIPE)
            }),
            Err(errno::EPIPE)
        );
    }

    #[tokio::test]
    async fn tcp_transfers_progress_without_yielding_to_the_reactor() {
        let net = open_net();

        let srv = tcp(&net);
        net.bind(srv, loopback(0)).unwrap();
        net.listen(srv, 1).unwrap();
        let cli = net.socket(AF_INET, SOCK_STREAM, 6).unwrap();
        connect_blocking(&net, cli, net.local_addr(srv).unwrap()).unwrap();
        wait(&net, srv, POLLIN);
        let (conn, _) = net.accept(srv).unwrap();
        for _ in 0..2 {
            assert_eq!(net.send(cli, b"ping"), Ok(4));
            wait(&net, conn, POLLIN);
            assert_eq!(net.recvfrom(conn, 4).unwrap(), (b"ping".to_vec(), None));
            assert_eq!(net.send(conn, b"pong"), Ok(4));
            wait(&net, cli, POLLIN);
            assert_eq!(net.recvfrom(cli, 4).unwrap().0, b"pong");
        }
        assert_eq!(registrations(&net).len(), 2);
        assert_eq!(net.peer_addr(cli).unwrap(), net.local_addr(conn).unwrap());
        assert_eq!(net.peer_addr(conn).unwrap(), net.local_addr(cli).unwrap());
        net.shutdown(cli, SHUT_WR).unwrap();
        wait(&net, conn, POLLIN);
        assert!(net.recvfrom(conn, 1).unwrap().0.is_empty());
        assert!(
            registrations(&net)
                .values()
                .all(|(runtime, _)| *runtime == tokio::runtime::Handle::current().id())
        );
    }

    #[tokio::test]
    async fn udp_transfers_preserve_addresses_empty_datagrams_and_cached_readiness() {
        let net = open_net();

        let fd = net.socket(AF_INET, SOCK_DGRAM, 17).unwrap();
        net.bind(fd, loopback(0)).unwrap();
        let addr = net.local_addr(fd).unwrap();
        let peer = std::net::UdpSocket::bind(loopback(0)).unwrap();
        peer.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let peer_addr = peer.local_addr().unwrap();
        assert_eq!(net.sendto(fd, b"ping", peer_addr), Ok(4));
        let mut buf = [0; 4];
        assert_eq!(peer.recv_from(&mut buf).unwrap(), (4, addr));
        assert_eq!(&buf, b"ping");
        peer.send_to(b"pong", addr).unwrap();
        wait(&net, fd, POLLIN);
        assert_eq!(
            net.recvfrom(fd, 4).unwrap(),
            (b"pong".to_vec(), Some(peer_addr))
        );

        assert_eq!(net.poll(&[(fd, POLLIN)], 0).0, 0);
        peer.send_to(b"ready", addr).unwrap();
        tokio::time::timeout(Duration::from_secs(2), wait_network(&net))
            .await
            .unwrap()
            .unwrap();
        assert!(cached_readable(&net, fd).unwrap().is_ok());
        assert_eq!(net.recvfrom(fd, 8).unwrap().0, b"ready");
        assert_eq!(net.recvfrom(fd, 8), Err(errno::EAGAIN));
        assert!(
            cached_readable(&net, fd).is_none(),
            "Tokio I/O must clear stale readiness"
        );

        peer.send_to(b"", addr).unwrap();
        wait(&net, fd, POLLIN);
        assert_eq!(net.recvfrom(fd, 0).unwrap(), (Vec::new(), Some(peer_addr)));
        assert_eq!(net.recvfrom(fd, 8), Err(errno::EAGAIN));
        net.connect(fd, peer_addr).unwrap();
        assert!(!registrations(&net).contains_key(&fd));
        assert_eq!(net.peer_addr(fd).unwrap(), peer_addr);
        assert_eq!(net.send(fd, b""), Ok(0));
        assert_eq!(peer.recv_from(&mut buf).unwrap(), (0, addr));
        assert_eq!(net.sendto(fd, b"same", peer_addr), Ok(4));
        assert_eq!(peer.recv_from(&mut buf).unwrap(), (4, addr));
        assert_eq!(&buf, b"same");
        net.disconnect(fd).unwrap();
        assert!(!registrations(&net).contains_key(&fd));
        assert_eq!(net.peer_addr(fd), Err(errno::ENOTCONN));
        assert_eq!(net.sendto(fd, b"free", peer_addr), Ok(4));
        assert_eq!(
            peer.recv_from(&mut buf).unwrap(),
            (4, net.local_addr(fd).unwrap())
        );
        assert_eq!(&buf, b"free");

        let unbound = udp(&net);
        assert_eq!(net.sendto(unbound, b"auto", peer_addr), Ok(4));
        let source = peer.recv_from(&mut buf).unwrap().1;
        assert_eq!(source.port(), net.local_addr(unbound).unwrap().port());
        assert!(!registrations(&net).contains_key(&unbound));
    }

    #[test]
    fn setup_io_survives_runtime_changes_without_driving_futures() {
        let net = open_net();
        let fd = udp(&net);
        net.bind(fd, loopback(0)).unwrap();
        let peer = std::net::UdpSocket::bind(loopback(0)).unwrap();
        peer.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let peer_addr = peer.local_addr().unwrap();
        let mut buf = [0; 4];
        for _ in 0..2 {
            let old = registrations(&net).get(&fd).copied();
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            runtime.block_on(async {
                assert_eq!(net.sendto(fd, b"data", peer_addr), Ok(4));
                assert_eq!(registrations(&net)[&fd].0, runtime.handle().id());
                assert_eq!(peer.recv_from(&mut buf).unwrap().0, 4);
                assert_eq!(&buf, b"data");
            });
            assert!(old.is_none_or(|old| old.1 != registrations(&net)[&fd].1));
            drop(runtime);
            assert_eq!(net.sendto(fd, b"sync", peer_addr), Ok(4));
            assert_eq!(peer.recv_from(&mut buf).unwrap().0, 4);
            assert_eq!(&buf, b"sync");
            peer.send_to(b"back", net.local_addr(fd).unwrap()).unwrap();
            wait(&net, fd, POLLIN);
            assert_eq!(net.recvfrom(fd, 4).unwrap().0, b"back");
        }
    }

    #[tokio::test]
    async fn tokio_transfers_keep_policy_checks_ahead_of_io() {
        let net = Arc::new(Net::new(NetworkPolicy::AllowList(AllowList::empty()), None));

        let fd = udp(&net);
        net.bind(fd, loopback(0)).unwrap();
        assert_eq!(net.sendto(fd, b"denied", loopback(9)), Err(errno::EACCES));
        assert!(registrations(&net).is_empty());
        // Establish a DNS association without the outbound-address check to
        // exercise the separate payload policy in connected send.
        net.connect_allowed(fd, loopback(53)).unwrap();
        assert_eq!(net.send(fd, b"not a DNS question"), Err(errno::EACCES));
        assert!(registrations(&net).is_empty());
    }

    #[test]
    fn readiness_io_errors_use_the_shared_failure_path() {
        let net = open_net();
        let fd = udp(&net);
        net.bind(fd, loopback(0)).unwrap();
        net.poll(&[(fd, POLLIN)], 0);
        let engine = PendingCalls::default();
        queue_network(&net, &engine);
        assert!(
            poll_fn(|cx| engine.poll_batch(cx))
                .now_or_never()
                .unwrap()
                .is_err()
        );
        assert!(!net.async_waiting.load(Ordering::Relaxed));
        engine.clear();
        assert!(!engine.is_pending());
    }

    #[tokio::test]
    async fn pending_readiness_observes_new_socket_interests() {
        let net = open_net();
        let first = udp(&net);
        net.bind(first, loopback(0)).unwrap();
        net.poll(&[(first, POLLIN)], 0);
        let pending = net.clone();
        let wait = tokio::spawn(async move { wait_network(&pending).await });
        tokio::task::yield_now().await;
        assert!(!wait.is_finished());
        assert!(registrations(&net).contains_key(&first));
        let second = udp(&net);
        net.bind(second, loopback(0)).unwrap();
        net.poll(&[(second, POLLIN)], 0);
        let peer = std::net::UdpSocket::bind(loopback(0)).unwrap();
        peer.send_to(b"new", net.local_addr(second).unwrap())
            .unwrap();
        tokio::time::timeout(Duration::from_secs(1), wait)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(net.recvfrom(second, 3).unwrap().0, b"new");
    }

    #[tokio::test]
    async fn binding_replaces_prebind_registration_and_preserves_local_address() {
        let net = open_net();
        let fd = tcp(&net);
        lock(&net.table.get(fd).unwrap())
            .register(tokio::runtime::Handle::current().id())
            .unwrap();
        assert!(registrations(&net).contains_key(&fd));
        net.bind(fd, loopback(0)).unwrap();
        assert!(!registrations(&net).contains_key(&fd));
        let bound = net.local_addr(fd).unwrap();
        assert_ne!(bound.port(), 0);
        net.listen(fd, 1).unwrap();
        lock(&net.table.get(fd).unwrap())
            .register(tokio::runtime::Handle::current().id())
            .unwrap();
        assert_eq!(net.local_addr(fd).unwrap(), bound);
    }

    #[tokio::test]
    async fn listening_replaces_stream_registration_and_wakes_the_waiter() {
        let net = open_net();
        let srv = tcp(&net);
        net.bind(srv, loopback(0)).unwrap();
        lock(&net.table.get(srv).unwrap())
            .interests
            .insert(PollFlags::IN);
        let wakes = Arc::new(WakeCount::default());
        let waker = std::task::Waker::from(wakes.clone());
        let mut cx = Context::from_waker(&waker);
        assert!(net.poll_ready(&mut cx).is_pending());
        assert!(registrations(&net).contains_key(&srv));
        wakes.0.store(0, Ordering::Relaxed);

        net.listen(srv, 1).unwrap();
        assert!(wakes.0.load(Ordering::Relaxed) > 0);
        assert!(!registrations(&net).contains_key(&srv));
        assert!(net.has_waitable());
        assert!(net.poll_ready(&mut cx).is_pending());
        let peer = std::net::TcpStream::connect(net.local_addr(srv).unwrap()).unwrap();
        tokio::time::timeout(Duration::from_secs(1), wait_network(&net))
            .await
            .unwrap()
            .unwrap();
        assert!(lock(&net.table.get(srv).unwrap()).has_accepted());
        assert_eq!(net.accept(srv).unwrap().1, Some(peer.local_addr().unwrap()));
    }

    #[tokio::test]
    async fn pending_readiness_survives_udp_reconnect_and_disconnect() {
        let net = Arc::new(Net::new(NetworkPolicy::AllowAll, Some(ListenPorts::all())));
        let fd = udp(&net);
        let reservation = std::net::UdpSocket::bind(loopback(0)).unwrap();
        let addr = reservation.local_addr().unwrap();
        drop(reservation);
        net.bind(fd, addr).unwrap();
        let first = std::net::UdpSocket::bind(loopback(0)).unwrap();
        let second = std::net::UdpSocket::bind(loopback(0)).unwrap();
        net.connect(fd, first.local_addr().unwrap()).unwrap();

        for reconnect in [true, false] {
            assert_eq!(net.poll(&[(fd, POLLIN)], 0).0, 0);
            let wakes = Arc::new(WakeCount::default());
            let waker = std::task::Waker::from(wakes.clone());
            let mut cx = Context::from_waker(&waker);
            assert!(net.poll_ready(&mut cx).is_pending());
            wakes.0.store(0, Ordering::Relaxed);
            if reconnect {
                net.connect(fd, second.local_addr().unwrap()).unwrap();
            } else {
                net.disconnect(fd).unwrap();
            }
            #[cfg(target_vendor = "apple")]
            assert!(wakes.0.load(Ordering::Relaxed) > 0);
            assert!(net.has_waitable());
            assert_eq!(net.local_addr(fd).unwrap(), addr);
            second.send_to(b"new", addr).unwrap();
            tokio::time::timeout(Duration::from_secs(1), wait_network(&net))
                .await
                .unwrap()
                .unwrap();
            assert_eq!(net.recvfrom(fd, 3).unwrap().0, b"new");
            assert_eq!(net.recvfrom(fd, 3), Err(errno::EAGAIN));
        }
    }

    #[test]
    fn readiness_submission_is_bounded_and_cancellation_releases_the_wait() {
        let net = open_net();
        let fd = udp(&net);
        net.bind(fd, loopback(0)).unwrap();
        net.poll(&[(fd, POLLIN)], 0);
        let engine = PendingCalls::default();
        queue_network(&net, &engine);

        assert_eq!(net.wait_reply(&engine.inbox), int_reply(-errno::EBUSY));
        engine.clear();
        assert!(!net.async_waiting.load(Ordering::Relaxed));
        let mut count = 0;
        while engine
            .inbox
            .lock()
            .unwrap()
            .submit_reply(std::future::pending())
            .is_ok()
        {
            count += 1;
            assert!(count <= 1024);
        }
        assert_eq!(count, 1024);
        assert_eq!(net.wait_reply(&engine.inbox), int_reply(-errno::ENOBUFS));
        assert!(!net.async_waiting.load(Ordering::Relaxed));
        engine.clear();
    }

    #[test]
    fn socket_churn_across_runtimes_releases_old_registrations() {
        let net = Arc::new(Net::new(NetworkPolicy::AllowAll, Some(ListenPorts::all())));
        let mut sockets: Vec<_> = (0..32)
            .map(|_| {
                let fd = udp(&net);
                net.bind(fd, loopback(0)).unwrap();
                (fd, net.local_addr(fd).unwrap())
            })
            .collect();
        let peer = std::net::UdpSocket::bind(loopback(0)).unwrap();
        for turn in 0..8u8 {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            runtime.block_on(async {
                let old = registrations(&net);
                let interests: Vec<_> = sockets.iter().map(|(fd, _)| (*fd, POLLIN)).collect();
                assert_eq!(net.poll(&interests, 0).0, 0);
                assert!(wait_network(&net).now_or_never().is_none());
                let current = registrations(&net);
                assert!(current.values().all(|s| s.0 == runtime.handle().id()));
                assert!(old.iter().all(|(fd, s)| s.1 != current[fd].1));
                for (fd, addr) in sockets.iter_mut().step_by(2) {
                    net.close(*fd).unwrap();
                    assert!(!net.table.contains_key(fd));
                    *fd = udp(&net);
                    net.bind(*fd, *addr).unwrap();
                }
                let interests: Vec<_> = sockets.iter().map(|(fd, _)| (*fd, POLLIN)).collect();
                assert_eq!(net.poll(&interests, 0).0, 0);
                assert!(wait_network(&net).now_or_never().is_none());
                assert_eq!(registrations(&net).len(), sockets.len());
                for (_, addr) in &sockets {
                    assert_eq!(peer.send_to(&[turn], addr).unwrap(), 1);
                }
                let mut remaining: HashSet<_> = sockets.iter().map(|(fd, _)| *fd).collect();
                tokio::time::timeout(Duration::from_secs(2), async {
                    while !remaining.is_empty() {
                        wait_network(&net).await.unwrap();
                        remaining.retain(|fd| match net.recvfrom(*fd, 1) {
                            Ok((bytes, _)) => {
                                assert_eq!(bytes, [turn]);
                                false
                            }
                            Err(e) if e == errno::EAGAIN => true,
                            Err(e) => panic!("recv failed: errno {e}"),
                        });
                    }
                })
                .await
                .unwrap();
                net.poll(&interests, 0);
                assert!(wait_network(&net).now_or_never().is_none());
            });
        }
        net.reset();
        assert_eq!(net.table.len(), 0);
        for (_, addr) in sockets {
            let _rebound = std::net::UdpSocket::bind(addr).unwrap();
        }
    }

    #[tokio::test]
    async fn live_policy_checks_use_typed_completions_and_cancel_before_side_effects() {
        use crate::net_policy::BlockList;
        let net = Arc::new(Net::new(
            NetworkPolicy::BlockList(BlockList::from_hosts(&["localhost"]).unwrap()),
            None,
        ));
        let addr = "192.0.2.1:9".parse().unwrap();
        let engine = PendingCalls::default();
        engine.inbox.lock().unwrap().negotiated = true;
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));

        assert_eq!(net.allow_outbound(&addr, true), Err(errno::EOPNOTSUPP));
        for cancel in [true, false] {
            let called = calls.clone();
            let reply = reply_for(&net, addr, &engine.inbox, move |_| {
                called.fetch_add(1, Ordering::Relaxed);
                42
            });
            assert_eq!(reply.len(), 9);
            assert_eq!(reply[0], 2);
            assert!(engine.is_pending());
            assert_eq!(calls.load(Ordering::Relaxed), 0);
            if cancel {
                engine.clear();
                assert!(poll_fn(|cx| engine.poll_batch(cx)).now_or_never().is_none());
            } else {
                assert_eq!(
                    tokio::time::timeout(
                        Duration::from_secs(2),
                        poll_fn(|cx| engine.poll_batch(cx))
                    )
                    .await
                    .unwrap()
                    .unwrap(),
                    Wake::Calls
                );
                let batch = engine.take_batch();
                assert_eq!(&batch[20..], int_reply(42));
                assert_eq!(calls.load(Ordering::Relaxed), 1);
                engine.delivered();
            }
        }
        assert!(!engine.is_pending());
    }

    /// A run's policy replaces the boot one with nothing learned, and a
    /// reset (a restore) puts the boot one back, again with nothing
    /// learned: neither destinations nor DNS answers cross a restore.
    #[test]
    fn a_runs_policy_lasts_until_reset_and_learns_afresh() {
        use crate::net_policy::tests::{dns_answer, dns_query};

        let resolver: SocketAddr = "8.8.8.8:53".parse().unwrap();
        let at_boot: SocketAddr = "203.0.113.9:443".parse().unwrap();
        let in_run: SocketAddr = "203.0.113.10:443".parse().unwrap();
        let listed: SocketAddr = "192.0.2.7:80".parse().unwrap();
        let learn = |net: &Net, ip| {
            net.policy()
                .unwrap()
                .learn_from_dns_answer(resolver, &dns_answer("localhost", ip))
        };
        let net = Net::new(
            NetworkPolicy::AllowList(AllowList::from_hosts(&["localhost"]).unwrap()),
            None,
        );
        learn(&net, at_boot.ip());
        assert_eq!(net.allow_outbound(&at_boot, false), Ok(()));
        assert_eq!(net.allow_outbound(&listed, false), Err(errno::EACCES));

        let run = AllowList::from_hosts(&["localhost", "192.0.2.7"]).unwrap();
        assert!(net.set_policy(NetworkPolicy::AllowList(run).detached()));
        assert_eq!(net.allow_outbound(&at_boot, false), Err(errno::EACCES));
        assert_eq!(net.allow_outbound(&listed, false), Ok(()));
        learn(&net, in_run.ip());
        assert_eq!(net.allow_outbound(&in_run, false), Ok(()));

        net.reset();
        for gone in [at_boot, in_run, listed] {
            assert_eq!(
                net.allow_outbound(&gone, false),
                Err(errno::EACCES),
                "{gone}"
            );
        }
        // The boot policy's rules are back: its name may still be asked.
        assert!(
            net.policy()
                .unwrap()
                .allows_query(&dns_query(&["localhost"]))
        );
    }

    /// A policy that learns `localhost` from one resolver, and helpers to
    /// ask and answer on a UDP socket with a chosen ID.
    struct DnsRig {
        net: Net,
        resolver: SocketAddr,
    }

    impl DnsRig {
        const OLD: &str = "203.0.113.9";

        fn new() -> Self {
            let resolver: SocketAddr = "192.0.2.53:53".parse().unwrap();
            let rig = DnsRig {
                net: Net::new(NetworkPolicy::AllowAll, None),
                resolver,
            };
            assert!(rig.net.set_policy(rig.listed()));
            rig
        }

        fn listed(&self) -> NetworkPolicy {
            let list = AllowList::from_hosts(&["localhost"]).unwrap();
            list.exempt_resolvers([self.resolver.ip()]);
            NetworkPolicy::AllowList(list)
        }

        fn swap(&self) {
            assert!(self.net.set_policy(self.listed()));
        }

        fn ask(&self, s: i32, id: u16) {
            let mut q = crate::net_policy::tests::dns_query(&["localhost"]);
            q[..2].copy_from_slice(&id.to_be_bytes());
            self.net.sendto(s, &q, self.resolver).unwrap();
        }

        /// Reads an answer for `localhost` at `ip`; true if it taught.
        fn answer(&self, s: i32, id: u16, ip: &str) -> bool {
            let mut a = crate::net_policy::tests::dns_answer("localhost", ip.parse().unwrap());
            a[..2].copy_from_slice(&id.to_be_bytes());
            let asked = self.net.answered(s, id);
            self.net.learn_answer(asked, self.resolver, &a);
            self.reaches(ip)
        }

        fn reaches(&self, ip: &str) -> bool {
            let to = SocketAddr::new(ip.parse().unwrap(), 443);
            self.net.allow_outbound(&to, false) == Ok(())
        }
    }

    /// An answer read after the policy was replaced teaches nothing if its
    /// question went out under the old one: it must not bring back an
    /// address the new policy excludes.  A question asked under the current
    /// policy does teach, and an answer nobody asked for does not.
    #[test]
    fn an_answer_to_a_question_asked_under_a_replaced_policy_teaches_nothing() {
        let rig = DnsRig::new();
        let s = udp(&rig.net);
        rig.ask(s, 1);
        rig.swap();
        assert!(!rig.answer(s, 1, DnsRig::OLD));

        rig.ask(s, 2);
        assert!(rig.answer(s, 2, DnsRig::OLD));
        assert!(!rig.answer(s, 3, "203.0.113.10"));
    }

    /// A question asked after a swap does not vouch for the answer to one
    /// asked before it, with another ID or with the same one, in either
    /// order of arrival.
    #[test]
    fn a_later_question_does_not_vouch_for_an_earlier_answer() {
        // Q1 before the swap, Q2 after: Q1's answer teaches nothing.
        let rig = DnsRig::new();
        let s = udp(&rig.net);
        rig.ask(s, 1);
        rig.swap();
        rig.ask(s, 2);
        assert!(!rig.answer(s, 1, DnsRig::OLD));

        // One ID asked before and after: the answers cannot be told
        // apart, so neither teaches, whichever is read first.
        for stale_last in [true, false] {
            let rig = DnsRig::new();
            let s = udp(&rig.net);
            rig.ask(s, 7);
            rig.swap();
            rig.ask(s, 7);
            let (first, second) = if stale_last {
                ("203.0.113.20", DnsRig::OLD)
            } else {
                (DnsRig::OLD, "203.0.113.20")
            };
            assert!(!rig.answer(s, 7, first));
            assert!(!rig.answer(s, 7, second));
            // A fresh ID still teaches.
            rig.ask(s, 8);
            assert!(rig.answer(s, 8, "203.0.113.30"));
        }
    }

    /// Pushing a stale question out of the waiting list with a flood of
    /// new ones does not let a later question reuse its ID: the ID stays
    /// tainted.  A flood under one policy loses only the oldest answers.
    #[test]
    fn a_flood_neither_frees_a_stale_id_nor_stops_learning() {
        let rig = DnsRig::new();
        let s = udp(&rig.net);
        rig.ask(s, 0xbeef);
        rig.swap();
        for id in 0..=MAX_QUESTIONS as u16 {
            rig.ask(s, id);
        }
        rig.ask(s, 0xbeef);
        assert!(!rig.answer(s, 0xbeef, DnsRig::OLD));

        // The oldest of the flood was dropped; the newest still teach.
        assert!(!rig.answer(s, 0, "203.0.113.40"));
        assert!(rig.answer(s, MAX_QUESTIONS as u16, "203.0.113.41"));
    }

    /// An ID whose question left the waiting list before the swap, pushed
    /// out by newer ones or used up by another datagram with its ID, is
    /// tainted all the same: its real answer may still be unread.
    #[test]
    fn an_id_asked_before_a_swap_stays_tainted_once_it_stops_waiting() {
        // Pushed out under the old policy.
        let rig = DnsRig::new();
        let s = udp(&rig.net);
        rig.ask(s, 0xbeef);
        for id in 0..MAX_QUESTIONS as u16 {
            rig.ask(s, id);
        }
        rig.swap();
        rig.ask(s, 0xbeef);
        assert!(!rig.answer(s, 0xbeef, DnsRig::OLD));

        // Used up by an earlier datagram with its ID.
        let rig = DnsRig::new();
        let s = udp(&rig.net);
        rig.ask(s, 0xbeef);
        assert!(rig.answer(s, 0xbeef, "203.0.113.60"));
        rig.swap();
        rig.ask(s, 0xbeef);
        assert!(!rig.answer(s, 0xbeef, DnsRig::OLD));
    }

    /// A resolver that keeps one socket for every lookup in flight (c-ares)
    /// sends A and AAAA for many names before any answer: each answer
    /// still teaches.
    #[test]
    fn a_burst_on_one_socket_learns_every_answer() {
        let rig = DnsRig::new();
        let s = udp(&rig.net);
        for id in 0..64 {
            rig.ask(s, id);
        }
        for id in 0..64u16 {
            assert!(rig.answer(s, id, &format!("203.0.113.{}", 100 + id)));
        }
    }

    /// Two questions sharing an ID under one policy (A and AAAA, say) get
    /// two answers, and each teaches.
    #[test]
    fn two_answers_to_one_id_both_teach() {
        let rig = DnsRig::new();
        let s = udp(&rig.net);
        rig.ask(s, 5);
        rig.ask(s, 5);
        assert!(rig.answer(s, 5, "203.0.113.50"));
        assert!(rig.answer(s, 5, "203.0.113.51"));
    }

    /// A question that failed to send is not recorded: no answer to it is
    /// coming, so none may be taken for one.
    #[test]
    fn a_question_that_fails_to_send_is_not_recorded() {
        let rig = DnsRig::new();
        let s = udp(&rig.net);
        // Too big for one datagram: the send fails after the name check.
        let mut big = crate::net_policy::tests::dns_query(&["localhost"]);
        big[..2].copy_from_slice(&9u16.to_be_bytes());
        big.resize(70_000, 0);
        assert!(rig.net.sendto(s, &big, rig.resolver).is_err());
        assert!(!rig.answer(s, 9, DnsRig::OLD));
    }

    /// The boot policy a restore puts back is the one the sandbox was
    /// booted with, not what the embedder does later through a clone of it.
    #[test]
    fn a_restore_ignores_changes_made_through_a_clone_of_the_boot_policy() {
        let extra: SocketAddr = "192.0.2.54:53".parse().unwrap();
        let list = AllowList::from_hosts(&["localhost"]).unwrap();
        let embedders = list.clone();
        let net = Net::new(NetworkPolicy::AllowList(list), None);
        embedders.exempt_resolvers([extra.ip()]);
        net.reset();
        assert_eq!(net.allow_outbound(&extra, true), Err(errno::EACCES));
    }

    /// A guest without a network gets none from a policy.
    #[test]
    fn a_disabled_network_takes_no_policy() {
        let net = Net::disabled();
        assert!(!net.set_policy(NetworkPolicy::AllowAll));
        assert!(net.policy().is_none());
        net.reset();
        assert!(net.policy().is_none());
    }

    /// A check deferred for a block-list lookup refuses if the policy was
    /// replaced, even when the old policy would allow it: replaced before
    /// the check is first polled, it answers at once, starting no lookup;
    /// replaced while the lookup runs, it refuses when the lookup ends.
    #[tokio::test]
    async fn a_deferred_check_refuses_once_its_policy_is_replaced() {
        use crate::net_policy::BlockList;
        for while_looking_up in [false, true] {
            // The lookup (of `localhost`, from the hosts file) runs on a
            // thread of its own and may win the race with the first poll;
            // an attempt it wins was decided under the old policy, as it
            // should be, and proves nothing here, so it is tried again.
            let mut attempts = 0;
            loop {
                attempts += 1;
                assert!(
                    attempts <= 50,
                    "the lookup always ended before the first poll"
                );
                let net = Arc::new(Net::new(
                    NetworkPolicy::BlockList(BlockList::from_hosts(&["localhost"]).unwrap()),
                    None,
                ));
                let addr = "192.0.2.1:9".parse().unwrap();
                let fd = udp(&net);
                let sock = net.table.get(fd).unwrap();
                let engine = PendingCalls::default();
                engine.inbox.lock().unwrap().negotiated = true;
                let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
                let called = calls.clone();
                let reply = net.authorized_reply(
                    &sock,
                    Some((addr, true)),
                    true,
                    &engine.inbox,
                    |_, _| Ok(()),
                    move |_, _, ()| {
                        called.fetch_add(1, Ordering::Relaxed);
                        42
                    },
                );
                assert_eq!(reply[0], 2);
                let woke = if while_looking_up {
                    // The first poll starts the lookup.
                    if poll_fn(|cx| engine.poll_batch(cx)).now_or_never().is_some() {
                        continue;
                    }
                    assert!(net.set_policy(NetworkPolicy::AllowAll));
                    tokio::time::timeout(
                        Duration::from_secs(2),
                        poll_fn(|cx| engine.poll_batch(cx)),
                    )
                    .await
                    .unwrap()
                } else {
                    assert!(net.set_policy(NetworkPolicy::AllowAll));
                    poll_fn(|cx| engine.poll_batch(cx))
                        .now_or_never()
                        .expect("answered without a lookup")
                };
                assert_eq!(woke.unwrap(), Wake::Calls, "{while_looking_up}");
                let batch = engine.take_batch();
                assert_eq!(
                    &batch[20..],
                    int_reply(-errno::EACCES),
                    "{while_looking_up}"
                );
                assert_eq!(calls.load(Ordering::Relaxed), 0);
                engine.delivered();
                break;
            }
        }
    }

    #[tokio::test]
    async fn connected_datagram_sends_defer_policy_and_recheck_the_peer() {
        use crate::net_policy::BlockList;

        let net = Arc::new(Net::new(
            NetworkPolicy::BlockList(BlockList::from_hosts(&["localhost"]).unwrap()),
            None,
        ));
        let engine = PendingCalls::default();
        engine.inbox.lock().unwrap().negotiated = true;
        let addr = "192.0.2.1:9".parse().unwrap();
        for close in [false, true] {
            let fd = udp(&net);
            assert_eq!(net.connect_reply(fd, addr, &engine.inbox), int_reply(0));
            let reply = net.send_reply(fd, b"blocked".to_vec(), &engine.inbox);
            assert_eq!(reply[0], 2);
            let error = if close {
                // A call submitted before the close still acts on its own
                // socket, as it would have inline.
                net.close(fd).unwrap();
                0
            } else {
                assert_eq!(
                    net.connect_reply(fd, loopback(9), &engine.inbox),
                    int_reply(0)
                );
                errno::EACCES
            };
            assert_eq!(
                tokio::time::timeout(Duration::from_secs(2), poll_fn(|cx| engine.poll_batch(cx)),)
                    .await
                    .unwrap()
                    .unwrap(),
                Wake::Calls
            );
            let batch = engine.take_batch();
            if close {
                assert_ne!(&batch[20..], int_reply(-errno::EBADF));
                assert_ne!(&batch[20..], int_reply(-errno::EACCES));
            } else {
                assert_eq!(&batch[20..], int_reply(-error));
            }
            engine.delivered();
            if !close {
                net.close(fd).unwrap();
            }
        }
    }

    /// A filter whose verdict on port 1 waits for `gate`; others are instant.
    fn gated_filter(gate: Arc<AtomicBool>) -> NetworkPolicy {
        use crate::net_policy::{Destination, Filter, NetworkFilter};
        struct Gated(Arc<AtomicBool>);
        impl NetworkFilter for Gated {
            fn allows_name(&self, _: &str) -> bool {
                true
            }
            fn allows(&self, d: &Destination<'_>) -> bool {
                if d.addr.port() == 1 {
                    while !self.0.load(Ordering::Relaxed) {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                }
                true
            }
        }
        NetworkPolicy::Filter(Filter::new(Gated(gate)))
    }

    /// Polls the inbox's pending calls, as the step loop does.
    fn drive(inbox: Arc<Mutex<crate::async_calls::Inbox>>) -> tokio::task::JoinHandle<()> {
        tokio::spawn(async move {
            let engine = PendingCalls::new(inbox);
            while poll_fn(|cx| engine.poll_batch(cx)).await.is_ok() {
                engine.take_batch();
                engine.delivered();
            }
        })
    }

    fn submit(
        net: &Arc<Net>,
        sock: &SocketRef,
        inbox: &Arc<Mutex<crate::async_calls::Inbox>>,
        port: u16,
        io: impl FnOnce() + Send + 'static,
    ) {
        let addr: SocketAddr = format!("192.0.2.1:{port}").parse().unwrap();
        let reply = net.authorized_reply(
            sock,
            Some((addr, true)),
            true,
            inbox,
            |_, _| Ok(()),
            move |_, _, ()| {
                io();
                0
            },
        );
        assert_eq!(reply[0], 2);
    }

    #[tokio::test]
    async fn pending_calls_on_one_socket_run_in_submission_order() {
        let gate = Arc::new(AtomicBool::new(false));
        let net = Arc::new(Net::new(gated_filter(gate.clone()), None));
        let inbox = Arc::new(Mutex::new(crate::async_calls::Inbox::default()));
        inbox.lock().unwrap().negotiated = true;
        let sock = net.table.get(udp(&net)).unwrap();
        let order = Arc::new(Mutex::new(Vec::new()));
        // The first call's verdict is the slow one; the second's is
        // instant, yet it must not act first.
        for (n, port) in [(1, 1), (2, 9)] {
            let order = order.clone();
            submit(&net, &sock, &inbox, port, move || {
                order.lock().unwrap().push(n)
            });
        }
        let driver = drive(inbox);
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert!(order.lock().unwrap().is_empty());
        gate.store(true, Ordering::Relaxed);
        tokio::time::timeout(Duration::from_secs(2), async {
            while order.lock().unwrap().len() < 2 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        assert_eq!(*order.lock().unwrap(), vec![1, 2]);
        driver.abort();
    }

    #[tokio::test]
    async fn a_cancelled_pending_call_never_acts_and_frees_its_turn() {
        let gate = Arc::new(AtomicBool::new(false));
        let net = Arc::new(Net::new(gated_filter(gate.clone()), None));
        let inbox = Arc::new(Mutex::new(crate::async_calls::Inbox::default()));
        inbox.lock().unwrap().negotiated = true;
        let sock = net.table.get(udp(&net)).unwrap();
        let acted = Arc::new(AtomicBool::new(false));
        for port in [1, 9] {
            let acted = acted.clone();
            submit(&net, &sock, &inbox, port, move || {
                acted.store(true, Ordering::Relaxed)
            });
        }
        let engine = PendingCalls::new(inbox);
        engine.clear();
        gate.store(true, Ordering::Relaxed);
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert!(!acted.load(Ordering::Relaxed));
        assert!(lock(&sock).turn.idle());
    }

    #[test]
    fn clearing_the_table_revokes_calls_authorized_earlier() {
        let net = open_net();
        let sock = net.table.get(udp(&net)).unwrap();
        net.table.clear();
        assert_eq!(
            net.sendto_on(3, &sock, b"x", loopback(9), None),
            Err(errno::EBADF)
        );
        assert_eq!(net.connect_on(3, &sock, loopback(9)), Err(errno::EBADF));
    }

    #[test]
    fn clearing_revokes_a_call_on_a_socket_closed_before() {
        let net = open_net();
        let fd = udp(&net);
        let sock = net.table.get(fd).unwrap();
        net.close(fd).unwrap();
        net.table.clear();
        assert_eq!(
            net.sendto_on(fd, &sock, b"x", loopback(9), None),
            Err(errno::EBADF)
        );
    }

    #[tokio::test]
    async fn a_dns_name_filter_on_a_stream_send_is_never_taken_inline() {
        use crate::net_policy::{Destination, Filter, NetworkFilter};
        struct Slow;
        impl NetworkFilter for Slow {
            fn allows_name(&self, _: &str) -> bool {
                std::thread::sleep(Duration::from_millis(200));
                true
            }
            fn allows(&self, _: &Destination<'_>) -> bool {
                true
            }
        }
        let net = Arc::new(Net::new(NetworkPolicy::Filter(Filter::new(Slow)), None));
        let inbox = Arc::new(Mutex::new(crate::async_calls::Inbox::default()));
        inbox.lock().unwrap().negotiated = true;
        let fd = net.socket(AF_INET, SOCK_STREAM, 0).unwrap();
        net.table.get(fd).unwrap().lock().unwrap().meta.peer = Some(loopback(53));
        let started = std::time::Instant::now();
        let reply = net.send_reply(fd, vec![0; 12], &inbox);
        assert_eq!(reply[0], 2);
        assert!(started.elapsed() < Duration::from_millis(100));
    }

    #[tokio::test]
    async fn a_pending_filter_call_does_not_hold_up_another_socket() {
        let gate = Arc::new(AtomicBool::new(false));
        let net = Arc::new(Net::new(gated_filter(gate.clone()), None));
        let inbox = Arc::new(Mutex::new(crate::async_calls::Inbox::default()));
        inbox.lock().unwrap().negotiated = true;
        let a = net.table.get(udp(&net)).unwrap();
        let b = net.table.get(udp(&net)).unwrap();
        let done = Arc::new(Mutex::new(Vec::new()));
        for (name, sock, port) in [("slow", &a, 1), ("fast", &b, 9)] {
            let done = done.clone();
            submit(&net, sock, &inbox, port, move || {
                done.lock().unwrap().push(name)
            });
        }
        let driver = drive(inbox);
        tokio::time::timeout(Duration::from_secs(2), async {
            while done.lock().unwrap().is_empty() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        assert_eq!(*done.lock().unwrap(), vec!["fast"]);
        gate.store(true, Ordering::Relaxed);
        driver.abort();
    }

    #[test]
    fn typed_network_calls_reject_closed_fds_before_authorization() {
        let net = open_net();
        let inbox = Arc::new(Mutex::new(crate::async_calls::Inbox::default()));
        let fd = udp(&net);
        net.close(fd).unwrap();
        assert_eq!(
            net.connect_reply(fd, loopback(9), &inbox),
            int_reply(-errno::EBADF)
        );
        assert_eq!(
            net.send_reply(fd, vec![1], &inbox),
            int_reply(-errno::EBADF)
        );
        assert_eq!(
            net.sendto_reply(fd, vec![1], loopback(9), &inbox),
            int_reply(-errno::EBADF)
        );
        assert!(!inbox.lock().unwrap().is_pending());
    }

    #[tokio::test]
    async fn network_policy_fast_paths_and_closed_fd_errors_keep_their_shape() {
        use crate::net_policy::BlockList;
        let inbox = Arc::new(Mutex::new(crate::async_calls::Inbox::default()));
        inbox.lock().unwrap().negotiated = true;
        let net = open_net();

        assert_eq!(reply_for(&net, loopback(9), &inbox, |_| 1), int_reply(1));
        assert!(!inbox.lock().unwrap().is_pending());

        let net = Arc::new(Net::new(
            NetworkPolicy::BlockList(BlockList::from_hosts(&["localhost"]).unwrap()),
            None,
        ));
        let fd = udp(&net);

        assert_eq!(
            reply_for(&net, loopback(9), &inbox, |_| panic!("denied")),
            int_reply(-errno::EACCES)
        );
        let addr = "192.0.2.1:9".parse().unwrap();
        assert_eq!(
            reply_for(&net, addr, &inbox, move |net| {
                ret(net.connect_allowed(fd, addr), |()| 0)
            })[0],
            2
        );
        net.close(fd).unwrap();
        let engine = PendingCalls::new(inbox);
        assert_eq!(
            poll_fn(|cx| engine.poll_batch(cx)).await.unwrap(),
            Wake::Calls
        );
        assert_eq!(&engine.take_batch()[20..], int_reply(-errno::EBADF));
        engine.delivered();
    }

    #[tokio::test]
    async fn a_slow_filter_runs_off_the_submission_path_and_keeps_its_verdict() {
        use crate::net_policy::{Destination, Filter, NetworkFilter};
        struct Slow(bool);
        impl NetworkFilter for Slow {
            fn allows_name(&self, _: &str) -> bool {
                true
            }
            fn allows(&self, _: &Destination<'_>) -> bool {
                std::thread::sleep(Duration::from_millis(300));
                self.0
            }
        }
        let addr: SocketAddr = "192.0.2.1:9".parse().unwrap();
        for (allow, expected) in [(true, 7), (false, -errno::EACCES)] {
            let inbox = Arc::new(Mutex::new(crate::async_calls::Inbox::default()));
            inbox.lock().unwrap().negotiated = true;
            let net = Arc::new(Net::new(
                NetworkPolicy::Filter(Filter::new(Slow(allow))),
                None,
            ));
            let started = std::time::Instant::now();
            let reply = reply_for(&net, addr, &inbox, move |_| {
                assert!(allow, "refused destinations are never acted on");
                7
            });
            // Submission returns at once with a pending call; only that call waits.
            assert_eq!(reply[0], 2);
            assert!(started.elapsed() < Duration::from_millis(150));
            let engine = PendingCalls::new(inbox);
            assert_eq!(
                poll_fn(|cx| engine.poll_batch(cx)).await.unwrap(),
                Wake::Calls
            );
            assert_eq!(&engine.take_batch()[20..], int_reply(expected));
            engine.delivered();
        }
    }

    #[tokio::test]
    async fn readiness_calls_share_batches_with_embedder_calls_and_timers() {
        let net = open_net();
        let fd = udp(&net);
        net.bind(fd, loopback(0)).unwrap();
        assert_eq!(net.poll(&[(fd, POLLIN)], 0).0, 0);
        let peer = std::net::UdpSocket::bind(loopback(0)).unwrap();
        let engine = PendingCalls::default();
        engine.inbox.lock().unwrap().negotiated = true;
        queue_network(&net, &engine);
        assert!(poll_fn(|cx| engine.poll_batch(cx)).now_or_never().is_none());
        let registration = registrations(&net)[&fd];
        for _ in 0..3 {
            assert_eq!(registration, registrations(&net)[&fd]);
            engine
                .inbox
                .lock()
                .unwrap()
                .submit(
                    "ready".into(),
                    String::new(),
                    crate::closure_handler(|_| futures::future::ready(Ok("7".into())).boxed()),
                )
                .unwrap();
            assert_eq!(
                poll_fn(|cx| engine.poll_batch(cx)).await.unwrap(),
                Wake::Calls
            );
            engine.delivered();
            assert_eq!(registration, registrations(&net)[&fd]);
        }
        peer.send_to(b"data", net.local_addr(fd).unwrap()).unwrap();
        tokio::time::sleep(Duration::from_millis(10)).await;
        engine.set_timer(Some(std::time::Instant::now() - Duration::from_secs(1)));
        engine
            .inbox
            .lock()
            .unwrap()
            .submit(
                "ready".into(),
                String::new(),
                crate::closure_handler(|_| futures::future::ready(Ok("7".into())).boxed()),
            )
            .unwrap();
        assert_eq!(
            poll_fn(|cx| engine.poll_batch(cx)).await.unwrap(),
            Wake::Calls
        );
        let batch = engine.take_batch();
        assert_eq!(u32::from_le_bytes(batch[4..8].try_into().unwrap()), 2);
        assert_eq!(
            batch.len(),
            39,
            "readiness uses an ordinary typed completion"
        );
        engine.delivered();
        assert!(!net.has_waitable());
        assert!(!engine.is_pending());
        assert!(poll_fn(|cx| engine.poll_batch(cx)).now_or_never().is_none());
    }

    #[tokio::test]
    async fn readiness_rechecks_changed_interests_and_rearms_each_direction() {
        let net = open_net();
        let fd = udp(&net);
        net.bind(fd, loopback(0)).unwrap();
        let peer = std::net::UdpSocket::bind(loopback(0)).unwrap();
        for _ in 0..2 {
            assert_eq!(net.poll(&[(fd, POLLIN)], 0).0, 0);
            let mut wait = Box::pin(wait_network(&net));
            assert!(futures::poll!(wait.as_mut()).is_pending());
            peer.send_to(b"data", net.local_addr(fd).unwrap()).unwrap();
            tokio::time::sleep(Duration::from_millis(10)).await;
            // A synchronous guest poll/recv consumes the interest before the
            // shared engine observes its queued readiness.
            assert_eq!(net.poll(&[(fd, POLLIN)], 0).0, 1);
            assert_eq!(net.recvfrom(fd, 16).unwrap().0, b"data");
            assert!(wait.now_or_never().unwrap().is_ok());

            lock(&net.table.get(fd).unwrap())
                .interests
                .insert(PollFlags::OUT);
            tokio::time::timeout(Duration::from_secs(1), wait_network(&net))
                .await
                .unwrap()
                .unwrap();
            assert!(!net.has_waitable());
        }
    }

    #[tokio::test]
    async fn persistent_waits_do_not_retain_closed_reset_or_dropped_sockets() {
        for action in 0..3 {
            let net = open_net();
            let fd = udp(&net);
            net.bind(fd, loopback(0)).unwrap();
            let addr = net.local_addr(fd).unwrap();
            net.poll(&[(fd, POLLIN)], 0);
            let engine = PendingCalls::default();
            queue_network(&net, &engine);
            let wakes = Arc::new(WakeCount::default());
            let waker = std::task::Waker::from(wakes.clone());
            let mut cx = Context::from_waker(&waker);
            assert!(engine.poll_batch(&mut cx).is_pending());
            assert!(registrations(&net).contains_key(&fd));
            wakes.0.store(0, Ordering::Relaxed);
            match action {
                0 => net.close(fd).unwrap(),
                1 => net.reset(),
                _ => drop(net),
            }
            // No intervening engine poll or prune: close/rebind can happen
            // during one guest entry while its old future is still retained.
            assert!(wakes.0.load(Ordering::Relaxed) > 0);
            let _rebound = std::net::UdpSocket::bind(addr).unwrap();
            assert_eq!(
                engine.poll_batch(&mut cx).map(Result::unwrap),
                Poll::Ready(Wake::Calls)
            );
            engine.clear();
        }
    }

    #[test]
    fn readiness_reports_io_errors_and_rebinds_after_runtime_changes() {
        let net = open_net();
        let fd = udp(&net);
        net.bind(fd, loopback(0)).unwrap();
        net.poll(&[(fd, POLLIN)], 0);
        assert!(
            wait_network(&net).now_or_never().unwrap().is_err(),
            "missing runtime must be an error"
        );
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            assert!(wait_network(&net).now_or_never().is_none());
        });
        drop(runtime);
        assert!(wait_network(&net).now_or_never().unwrap().is_err());
        net.poll(&[(fd, POLLIN)], 0);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            assert!(wait_network(&net).now_or_never().is_none());
            let peer = std::net::UdpSocket::bind(loopback(0)).unwrap();
            peer.send_to(b"data", net.local_addr(fd).unwrap()).unwrap();
            tokio::time::timeout(Duration::from_secs(1), wait_network(&net))
                .await
                .unwrap()
                .unwrap();
        });
    }

    #[tokio::test]
    async fn clearing_shared_waits_keeps_live_sockets_but_discards_their_wakes() {
        let net = open_net();
        let fd = udp(&net);
        net.bind(fd, loopback(0)).unwrap();
        net.poll(&[(fd, POLLIN)], 0);
        let engine = PendingCalls::default();
        queue_network(&net, &engine);
        assert!(poll_fn(|cx| engine.poll_batch(cx)).now_or_never().is_none());
        engine.clear();
        assert!(!net.async_waiting.load(Ordering::Relaxed));
        let peer = std::net::UdpSocket::bind(loopback(0)).unwrap();
        peer.send_to(b"data", net.local_addr(fd).unwrap()).unwrap();
        tokio::time::sleep(Duration::from_millis(10)).await;
        assert!(poll_fn(|cx| engine.poll_batch(cx)).now_or_never().is_none());
        queue_network(&net, &engine);
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(1), poll_fn(|cx| engine.poll_batch(cx)))
                .await
                .unwrap()
                .unwrap(),
            Wake::Calls
        );
        assert_eq!(net.recvfrom(fd, 16).unwrap().0, b"data");
    }

    #[tokio::test]
    async fn async_readiness_rearms_without_stale_events_and_releases_sockets() {
        let net = open_net();

        let fd = udp(&net);
        net.bind(fd, loopback(0)).unwrap();
        let peer = std::net::UdpSocket::bind(loopback(0)).unwrap();
        let addr = net.local_addr(fd).unwrap();
        for _ in 0..2 {
            assert_eq!(net.poll(&[(fd, POLLIN)], 0).0, 0);
            assert!(
                tokio::time::timeout(Duration::from_millis(20), wait_network(&net))
                    .await
                    .is_err()
            );
            peer.send_to(b"data", addr).unwrap();
            tokio::time::timeout(Duration::from_secs(1), wait_network(&net))
                .await
                .unwrap()
                .unwrap();
            assert!(!net.has_waitable());
            assert_eq!(net.recvfrom(fd, 16).unwrap().0, b"data");
        }
        assert_eq!(registrations(&net).len(), 1);
        net.table.remove(fd).unwrap();
        assert_eq!(net.table.len(), 0);
    }

    #[tokio::test]
    async fn async_listener_preserves_accepts_across_wait_cancellation_and_guest_polling() {
        let net = open_net();
        let srv = tcp(&net);
        net.bind(srv, loopback(0)).unwrap();
        net.listen(srv, 4).unwrap();
        for _ in 0..2 {
            assert_eq!(net.poll(&[(srv, POLLIN | POLLOUT)], 0), (0, vec![0]));
            assert!(
                tokio::time::timeout(Duration::from_millis(20), wait_network(&net))
                    .await
                    .is_err()
            );
            let peer = std::net::TcpStream::connect(net.local_addr(srv).unwrap()).unwrap();
            tokio::time::timeout(Duration::from_secs(1), wait_network(&net))
                .await
                .unwrap()
                .unwrap();
            assert!(lock(&net.table.get(srv).unwrap()).has_accepted());
            // A second wait must not consume another connection or overwrite
            // the first. Its writable interest must not wake spuriously.
            lock(&net.table.get(srv).unwrap())
                .interests
                .insert(PollFlags::IN);
            wait_network(&net).await.unwrap();
            assert_eq!(net.poll(&[(srv, POLLIN | POLLOUT)], 0), (1, vec![POLLIN]));
            let (fd, addr) = net.accept(srv).unwrap();
            assert_eq!(addr, Some(peer.local_addr().unwrap()));
            assert_eq!(net.recvfrom(fd, 1), Err(errno::EAGAIN));
            net.close(fd).unwrap();
        }
        net.close(srv).unwrap();
        assert_eq!(net.table.len(), 0);
    }

    #[tokio::test]
    async fn async_stream_connect_read_rearm_and_eof() {
        use std::io::Write;
        let net = open_net();

        let listener = std::net::TcpListener::bind(loopback(0)).unwrap();
        let fd = tcp(&net);
        let result = net.connect(fd, listener.local_addr().unwrap());
        assert!(
            result == Ok(()) || result == Err(errno::EINPROGRESS),
            "{result:?}"
        );
        let (mut peer, _) = listener.accept().unwrap();
        lock(&net.table.get(fd).unwrap())
            .interests
            .insert(PollFlags::OUT);
        tokio::time::timeout(Duration::from_secs(1), wait_network(&net))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(net.getsockopt(fd, SOL_SOCKET, SO_ERROR).unwrap(), 0);
        for _ in 0..2 {
            assert_eq!(net.poll(&[(fd, POLLIN)], 0).0, 0);
            assert!(
                tokio::time::timeout(Duration::from_millis(20), wait_network(&net))
                    .await
                    .is_err()
            );
            peer.write_all(b"ping").unwrap();
            tokio::time::timeout(Duration::from_secs(1), wait_network(&net))
                .await
                .unwrap()
                .unwrap();
            assert_eq!(net.recvfrom(fd, 4).unwrap().0, b"ping");
            assert_eq!(net.recvfrom(fd, 4), Err(errno::EAGAIN));
            assert!(cached_readable(&net, fd).is_none());
        }
        assert_eq!(net.poll(&[(fd, POLLIN)], 0).0, 0);
        peer.shutdown(std::net::Shutdown::Write).unwrap();
        tokio::time::timeout(Duration::from_secs(1), wait_network(&net))
            .await
            .unwrap()
            .unwrap();
        assert!(net.recvfrom(fd, 1).unwrap().0.is_empty());
    }

    #[tokio::test]
    async fn async_stream_writability_recovers_after_backpressure() {
        use std::io::Read;
        let net = open_net();

        let listener = std::net::TcpListener::bind(loopback(0)).unwrap();
        let fd = tcp(&net);
        connect_blocking(&net, fd, listener.local_addr().unwrap()).unwrap();
        let (mut peer, _) = listener.accept().unwrap();
        net.setsockopt(fd, SOL_SOCKET, SO_SNDBUF, 4096).unwrap();
        let chunk = [1u8; 65536];
        let mut sent = 0;
        loop {
            match net.send(fd, &chunk) {
                Ok(n) => sent += n,
                Err(e) if e == errno::EAGAIN => break,
                Err(e) => panic!("send failed: {e}"),
            }
            assert!(sent < 16 * 1024 * 1024, "failed to fill the send buffer");
        }
        // ACKs may free buffer space between EAGAIN and this poll, even
        // before the peer reads. Either readiness result is legitimate.
        let (ready, _) = net.poll(&[(fd, POLLOUT)], 0);
        assert!(ready == 0 || ready == 1);
        let reader = std::thread::spawn(move || {
            peer.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let mut data = vec![0; sent];
            peer.read_exact(&mut data).unwrap();
            peer
        });
        tokio::time::timeout(Duration::from_secs(5), wait_network(&net))
            .await
            .unwrap()
            .unwrap();
        let _peer = reader.join().unwrap();
        assert!(net.send(fd, b"more").unwrap() > 0);
    }

    #[tokio::test]
    async fn closing_or_resetting_sockets_wakes_pending_readiness_and_releases_ports() {
        use futures::{FutureExt, poll};
        for reset in [false, true] {
            let net = open_net();
            let fd = udp(&net);
            net.bind(fd, loopback(0)).unwrap();
            let addr = net.local_addr(fd).unwrap();
            assert_eq!(net.poll(&[(fd, POLLIN)], 0).0, 0);
            let mut wait = wait_network(&net).boxed();
            assert!(poll!(&mut wait).is_pending());
            if reset {
                net.reset();
            } else {
                net.close(fd).unwrap();
            }
            tokio::time::timeout(Duration::from_secs(1), wait)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(net.table.len(), 0);
            assert!(!net.has_waitable());
            let _rebound = std::net::UdpSocket::bind(addr).unwrap();
        }
    }

    #[test]
    fn async_registration_moves_between_runtimes_without_losing_accepts() {
        let net = open_net();
        let srv = tcp(&net);
        net.bind(srv, loopback(0)).unwrap();
        net.listen(srv, 1).unwrap();
        assert_eq!(net.poll(&[(srv, POLLIN)], 0).0, 0);
        let peer = std::net::TcpStream::connect(net.local_addr(srv).unwrap()).unwrap();
        for _ in 0..2 {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            runtime.block_on(async {
                lock(&net.table.get(srv).unwrap())
                    .interests
                    .insert(PollFlags::IN);
                tokio::time::timeout(Duration::from_secs(1), wait_network(&net))
                    .await
                    .unwrap()
                    .unwrap();
                assert_eq!(registrations(&net)[&srv].0, runtime.handle().id());
                assert!(lock(&net.table.get(srv).unwrap()).has_accepted());
            });
        }
        assert_eq!(net.poll(&[(srv, POLLIN)], 0), (1, vec![POLLIN]));
        assert_eq!(net.accept(srv).unwrap().1, Some(peer.local_addr().unwrap()));
    }

    #[tokio::test]
    async fn buffered_listener_errors_reach_guest_accept_and_poll_counts_each_entry() {
        let net = open_net();
        let srv = tcp(&net);
        net.bind(srv, loopback(0)).unwrap();
        net.listen(srv, 1).unwrap();
        assert_eq!(net.poll(&[(srv, POLLIN)], 0).0, 0);
        assert!(
            tokio::time::timeout(Duration::from_millis(20), wait_network(&net))
                .await
                .is_err()
        );
        {
            let sock = net.table.get(srv).unwrap();
            let mut sock = lock(&sock);
            let AsyncSocketIo::Listener { accepted, .. } =
                &mut sock.registration.as_mut().unwrap().io
            else {
                panic!("listener registered as a stream");
            };
            *accepted = Some(Err(std::io::ErrorKind::ConnectionAborted.into()));
        }
        assert_eq!(
            net.poll(&[(srv, POLLIN), (srv, POLLIN), (-1, POLLOUT)], 1000),
            (3, vec![POLLIN, POLLIN, POLLNVAL])
        );
        assert_eq!(net.poll(&[(srv, POLLIN)], -1).0, -errno::EINVAL);
        assert_eq!(net.accept(srv), Err(errno::ECONNABORTED));
        assert_eq!(net.poll(&[(srv, POLLIN)], 0).0, 0);
    }

    /// Wait until `fd` reports `events` (bounded), returning revents.
    fn wait(net: &Net, fd: i32, events: i16) -> i16 {
        let (ready, rev) = net.poll(&[(fd, events)], 5000);
        assert!(
            ready > 0,
            "poll timed out waiting for {events:#x} on fd {fd}"
        );
        rev[0]
    }

    /// Connect as the guest's socket layer does: a connect in progress is
    /// completed by waiting for `POLLOUT` and reading `SO_ERROR`.
    fn connect_blocking(net: &Net, fd: i32, addr: SocketAddr) -> Res<()> {
        match net.connect(fd, addr) {
            Err(e) if e == errno::EINPROGRESS => {
                wait(net, fd, POLLOUT);
                match net.getsockopt(fd, SOL_SOCKET, SO_ERROR)? {
                    0 => Ok(()),
                    e => Err(e),
                }
            }
            r => r,
        }
    }

    /// Receive, retrying on EAGAIN until data or EOF arrives.  Like the
    /// guest driver, only proceeds on `POLLIN` — EOF must report it too.
    fn recv(net: &Net, fd: i32) -> Vec<u8> {
        loop {
            assert_ne!(wait(net, fd, POLLIN) & POLLIN, 0, "readable without POLLIN");
            match net.recvfrom(fd, 65536) {
                Ok((data, _)) => return data,
                Err(e) if e == errno::EAGAIN => continue,
                Err(e) => panic!("recvfrom failed: errno {e}"),
            }
        }
    }

    #[test]
    fn tcp_loopback_round_trip() {
        let net = open_net();
        let srv = tcp(&net);
        net.bind(srv, loopback(0)).unwrap();
        net.listen(srv, 4).unwrap();
        let addr = net.local_addr(srv).unwrap();
        assert_eq!(net.getsockopt(srv, SOL_SOCKET, SO_ACCEPTCONN).unwrap(), 1);

        let cli = tcp(&net);
        assert_eq!(net.peer_addr(cli), Err(errno::ENOTCONN));
        connect_blocking(&net, cli, addr).unwrap();
        assert_eq!(net.connect(cli, addr), Err(errno::EISCONN));
        assert_eq!(net.peer_addr(cli).unwrap(), addr);

        assert_ne!(wait(&net, srv, POLLIN) & POLLIN, 0);
        let (conn, peer) = net.accept(srv).unwrap();
        assert_eq!(peer, Some(net.local_addr(cli).unwrap()));
        // Nothing pending on the listener any more, and an idle stream is
        // writable but not readable.
        let (ready, rev) = net.poll(&[(srv, POLLIN), (cli, POLLIN | POLLOUT)], 0);
        assert_eq!((ready, rev), (1, vec![0, POLLOUT]));
        assert_eq!(net.recvfrom(cli, 64), Err(errno::EAGAIN));

        assert_eq!(net.send(cli, b"ping").unwrap(), 4);
        assert_eq!(recv(&net, conn), b"ping");

        assert_eq!(
            net.getsockopt(cli, SOL_SOCKET, SO_TYPE).unwrap(),
            SOCK_STREAM
        );
        assert_eq!(net.getsockopt(cli, SOL_SOCKET, SO_ERROR).unwrap(), 0);
        net.setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, 1).unwrap();
        assert_eq!(net.getsockopt(cli, IPPROTO_TCP, TCP_NODELAY).unwrap(), 1);
        assert_eq!(
            net.getsockopt(cli, SOL_SOCKET, 9999),
            Err(errno::ENOPROTOOPT)
        );
        assert_eq!(
            net.setsockopt(cli, SOL_SOCKET, SO_LINGER, 1),
            Err(errno::EINVAL)
        );
        // glibc's resolver requires this to succeed.
        net.setsockopt(cli, IPPROTO_IP, IP_RECVERR, 1).unwrap();
        assert_eq!(net.getsockopt(cli, IPPROTO_IP, IP_RECVERR).unwrap(), 0);

        // Half-close → EOF on the other side.
        net.shutdown(cli, SHUT_WR).unwrap();
        assert!(recv(&net, conn).is_empty());

        for fd in [cli, conn, srv] {
            net.close(fd).unwrap();
        }
        assert_eq!(net.close(cli), Err(errno::EBADF));
    }

    /// A send that outruns the peer must never block the host: the guest
    /// driver relies on `-EAGAIN` to yield to the receiving thread.
    #[test]
    fn large_transfer_never_blocks() {
        let net = open_net();
        let srv = tcp(&net);
        net.bind(srv, loopback(0)).unwrap();
        net.listen(srv, 1).unwrap();
        let cli = tcp(&net);
        connect_blocking(&net, cli, net.local_addr(srv).unwrap()).unwrap();
        wait(&net, srv, POLLIN);
        let (conn, _) = net.accept(srv).unwrap();

        let chunk = vec![0xAAu8; 60 * 1024];
        let total = 4 * 1024 * 1024;
        let (mut sent, mut received) = (0usize, 0usize);
        while sent < total {
            match net.send(cli, &chunk[..chunk.len().min(total - sent)]) {
                Ok(n) => sent += n,
                Err(e) => assert_eq!(e, errno::EAGAIN),
            }
            // Drain whatever has arrived so the sender can make progress.
            while let Ok((data, _)) = net.recvfrom(conn, 65536) {
                received += data.len();
            }
            if sent == received {
                continue;
            }
            wait(&net, conn, POLLIN);
        }
        while received < total {
            received += recv(&net, conn).len();
        }
        assert_eq!(received, total);
    }

    /// The guest driver polls every socket for `POLLIN|POLLOUT` as soon as
    /// it is created and caches the answer: a fresh, unconnected socket
    /// must not claim to be readable, or the guest spins on it.
    #[test]
    fn fresh_socket_is_not_readable() {
        let net = open_net();
        let s = tcp(&net);
        let (_, rev) = net.poll(&[(s, POLLIN | POLLOUT)], 0);
        assert_eq!(rev[0] & POLLIN, 0, "unconnected socket reported readable");
    }

    /// The guest driver polls every socket for `POLLIN|POLLOUT`, listeners
    /// included: an idle listener must report neither, not an error.
    #[test]
    fn poll_listener_for_pollout() {
        let net = open_net();
        let srv = tcp(&net);
        net.bind(srv, loopback(0)).unwrap();
        net.listen(srv, 1).unwrap();
        assert_eq!(net.poll(&[(srv, POLLIN | POLLOUT)], 0), (0, vec![0]));
        let cli = tcp(&net);
        connect_blocking(&net, cli, net.local_addr(srv).unwrap()).unwrap();
        assert_eq!(
            wait(&net, srv, POLLIN | POLLOUT) & (POLLIN | POLLOUT),
            POLLIN
        );
    }

    #[test]
    fn udp_loopback_sendto_recvfrom() {
        let net = open_net();
        let a = udp(&net);
        net.bind(a, loopback(0)).unwrap();
        let a_addr = net.local_addr(a).unwrap();
        assert_eq!(net.getsockopt(a, SOL_SOCKET, SO_TYPE).unwrap(), SOCK_DGRAM);
        assert_eq!(net.listen(a, 1), Err(errno::EOPNOTSUPP));
        assert_eq!(net.recvfrom(a, 64), Err(errno::EAGAIN));

        let b = udp(&net);
        net.bind(b, loopback(0)).unwrap();
        assert_eq!(net.sendto(b, b"dgram", a_addr).unwrap(), 5);
        assert_ne!(wait(&net, a, POLLIN) & POLLIN, 0);
        let (data, from) = net.recvfrom(a, 64).unwrap();
        assert_eq!(data, b"dgram");
        assert_eq!(from, Some(net.local_addr(b).unwrap()));

        // Connected UDP can use plain send.
        connect_blocking(&net, b, a_addr).unwrap();
        assert_eq!(net.send(b, b"x").unwrap(), 1);
        assert_eq!(recv(&net, a), b"x");
    }

    #[test]
    fn ipv6_loopback_socket() {
        let net = open_net();
        let addr = SocketAddr::new(Ipv6Addr::LOCALHOST.into(), 0);
        let Ok(s) = net.socket(AF_INET6, SOCK_STREAM, 0) else {
            eprintln!("SKIP: no IPv6");
            return;
        };
        if net.bind(s, addr).is_err() {
            eprintln!("SKIP: no IPv6 loopback");
            return;
        }
        assert_eq!(net.local_addr(s).unwrap().ip(), addr.ip());
        assert!(net.getsockopt(s, IPPROTO_IPV6, IPV6_V6ONLY).is_ok());
    }

    /// What glibc's getaddrinfo() does to sort a dual-stack answer: one
    /// IPv6 UDP socket, connected to an IPv6 candidate, disconnected, then
    /// connected to an IPv4 one, whose source address must be v4-mapped.
    #[test]
    fn disconnect_resets_datagram_association() {
        let net = open_net();
        let Ok(s) = net.socket(AF_INET6, SOCK_DGRAM, 0) else {
            eprintln!("SKIP: no IPv6");
            return;
        };
        let v6 = SocketAddr::new(Ipv6Addr::LOCALHOST.into(), 8000);
        if net.connect(s, v6).is_err() {
            eprintln!("SKIP: no IPv6 loopback");
            return;
        }
        assert_eq!(net.peer_addr(s).unwrap(), v6);

        net.disconnect(s).unwrap();
        assert_eq!(net.peer_addr(s), Err(errno::ENOTCONN));

        // A dual-stack socket takes the IPv4 candidate as is on Linux, where
        // glibc runs; Windows wants it spelled v4-mapped and refuses a raw
        // IPv4 address on an IPv6 socket.
        #[cfg(target_os = "linux")]
        {
            net.connect(s, loopback(8000)).unwrap();
            assert_eq!(net.peer_addr(s).unwrap().port(), 8000);
            let local = net.local_addr(s).unwrap();
            assert!(
                matches!(local.ip(), IpAddr::V6(ip) if ip.to_ipv4_mapped().is_some()),
                "source after an IPv4 reconnect must be v4-mapped, got {local}"
            );
        }

        // A stream socket has no association to dissolve this way.
        assert_eq!(net.disconnect(tcp(&net)), Err(errno::EOPNOTSUPP));
    }

    /// A datagram socket bound to a port keeps it across a reconnect and a
    /// disconnect, as on Linux (macOS replaces the host socket for both).
    #[test]
    fn datagram_rebind_keeps_bound_port() {
        let port = std::net::UdpSocket::bind(loopback(0))
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let net = Net::new(
            NetworkPolicy::AllowAll,
            Some(ListenPorts::from_ports([port])),
        );
        let s = udp(&net);
        net.setsockopt(s, SOL_SOCKET, SO_REUSEADDR, 1).unwrap();
        net.bind(s, loopback(port)).unwrap();
        net.connect(s, loopback(9)).unwrap();
        net.connect(s, loopback(10)).unwrap();
        net.connect(s, loopback(10)).unwrap();
        assert_eq!(net.peer_addr(s).unwrap().port(), 10);
        assert_eq!(net.local_addr(s).unwrap().port(), port);
        // Windows takes SO_REUSEADDR without setting it (see `setsockopt`).
        #[cfg(not(windows))]
        assert_ne!(net.getsockopt(s, SOL_SOCKET, SO_REUSEADDR).unwrap(), 0);
        net.disconnect(s).unwrap();
        assert_eq!(net.local_addr(s).unwrap().port(), port);
        net.connect(s, loopback(11)).unwrap();
        assert_eq!(net.local_addr(s).unwrap().port(), port);

        // A reconnect that fails (an IPv6 peer for an IPv4 socket) leaves
        // the socket connected where it was.
        let v6 = SocketAddr::new(Ipv6Addr::LOCALHOST.into(), 9);
        assert!(net.connect(s, v6).is_err());
        assert_eq!(net.peer_addr(s).unwrap().port(), 11);
        assert_eq!(net.local_addr(s).unwrap().port(), port);
        net.send(s, b"still connected").unwrap();
    }

    #[test]
    fn connection_refused_is_linux_errno() {
        let net = open_net();
        // Bound but not listening: a SYN is answered with RST.  macOS drops
        // it instead, so there the port is freed and nothing holds it.
        let closed = tcp(&net);
        net.bind(closed, loopback(0)).unwrap();
        let addr = net.local_addr(closed).unwrap();
        #[cfg(target_vendor = "apple")]
        net.close(closed).unwrap();
        let c = tcp(&net);
        assert_eq!(connect_blocking(&net, c, addr), Err(errno::ECONNREFUSED));
        // The fd survives a failed connect so the guest can close it.
        net.close(c).unwrap();
    }

    #[tokio::test]
    async fn refused_connection_wakes_async_wait_with_original_socket_error() {
        let net = open_net();
        let closed = tcp(&net);
        net.bind(closed, loopback(0)).unwrap();
        let addr = net.local_addr(closed).unwrap();
        net.close(closed).unwrap();
        let fd = tcp(&net);
        net.poll(&[(fd, POLLIN | POLLOUT)], 0);
        let waker = futures::task::noop_waker();
        if let Poll::Ready(result) = net.poll_ready(&mut Context::from_waker(&waker)) {
            result.unwrap();
        }
        match net.connect(fd, addr) {
            Err(errno::EINPROGRESS) => {
                if net.poll(&[(fd, POLLIN | POLLOUT)], 0).0 == 0 {
                    match tokio::time::timeout(Duration::from_secs(10), wait_network(&net)).await {
                        Ok(result) => result.unwrap(),
                        Err(error) => panic!(
                            "refused connect did not wake the reactor: {error}; poll={:?}, SO_ERROR={:?}",
                            net.poll(&[(fd, POLLIN | POLLOUT)], 0),
                            net.getsockopt(fd, SOL_SOCKET, SO_ERROR),
                        ),
                    }
                }
                assert_ne!(net.poll(&[(fd, POLLOUT)], 0).1[0] & POLLOUT, 0);
                assert_eq!(
                    net.getsockopt(fd, SOL_SOCKET, SO_ERROR),
                    Ok(errno::ECONNREFUSED)
                );
            }
            result => assert_eq!(result, Err(errno::ECONNREFUSED)),
        }
    }

    #[test]
    fn unsupported_family_type_and_protocol() {
        let net = open_net();
        assert_eq!(net.socket(99, SOCK_STREAM, 0), Err(errno::EAFNOSUPPORT));
        assert_eq!(net.socket(AF_INET, 3, 0), Err(errno::EPROTONOSUPPORT));
        // Explicit matching protocols are accepted, mismatched ones rejected.
        net.close(net.socket(AF_INET, SOCK_STREAM, 6).unwrap())
            .unwrap();
        net.close(net.socket(AF_INET, SOCK_DGRAM, 17).unwrap())
            .unwrap();
        assert!(net.socket(AF_INET, SOCK_STREAM, 17).is_err());
        assert_eq!(net.socket(AF_INET, SOCK_STREAM, -1), Err(errno::EINVAL));
        // SOCK_NONBLOCK/SOCK_CLOEXEC bits are masked off.
        let s = net
            .socket(AF_INET, SOCK_STREAM | 0x800 | 0x80000, 0)
            .unwrap();
        net.close(s).unwrap();
    }

    #[test]
    fn unknown_fd_is_ebadf_and_pollnval() {
        let net = open_net();
        assert_eq!(net.send(42, b"x"), Err(errno::EBADF));
        assert_eq!(net.listen(42, 1), Err(errno::EBADF));
        let (ready, rev) = net.poll(&[(42, POLLIN)], 0);
        assert_eq!(ready, 1);
        assert_eq!(rev, vec![POLLNVAL]);
        assert_eq!(net.poll(&[], 0), (0, vec![]));
        // An invalid entry is ready now, even next to an idle valid one
        // and an indefinite timeout.
        let idle = udp(&net);
        let t = std::time::Instant::now();
        let (ready, rev) = net.poll(&[(idle, POLLIN), (42, POLLIN)], -1);
        assert!(t.elapsed() < Duration::from_secs(1));
        assert_eq!((ready, rev), (1, vec![0, POLLNVAL]));
    }

    /// The filter decides a DNS question sent on a connected socket with
    /// the socket table unlocked: it is the embedder's code.
    #[test]
    fn filters_decide_connected_dns_sends_unlocked() {
        use std::sync::OnceLock;
        use std::sync::atomic::{AtomicBool, Ordering};

        use crate::net_policy::{Destination, Filter, NetworkFilter};

        struct Probe {
            net: Arc<OnceLock<Arc<Net>>>,
            asked_unlocked: Arc<AtomicBool>,
        }
        impl NetworkFilter for Probe {
            fn allows_name(&self, _: &str) -> bool {
                let unlocked = self
                    .net
                    .get()
                    .is_some_and(|n| n.table.all().iter().all(|(_, s)| s.try_lock().is_ok()));
                self.asked_unlocked.store(unlocked, Ordering::SeqCst);
                true
            }
            fn allows(&self, _: &Destination<'_>) -> bool {
                true
            }
        }

        let cell = Arc::new(OnceLock::new());
        let asked_unlocked = Arc::new(AtomicBool::new(false));
        let filter = Filter::new(Probe {
            net: cell.clone(),
            asked_unlocked: asked_unlocked.clone(),
        });
        let net = Arc::new(Net::new(NetworkPolicy::Filter(filter), None));
        cell.set(net.clone()).ok();
        let u = udp(&net);
        // A documentation address: connecting a datagram socket sends
        // nothing, and what is sent after goes nowhere.
        net.connect(u, "192.0.2.1:53".parse().unwrap()).unwrap();
        let mut query = vec![0x12, 0x34, 0x01, 0x00, 0, 1, 0, 0, 0, 0, 0, 0];
        query.extend_from_slice(b"\x07example\x03com\x00\x00\x01\x00\x01");
        let _ = net.send(u, &query);
        assert!(asked_unlocked.load(Ordering::SeqCst));
    }

    /// A sendto on a connected stream socket goes to its peer, and is
    /// judged by it, not by the address it names.
    #[test]
    fn stream_sendto_goes_to_and_is_judged_by_the_peer() {
        use std::io::Read as _;
        let net = Arc::new(Net::new(NetworkPolicy::AllowAll, None));
        let inbox = Arc::new(Mutex::new(crate::async_calls::Inbox::default()));
        let listener = std::net::TcpListener::bind(loopback(0)).unwrap();
        let s = tcp(&net);
        match net.connect(s, listener.local_addr().unwrap()) {
            Ok(()) | Err(errno::EINPROGRESS) => {}
            Err(e) => panic!("connect: {e}"),
        }
        let (mut peer, _) = listener.accept().unwrap();
        wait(&net, s, POLLOUT);
        // An address every policy refuses: what is named does not matter.
        let metadata: SocketAddr = "169.254.169.254:80".parse().unwrap();
        assert_eq!(net.sendto(s, b"hi", metadata), Ok(2));
        let mut got = [0u8; 2];
        peer.read_exact(&mut got).unwrap();
        assert_eq!(&got, b"hi");
        assert_eq!(
            net.sendto_reply(s, b"hi".to_vec(), metadata, &inbox),
            int_reply(2)
        );
        peer.read_exact(&mut got).unwrap();
        assert_eq!(&got, b"hi");
    }

    #[test]
    fn policy_denies_connect_and_sendto() {
        // An allow-list always blocks loopback.
        let al = AllowList::from_hosts(&["93.184.216.34"]).unwrap();
        let net = Net::new(NetworkPolicy::AllowList(al), None);
        let t = tcp(&net);
        assert_eq!(net.connect(t, loopback(80)), Err(errno::EACCES));
        let u = udp(&net);
        assert_eq!(net.sendto(u, b"x", loopback(80)), Err(errno::EACCES));
    }

    /// A reply as the guest finally sees it: a deferred policy check is
    /// delivered by the call engine rather than returned.
    async fn settled(reply: Vec<u8>, inbox: &Arc<Mutex<crate::async_calls::Inbox>>) -> Vec<u8> {
        if reply[0] != 2 {
            return reply;
        }
        let engine = PendingCalls::new(inbox.clone());
        poll_fn(|cx| engine.poll_batch(cx)).await.unwrap();
        let batch = engine.take_batch();
        engine.delivered();
        batch[20..].to_vec()
    }

    #[tokio::test]
    async fn restricted_datagram_connect_does_not_authorize_payloads() {
        use crate::net_policy::{BlockList, Destination, Filter, NetworkFilter};
        use std::net::UdpSocket;

        struct DenyAll;
        impl NetworkFilter for DenyAll {
            fn allows_name(&self, _: &str) -> bool {
                false
            }
            fn allows(&self, _: &Destination<'_>) -> bool {
                false
            }
        }

        let policies = [
            NetworkPolicy::AllowList(AllowList::empty()),
            NetworkPolicy::BlockList(BlockList::from_hosts(&["192.0.2.1"]).unwrap()),
            NetworkPolicy::Filter(Filter::new(DenyAll)),
        ];
        for policy in policies {
            let net = Arc::new(Net::new(policy, None));
            let inbox = Arc::new(Mutex::new(crate::async_calls::Inbox::default()));
            inbox.lock().unwrap().negotiated = true;
            let first = UdpSocket::bind(loopback(0)).unwrap();
            let second = UdpSocket::bind(loopback(0)).unwrap();
            first.set_nonblocking(true).unwrap();
            second.set_nonblocking(true).unwrap();
            let s = udp(&net);
            for peer in [&first, &second] {
                let addr = peer.local_addr().unwrap();
                net.connect(s, addr).unwrap();
                assert_eq!(net.connect_reply(s, addr, &inbox), int_reply(0));
                assert_eq!(net.peer_addr(s).unwrap(), addr);
                assert_eq!(net.table.meta(s).unwrap().peer, Some(addr));
                assert!(net.local_addr(s).unwrap().ip().is_loopback());
                assert_ne!(net.local_addr(s).unwrap().port(), 0);
                assert_eq!(net.send(s, b"blocked"), Err(errno::EACCES));
                assert_eq!(net.send(s, b""), Err(errno::EACCES));
                assert_eq!(net.sendto(s, b"blocked", addr), Err(errno::EACCES));
                let reply = net.send_reply(s, b"blocked".to_vec(), &inbox);
                assert_eq!(settled(reply, &inbox).await, int_reply(-errno::EACCES));
                let reply = net.sendto_reply(s, b"blocked".to_vec(), addr, &inbox);
                assert_eq!(settled(reply, &inbox).await, int_reply(-errno::EACCES));
                assert_eq!(net.recvfrom(s, 64), Err(errno::EAGAIN));
            }
            let previous = net.peer_addr(s).unwrap();
            assert!(net.connect(s, "[::1]:9".parse().unwrap()).is_err());
            assert_eq!(net.peer_addr(s).unwrap(), previous);
            assert_eq!(net.send(s, b"still blocked"), Err(errno::EACCES));

            net.disconnect(s).unwrap();
            assert_eq!(net.peer_addr(s), Err(errno::ENOTCONN));
            assert_eq!(net.table.meta(s).unwrap().peer, None);
            assert!(net.send(s, b"no peer").is_err());
            let addr = first.local_addr().unwrap();
            assert_eq!(net.sendto(s, b"blocked", addr), Err(errno::EACCES));
            net.connect(s, addr).unwrap();
            assert_eq!(net.send(s, b"blocked again"), Err(errno::EACCES));
            for peer in [&first, &second] {
                assert_eq!(
                    peer.recv_from(&mut [0u8; 64]).unwrap_err().kind(),
                    std::io::ErrorKind::WouldBlock
                );
            }
            net.close(s).unwrap();
            assert_eq!(net.send(s, b"closed"), Err(errno::EBADF));
        }
    }

    #[test]
    fn restricted_ipv6_datagram_probes_cannot_send_to_host() {
        use std::net::UdpSocket;

        let net = Net::new(NetworkPolicy::AllowList(AllowList::empty()), None);
        let Ok(peer) = UdpSocket::bind("[::1]:0") else {
            eprintln!("SKIP: no IPv6 loopback");
            return;
        };
        peer.set_nonblocking(true).unwrap();
        let s = net.socket(AF_INET6, SOCK_DGRAM, 17).unwrap();
        let addr = peer.local_addr().unwrap();
        net.connect(s, addr).unwrap();
        assert_eq!(net.peer_addr(s).unwrap(), addr);
        assert_eq!(net.send(s, b"blocked"), Err(errno::EACCES));
        assert_eq!(net.sendto(s, b"blocked", addr), Err(errno::EACCES));
        assert_eq!(
            peer.recv_from(&mut [0u8; 64]).unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock
        );
        net.disconnect(s).unwrap();

        let v4 = UdpSocket::bind(loopback(0)).unwrap();
        v4.set_nonblocking(true).unwrap();
        let mapped = SocketAddr::new(
            Ipv4Addr::LOCALHOST.to_ipv6_mapped().into(),
            v4.local_addr().unwrap().port(),
        );
        net.connect(s, mapped).unwrap();
        assert_eq!(net.send(s, b"mapped"), Err(errno::EACCES));
        assert_eq!(net.sendto(s, b"mapped", mapped), Err(errno::EACCES));
        assert_eq!(
            v4.recv_from(&mut [0u8; 64]).unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock
        );
    }

    #[test]
    fn datagram_probes_do_not_authorize_unlisted_or_metadata_destinations() {
        let net = Net::new(NetworkPolicy::AllowList(AllowList::empty()), None);
        for peer in ["192.0.2.1:9", "169.254.169.254:80", "0.0.0.0:9", "[::1]:9"] {
            let addr = peer.parse().unwrap();
            let s = udp(&net);
            // Routing and unspecified-peer behavior belong to the host.
            // An incompatible family also exercises real connect failure.
            let control =
                net::socket_with(AddressFamily::INET, SocketType::DGRAM, socket_flags(), None)
                    .unwrap();
            rustix::io::ioctl_fionbio(&control, true).unwrap();
            let expected = net::connect(&control, &addr).map_err(from_rustix);
            assert_eq!(net.connect(s, addr), expected, "UDP connect to {addr}");
            assert_eq!(net.sendto(s, b"blocked", addr), Err(errno::EACCES));
            if expected.is_ok() {
                assert_eq!(net.send(s, b"blocked"), Err(errno::EACCES));
                net.disconnect(s).unwrap();
            } else {
                assert_eq!(net.table.meta(s).unwrap().peer, None);
                assert_eq!(net.peer_addr(s), Err(errno::ENOTCONN));
                assert!(net.send(s, b"no peer").is_err());
            }
            net.reset();
            assert_eq!(net.send(s, b"reset"), Err(errno::EBADF));
            assert_eq!(net.poll(&[(s, POLLIN | POLLOUT)], 0), (1, vec![POLLNVAL]));
        }
    }

    #[test]
    fn connected_datagram_sends_recheck_the_filter_unlocked() {
        use crate::net_policy::{Destination, Filter, NetworkFilter};
        use std::sync::OnceLock;
        use std::sync::atomic::{AtomicBool, Ordering};

        struct Switch {
            net: Arc<OnceLock<Arc<Net>>>,
            allow: Arc<AtomicBool>,
        }
        impl NetworkFilter for Switch {
            fn allows_name(&self, name: &str) -> bool {
                name == "allowed.test"
            }
            fn allows(&self, _: &Destination<'_>) -> bool {
                assert!(
                    self.net
                        .get()
                        .unwrap()
                        .table
                        .all()
                        .iter()
                        .all(|(_, s)| s.try_lock().is_ok())
                );
                self.allow.load(Ordering::SeqCst)
            }
        }
        let cell = Arc::new(OnceLock::new());
        let allow = Arc::new(AtomicBool::new(false));
        let net = Arc::new(Net::new(
            NetworkPolicy::Filter(Filter::new(Switch {
                net: cell.clone(),
                allow: allow.clone(),
            })),
            None,
        ));
        cell.set(net.clone()).ok();
        let s = udp(&net);
        let addr = "192.0.2.1:9".parse().unwrap();
        net.connect(s, addr).unwrap();
        assert_eq!(net.send(s, b"denied"), Err(errno::EACCES));
        allow.store(true, Ordering::SeqCst);
        assert_eq!(net.send(s, b"allowed"), Ok(7));
        allow.store(false, Ordering::SeqCst);
        assert_eq!(net.send(s, b"revoked"), Err(errno::EACCES));
        assert_eq!(net.sendto(s, b"revoked", addr), Err(errno::EACCES));

        allow.store(true, Ordering::SeqCst);
        let resolver = "192.0.2.1:53".parse().unwrap();
        net.connect(s, resolver).unwrap();
        let mut query = vec![0x12, 0x34, 0x01, 0x00, 0, 1, 0, 0, 0, 0, 0, 0];
        query.extend_from_slice(b"\x06denied\x04test\x00\x00\x01\x00\x01");
        for data in [b"not DNS".as_slice(), query.as_slice()] {
            assert_eq!(net.send(s, data), Err(errno::EACCES));
            assert_eq!(net.sendto(s, data, resolver), Err(errno::EACCES));
        }
    }

    /// What listen ports alone give a guest (GuestConfig::new): it serves
    /// connections from outside and opens none of its own, not even to
    /// its own listener or a resolver.
    #[test]
    fn empty_allow_list_serves_but_reaches_nothing() {
        let net = Net::new(
            NetworkPolicy::AllowList(AllowList::empty()),
            Some(ListenPorts::all()),
        );
        let srv = tcp(&net);
        net.bind(srv, loopback(0)).unwrap();
        net.listen(srv, 4).unwrap();
        let addr = net.local_addr(srv).unwrap();

        let _outside = std::net::TcpStream::connect(addr).unwrap();
        assert_ne!(wait(&net, srv, POLLIN) & POLLIN, 0);
        net.accept(srv).unwrap();

        let cli = tcp(&net);
        assert_eq!(net.connect(cli, addr), Err(errno::EACCES));
        let u = udp(&net);
        let resolver: SocketAddr = "8.8.8.8:53".parse().unwrap();
        assert_eq!(net.sendto(u, b"x", resolver), Err(errno::EACCES));
    }

    #[test]
    fn listen_ports_gate_bind() {
        let net = Net::new(
            NetworkPolicy::AllowAll,
            Some(ListenPorts::from_ports([8080])),
        );
        let s = tcp(&net);
        assert_eq!(net.bind(s, loopback(19_999)), Err(errno::EACCES));
        // Ephemeral binds are always allowed.
        net.bind(s, loopback(0)).unwrap();
    }

    /// Without listen ports every bind but an ephemeral one is refused,
    /// under a policy that allows everything: the guest can serve only on
    /// a port the host picks.
    #[test]
    fn no_listen_ports_rejects_every_bind() {
        let net = Net::new(NetworkPolicy::AllowAll, None);
        let s = tcp(&net);
        assert_eq!(net.bind(s, loopback(8080)), Err(errno::EACCES));
        assert_eq!(net.bind(s, loopback(19_999)), Err(errno::EACCES));
        // Ephemeral binds are always allowed.
        net.bind(s, loopback(0)).unwrap();
    }

    /// A sandbox whose TCP listeners the host binds at 127.0.0.1.
    fn redirected_net() -> Net {
        Net::new(NetworkPolicy::AllowAll, Some(ListenPorts::all()))
            .with_listen_redirect(Some(Ipv4Addr::LOCALHOST.into()))
    }

    fn unspecified(port: u16) -> SocketAddr {
        SocketAddr::new(Ipv4Addr::UNSPECIFIED.into(), port)
    }

    /// A port free on the host when this returns.
    fn free_port() -> u16 {
        std::net::TcpListener::bind(loopback(0))
            .unwrap()
            .local_addr()
            .unwrap()
            .port()
    }

    /// Under a listen redirect a guest listener is bound at the redirect
    /// address, on a port the host picks, even where its own port is
    /// taken on the host; the guest sees the address it bound, for the
    /// listener and for the connections it accepts.
    #[test]
    fn listen_redirect_binds_at_the_redirect_address() {
        let taken = std::net::TcpListener::bind(unspecified(0)).unwrap();
        let port = taken.local_addr().unwrap().port();
        let net = redirected_net();
        let srv = tcp(&net);
        net.bind(srv, unspecified(port)).unwrap();
        assert_eq!(net.local_addr(srv), Ok(unspecified(port)));
        // Nothing listens until the guest does.
        assert_eq!(net.listen_addr(port), None);
        net.listen(srv, 4).unwrap();
        assert_eq!(net.local_addr(srv), Ok(unspecified(port)));
        let host = net.listen_addr(port).unwrap();
        assert_eq!(host.ip(), IpAddr::from(Ipv4Addr::LOCALHOST));
        assert_ne!(host.port(), port);

        let mut client = std::net::TcpStream::connect(host).unwrap();
        assert_ne!(wait(&net, srv, POLLIN) & POLLIN, 0);
        let (conn, peer) = net.accept(srv).unwrap();
        assert_eq!(peer, Some(client.local_addr().unwrap()));
        assert_eq!(net.local_addr(conn), Ok(loopback(port)));
        std::io::Write::write_all(&mut client, b"ping").unwrap();
        assert_eq!(recv(&net, conn), b"ping");

        // A guest that bound a specific address sees it on its connections.
        let srv = tcp(&net);
        let other = free_port();
        net.bind(srv, loopback(other)).unwrap();
        net.listen(srv, 4).unwrap();
        let _client = std::net::TcpStream::connect(net.listen_addr(other).unwrap()).unwrap();
        assert_ne!(wait(&net, srv, POLLIN) & POLLIN, 0);
        let (conn, _) = net.accept(srv).unwrap();
        assert_eq!(net.local_addr(conn), Ok(loopback(other)));
    }

    /// Two sandboxes (or one restored twice) listen on one guest port, each
    /// on a host port of its own; within one, a guest port names one
    /// listener.
    #[test]
    fn listen_redirect_gives_each_sandbox_its_own_port() {
        let port = free_port();
        let (a, b) = (redirected_net(), redirected_net());
        for net in [&a, &b] {
            let srv = tcp(net);
            net.bind(srv, unspecified(port)).unwrap();
            net.listen(srv, 4).unwrap();
        }
        let (at_a, at_b) = (a.listen_addr(port).unwrap(), b.listen_addr(port).unwrap());
        assert_ne!(at_a, at_b);
        std::net::TcpStream::connect(at_a).unwrap();
        std::net::TcpStream::connect(at_b).unwrap();

        let second = tcp(&a);
        assert_eq!(a.bind(second, unspecified(port)), Err(errno::EADDRINUSE));
        // What the guest gets back after a restore: no sockets, then its
        // listener again, on another host port.
        a.reset();
        assert_eq!(a.listen_addr(port), None);
        let srv = tcp(&a);
        bind_and_listen(&a, srv, unspecified(port));
        assert!(a.listen_addr(port).is_some());
    }

    fn bind_and_listen(net: &Net, fd: i32, addr: SocketAddr) {
        net.bind(fd, addr).unwrap();
        net.listen(fd, 4).unwrap();
    }

    /// A bind to port 0 is redirected at once, so the guest learns its port
    /// before it listens, and the listener is known by it; so is one the
    /// guest never bound, which `listen` gives a port.
    #[test]
    fn listen_redirect_names_port_zero_listeners_by_their_port() {
        let net = redirected_net();
        let srv = tcp(&net);
        net.bind(srv, unspecified(0)).unwrap();
        let port = net.local_addr(srv).unwrap().port();
        assert_ne!(port, 0);
        net.listen(srv, 4).unwrap();
        assert_eq!(net.listen_addr(port), Some(loopback(port)));

        let unbound = tcp(&net);
        net.listen(unbound, 4).unwrap();
        let local = net.local_addr(unbound).unwrap();
        assert_eq!(local.ip(), IpAddr::from(Ipv4Addr::UNSPECIFIED));
        assert_eq!(net.listen_addr(local.port()), Some(loopback(local.port())));
        std::net::TcpStream::connect(loopback(local.port())).unwrap();
    }

    /// A listener bound to a port of the guest's choosing listens on
    /// another host port, so the host may pick the guest's port for a
    /// socket bound to port 0, or one that listens unbound (#294).  That
    /// socket is then known by the next port none goes by, so that each
    /// guest port still names one listener.
    #[test]
    fn listen_redirect_names_port_zero_listeners_apart_from_chosen_ports() {
        let net = redirected_net();
        let chosen = tcp(&net);
        bind_and_listen(&net, chosen, unspecified(50_000));
        // Bound, not listening yet: its port is taken all the same.
        net.bind(tcp(&net), unspecified(50_001)).unwrap();
        let picked = tcp(&net);
        // What `picked` is known by if the host hands it 50000.
        assert_eq!(net.table.guest_port_for(picked, 50_000), 50_002);
        // A port no other socket goes by stays the host's.
        assert_eq!(net.table.guest_port_for(picked, 50_002), 50_002);
        assert_eq!(net.table.guest_port_for(chosen, 50_000), 50_000);

        // The port names wrap around past the last.
        let net = redirected_net();
        net.bind(tcp(&net), unspecified(u16::MAX)).unwrap();
        let picked = tcp(&net);
        assert_eq!(net.table.guest_port_for(picked, u16::MAX), 1);
    }

    /// A client that chose its source port is bound where it asked, at
    /// its connect; a datagram socket at its bind.
    #[test]
    fn listen_redirect_leaves_clients_and_datagrams_alone() {
        let net = redirected_net();
        let peer = std::net::TcpListener::bind(loopback(0)).unwrap();
        let cli = tcp(&net);
        let source = loopback(free_port());
        net.bind(cli, source).unwrap();
        connect_blocking(&net, cli, peer.local_addr().unwrap()).unwrap();
        let (_, from) = peer.accept().unwrap();
        assert_eq!(from, source);
        assert_eq!(net.local_addr(cli), Ok(source));
        // Bound now: a second bind is refused, as on Linux.
        assert_eq!(net.bind(cli, loopback(0)), Err(errno::EINVAL));

        let u = udp(&net);
        let at = loopback(free_port());
        net.bind(u, at).unwrap();
        assert_eq!(net.local_addr(u), Ok(at));
        let probe = std::net::UdpSocket::bind(loopback(0)).unwrap();
        probe.send_to(b"x", at).unwrap();
        assert_eq!(recv(&net, u), b"x");
    }

    /// A socket a connect bound on the host, even a failed one, is not
    /// moved to the redirect address by `listen`, and cannot listen where
    /// the guest chose its source address.
    #[test]
    fn listen_redirect_refuses_listen_after_a_failed_connect() {
        let net = redirected_net();
        let s = tcp(&net);
        net.bind(s, unspecified(free_port())).unwrap();
        let v6 = SocketAddr::new(Ipv6Addr::LOCALHOST.into(), 9);
        assert!(connect_blocking(&net, s, v6).is_err());
        assert_eq!(net.listen(s, 4), Err(errno::EINVAL));
    }

    /// A client that bound the wildcard with port 0 is told, once it
    /// connects, the source address the host gave it.
    #[test]
    fn listen_redirect_reports_a_connected_clients_source() {
        let net = redirected_net();
        let peer = std::net::TcpListener::bind(loopback(0)).unwrap();
        let cli = tcp(&net);
        net.bind(cli, unspecified(0)).unwrap();
        connect_blocking(&net, cli, peer.local_addr().unwrap()).unwrap();
        let (_, from) = peer.accept().unwrap();
        assert_eq!(net.local_addr(cli), Ok(from));
    }

    /// What a redirect leaves to the rules a bind already follows: the
    /// guest's port must be listed, a socket binds once, and an address
    /// must match the socket's family.
    #[test]
    fn listen_redirect_keeps_the_bind_rules() {
        let net = Net::new(NetworkPolicy::AllowAll, Some(ListenPorts::from_ports([80])))
            .with_listen_redirect(Some(Ipv4Addr::LOCALHOST.into()));
        let s = tcp(&net);
        assert_eq!(net.bind(s, unspecified(8080)), Err(errno::EACCES));
        let v6 = SocketAddr::new(Ipv6Addr::UNSPECIFIED.into(), 80);
        assert_eq!(net.bind(s, v6), Err(errno::EAFNOSUPPORT));
        net.bind(s, unspecified(80)).unwrap();
        assert_eq!(net.bind(s, unspecified(80)), Err(errno::EINVAL));
        // The socket was never bound on the host: closing it frees the
        // guest port.
        net.close(s).unwrap();
        bind_and_listen(&net, tcp(&net), unspecified(80));
        assert!(net.listen_addr(80).is_some());
    }

    /// An IPv6 listener under an IPv4 redirect listens at the IPv4-mapped
    /// address, which the embedder is told as plain IPv4.
    #[test]
    fn listen_redirect_serves_ipv6_sockets_mapped() {
        let net = redirected_net();
        let Ok(srv) = net.socket(AF_INET6, SOCK_STREAM, 0) else {
            eprintln!("SKIP: no IPv6");
            return;
        };
        let port = free_port();
        let any6 = SocketAddr::new(Ipv6Addr::UNSPECIFIED.into(), port);
        net.bind(srv, any6).unwrap();
        if net.listen(srv, 4) == Err(errno::EADDRNOTAVAIL) {
            eprintln!("SKIP: no IPv4-mapped IPv6");
            return;
        }
        assert_eq!(net.local_addr(srv), Ok(any6));
        let host = net.listen_addr(port).unwrap();
        assert_eq!(host.ip(), IpAddr::from(Ipv4Addr::LOCALHOST));
        std::net::TcpStream::connect(host).unwrap();
    }

    #[test]
    fn redirect_ip_per_family() {
        let (v4, v6) = (AddressFamily::INET, AddressFamily::INET6);
        let lo4 = IpAddr::from(Ipv4Addr::LOCALHOST);
        let lo6 = IpAddr::from(Ipv6Addr::LOCALHOST);
        assert_eq!(redirect_ip(lo4, v4), Ok(lo4));
        assert_eq!(
            redirect_ip(lo4, v6),
            Ok(Ipv4Addr::LOCALHOST.to_ipv6_mapped().into())
        );
        assert_eq!(redirect_ip(lo6, v6), Ok(lo6));
        assert_eq!(redirect_ip(lo6, v4), Ok(lo4));
        assert_eq!(
            redirect_ip(Ipv6Addr::UNSPECIFIED.into(), v4),
            Ok(Ipv4Addr::UNSPECIFIED.into())
        );
        let mapped = Ipv4Addr::new(10, 0, 0, 5).to_ipv6_mapped();
        assert_eq!(
            redirect_ip(mapped.into(), v4),
            Ok(Ipv4Addr::new(10, 0, 0, 5).into())
        );
        let global: IpAddr = "2001:db8::1".parse().unwrap();
        assert_eq!(redirect_ip(global, v4), Err(errno::EAFNOSUPPORT));
    }

    /// Without a redirect the embedder is told where the guest bound.
    #[test]
    fn listen_addr_without_a_redirect_is_the_guests() {
        let net = Net::new(NetworkPolicy::AllowAll, Some(ListenPorts::all()));
        let srv = tcp(&net);
        net.bind(srv, loopback(0)).unwrap();
        let addr = net.local_addr(srv).unwrap();
        assert_eq!(net.listen_addr(addr.port()), None);
        net.listen(srv, 4).unwrap();
        assert_eq!(net.listen_addr(addr.port()), Some(addr));
        assert_eq!(net.listen_addr(addr.port().wrapping_add(1)), None);
    }

    #[test]
    fn wire_addr_packing() {
        let mut buf = Vec::new();
        pack_addr(&mut buf, &loopback(0x1234));
        assert_eq!(buf, [2, 0, 0, 0, 0x34, 0x12, 4, 127, 0, 0, 1]);
        assert_eq!(parse_addr(AF_INET, "127.0.0.1", 80), Some(loopback(80)));
        assert_eq!(
            parse_addr(AF_INET6, "0:0:0:0:0:0:0:1", 80).map(|a| a.ip()),
            Some(IpAddr::V6(Ipv6Addr::LOCALHOST))
        );
        assert_eq!(parse_addr(AF_INET, "nope", 80), None);
        assert_eq!(parse_addr(AF_INET, "127.0.0.1", 70000), None);
    }

    #[tokio::test]
    async fn socket_table_quiescence_tracks_open_sockets_waiters_and_batched_ops() {
        let net = open_net();
        assert!(net.is_quiesced());

        // Open TCP/UDP sockets flip quiescence false until every descriptor closes.
        let s1 = tcp(&net);
        assert!(!net.is_quiesced());
        let s2 = udp(&net);
        assert!(!net.is_quiesced());
        net.close(s1).unwrap();
        assert!(!net.is_quiesced());
        net.close(s2).unwrap();
        assert!(net.is_quiesced());

        // Active async readiness waiter keeps net unquiesced; cancelling and closing restores it.
        let waiter_fd = udp(&net);
        net.bind(waiter_fd, loopback(0)).unwrap();
        net.poll(&[(waiter_fd, POLLIN)], 0);
        let engine = PendingCalls::default();
        queue_network(&net, &engine);
        assert!(!net.is_quiesced());
        engine.clear();
        assert!(
            !net.is_quiesced(),
            "open socket still keeps table unquiesced"
        );
        net.close(waiter_fd).unwrap();
        assert!(net.is_quiesced());

        // Queued batched socket creation holds in_flight even before polling creates the fd.
        engine.inbox.lock().unwrap().negotiated = true;
        let reply = net.async_reply(
            AsyncRequest::Socket(SocketRequest::Socket(AF_INET, SOCK_STREAM, 0)),
            &engine.inbox,
            &crate::profile::Profile::new(),
        );
        assert_eq!(reply[0], 2);
        assert_eq!(net.table.len(), 0);
        assert!(!net.is_quiesced());
        engine.clear();
        assert!(net.is_quiesced());
    }

    #[test]
    fn poll_clones_arc_owned_fd_without_dup_and_preserves_close_semantics() {
        let net = Arc::new(open_net());
        let fds: Vec<i32> = (0..4)
            .map(|_| {
                let fd = udp(&net);
                net.bind(fd, loopback(0)).unwrap();
                fd
            })
            .collect();
        let ptr_before: Vec<_> = fds
            .iter()
            .map(|&fd| {
                let sock = net.table.get(fd).unwrap();
                let guard = lock(&sock);
                assert_eq!(Arc::strong_count(&guard.handle), 1);
                Arc::as_ptr(&guard.handle) as usize
            })
            .collect();

        let entries: Vec<(i32, i16)> = fds.iter().map(|&fd| (fd, POLLIN | POLLOUT)).collect();
        for _ in 0..128 {
            let (ready, revents) = net.poll(&entries, 0);
            assert_eq!(ready, fds.len() as i32);
            assert!(revents.iter().all(|&ev| ev & POLLOUT != 0));
        }

        for (&fd, expected_ptr) in fds.iter().zip(ptr_before) {
            let sock = net.table.get(fd).unwrap();
            let guard = lock(&sock);
            assert_eq!(
                Arc::strong_count(&guard.handle),
                1,
                "Arc<OwnedFd> strong count must return to 1 after poll"
            );
            assert_eq!(Arc::as_ptr(&guard.handle) as usize, expected_ptr);
        }

        // Exercise concurrent multi-thread `Net::poll` racing with `close` + `socket`.
        let barrier = Arc::new(std::sync::Barrier::new(5));
        let stop = Arc::new(AtomicBool::new(false));
        let mut pollers = Vec::new();
        for _ in 0..4 {
            let net_cl = Arc::clone(&net);
            let entries_cl = entries.clone();
            let bar = Arc::clone(&barrier);
            let stop_cl = Arc::clone(&stop);
            pollers.push(std::thread::spawn(move || {
                bar.wait();
                while !stop_cl.load(Ordering::Acquire) {
                    let (_n, revents) = net_cl.poll(&entries_cl, 0);
                    assert_eq!(revents.len(), entries_cl.len());
                }
            }));
        }
        barrier.wait();
        for &fd in &fds[..2] {
            net.close(fd).unwrap();
        }
        for _ in 0..32 {
            let extra = udp(&net);
            net.bind(extra, loopback(0)).unwrap();
            let _ = net.poll(&[(extra, POLLIN | POLLOUT)], 0);
            net.close(extra).unwrap();
        }
        stop.store(true, Ordering::Release);
        for h in pollers {
            h.join().unwrap();
        }

        let (_n, revents) = net.poll(&entries, 0);
        assert_eq!(revents[0], POLLNVAL);
        assert_eq!(revents[1], POLLNVAL);
        assert_ne!(revents[2] & POLLOUT, 0);
        assert_ne!(revents[3] & POLLOUT, 0);
        for &fd in &fds[2..] {
            let sock = net.table.get(fd).unwrap();
            assert_eq!(Arc::strong_count(&lock(&sock).handle), 1);
            net.close(fd).unwrap();
        }
        assert!(net.is_quiesced());
    }

    #[tokio::test]
    async fn cancelling_harvested_net_wait_restores_unprobed_interest_for_successor_wait() {
        use crate::async_calls::ReactorStep;

        let net = open_net();
        let fd = udp(&net);
        net.bind(fd, loopback(0)).unwrap();
        let peer = std::net::UdpSocket::bind(loopback(0)).unwrap();
        let engine = PendingCalls::default();
        engine.inbox.lock().unwrap().negotiated = true;

        let harvest_ready = || async {
            let deadline = tokio::time::Instant::now() + Duration::from_secs(1);
            loop {
                tokio::time::sleep(Duration::from_millis(5)).await;
                let step = poll_fn(|cx| Poll::Ready(engine.poll_reactor_step(cx))).await;
                if matches!(step, ReactorStep::SignalNeeded(_)) {
                    return step;
                }
                assert!(
                    tokio::time::Instant::now() < deadline,
                    "timed out waiting for reactor to harvest ready net_wait_async: last={step:?}"
                );
            }
        };

        // Round 1: `net_poll` sees no data and arms `POLLIN`; `net_wait_async` #1 starts
        // and registers `fd`'s `AsyncSocket` with the reactor (`Pending`).
        assert_eq!(net.poll(&[(fd, POLLIN)], 0).0, 0);
        let first = net.wait_reply(&engine.inbox);
        assert_eq!(first[0], 2);
        let id1 = u64::from_le_bytes(first[1..].try_into().unwrap());
        assert_eq!(
            poll_fn(|cx| Poll::Ready(engine.poll_reactor_step(cx))).await,
            ReactorStep::Pending
        );

        // Guest locally interrupts Round 1 (`cancel(id1)` still buffered in guest batch)
        // and runs Round 2's synchronous `net_poll` BEFORE peer sends.
        assert_eq!(net.poll(&[(fd, POLLIN)], 0).0, 0);

        // Peer sends data; concurrent `SmpReactor` harvests `id1` into `ready_queue`
        // while keeping `net.async_waiting == true` until `on_cancel` / `on_deliver`!
        peer.send_to(b"hello", net.local_addr(fd).unwrap()).unwrap();
        let step1 = harvest_ready().await;
        assert!(matches!(step1, ReactorStep::SignalNeeded(_)));
        assert!(net.async_waiting.load(Ordering::Acquire));
        assert!(!net.needs_async_wait());
        assert_eq!(net.wait_reply(&engine.inbox), int_reply(-errno::EBUSY));

        // Guest flushes `[cancel(id1), net_wait_async #2]`: `id1`'s `on_cancel` must
        // clear `async_waiting` and preserve `POLLIN` so #2 arms and wakes!
        crate::async_calls::SharedInboxExt::cancel_id(&*engine.inbox, id1);
        assert!(!net.async_waiting.load(Ordering::Acquire));
        assert!(net.has_waitable(), "POLLIN interest must be restored");

        let second = net.wait_reply(&engine.inbox);
        assert_eq!(second[0], 2);
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(1), poll_fn(|cx| engine.poll_batch(cx)))
                .await
                .unwrap()
                .unwrap(),
            Wake::Calls
        );
        assert!(net.async_waiting.load(Ordering::Acquire));
        engine.delivered();
        assert!(!net.async_waiting.load(Ordering::Acquire));
        assert!(
            !net.has_waitable(),
            "un-superseded delivery (poll_epoch == submit_epoch) clears the ready interest"
        );

        // Superseded `on_deliver` case (`"AsyncHostCallPoll"` popped `id3` after
        // guest interrupted `id3` and ran a newer `net_poll` before data arrived):
        assert_eq!(net.recvfrom(fd, 16).unwrap().0, b"hello");
        assert_eq!(net.poll(&[(fd, POLLIN)], 0).0, 0);
        let third = net.wait_reply(&engine.inbox);
        assert_eq!(third[0], 2);
        assert_eq!(
            poll_fn(|cx| Poll::Ready(engine.poll_reactor_step(cx))).await,
            ReactorStep::Pending
        );
        // Newer `net_poll` advances `poll_epoch` before data arrives and `id3` wakes:
        assert_eq!(net.poll(&[(fd, POLLIN)], 0).0, 0);
        peer.send_to(b"world", net.local_addr(fd).unwrap()).unwrap();
        let step3 = harvest_ready().await;
        assert!(matches!(step3, ReactorStep::SignalNeeded(_)));
        assert!(net.async_waiting.load(Ordering::Acquire));
        assert!(!net.needs_async_wait());

        assert!(!engine.poll_host_call().unwrap().is_empty());
        assert!(!net.async_waiting.load(Ordering::Acquire));
        assert!(
            net.has_waitable(),
            "superseded on_deliver (poll_epoch != submit_epoch) must preserve newer net_poll interest"
        );
        assert_eq!(net.poll(&[(fd, POLLIN)], 0).0, 1);
        assert!(!net.has_waitable());
        assert_eq!(net.recvfrom(fd, 16).unwrap().0, b"world");
        net.close(fd).unwrap();
    }

    // ── HostSockRing unit tests ──────────────────────────────────────

    struct TestRingScratch {
        base_gpa: u64,
        words: Box<[std::sync::atomic::AtomicU32]>,
        accessible: std::sync::atomic::AtomicBool,
        in_window: std::sync::atomic::AtomicUsize,
    }

    struct TestRingScratchSlice<'a> {
        scratch: &'a TestRingScratch,
        base: usize,
        len: usize,
    }

    impl TestRingScratch {
        fn new(base_gpa: u64, total_bytes: usize) -> Arc<Self> {
            assert!(total_bytes.is_multiple_of(4));
            let words: Vec<_> = (0..total_bytes / 4)
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect();
            Arc::new(Self {
                base_gpa,
                words: words.into_boxed_slice(),
                accessible: std::sync::atomic::AtomicBool::new(true),
                in_window: std::sync::atomic::AtomicUsize::new(0),
            })
        }

        fn init_valid_header(&self, ring_off: usize) {
            for i in 0..HOSTSOCK_RING_BYTES / 4 {
                self.words[ring_off / 4 + i].store(0, Ordering::Relaxed);
            }
            self.write_u32(ring_off + OFF_MAGIC, RING_MAGIC, Ordering::Release);
            self.write_u32(ring_off + OFF_VERSION, RING_VERSION, Ordering::Release);
            self.write_u32(ring_off + OFF_RX_CAP, RING_RX_CAP, Ordering::Release);
            self.write_u32(ring_off + OFF_TX_CAP, RING_TX_CAP, Ordering::Release);
        }

        fn read_u32(&self, abs_off: usize, ord: Ordering) -> u32 {
            self.words[abs_off / 4].load(ord)
        }

        fn write_u32(&self, abs_off: usize, val: u32, ord: Ordering) {
            self.words[abs_off / 4].store(val, ord);
        }

        fn read_i32(&self, abs_off: usize, ord: Ordering) -> i32 {
            self.read_u32(abs_off, ord) as i32
        }

        fn read_byte(&self, abs_off: usize) -> u8 {
            let w = self.words[abs_off / 4].load(Ordering::Acquire);
            w.to_le_bytes()[abs_off % 4]
        }

        fn write_byte(&self, abs_off: usize, b: u8) {
            let slot = &self.words[abs_off / 4];
            let shift = (abs_off % 4) * 8;
            let mask = !(0xffu32 << shift);
            let set = u32::from(b) << shift;
            let mut cur = slot.load(Ordering::Relaxed);
            loop {
                let next = (cur & mask) | set;
                match slot.compare_exchange_weak(cur, next, Ordering::Release, Ordering::Relaxed) {
                    Ok(_) => break,
                    Err(actual) => cur = actual,
                }
            }
        }

        fn guest_write_tx(&self, ring_off: usize, data: &[u8]) -> u32 {
            let head = self.read_u32(ring_off + OFF_TX_HEAD, Ordering::Acquire);
            let mut tail = self.read_u32(ring_off + OFF_TX_TAIL, Ordering::Relaxed);
            assert!(tail.wrapping_sub(head) as usize + data.len() <= RING_TX_CAP as usize);
            for &b in data {
                let pos = (tail as usize) & RING_BUF_MASK;
                self.write_byte(ring_off + OFF_TX_BUF + pos, b);
                tail = tail.wrapping_add(1);
            }
            self.write_u32(ring_off + OFF_TX_TAIL, tail, Ordering::SeqCst);
            tail
        }

        fn guest_read_rx(&self, ring_off: usize, max_bytes: usize) -> Vec<u8> {
            let tail = self.read_u32(ring_off + OFF_RX_TAIL, Ordering::Acquire);
            let mut head = self.read_u32(ring_off + OFF_RX_HEAD, Ordering::Relaxed);
            let avail = (tail.wrapping_sub(head) as usize).min(max_bytes);
            let mut out = Vec::with_capacity(avail);
            for _ in 0..avail {
                let pos = (head as usize) & RING_BUF_MASK;
                out.push(self.read_byte(ring_off + OFF_RX_BUF + pos));
                head = head.wrapping_add(1);
            }
            self.write_u32(ring_off + OFF_RX_HEAD, head, Ordering::SeqCst);
            out
        }
    }

    impl RingScratchView for TestRingScratchSlice<'_> {
        fn load_u32(&self, rel_off: usize, ordering: Ordering) -> Res<u32> {
            assert!(rel_off + 4 <= self.len && rel_off.is_multiple_of(4));
            Ok(self.scratch.read_u32(self.base + rel_off, ordering))
        }

        fn store_u32(&self, rel_off: usize, val: u32, ordering: Ordering) -> Res<()> {
            assert!(rel_off + 4 <= self.len && rel_off.is_multiple_of(4));
            self.scratch.write_u32(self.base + rel_off, val, ordering);
            Ok(())
        }

        fn swap_zero_u32(&self, rel_off: usize, ordering: Ordering) -> Res<u32> {
            assert!(rel_off + 4 <= self.len && rel_off.is_multiple_of(4));
            Ok(self.scratch.words[(self.base + rel_off) / 4].swap(0, ordering))
        }

        fn load_i32(&self, rel_off: usize, ordering: Ordering) -> Res<i32> {
            self.load_u32(rel_off, ordering).map(|v| v as i32)
        }

        fn store_i32(&self, rel_off: usize, val: i32, ordering: Ordering) -> Res<()> {
            self.store_u32(rel_off, val as u32, ordering)
        }

        fn read_bytes(&self, rel_off: usize, dst: &mut [u8]) -> Res<()> {
            assert!(rel_off + dst.len() <= self.len);
            for (i, slot) in dst.iter_mut().enumerate() {
                *slot = self.scratch.read_byte(self.base + rel_off + i);
            }
            Ok(())
        }

        fn write_bytes(&self, rel_off: usize, src: &[u8]) -> Res<()> {
            assert!(rel_off + src.len() <= self.len);
            for (i, &b) in src.iter().enumerate() {
                self.scratch.write_byte(self.base + rel_off + i, b);
            }
            Ok(())
        }
    }

    impl UserScratchAccess for TestRingScratch {
        fn user_scratch_gpa_bounds(&self) -> Option<(u64, usize)> {
            self.accessible
                .load(Ordering::Acquire)
                .then_some((self.base_gpa, self.words.len() * 4))
        }

        fn with_user_scratch(
            &self,
            offset: usize,
            len: usize,
            f: &mut RingScratchCallback<'_>,
        ) -> Res<bool> {
            if !self.accessible.load(Ordering::Acquire) {
                return Ok(false);
            }
            if offset
                .checked_add(len)
                .is_none_or(|e| e > self.words.len() * 4)
            {
                return Err(errno::EINVAL);
            }
            self.in_window.fetch_add(1, Ordering::SeqCst);
            let view = TestRingScratchSlice {
                scratch: self,
                base: offset,
                len,
            };
            let res = f(&view);
            self.in_window.fetch_sub(1, Ordering::SeqCst);
            res.map(|()| true)
        }
    }

    fn connected_tcp_pair(net: &Net) -> (i32, std::net::TcpStream) {
        let listener = std::net::TcpListener::bind(loopback(0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let fd = tcp(net);
        connect_blocking(net, fd, addr).unwrap();
        assert_eq!(net.getsockopt(fd, SOL_SOCKET, SO_ERROR), Ok(0));
        let (peer, _) = listener.accept().unwrap();
        (fd, peer)
    }

    #[test]
    fn stream_ring_bounds_alignment_disjointness_connecting_and_window_mutex_isolation() {
        let base_gpa = 0x4000_0000u64;
        let arena_off = 3 * HOSTSOCK_RING_BYTES;
        let scratch = TestRingScratch::new(base_gpa, arena_off);
        let net = open_net();
        let (fd1, _peer1) = connected_tcp_pair(&net);
        let (fd2, _peer2) = connected_tcp_pair(&net);

        // Unattached user scratch returns transient EAGAIN; zero-sized user
        // scratch layout returns permanent EOPNOTSUPP.
        assert_eq!(
            net.stream_ring_bind(fd1, base_gpa, HOSTSOCK_RING_BYTES as u32),
            Err(errno::EAGAIN)
        );
        let zero_scratch = TestRingScratch::new(base_gpa, 0);
        net.set_user_scratch(Some(zero_scratch));
        assert_eq!(
            net.stream_ring_bind(fd1, base_gpa, HOSTSOCK_RING_BYTES as u32),
            Err(errno::EOPNOTSUPP)
        );
        net.set_user_scratch(Some(scratch.clone()));
        scratch.accessible.store(false, Ordering::Release);
        assert_eq!(
            net.stream_ring_bind(fd1, base_gpa, HOSTSOCK_RING_BYTES as u32),
            Err(errno::EAGAIN)
        );
        scratch.accessible.store(true, Ordering::Release);

        // Invalid length, unaligned GPA, and out-of-bounds GPAs -> EINVAL.
        scratch.init_valid_header(0);
        assert_eq!(
            net.stream_ring_bind(fd1, base_gpa, (HOSTSOCK_RING_BYTES - 4096) as u32),
            Err(errno::EINVAL)
        );
        assert_eq!(
            net.stream_ring_bind(fd1, base_gpa + 0x100, HOSTSOCK_RING_BYTES as u32),
            Err(errno::EINVAL)
        );
        assert_eq!(
            net.stream_ring_bind(fd1, base_gpa - 0x1000, HOSTSOCK_RING_BYTES as u32),
            Err(errno::EINVAL)
        );
        assert_eq!(
            net.stream_ring_bind(
                fd1,
                base_gpa + (arena_off - HOSTSOCK_RING_BYTES + 0x1000) as u64,
                HOSTSOCK_RING_BYTES as u32
            ),
            Err(errno::EINVAL)
        );

        // Reject UDP, listener, unconnected TCP, and unconfirmed `connecting` sockets.
        let udp_fd = udp(&net);
        assert_eq!(
            net.stream_ring_bind(udp_fd, base_gpa, HOSTSOCK_RING_BYTES as u32),
            Err(errno::EINVAL)
        );
        let unconn_fd = tcp(&net);
        assert_eq!(
            net.stream_ring_bind(unconn_fd, base_gpa, HOSTSOCK_RING_BYTES as u32),
            Err(errno::ENOTCONN)
        );
        let srv_fd = tcp(&net);
        net.bind(srv_fd, loopback(0)).unwrap();
        net.listen(srv_fd, 4).unwrap();
        assert_eq!(
            net.stream_ring_bind(srv_fd, base_gpa, HOSTSOCK_RING_BYTES as u32),
            Err(errno::EINVAL)
        );
        {
            let sock = net.table.get(fd1).unwrap();
            lock(&sock).meta.connecting = true;
        }
        assert_eq!(
            net.stream_ring_bind(fd1, base_gpa, HOSTSOCK_RING_BYTES as u32),
            Err(errno::EINPROGRESS)
        );
        assert_eq!(net.getsockopt(fd1, SOL_SOCKET, SO_ERROR), Ok(0));

        // Reject DNS-over-TCP port 53 under restricted policies with EACCES.
        let restricted = Net::new(NetworkPolicy::AllowList(AllowList::empty()), None);
        restricted.set_user_scratch(Some(scratch.clone()));
        let dns_fd = tcp(&restricted);
        {
            let sock = restricted.table.get(dns_fd).unwrap();
            lock(&sock).meta.peer = Some(loopback(53));
        }
        assert_eq!(
            restricted.stream_ring_bind(dns_fd, base_gpa, HOSTSOCK_RING_BYTES as u32),
            Err(errno::EACCES)
        );
        restricted.close(dns_fd).unwrap();

        // Reject bad magic, bad version, bad caps, and corrupt initial cursors.
        for (off, bad) in [
            (OFF_MAGIC, 0xdead_beef),
            (OFF_VERSION, 2),
            (OFF_RX_CAP, 16_384),
            (OFF_TX_CAP, 65_536),
            (OFF_RX_TAIL, RING_RX_CAP + 1),
            (OFF_TX_TAIL, RING_TX_CAP + 1),
        ] {
            scratch.init_valid_header(0);
            scratch.write_u32(off, bad, Ordering::SeqCst);
            assert_eq!(
                net.stream_ring_bind(fd1, base_gpa, HOSTSOCK_RING_BYTES as u32),
                Err(errno::EINVAL)
            );
        }

        // Valid bind at `[0, 69_632)` succeeds; duplicate bind on `fd1` -> EBUSY;
        // overlapping intervals on `fd2` -> EINVAL; adjacent `[69_632, 139_264)` succeeds!
        scratch.init_valid_header(0);
        scratch.init_valid_header(0x1000);
        scratch.init_valid_header(HOSTSOCK_RING_BYTES);
        net.stream_ring_bind(fd1, base_gpa, HOSTSOCK_RING_BYTES as u32)
            .unwrap();
        assert!(!net.is_quiesced());
        assert_eq!(
            net.stream_ring_bind(
                fd1,
                base_gpa + HOSTSOCK_RING_BYTES as u64,
                HOSTSOCK_RING_BYTES as u32
            ),
            Err(errno::EBUSY)
        );
        assert_eq!(
            net.stream_ring_bind(fd2, base_gpa, HOSTSOCK_RING_BYTES as u32),
            Err(errno::EINVAL)
        );
        assert_eq!(
            net.stream_ring_bind(fd2, base_gpa + 0x1000, HOSTSOCK_RING_BYTES as u32),
            Err(errno::EINVAL)
        );
        scratch.init_valid_header(HOSTSOCK_RING_BYTES);
        net.stream_ring_bind(
            fd2,
            base_gpa + HOSTSOCK_RING_BYTES as u64,
            HOSTSOCK_RING_BYTES as u32,
        )
        .unwrap();

        // Verify `with_user_scratch` (`WindowMutex`) is never held while
        // `TestStreamIo` `try_write` / `try_read` executes.
        struct WindowCheckIo {
            scratch: Arc<TestRingScratch>,
            written: Mutex<Vec<u8>>,
        }
        impl TestStreamIo for WindowCheckIo {
            fn try_write(&self, buf: &[u8]) -> Res<usize> {
                assert_eq!(
                    self.scratch.in_window.load(Ordering::SeqCst),
                    0,
                    "OS write must never run inside with_user_scratch WindowMutex"
                );
                self.written.lock().unwrap().extend_from_slice(buf);
                Ok(buf.len())
            }
            fn try_read(&self, buf: &mut [u8]) -> Res<usize> {
                assert_eq!(
                    self.scratch.in_window.load(Ordering::SeqCst),
                    0,
                    "OS read must never run inside with_user_scratch WindowMutex"
                );
                buf[0] = b'!';
                Ok(1)
            }
        }
        let check_io = Arc::new(WindowCheckIo {
            scratch: scratch.clone(),
            written: Mutex::new(Vec::new()),
        });
        let fd3 = tcp(&net);
        let off3 = 2 * HOSTSOCK_RING_BYTES;
        scratch.init_valid_header(off3);
        net.stream_ring_bind_inner(
            fd3,
            base_gpa + off3 as u64,
            HOSTSOCK_RING_BYTES as u32,
            Some(check_io.clone()),
        )
        .unwrap();
        scratch.guest_write_tx(off3, b"window-free");
        net.stream_kick(fd3).unwrap();
        assert_eq!(&*check_io.written.lock().unwrap(), b"window-free");

        net.stream_ring_unbind(fd1).unwrap();
        net.close(fd1).unwrap();
        net.close(fd2).unwrap();
        net.close(fd3).unwrap();
        net.close(udp_fd).unwrap();
        net.close(unconn_fd).unwrap();
        net.close(srv_fd).unwrap();
        assert!(net.is_quiesced());
    }

    #[test]
    fn stream_ring_corrupt_guest_indices_contained_with_eproto_without_panic() {
        use std::io::Write;
        let base_gpa = 0x5000_0000u64;
        let scratch = TestRingScratch::new(base_gpa, 2 * HOSTSOCK_RING_BYTES);
        let net = open_net();
        net.set_user_scratch(Some(scratch.clone()));

        // Case 1: guest corrupts `tx_tail` (`queued > 32768`).
        let (fd_tx, _peer_tx) = connected_tcp_pair(&net);
        scratch.init_valid_header(0);
        net.stream_ring_bind(fd_tx, base_gpa, HOSTSOCK_RING_BYTES as u32)
            .unwrap();
        scratch.write_u32(OFF_GUEST_RX_NEED_WAKE, 1, Ordering::SeqCst);
        scratch.write_u32(OFF_GUEST_TX_NEED_WAKE, 1, Ordering::SeqCst);
        scratch.write_u32(OFF_TX_TAIL, RING_TX_CAP + 42, Ordering::SeqCst);
        net.stream_kick(fd_tx).unwrap();
        assert_eq!(
            scratch.read_i32(OFF_RX_ERR, Ordering::Acquire),
            errno::EPROTO
        );
        assert_eq!(
            scratch.read_i32(OFF_TX_ERR, Ordering::Acquire),
            errno::EPROTO
        );
        assert_eq!(scratch.read_u32(OFF_HOST_TX_ACTIVE, Ordering::Acquire), 0);
        assert_eq!(scratch.read_u32(OFF_RX_NOTIFY_SEQ, Ordering::Acquire), 1);
        let ep = net
            .pending_ring_irq_epoch()
            .expect("poison wakeup must advance ring_irq_epoch");
        net.ack_ring_irq(ep);
        assert_eq!(net.pending_ring_irq_epoch(), None);
        assert_eq!(
            net.getsockopt(fd_tx, SOL_SOCKET, SO_ERROR),
            Ok(errno::EPROTO)
        );
        assert_eq!(net.getsockopt(fd_tx, SOL_SOCKET, SO_ERROR), Ok(0));
        let (ready, revents) = net.poll(&[(fd_tx, POLLIN | POLLOUT)], 0);
        assert_eq!(ready, 1);
        assert_eq!(revents[0], POLLIN | POLLOUT | POLLERR);

        // Case 2: guest corrupts `rx_head` (`host_rx_tail.wrapping_sub(rx_head) > 32768`).
        let (fd_rx, mut peer_rx) = connected_tcp_pair(&net);
        let off2 = HOSTSOCK_RING_BYTES;
        scratch.init_valid_header(off2);
        net.stream_ring_bind(fd_rx, base_gpa + off2 as u64, HOSTSOCK_RING_BYTES as u32)
            .unwrap();
        peer_rx.write_all(b"abc").unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while scratch.read_u32(off2 + OFF_RX_TAIL, Ordering::Acquire) < 3 {
            net.stream_kick(fd_rx).unwrap();
            assert!(std::time::Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(scratch.read_u32(off2 + OFF_RX_TAIL, Ordering::Acquire), 3);
        scratch.write_u32(off2 + OFF_RX_HEAD, 100, Ordering::SeqCst);
        net.stream_kick(fd_rx).unwrap();
        assert_eq!(
            scratch.read_i32(off2 + OFF_RX_ERR, Ordering::Acquire),
            errno::EPROTO
        );
        assert_eq!(
            scratch.read_i32(off2 + OFF_TX_ERR, Ordering::Acquire),
            errno::EPROTO
        );

        net.close(fd_tx).unwrap();
        net.close(fd_rx).unwrap();
        assert!(net.is_quiesced());
    }

    #[test]
    fn stream_ring_tx_wrap_close_flush_shutdown_and_rx_full_park_backpressure() {
        use std::io::{Read, Write};
        let base_gpa = 0x6000_0000u64;
        let scratch = TestRingScratch::new(base_gpa, 2 * HOSTSOCK_RING_BYTES);
        let net = open_net();
        net.set_user_scratch(Some(scratch.clone()));

        // 1. Wrap-around TX + `tx_shutdown = 1` + full `32 KiB` RX `host_rx_parked`.
        let (fd1, mut peer1) = connected_tcp_pair(&net);
        peer1
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        scratch.init_valid_header(0);
        let start_cursor = RING_TX_CAP - 68;
        scratch.write_u32(OFF_TX_HEAD, start_cursor, Ordering::Release);
        scratch.write_u32(OFF_TX_TAIL, start_cursor, Ordering::Release);
        net.stream_ring_bind(fd1, base_gpa, HOSTSOCK_RING_BYTES as u32)
            .unwrap();

        let wrapped_tx: Vec<u8> = (0..500u32).map(|i| (i % 251) as u8).collect();
        scratch.guest_write_tx(0, &wrapped_tx);
        scratch.write_u32(OFF_TX_SHUTDOWN, 1, Ordering::SeqCst);
        net.stream_kick(fd1).unwrap();

        let mut received_by_peer = Vec::new();
        peer1.read_to_end(&mut received_by_peer).unwrap();
        assert_eq!(received_by_peer, wrapped_tx);

        // Peer streams `40,000` bytes (`> 32 KiB`) and closes write half:
        let full_rx_payload: Vec<u8> = (0..40_000u32).map(|i| ((i * 7) % 253) as u8).collect();
        let writer_payload = full_rx_payload.clone();
        let writer = std::thread::spawn(move || {
            peer1.write_all(&writer_payload).unwrap();
            peer1.shutdown(std::net::Shutdown::Write).unwrap();
            peer1
        });

        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while scratch.read_u32(OFF_HOST_RX_PARKED, Ordering::Acquire) == 0 {
            net.stream_kick(fd1).unwrap();
            assert!(
                std::time::Instant::now() < deadline,
                "expected host_rx_parked == 1 once 32 KiB rx_buf fills"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(
            scratch.read_u32(OFF_RX_TAIL, Ordering::Acquire),
            RING_RX_CAP
        );
        // `Net::poll` must report `POLLIN` from `rx_buf`.
        assert_eq!(
            net.poll(&[(fd1, POLLIN | POLLOUT)], 0),
            (1, vec![POLLIN | POLLOUT])
        );

        let mut guest_received = scratch.guest_read_rx(0, RING_RX_CAP as usize);
        assert_eq!(guest_received.len(), RING_RX_CAP as usize);
        assert_eq!(scratch.read_u32(OFF_HOST_RX_PARKED, Ordering::SeqCst), 1);
        net.stream_kick(fd1).unwrap();
        assert_eq!(scratch.read_u32(OFF_HOST_RX_PARKED, Ordering::Acquire), 0);

        while scratch.read_u32(OFF_RX_EOF, Ordering::Acquire) == 0 {
            net.stream_kick(fd1).unwrap();
            guest_received.extend(scratch.guest_read_rx(0, RING_RX_CAP as usize));
            assert!(std::time::Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        guest_received.extend(scratch.guest_read_rx(0, RING_RX_CAP as usize));
        let _peer1 = writer.join().unwrap();
        assert_eq!(guest_received, full_rx_payload);
        // Follow-up `net_shutdown(SHUT_WR)` after `tx_shutdown = 1` + peer FIN
        // must succeed idempotently on macOS XNU, Linux, and Windows.
        net.shutdown(fd1, SHUT_WR).unwrap();
        // Even with OS socket completely drained at EOF, `Net::poll` preserves `POLLIN | POLLHUP`.
        let (_, rev) = net.poll(&[(fd1, POLLIN | POLLOUT)], 0);
        assert_ne!(rev[0] & POLLIN, 0);
        assert_ne!(rev[0] & POLLHUP, 0);
        net.close(fd1).unwrap();

        // 2. Unkicked `tx_buf` bytes must flush on `"net_close"` without losing data!
        let (fd2, mut peer2) = connected_tcp_pair(&net);
        peer2
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let off2 = HOSTSOCK_RING_BYTES;
        scratch.init_valid_header(off2);
        net.stream_ring_bind(fd2, base_gpa + off2 as u64, HOSTSOCK_RING_BYTES as u32)
            .unwrap();
        let close_payload: Vec<u8> = (0..4096u32).map(|i| (i & 0xff) as u8).collect();
        scratch.guest_write_tx(off2, &close_payload);
        // Deliberately NO `stream_kick(fd2)` before `close(fd2)`!
        net.close(fd2).unwrap();
        let mut flushed_on_close = Vec::new();
        peer2.read_to_end(&mut flushed_on_close).unwrap();
        assert_eq!(flushed_on_close, close_payload);
        assert!(net.is_quiesced());
    }

    #[test]
    fn stream_ring_smp_reactor_and_inter_step_wait_drive_zero_exit_wakeups() {
        use crate::async_calls::{ASYNC_COMPLETE_VECTOR, PvIrqWaker, SmpReactor};
        use std::io::{Read, Write};

        struct ChannelIrqWaker {
            tx: std::sync::mpsc::Sender<u8>,
        }
        impl PvIrqWaker for ChannelIrqWaker {
            fn signal_pv_irq(&self, vcpu_id: usize, vector: u8) -> bool {
                assert_eq!(vcpu_id, 0);
                let _ = self.tx.send(vector);
                true
            }
        }

        let caller_rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        caller_rt.block_on(async {
            let base_gpa = 0x7000_0000u64;
            let scratch = TestRingScratch::new(base_gpa, HOSTSOCK_RING_BYTES);
            scratch.init_valid_header(0);

            let net = Arc::new(open_net());
            net.set_user_scratch(Some(scratch.clone()));
            let calls = Arc::new(PendingCalls::default());
            let reactor = SmpReactor::with_net(Arc::clone(&calls), Arc::clone(&net)).unwrap();

            let (fd, mut peer) = connected_tcp_pair(&net);
            peer.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            net.stream_ring_bind(fd, base_gpa, HOSTSOCK_RING_BYTES as u32)
                .unwrap();

            // Guest arms `guest_rx_need_wake = 1` with zero `PendingCalls`:
            scratch.write_u32(OFF_GUEST_RX_NEED_WAKE, 1, Ordering::SeqCst);
            net.stream_kick(fd).unwrap();
            assert!(net.has_reactor_work());

            let (irq_tx, irq_rx) = std::sync::mpsc::channel();
            let waker: Arc<dyn PvIrqWaker> = Arc::new(ChannelIrqWaker { tx: irq_tx });
            {
                let _step_guard = reactor.arm_step(Arc::clone(&waker));
                peer.write_all(b"SELECT 1;").unwrap();
                // Caller's `current_thread` runtime is blocked synchronously here;
                // `hl-smp-reactor` must fill `rx_buf` and signal `0xf4`!
                let vec = irq_rx
                    .recv_timeout(Duration::from_secs(2))
                    .expect("hl-smp-reactor must signal 0xf4 when rx_buf receives data");
                assert_eq!(vec, ASYNC_COMPLETE_VECTOR);
                assert_eq!(&scratch.guest_read_rx(0, 64), b"SELECT 1;");
                assert_eq!(
                    scratch.read_u32(OFF_GUEST_RX_NEED_WAKE, Ordering::Acquire),
                    0
                );
                assert_eq!(scratch.read_u32(OFF_RX_NOTIFY_SEQ, Ordering::Acquire), 1);

                // Guest replies via `tx_buf` + `stream_kick`.
                scratch.guest_write_tx(0, b"ROW 1");
                net.stream_kick(fd).unwrap();
            }
            let mut reply_buf = [0u8; 5];
            peer.read_exact(&mut reply_buf).unwrap();
            assert_eq!(&reply_buf, b"ROW 1");

            // Between-epoch `wait_batch()` test (`scratch.accessible == false`):
            scratch.write_u32(OFF_GUEST_RX_NEED_WAKE, 1, Ordering::SeqCst);
            net.stream_kick(fd).unwrap();
            assert!(net.has_reactor_work());
            scratch.accessible.store(false, Ordering::Release);
            let sender = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(15));
                peer.write_all(b"SELECT 2;").unwrap();
                peer
            });
            let wake = tokio::time::timeout(Duration::from_secs(2), reactor.wait_batch(None))
                .await
                .unwrap()
                .unwrap();
            assert_eq!(wake, Some(Wake::Timer));
            scratch.accessible.store(true, Ordering::Release);
            net.pump_rings_once().unwrap();
            assert_eq!(&scratch.guest_read_rx(0, 64), b"SELECT 2;");

            let _peer = sender.join().unwrap();
            net.close(fd).unwrap();
            assert!(net.is_quiesced());
        });
    }

    #[test]
    fn stream_ring_mid_pump_epoch_closure_ebusy_shut_rd_and_timeout_poll() {
        use std::io::Write;

        // 1. Mid-pump epoch closure right after `try_write` and `try_read` must
        //    never duplicate TX bytes, drop RX bytes/EOF, or lose `0xf4` wakeups!
        struct EpochCutIo {
            scratch: Arc<TestRingScratch>,
            cut_on_write: AtomicBool,
            cut_on_read: AtomicBool,
            rx_chunks: Mutex<std::collections::VecDeque<Vec<u8>>>,
            tx_sent: Mutex<Vec<u8>>,
        }
        impl TestStreamIo for EpochCutIo {
            fn try_write(&self, buf: &[u8]) -> Res<usize> {
                self.tx_sent.lock().unwrap().extend_from_slice(buf);
                if self.cut_on_write.swap(false, Ordering::SeqCst) {
                    self.scratch.accessible.store(false, Ordering::SeqCst);
                }
                Ok(buf.len())
            }
            fn try_read(&self, buf: &mut [u8]) -> Res<usize> {
                let Some(next) = self.rx_chunks.lock().unwrap().pop_front() else {
                    return Err(errno::EAGAIN);
                };
                let n = next.len().min(buf.len());
                buf[..n].copy_from_slice(&next[..n]);
                if self.cut_on_read.swap(false, Ordering::SeqCst) {
                    self.scratch.accessible.store(false, Ordering::SeqCst);
                }
                Ok(n)
            }
        }

        let base_gpa = 0x7800_0000u64;
        let scratch = TestRingScratch::new(base_gpa, 2 * HOSTSOCK_RING_BYTES);
        let net = open_net();
        net.set_user_scratch(Some(scratch.clone()));

        let io = Arc::new(EpochCutIo {
            scratch: scratch.clone(),
            cut_on_write: AtomicBool::new(true),
            cut_on_read: AtomicBool::new(false),
            rx_chunks: Mutex::new(std::collections::VecDeque::from([
                b"part1-".to_vec(),
                b"part2".to_vec(),
                Vec::new(), // EOF
            ])),
            tx_sent: Mutex::new(Vec::new()),
        });
        let fd = tcp(&net);
        scratch.init_valid_header(0);
        net.stream_ring_bind_inner(fd, base_gpa, HOSTSOCK_RING_BYTES as u32, Some(io.clone()))
            .unwrap();
        assert_eq!(&scratch.guest_read_rx(0, 64), b"part1-part2");
        assert_eq!(scratch.read_u32(OFF_RX_EOF, Ordering::Acquire), 1);
        net.close(fd).unwrap();

        // Re-open with cut triggered mid-TX and mid-RX:
        let io2 = Arc::new(EpochCutIo {
            scratch: scratch.clone(),
            cut_on_write: AtomicBool::new(true),
            cut_on_read: AtomicBool::new(false),
            rx_chunks: Mutex::new(std::collections::VecDeque::new()),
            tx_sent: Mutex::new(Vec::new()),
        });
        let fd_cut = tcp(&net);
        scratch.init_valid_header(0);
        net.stream_ring_bind_inner(
            fd_cut,
            base_gpa,
            HOSTSOCK_RING_BYTES as u32,
            Some(io2.clone()),
        )
        .unwrap();

        // Direct `send` / `recvfrom` while ring is bound must return `EBUSY`.
        assert_eq!(net.recvfrom(fd_cut, 16), Err(errno::EBUSY));
        assert_eq!(net.send(fd_cut, b"splice"), Err(errno::EBUSY));

        // TX cut: `try_write` sends `b"EXACT-ONCE"`, then epoch closes before `OFF_TX_HEAD` writeback!
        scratch.write_u32(OFF_GUEST_TX_NEED_WAKE, 1, Ordering::SeqCst);
        scratch.guest_write_tx(0, b"EXACT-ONCE");
        net.stream_kick(fd_cut).unwrap();
        assert!(!scratch.accessible.load(Ordering::Acquire));
        assert_eq!(&*io2.tx_sent.lock().unwrap(), b"EXACT-ONCE");
        assert!(
            net.has_reactor_work(),
            "unsynced TX head must keep reactor work alive across epoch boundary"
        );

        // Next stopped pump restores scratch access: `OFF_TX_HEAD` syncs WITHOUT re-sending!
        scratch.accessible.store(true, Ordering::SeqCst);
        let woke = net
            .pump_stopped_rings_with(false, &mut |off, len, f| {
                let _ = scratch.with_user_scratch(off, len, f)?;
                Ok(())
            })
            .unwrap();
        assert!(woke);
        assert!(net.pending_ring_irq_epoch().is_some());
        assert_eq!(&*io2.tx_sent.lock().unwrap(), b"EXACT-ONCE");
        assert_eq!(scratch.read_u32(OFF_TX_HEAD, Ordering::Acquire), 10);

        // Verify `pump_stopped_rings_with` with no new work NEVER clears un-acked `ring_irq_epoch`!
        let woke2 = net
            .pump_stopped_rings_with(false, &mut |off, len, f| {
                let _ = scratch.with_user_scratch(off, len, f)?;
                Ok(())
            })
            .unwrap();
        assert!(!woke2);
        assert!(
            net.pending_ring_irq_epoch().is_some(),
            "stopped pump must preserve un-acked ring wakeup until VM entry"
        );
        net.ack_all_ring_irqs();
        assert_eq!(net.pending_ring_irq_epoch(), None);

        // Verify late `ActiveStep` `0xf4` acked right before CPU 0 masks IRQs in
        // `hl_emit_yield` (guest neither advanced `rx_head` nor re-armed
        // `OFF_GUEST_RX_NEED_WAKE`) re-latches on `post_step_recheck = true` once:
        net.set_reactor_step_active(true);
        scratch.write_u32(OFF_GUEST_RX_NEED_WAKE, 1, Ordering::SeqCst);
        io2.rx_chunks
            .lock()
            .unwrap()
            .push_back(b"LATE-IRQ".to_vec());
        net.pump_rings_once().unwrap();
        let ep_late = net.pending_ring_irq_epoch().unwrap();
        net.ack_ring_irq(ep_late);
        assert_eq!(net.pending_ring_irq_epoch(), None);
        net.set_reactor_step_active(false);
        let relatched = net
            .pump_stopped_rings_with(true, &mut |off, len, f| {
                let _ = scratch.with_user_scratch(off, len, f)?;
                Ok(())
            })
            .unwrap();
        assert!(
            relatched,
            "unconsumed ActiveStep wakeup must re-latch post-step"
        );
        assert!(net.pending_ring_irq_epoch().is_some());
        net.ack_all_ring_irqs();
        assert!(
            !net.pump_stopped_rings_with(true, &mut |off, len, f| {
                let _ = scratch.with_user_scratch(off, len, f)?;
                Ok(())
            })
            .unwrap(),
            "post-step re-latch must fire at most once per wakeup"
        );
        assert_eq!(&scratch.guest_read_rx(0, 64), b"LATE-IRQ");

        // RX cut: `try_read` consumes `b"NO-LOSS"` from socket, then epoch closes before `rx_buf` copy!
        scratch.write_u32(OFF_GUEST_RX_NEED_WAKE, 1, Ordering::SeqCst);
        io2.rx_chunks.lock().unwrap().push_back(b"NO-LOSS".to_vec());
        io2.cut_on_read.store(true, Ordering::SeqCst);
        net.stream_kick(fd_cut).unwrap();
        assert!(!scratch.accessible.load(Ordering::Acquire));
        assert!(net.has_reactor_work());
        assert_eq!(
            net.poll(&[(fd_cut, POLLIN)], 0),
            (1, vec![POLLIN]),
            "stashed pending_rx must report POLLIN"
        );
        scratch.accessible.store(true, Ordering::SeqCst);
        net.stream_kick(fd_cut).unwrap();
        assert_eq!(&scratch.guest_read_rx(0, 64), b"NO-LOSS");
        assert!(net.pending_ring_irq_epoch().is_some());
        net.ack_all_ring_irqs();
        net.close(fd_cut).unwrap();

        // 2. `shutdown(SHUT_RD)` sets `OFF_RX_EOF = 1`, and `poll(timeout_ms > 0)`
        //    pumps newly arrived bytes in the post-poll pass!
        let (fd_live, mut peer_live) = connected_tcp_pair(&net);
        let off2 = HOSTSOCK_RING_BYTES;
        scratch.init_valid_header(off2);
        net.stream_ring_bind(fd_live, base_gpa + off2 as u64, HOSTSOCK_RING_BYTES as u32)
            .unwrap();
        let writer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(15));
            peer_live.write_all(b"delayed").unwrap();
            peer_live
        });
        let (ready, rev) = net.poll(&[(fd_live, POLLIN)], 500);
        assert_eq!((ready, rev), (1, vec![POLLIN]));
        assert_eq!(&scratch.guest_read_rx(off2, 64), b"delayed");

        net.shutdown(fd_live, SHUT_RD).unwrap();
        assert_eq!(scratch.read_u32(off2 + OFF_RX_EOF, Ordering::Acquire), 1);

        let _peer_live = writer.join().unwrap();
        // Drained ring (`rx_head == host_rx_tail` and `tx_tail == host_tx_head`)
        // unbinds cleanly and leaves `fd_live` usable for ordinary `send`.
        net.stream_ring_unbind(fd_live).unwrap();
        assert_eq!(net.send(fd_live, b"after-clean-unbind"), Ok(18));
        net.close(fd_live).unwrap();

        // 3. Unbinding while unread RX bytes sit in `rx_buf` detaches `ring_gpa`
        //    synchronously and rejects truncated fallback stream I/O with `EPROTO`.
        let (fd_mid, mut peer_mid) = connected_tcp_pair(&net);
        scratch.init_valid_header(off2);
        net.stream_ring_bind(fd_mid, base_gpa + off2 as u64, HOSTSOCK_RING_BYTES as u32)
            .unwrap();
        peer_mid.write_all(b"unread").unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while scratch.read_u32(off2 + OFF_RX_TAIL, Ordering::Acquire) < 6 {
            net.stream_kick(fd_mid).unwrap();
            assert!(std::time::Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        net.stream_ring_unbind(fd_mid).unwrap();
        assert_eq!(net.recvfrom(fd_mid, 16), Err(errno::EPROTO));
        assert_eq!(net.send(fd_mid, b"x"), Err(errno::EPROTO));
        assert_eq!(
            net.stream_ring_bind(fd_mid, base_gpa + off2 as u64, HOSTSOCK_RING_BYTES as u32),
            Err(errno::EPROTO)
        );
        net.close(fd_mid).unwrap();
        assert!(net.is_quiesced());
    }

    #[test]
    fn stream_ring_repeated_write_error_shared_linger_worker_and_unpumped_shutdown() {
        let base_gpa = 0x7c00_0000u64;
        let scratch = TestRingScratch::new(base_gpa, 3 * HOSTSOCK_RING_BYTES);
        let net = open_net();
        net.set_user_scratch(Some(scratch.clone()));
        assert!(!net.linger_worker.is_thread_spawned());

        // 1. Repeated `send(MSG_NOSIGNAL)` on a broken TCP peer with
        //    `reactor_step_active == true` must re-populate `OFF_TX_ERR` and
        //    keep `OFF_HOST_TX_ACTIVE == 0` on every subsequent write.
        let (fd_rst, peer_rst) = connected_tcp_pair(&net);
        scratch.init_valid_header(0);
        net.stream_ring_bind(fd_rst, base_gpa, HOSTSOCK_RING_BYTES as u32)
            .unwrap();
        // Force RST on peer close so subsequent sends fail deterministically.
        drop(peer_rst);
        net.set_reactor_step_active(true);

        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        loop {
            scratch.guest_write_tx(0, b"probe-after-close");
            net.pump_rings_once().unwrap();
            if scratch.read_i32(OFF_TX_ERR, Ordering::Acquire) > 0 {
                break;
            }
            assert!(std::time::Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(2));
        }
        let first_err = scratch.words[OFF_TX_ERR / 4].swap(0, Ordering::AcqRel) as i32;
        assert!(first_err > 0);
        assert_eq!(scratch.read_u32(OFF_HOST_TX_ACTIVE, Ordering::Acquire), 0);

        // Second and third `send(MSG_NOSIGNAL)` after consuming `OFF_TX_ERR`:
        for msg in [b"second-nosignal".as_slice(), b"third-nosignal".as_slice()] {
            scratch.guest_write_tx(0, msg);
            net.stream_kick(fd_rst).unwrap();
            let next_err = scratch.words[OFF_TX_ERR / 4].swap(0, Ordering::AcqRel) as i32;
            assert!(
                next_err > 0,
                "repeated write after consumed tx_err must report a fresh error"
            );
            assert_eq!(
                scratch.read_u32(OFF_HOST_TX_ACTIVE, Ordering::Acquire),
                0,
                "broken ring must never strand guest in host_tx_active == 1"
            );
        }

        // Also verify full-`32 KiB` `tx_buf` + RX unpark under `reactor_step_active`
        // does not skip synchronous TX drain in `stream_kick`.
        let (fd_full, peer_full) = connected_tcp_pair(&net);
        peer_full
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let off_full = HOSTSOCK_RING_BYTES;
        scratch.init_valid_header(off_full);
        scratch.write_u32(off_full + OFF_RX_HEAD, 0, Ordering::Release);
        scratch.write_u32(off_full + OFF_RX_TAIL, RING_RX_CAP, Ordering::Release);
        net.stream_ring_bind(
            fd_full,
            base_gpa + off_full as u64,
            HOSTSOCK_RING_BYTES as u32,
        )
        .unwrap();
        net.pump_rings_once().unwrap();
        assert_eq!(
            scratch.read_u32(off_full + OFF_HOST_RX_PARKED, Ordering::Acquire),
            1
        );
        // Advance `rx_head` AND fill `tx_buf` to `100%` (`32,768` bytes):
        let _ = scratch.guest_read_rx(off_full, 64);
        scratch.guest_write_tx(off_full, &vec![b'F'; RING_TX_CAP as usize]);
        net.stream_kick(fd_full).unwrap();
        assert!(
            scratch.read_u32(off_full + OFF_TX_HEAD, Ordering::Acquire) > 0,
            "100% full tx_buf must synchronously drain even when RX unparks"
        );
        net.set_reactor_step_active(false);
        net.close(fd_rst).unwrap();
        net.close(fd_full).unwrap();
        assert!(
            !net.linger_worker.is_thread_spawned(),
            "unbackpressured closes must not spawn linger worker thread"
        );

        // 2. Shared `LingerWorker`: standalone `stream_ring_unbind` drain,
        //    `MAX_SOCKETS` enforcement, and immediate `detach_all_rings()` cancel.
        struct BackpressuredMockIo {
            unblock: AtomicBool,
            events: Mutex<Vec<String>>,
        }
        impl TestStreamIo for BackpressuredMockIo {
            fn try_write(&self, buf: &[u8]) -> Res<usize> {
                if !self.unblock.load(Ordering::Acquire) {
                    return Err(errno::EAGAIN);
                }
                self.events
                    .lock()
                    .unwrap()
                    .push(format!("write:{}", String::from_utf8_lossy(buf)));
                Ok(buf.len())
            }
            fn try_read(&self, _buf: &mut [u8]) -> Res<usize> {
                Err(errno::EAGAIN)
            }
            fn shutdown_write(&self) -> Res<()> {
                self.events.lock().unwrap().push("shutdown_wr".into());
                Ok(())
            }
        }

        let bp_io1 = Arc::new(BackpressuredMockIo {
            unblock: AtomicBool::new(false),
            events: Mutex::new(Vec::new()),
        });
        let fd_ub = tcp(&net);
        scratch.init_valid_header(0);
        net.stream_ring_bind_inner(
            fd_ub,
            base_gpa,
            HOSTSOCK_RING_BYTES as u32,
            Some(bp_io1.clone()),
        )
        .unwrap();
        scratch.guest_write_tx(0, b"UNBIND-TAIL");
        scratch.write_u32(OFF_TX_SHUTDOWN, 1, Ordering::SeqCst);
        // Standalone `stream_ring_unbind` (without `close`) must enqueue onto
        // the shared linger worker and hold `!is_quiesced()` until drained!
        net.stream_ring_unbind(fd_ub).unwrap();
        assert!(net.linger_worker.is_thread_spawned());
        assert!(!net.is_quiesced());
        assert_eq!(net.table.linger_slots.load(Ordering::Acquire), 1);

        // Verify `linger_slots` counts toward `MAX_SOCKETS` (`EMFILE`):
        net.table
            .linger_slots
            .fetch_add(MAX_SOCKETS - 1, Ordering::AcqRel);
        assert_eq!(net.socket(AF_INET, SOCK_DGRAM, 0), Err(errno::EMFILE));
        net.table
            .linger_slots
            .fetch_sub(MAX_SOCKETS - 1, Ordering::AcqRel);

        bp_io1.unblock.store(true, Ordering::Release);
        while net.table.linger_slots.load(Ordering::Acquire) != 0 {
            assert!(std::time::Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(
            *bp_io1.events.lock().unwrap(),
            vec!["write:UNBIND-TAIL".to_string(), "shutdown_wr".to_string()]
        );
        net.close(fd_ub).unwrap();
        assert!(net.is_quiesced());

        // Verify `detach_all_rings()` immediately cancels lingering items synchronously:
        let bp_io2 = Arc::new(BackpressuredMockIo {
            unblock: AtomicBool::new(false),
            events: Mutex::new(Vec::new()),
        });
        let fd_ab = tcp(&net);
        scratch.init_valid_header(0);
        net.stream_ring_bind_inner(fd_ab, base_gpa, HOSTSOCK_RING_BYTES as u32, Some(bp_io2))
            .unwrap();
        scratch.guest_write_tx(0, b"ABORTED");
        net.close(fd_ab).unwrap();
        assert!(!net.is_quiesced());
        assert_eq!(net.table.linger_slots.load(Ordering::Acquire), 1);
        net.detach_all_rings();
        assert_eq!(net.table.linger_slots.load(Ordering::Acquire), 0);
        assert!(net.is_quiesced());

        // 3. `Net::shutdown(SHUT_WR)` when `!pumped` (`scratch.accessible == false`)
        //    must defer OS `Shutdown::Write` until unsent `tx_buf` bytes drain!
        let order_io = Arc::new(BackpressuredMockIo {
            unblock: AtomicBool::new(true),
            events: Mutex::new(Vec::new()),
        });
        let fd_sh = tcp(&net);
        let off_sh = 2 * HOSTSOCK_RING_BYTES;
        scratch.init_valid_header(off_sh);
        net.stream_ring_bind_inner(
            fd_sh,
            base_gpa + off_sh as u64,
            HOSTSOCK_RING_BYTES as u32,
            Some(order_io.clone()),
        )
        .unwrap();
        scratch.guest_write_tx(off_sh, b"BEFORE-FIN");
        scratch.accessible.store(false, Ordering::SeqCst);
        net.shutdown(fd_sh, SHUT_WR).unwrap();
        assert!(
            order_io.events.lock().unwrap().is_empty(),
            "FIN must not overtake unsent tx_buf bytes when !pumped"
        );
        assert!(net.has_reactor_work());
        scratch.accessible.store(true, Ordering::SeqCst);
        net.pump_rings_once().unwrap();
        assert_eq!(
            *order_io.events.lock().unwrap(),
            vec!["write:BEFORE-FIN".to_string(), "shutdown_wr".to_string()]
        );
        net.close(fd_sh).unwrap();
        assert!(net.is_quiesced());
    }

    #[test]
    fn stream_ring_arm_step_startup_pump_and_poison_cleanup() {
        use crate::async_calls::{ASYNC_COMPLETE_VECTOR, PvIrqWaker, SmpReactor, Wake};
        use std::io::{Read, Write};

        struct MaskedIrqWaker {
            tx: std::sync::mpsc::Sender<u8>,
        }
        impl PvIrqWaker for MaskedIrqWaker {
            fn signal_pv_irq(&self, vcpu_id: usize, vector: u8) -> bool {
                assert_eq!(vcpu_id, 0);
                let _ = self.tx.send(vector);
                // Models `signal_pv_irq(0, 0xf4)` succeeding while CPU 0 has
                // IRQs masked on its final `hl_emit_yield` exit path.
                true
            }
        }

        let caller_rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        caller_rt.block_on(async {
            let base_gpa = 0x7e00_0000u64;
            let scratch = TestRingScratch::new(base_gpa, 2 * HOSTSOCK_RING_BYTES);
            scratch.init_valid_header(0);

            let net = Arc::new(open_net());
            net.set_user_scratch(Some(scratch.clone()));
            let calls = Arc::new(PendingCalls::default());
            let reactor = SmpReactor::with_net(Arc::clone(&calls), Arc::clone(&net)).unwrap();

            let (fd, mut peer) = connected_tcp_pair(&net);
            peer.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            net.stream_ring_bind(fd, base_gpa, HOSTSOCK_RING_BYTES as u32)
                .unwrap();

            let (irq_tx, irq_rx) = std::sync::mpsc::channel();
            let waker: Arc<dyn PvIrqWaker> = Arc::new(MaskedIrqWaker { tx: irq_tx });

            // 1. Early `disarm_and_quiesce` before `hl-smp-reactor` pops
            //    `ActiveStep` must clear `reactor_step_active` and flush any
            //    deferred `stream_kick` TX bytes.
            reactor.set_pause_pickup_for_test(true);
            {
                let _step_guard = reactor.arm_step(Arc::clone(&waker));
                assert!(
                    net.is_reactor_step_active(),
                    "arm_step must set reactor_step_active synchronously before returning"
                );
                scratch.guest_write_tx(0, b"EARLY-CANCEL");
                net.stream_kick(fd).unwrap();
                assert_eq!(scratch.read_u32(OFF_HOST_TX_ACTIVE, Ordering::Acquire), 1);
            }
            assert!(
                !net.is_reactor_step_active(),
                "disarm_and_quiesce on unstarted ActiveStep must clear reactor_step_active"
            );
            reactor.set_pause_pickup_for_test(false);
            let mut early_buf = [0u8; 12];
            peer.read_exact(&mut early_buf).unwrap();
            assert_eq!(&early_buf, b"EARLY-CANCEL");

            // 2. Startup + late-`0xf4` `hl_emit_yield` race:
            //    Hold `hl-smp-reactor` at `work_cv` while `arm_step` arms the
            //    step and vCPU 1 synchronously runs `net.poll` (`pump_socket_locked`),
            //    consuming `OFF_GUEST_RX_NEED_WAKE` (`1 -> 0`). Then release
            //    `hl-smp-reactor` as CPU 0 enters `hl_emit_yield` (`IF = 0`),
            //    letting the reactor deliver `0xf4` and call `ack_ring_irq`.
            reactor.set_pause_pickup_for_test(true);
            {
                let _step_guard = reactor.arm_step(Arc::clone(&waker));
                assert!(net.is_reactor_step_active());
                scratch.write_u32(OFF_GUEST_RX_NEED_WAKE, 1, Ordering::SeqCst);
                peer.write_all(b"STARTUP-RACE").unwrap();
                let deadline = std::time::Instant::now() + Duration::from_secs(2);
                loop {
                    let (ready, rev) = net.poll(&[(fd, POLLIN)], 0);
                    if ready == 1 && rev[0] & POLLIN != 0 {
                        break;
                    }
                    assert!(std::time::Instant::now() < deadline);
                    std::thread::sleep(Duration::from_millis(1));
                }
                assert_eq!(
                    scratch.read_u32(OFF_GUEST_RX_NEED_WAKE, Ordering::Acquire),
                    0
                );
                assert!(net.pending_ring_irq_epoch().is_some());

                // Reactor wakes right as CPU 0 masks IRQs in `hl_emit_yield`:
                reactor.set_pause_pickup_for_test(false);
                let vec = irq_rx
                    .recv_timeout(Duration::from_secs(2))
                    .expect("reactor must signal 0xf4 for pending_ring_irq_epoch");
                assert_eq!(vec, ASYNC_COMPLETE_VECTOR);
                let deadline = std::time::Instant::now() + Duration::from_secs(2);
                while net.pending_ring_irq_epoch().is_some() {
                    assert!(std::time::Instant::now() < deadline);
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            assert!(!net.is_reactor_step_active());

            // Post-step stopped pump re-latches the unconsumed wakeup so
            // `wait_batch()` returns immediately instead of stranding the guest!
            let relatched = net
                .pump_stopped_rings_with(true, &mut |off, len, f| {
                    let _ = scratch.with_user_scratch(off, len, f)?;
                    Ok(())
                })
                .unwrap();
            assert!(
                relatched,
                "synchronous pump after arm_step must record unconsumed wakeup for post-step re-latch"
            );
            assert!(net.pending_ring_irq_epoch().is_some());
            let wake = tokio::time::timeout(Duration::from_secs(2), reactor.wait_batch(None))
                .await
                .unwrap()
                .unwrap();
            assert_eq!(wake, Some(Wake::Timer));
            assert_eq!(&scratch.guest_read_rx(0, 64), b"STARTUP-RACE");
            net.ack_all_ring_irqs();

            // 3. `poison_in_mem` clears `unconsumed_rx_wake_head` / `unconsumed_tx_wake_tail`.
            let off_bad = HOSTSOCK_RING_BYTES;
            scratch.init_valid_header(off_bad);
            let (fd_bad, mut peer_bad) = connected_tcp_pair(&net);
            net.stream_ring_bind(
                fd_bad,
                base_gpa + off_bad as u64,
                HOSTSOCK_RING_BYTES as u32,
            )
            .unwrap();
            net.set_reactor_step_active(true);
            scratch.write_u32(off_bad + OFF_GUEST_RX_NEED_WAKE, 1, Ordering::SeqCst);
            peer_bad.write_all(b"POISON-CHECK").unwrap();
            let deadline = std::time::Instant::now() + Duration::from_secs(2);
            while scratch.read_u32(off_bad + OFF_RX_TAIL, Ordering::Acquire) < 12 {
                net.pump_rings_once().unwrap();
                assert!(std::time::Instant::now() < deadline);
                std::thread::sleep(Duration::from_millis(1));
            }
            net.ack_all_ring_irqs();
            net.set_reactor_step_active(false);
            // Corrupt `tx_tail` (`> RING_TX_CAP`) so next pump poisons the ring:
            scratch.write_u32(off_bad + OFF_TX_TAIL, RING_TX_CAP + 4096, Ordering::SeqCst);
            net.pump_rings_once().unwrap();
            net.ack_all_ring_irqs();
            assert!(
                !net.pump_stopped_rings_with(true, &mut |off, len, f| {
                    let _ = scratch.with_user_scratch(off, len, f)?;
                    Ok(())
                })
                .unwrap(),
                "poison_in_mem must clear unconsumed_*_wake_* state"
            );

            net.close(fd_bad).unwrap();
            net.close(fd).unwrap();
            assert!(net.is_quiesced());
        });
    }

    #[test]
    fn stream_ring_hot_ping_pong_zero_kick_cooldown_unbind_wouldblock_and_1vcpu() {
        use crate::async_calls::{PvIrqWaker, SmpReactor};
        use std::io::{Read, Write};
        use std::task::{Context, Wake as TaskWake, Waker};

        struct NoopIrqWaker;
        impl PvIrqWaker for NoopIrqWaker {
            fn signal_pv_irq(&self, _vcpu_id: usize, _vector: u8) -> bool {
                true
            }
        }

        struct CountingWake(AtomicUsize);
        impl TaskWake for CountingWake {
            fn wake(self: Arc<Self>) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
            fn wake_by_ref(self: &Arc<Self>) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let caller_rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        caller_rt.block_on(async {
            let base_gpa = 0x7f00_0000u64;
            let scratch = TestRingScratch::new(base_gpa, 3 * HOSTSOCK_RING_BYTES);
            let net = Arc::new(open_net());
            net.set_user_scratch(Some(scratch.clone()));

            // (e) 1-vCPU (`reactor_step_active == false`) `stream_kick` drains
            //     immediately and never leaves `OFF_HOST_TX_ACTIVE == 1`.
            let (fd_1v, mut peer_1v) = connected_tcp_pair(&net);
            peer_1v
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            scratch.init_valid_header(0);
            net.stream_ring_bind(fd_1v, base_gpa, HOSTSOCK_RING_BYTES as u32)
                .unwrap();
            assert!(!net.is_reactor_step_active());
            scratch.guest_write_tx(0, b"ONE-VCPU");
            net.stream_kick(fd_1v).unwrap();
            assert_eq!(scratch.read_u32(OFF_TX_HEAD, Ordering::Acquire), 8);
            assert_eq!(
                scratch.read_u32(OFF_HOST_TX_ACTIVE, Ordering::Acquire),
                0,
                "1-vCPU stream_kick must never leave OFF_HOST_TX_ACTIVE == 1 when drained"
            );
            {
                let sock = net.table.get(fd_1v).unwrap();
                let s = lock(&sock);
                assert!(s.stream_ring.as_ref().unwrap().hot_until.is_none());
            }
            let mut one_v_buf = [0u8; 8];
            peer_1v.read_exact(&mut one_v_buf).unwrap();
            assert_eq!(&one_v_buf, b"ONE-VCPU");
            net.close(fd_1v).unwrap();

            // (a) SMP `ActiveStep` ping-pong with ZERO `stream_kick` calls
            //     across `hot_until`, followed by automatic `100 µs` cool-down.
            let calls = Arc::new(PendingCalls::default());
            let reactor = SmpReactor::with_net(Arc::clone(&calls), Arc::clone(&net)).unwrap();
            let waker: Arc<dyn PvIrqWaker> = Arc::new(NoopIrqWaker);

            let (fd_pp, mut peer_pp) = connected_tcp_pair(&net);
            peer_pp
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            scratch.init_valid_header(0);
            net.stream_ring_bind(fd_pp, base_gpa, HOSTSOCK_RING_BYTES as u32)
                .unwrap();

            {
                let _step_guard = reactor.arm_step(Arc::clone(&waker));
                for turn in 0..8u32 {
                    let req = format!("PING-{turn:02}");
                    peer_pp.write_all(req.as_bytes()).unwrap();
                    let deadline = std::time::Instant::now() + Duration::from_secs(2);
                    loop {
                        let got = scratch.guest_read_rx(0, 64);
                        if !got.is_empty() {
                            assert_eq!(got, req.as_bytes());
                            break;
                        }
                        assert!(std::time::Instant::now() < deadline);
                        std::hint::spin_loop();
                    }
                    assert_eq!(
                        scratch.read_u32(OFF_HOST_TX_ACTIVE, Ordering::Acquire),
                        1,
                        "RX arrival during ActiveStep must pre-arm OFF_HOST_TX_ACTIVE == 1"
                    );
                    let resp = format!("PONG-{turn:02}");
                    // Deliberately NO `net.stream_kick(fd_pp)`!
                    scratch.guest_write_tx(0, resp.as_bytes());
                    let mut resp_buf = [0u8; 7];
                    peer_pp.read_exact(&mut resp_buf).unwrap();
                    assert_eq!(&resp_buf, resp.as_bytes());
                }

                // Wait past `100 µs` idle window: `hl-smp-reactor` cools down
                // `OFF_HOST_TX_ACTIVE` from `1 -> 0` automatically.
                let deadline = std::time::Instant::now() + Duration::from_secs(2);
                while scratch.read_u32(OFF_HOST_TX_ACTIVE, Ordering::Acquire) != 0 {
                    assert!(std::time::Instant::now() < deadline);
                    std::thread::sleep(Duration::from_micros(50));
                }

                // Re-heat via 1 `stream_kick` (synchronously draining `KICK-1`
                // so `queued == 0` while `OFF_HOST_TX_ACTIVE == 1` is retained),
                // then immediately enqueue `NOKICK-2` with 0 kicks before any
                // blocking `read_exact` sleep can outlast the `100 µs` window:
                scratch.guest_write_tx(0, b"KICK-1");
                net.stream_kick(fd_pp).unwrap();
                assert_eq!(
                    scratch.read_u32(OFF_TX_HEAD, Ordering::Acquire),
                    scratch.read_u32(OFF_TX_TAIL, Ordering::Acquire)
                );
                assert_eq!(scratch.read_u32(OFF_HOST_TX_ACTIVE, Ordering::Acquire), 1);
                scratch.guest_write_tx(0, b"NOKICK-2");
                let mut both = [0u8; 14];
                peer_pp.read_exact(&mut both).unwrap();
                assert_eq!(&both, b"KICK-1NOKICK-2");
            }

            // (b) `ActiveStep` exit while `now < hot_until` must cool down in
            //     `flush_active_step_rings()` and NEVER livelock `WaitBatch`!
            {
                let _step_guard = reactor.arm_step(Arc::clone(&waker));
                scratch.guest_write_tx(0, b"HOT-EXIT");
                net.stream_kick(fd_pp).unwrap();
                assert_eq!(scratch.read_u32(OFF_HOST_TX_ACTIVE, Ordering::Acquire), 1);
                // Drop `_step_guard` immediately while `now < hot_until`!
            }
            let mut hb = [0u8; 8];
            peer_pp.read_exact(&mut hb).unwrap();
            assert_eq!(&hb, b"HOT-EXIT");
            assert_eq!(
                scratch.read_u32(OFF_HOST_TX_ACTIVE, Ordering::Acquire),
                0,
                "flush_active_step_rings must cool down OFF_HOST_TX_ACTIVE on epoch exit"
            );
            {
                let sock = net.table.get(fd_pp).unwrap();
                let s = lock(&sock);
                let ring = s.stream_ring.as_ref().unwrap();
                assert!(ring.hot_until.is_none());
                assert_eq!(ring.cached_flags & CACHED_TX_PENDING, 0);
            }
            assert!(
                tokio::time::timeout(Duration::from_millis(25), reactor.wait_batch(None))
                    .await
                    .is_err(),
                "WaitBatch must sleep cleanly without livelocking after hot ActiveStep exit"
            );

            // (c) `stream_ring_unbind` while `now < hot_until` must NOT set
            //     `abandoned_ring_stream` when `queued == 0`.
            reactor.set_pause_pickup_for_test(true);
            {
                let _step_guard = reactor.arm_step(Arc::clone(&waker));
                scratch.guest_write_tx(0, b"PRE-UB");
                net.stream_kick(fd_pp).unwrap();
                assert_eq!(scratch.read_u32(OFF_HOST_TX_ACTIVE, Ordering::Acquire), 1);
                net.stream_ring_unbind(fd_pp).unwrap();
            }
            reactor.set_pause_pickup_for_test(false);
            let mut ub = [0u8; 6];
            peer_pp.read_exact(&mut ub).unwrap();
            assert_eq!(&ub, b"PRE-UB");
            assert_eq!(net.send(fd_pp, b"FALLBACK-OK"), Ok(11));
            let mut fb = [0u8; 11];
            peer_pp.read_exact(&mut fb).unwrap();
            assert_eq!(&fb, b"FALLBACK-OK");
            net.close(fd_pp).unwrap();

            // (d) `WouldBlock` (`queued > 0`) on `hot_until` expiry clears
            //     `hot_until = None`, retains `OFF_HOST_TX_ACTIVE == 1` +
            //     `CACHED_TX_PENDING`, and parks on Tokio `WRITABLE` (`0` spin wakes).
            let off_wb = HOSTSOCK_RING_BYTES;
            scratch.init_valid_header(off_wb);
            let (fd_wb, mut peer_wb) = connected_tcp_pair(&net);
            peer_wb
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            // Saturate both `peer_wb`'s `SO_RCVBUF` and `fd_wb`'s `SO_SNDBUF`
            // across loopback ACK settling before binding the ring:
            let mut saturated_bytes = 0usize;
            let fill_chunk = vec![b'S'; 16 * 1024];
            for _ in 0..3 {
                loop {
                    match net.send(fd_wb, &fill_chunk) {
                        Ok(n) => saturated_bytes += n,
                        Err(e) if e == errno::EAGAIN => break,
                        Err(e) => panic!("unexpected send error while saturating socket: {e}"),
                    }
                }
                loop {
                    match net.send(fd_wb, &[b'S'; 1]) {
                        Ok(n) => saturated_bytes += n,
                        Err(e) if e == errno::EAGAIN => break,
                        Err(e) => panic!("unexpected 1B send error while saturating socket: {e}"),
                    }
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            net.stream_ring_bind(fd_wb, base_gpa + off_wb as u64, HOSTSOCK_RING_BYTES as u32)
                .unwrap();

            net.set_reactor_step_active(true);
            let wb_payload = vec![b'W'; 16 * 1024];
            scratch.guest_write_tx(off_wb, &wb_payload);
            net.stream_kick(fd_wb).unwrap();
            let head_after_kick = scratch.read_u32(off_wb + OFF_TX_HEAD, Ordering::Acquire);
            assert!(
                head_after_kick < wb_payload.len() as u32,
                "saturated socket must leave unsent bytes in tx_buf"
            );
            assert_eq!(
                scratch.read_u32(off_wb + OFF_HOST_TX_ACTIVE, Ordering::Acquire),
                1
            );

            // Let `100 µs` `hot_until` expire while `queued > 0` under `WouldBlock`:
            std::thread::sleep(Duration::from_micros(250));
            let counter = Arc::new(CountingWake(AtomicUsize::new(0)));
            let test_waker = Waker::from(Arc::clone(&counter));
            {
                let _enter = reactor.runtime_handle().enter();
                let mut cx = Context::from_waker(&test_waker);
                assert_eq!(net.poll_stream_rings(&mut cx).unwrap(), None);
            }
            assert_eq!(
                counter.0.load(Ordering::SeqCst),
                0,
                "expired hot_until under WouldBlock must sleep on WRITABLE with 0 spin self-wakes"
            );
            assert_eq!(
                scratch.read_u32(off_wb + OFF_HOST_TX_ACTIVE, Ordering::Acquire),
                1
            );
            {
                let sock = net.table.get(fd_wb).unwrap();
                let s = lock(&sock);
                let ring = s.stream_ring.as_ref().unwrap();
                assert!(ring.hot_until.is_none());
                assert_ne!(ring.cached_flags & CACHED_TX_PENDING, 0);
            }
            net.set_reactor_step_active(false);

            // Drain `peer_wb` while `SmpReactor` runs `ActiveStep` and verify
            // `WRITABLE` wakes the reactor, flushes all bytes, and cools down.
            {
                let _step_guard = reactor.arm_step(Arc::clone(&waker));
                let total_expected = saturated_bytes + wb_payload.len();
                let mut drained = vec![0u8; total_expected];
                peer_wb.read_exact(&mut drained).unwrap();
                assert_eq!(&drained[saturated_bytes..], wb_payload.as_slice());
                let deadline = std::time::Instant::now() + Duration::from_secs(2);
                while scratch.read_u32(off_wb + OFF_TX_HEAD, Ordering::Acquire)
                    != wb_payload.len() as u32
                    || scratch.read_u32(off_wb + OFF_HOST_TX_ACTIVE, Ordering::Acquire) != 0
                {
                    assert!(std::time::Instant::now() < deadline);
                    std::thread::sleep(Duration::from_micros(50));
                }
            }
            // (f) Late guest TX arriving after `fetch_tx_step` right as
            //     `hot_until` expires must trigger `repump_tx == true` in
            //     `finalize_pump_in_mem` instead of stranding `OFF_TX_BUF`.
            {
                let expired = std::time::Instant::now() - Duration::from_micros(1);
                {
                    let sock = net.table.get(fd_wb).unwrap();
                    let mut s = lock(&sock);
                    let ring = s.stream_ring.as_mut().unwrap();
                    ring.hot_until = Some(expired);
                    ring.tx_active_flag = true;
                }
                scratch.write_u32(off_wb + OFF_HOST_TX_ACTIVE, 1, Ordering::SeqCst);
                scratch.guest_write_tx(off_wb, b"LATE-EXPIRY");
                let mut repump = false;
                let mut out = RingPumpOutcome::default();
                scratch
                    .with_user_scratch(off_wb, HOSTSOCK_RING_BYTES, &mut |mem| {
                        let sock = net.table.get(fd_wb).unwrap();
                        let mut s = lock(&sock);
                        repump = s
                            .stream_ring
                            .as_mut()
                            .unwrap()
                            .finalize_pump_in_mem(
                                mem,
                                true,
                                false,
                                false,
                                true,
                                false,
                                std::time::Instant::now(),
                                &mut out,
                            )?;
                        Ok(())
                    })
                    .unwrap();
                assert!(
                    repump,
                    "finalize_pump_in_mem must request repump_tx when TX bytes arrive at hot_until expiry"
                );
                assert!(net.pump_rings_once().is_ok());
                let mut late_rx = [0u8; 11];
                peer_wb.read_exact(&mut late_rx).unwrap();
                assert_eq!(&late_rx, b"LATE-EXPIRY");
            }
            net.close(fd_wb).unwrap();
            assert!(net.is_quiesced());
        });
    }

    #[test]
    fn stream_ring_rx_low_water_cooldown_drains_tail_bytes_and_eof_without_second_kick() {
        use crate::async_calls::{ASYNC_COMPLETE_VECTOR, PvIrqWaker, SmpReactor};
        use std::io::Write;
        use std::net::Shutdown;

        struct ChannelIrqWaker(std::sync::mpsc::Sender<u8>);
        impl PvIrqWaker for ChannelIrqWaker {
            fn signal_pv_irq(&self, _vcpu_id: usize, vector: u8) -> bool {
                let _ = self.0.send(vector);
                true
            }
        }

        let caller_rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        caller_rt.block_on(async {
            let base_gpa = 0x7f80_0000u64;
            let scratch = TestRingScratch::new(base_gpa, 2 * HOSTSOCK_RING_BYTES);
            let net = Arc::new(open_net());
            net.set_user_scratch(Some(scratch.clone()));
            let calls = Arc::new(PendingCalls::default());
            let reactor = SmpReactor::with_net(Arc::clone(&calls), Arc::clone(&net)).unwrap();
            let (irq_tx, irq_rx) = std::sync::mpsc::channel();
            let waker: Arc<dyn PvIrqWaker> = Arc::new(ChannelIrqWaker(irq_tx));

            // 1. `36 KiB` + `EOF` burst: fills `32 KiB` (`OFF_HOST_RX_PARKED == 1`),
            //    guest reads `4 KiB` (`free < 16 KiB`) + 1 `stream_kick`
            //    (`OFF_HOST_RX_PARKED == 0`, `rx_low_water_pending` armed), then
            //    sleeping past `HOT_RING_WINDOW` (`100 µs`) with zero further
            //    kicks must unthrottle `socket_ring_io_read`, drain the remaining
            //    `4 KiB` + `EOF`, and deliver `0xf4` when `OFF_GUEST_RX_NEED_WAKE`
            //    is armed.
            let payload: Vec<u8> = (0..(36 * 1024))
                .map(|i| ((i * 29 + 7) % 251) as u8)
                .collect();
            scratch.init_valid_header(0);
            let (fd, mut peer) = connected_tcp_pair(&net);
            net.stream_ring_bind(fd, base_gpa, HOSTSOCK_RING_BYTES as u32)
                .unwrap();

            {
                let _step_guard = reactor.arm_step(Arc::clone(&waker));
                peer.write_all(&payload).unwrap();
                peer.shutdown(Shutdown::Write).unwrap();

                let deadline = std::time::Instant::now() + Duration::from_secs(2);
                while scratch.read_u32(OFF_RX_TAIL, Ordering::Acquire) < RING_RX_CAP
                    || scratch.read_u32(OFF_HOST_RX_PARKED, Ordering::Acquire) != 1
                {
                    assert!(std::time::Instant::now() < deadline);
                    std::thread::sleep(Duration::from_micros(50));
                }
                assert_eq!(scratch.read_u32(OFF_RX_EOF, Ordering::Acquire), 0);

                // Guest consumes `8 KiB` (`free = 8 KiB < 16 KiB` low-water
                // threshold) with `OFF_GUEST_RX_NEED_WAKE == 0`, then kicks once
                // because `OFF_HOST_RX_PARKED` was `1`.
                let mut got = scratch.guest_read_rx(0, 8 * 1024);
                assert_eq!(got.len(), 8 * 1024);
                scratch.write_u32(OFF_GUEST_RX_NEED_WAKE, 0, Ordering::SeqCst);
                net.stream_kick(fd).unwrap();
                assert_eq!(scratch.read_u32(OFF_HOST_RX_PARKED, Ordering::Acquire), 0);

                // Sleep past `100 µs` `HOT_RING_WINDOW` with ZERO further kicks:
                // `hl-smp-reactor` must clear `rx_low_water_pending` on `hot_until`
                // expiry, drain the remaining `4 KiB` (`OFF_RX_TAIL == 36 KiB`)
                // plus `OFF_RX_EOF == 1`, and deliver `0xf4`.
                while irq_rx.try_recv().is_ok() {}
                scratch.write_u32(OFF_GUEST_RX_NEED_WAKE, 1, Ordering::SeqCst);
                let deadline = std::time::Instant::now() + Duration::from_secs(2);
                while scratch.read_u32(OFF_RX_TAIL, Ordering::Acquire) < payload.len() as u32
                    || scratch.read_u32(OFF_RX_EOF, Ordering::Acquire) != 1
                {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "tail 4 KiB + EOF stranded after rx_low_water_pending cool-down"
                    );
                    std::thread::sleep(Duration::from_micros(100));
                }
                assert_eq!(
                    irq_rx.recv_timeout(Duration::from_secs(2)).unwrap(),
                    ASYNC_COMPLETE_VECTOR
                );
                got.extend_from_slice(&scratch.guest_read_rx(0, 28 * 1024));
                assert_eq!(got, payload);
                {
                    let sock = net.table.get(fd).unwrap();
                    let s = lock(&sock);
                    let ring = s.stream_ring.as_ref().unwrap();
                    assert!(!ring.rx_low_water_pending);
                    assert!(ring.hot_until.is_none());
                }
            }
            net.close(fd).unwrap();

            // 2. When `!can_be_hot()` (e.g. `tx_shutdown_done == true`), unparking
            //    from `OFF_HOST_RX_PARKED == 1` with `free < 16 KiB` must never
            //    defer behind `rx_low_water_pending`, draining tail bytes + `EOF`
            //    immediately on kick.
            let payload35: Vec<u8> = (0..(35 * 1024))
                .map(|i| ((i * 17 + 3) % 251) as u8)
                .collect();
            let off2 = HOSTSOCK_RING_BYTES;
            scratch.init_valid_header(off2);
            let (fd2, mut peer2) = connected_tcp_pair(&net);
            net.stream_ring_bind(fd2, base_gpa + off2 as u64, HOSTSOCK_RING_BYTES as u32)
                .unwrap();
            net.shutdown(fd2, 1).unwrap();
            peer2.write_all(&payload35).unwrap();
            peer2.shutdown(Shutdown::Write).unwrap();
            net.set_reactor_step_active(true);
            while scratch.read_u32(off2 + OFF_RX_TAIL, Ordering::Acquire) < RING_RX_CAP
                || scratch.read_u32(off2 + OFF_HOST_RX_PARKED, Ordering::Acquire) != 1
            {
                net.pump_rings_once().unwrap();
            }
            let mut got2 = scratch.guest_read_rx(off2, 4 * 1024);
            scratch.write_u32(off2 + OFF_GUEST_RX_NEED_WAKE, 0, Ordering::SeqCst);
            net.stream_kick(fd2).unwrap();
            assert_eq!(
                scratch.read_u32(off2 + OFF_RX_TAIL, Ordering::Acquire),
                payload35.len() as u32
            );
            assert_eq!(scratch.read_u32(off2 + OFF_RX_EOF, Ordering::Acquire), 1);
            got2.extend_from_slice(&scratch.guest_read_rx(off2, 32 * 1024));
            assert_eq!(got2, payload35);
            net.set_reactor_step_active(false);
            net.close(fd2).unwrap();
            assert!(net.is_quiesced());
        });
    }
}

#[cfg(all(test, loom))]
mod loom_tests {
    use super::*;

    #[test]
    fn loom_poll_seq_drops_stale_interest_updates() {
        loom::model(|| {
            let net = Arc::new(Net::new(NetworkPolicy::AllowAll, None));
            let fd = net.socket(AF_INET, SOCK_DGRAM, 0).unwrap();
            let sock = net.table.get(fd).unwrap();

            let s_a = sock.clone();
            let vcpu_a = loom::thread::spawn(move || {
                let seq = {
                    let mut guard = lock(&s_a);
                    guard.poll_seq += 1;
                    guard.poll_seq
                };
                // Simulate OS poll observing no data yet (`revents = 0`, would arm POLLIN).
                loom::thread::yield_now();
                let mut guard = lock(&s_a);
                let cur = guard.poll_seq;
                (
                    seq,
                    apply_poll_interests(&mut guard.interests, cur, seq, POLLIN, 0),
                )
            });

            let s_b = sock.clone();
            let vcpu_b = loom::thread::spawn(move || {
                let seq = {
                    let mut guard = lock(&s_b);
                    guard.poll_seq += 1;
                    guard.poll_seq
                };
                // Simulate OS poll observing ready data (`revents = POLLIN`, clears POLLIN).
                let mut guard = lock(&s_b);
                let cur = guard.poll_seq;
                (
                    seq,
                    apply_poll_interests(&mut guard.interests, cur, seq, POLLIN, POLLIN),
                )
            });

            let (seq_a, applied_a) = vcpu_a.join().unwrap();
            let (seq_b, _applied_b) = vcpu_b.join().unwrap();
            let final_interests = lock(&sock).interests;

            if seq_b > seq_a {
                assert!(
                    !final_interests.contains(PollFlags::IN),
                    "stale poll_seq={seq_a} overwrote newer poll_seq={seq_b}"
                );
            } else {
                assert!(applied_a);
            }
            net.close(fd).unwrap();
        });
    }

    #[test]
    fn loom_poll_seq_negative_control_catches_missing_sequence_guard() {
        let caught = std::panic::catch_unwind(|| {
            loom::model(|| {
                let net = Arc::new(Net::new(NetworkPolicy::AllowAll, None));
                let fd = net.socket(AF_INET, SOCK_DGRAM, 0).unwrap();
                let sock = net.table.get(fd).unwrap();

                let s_a = sock.clone();
                let vcpu_a = loom::thread::spawn(move || {
                    let seq = {
                        let mut g = lock(&s_a);
                        g.poll_seq += 1;
                        g.poll_seq
                    };
                    loom::thread::yield_now();
                    let mut g = lock(&s_a);
                    // Negative control: pass `cur` as `probe_seq`, bypassing `poll_seq` check.
                    let cur = g.poll_seq;
                    let _ = apply_poll_interests(&mut g.interests, cur, cur, POLLIN, 0);
                    seq
                });

                let s_b = sock.clone();
                let vcpu_b = loom::thread::spawn(move || {
                    let seq = {
                        let mut g = lock(&s_b);
                        g.poll_seq += 1;
                        g.poll_seq
                    };
                    let mut g = lock(&s_b);
                    let cur = g.poll_seq;
                    let _ = apply_poll_interests(&mut g.interests, cur, seq, POLLIN, POLLIN);
                    seq
                });

                let seq_a = vcpu_a.join().unwrap();
                let seq_b = vcpu_b.join().unwrap();
                if seq_b > seq_a {
                    assert!(!lock(&sock).interests.contains(PollFlags::IN));
                }
            });
        });
        assert!(
            caught.is_err(),
            "negative control without poll_seq guard must be caught by Loom"
        );
    }

    #[test]
    fn loom_quiescence_and_epoch_revocation_exclude_inflight_and_stale_ops() {
        loom::model(|| {
            let net = Arc::new(Net::new(NetworkPolicy::AllowAll, None));
            let fd = net.socket(AF_INET, SOCK_DGRAM, 0).unwrap();
            let sock = net.table.get(fd).unwrap();
            // Guest closes `fd` while a deferred policy check still holds `sock` + `op_guard`.
            net.close(fd).unwrap();
            let op = net.table.op_guard();

            let n_worker = net.clone();
            let worker = loom::thread::spawn(move || {
                let _op = op;
                let guard = lock(&sock);
                let was_revoked = guard.revoked();
                if !was_revoked {
                    assert!(!n_worker.is_quiesced());
                }
                drop(guard);
                was_revoked
            });

            let n_host = net.clone();
            let host = loom::thread::spawn(move || {
                let wait = n_host.try_arm_wait().unwrap();
                assert!(!n_host.is_quiesced());
                drop(wait);
                n_host.reset();
                n_host.is_quiesced()
            });

            let _was_revoked = worker.join().unwrap();
            let host_saw_quiesced = host.join().unwrap();
            if host_saw_quiesced {
                assert_eq!(net.table.in_flight.load(Ordering::Acquire), 0);
            }
            assert!(net.is_quiesced());
        });
    }

    #[test]
    fn loom_turn_ticket_preserves_submission_order_under_cancellation() {
        use std::task::{RawWaker, RawWakerVTable, Waker};

        fn notify_waker(notify: &Arc<loom::sync::Notify>) -> Waker {
            unsafe fn clone_raw(ptr: *const ()) -> RawWaker {
                let arc = unsafe { Arc::from_raw(ptr.cast::<loom::sync::Notify>()) };
                let cloned = arc.clone();
                let _ = Arc::into_raw(arc);
                RawWaker::new(Arc::into_raw(cloned).cast(), &VTABLE)
            }
            unsafe fn wake_raw(ptr: *const ()) {
                let arc = unsafe { Arc::from_raw(ptr.cast::<loom::sync::Notify>()) };
                arc.notify();
            }
            unsafe fn wake_by_ref_raw(ptr: *const ()) {
                let arc = unsafe { Arc::from_raw(ptr.cast::<loom::sync::Notify>()) };
                arc.notify();
                let _ = Arc::into_raw(arc);
            }
            unsafe fn drop_raw(ptr: *const ()) {
                let _ = unsafe { Arc::from_raw(ptr.cast::<loom::sync::Notify>()) };
            }
            static VTABLE: RawWakerVTable =
                RawWakerVTable::new(clone_raw, wake_raw, wake_by_ref_raw, drop_raw);
            let raw = RawWaker::new(Arc::into_raw(notify.clone()).cast(), &VTABLE);
            unsafe { Waker::from_raw(raw) }
        }

        let mut builder = loom::model::Builder::new();
        builder.preemption_bound = Some(2);
        builder.check(|| {
            let net = Arc::new(Net::new(NetworkPolicy::AllowAll, None));
            let fd = net.socket(AF_INET, SOCK_DGRAM, 0).unwrap();
            let sock = net.table.get(fd).unwrap();
            let turn = lock(&sock).turn.clone();
            net.close(fd).unwrap();

            let t0 = TurnTicket::new(turn.clone(), net.table.op_guard());
            let t1_cancelled = TurnTicket::new(turn.clone(), net.table.op_guard());
            let t2 = TurnTicket::new(turn.clone(), net.table.op_guard());
            assert!(!net.is_quiesced());

            let executed = loom::sync::Arc::new(loom::sync::Mutex::new(Vec::new()));
            let notify = Arc::new(loom::sync::Notify::new());

            let ex0 = executed.clone();
            let h0 = loom::thread::spawn(move || {
                assert!(t0.poll_ready(Waker::noop()).is_ready());
                ex0.lock().unwrap().push(0u64);
                drop(t0);
            });

            let h1 = loom::thread::spawn(move || {
                drop(t1_cancelled);
            });

            let ex2 = executed.clone();
            let n2 = notify.clone();
            let h2 = loom::thread::spawn(move || {
                let waker = notify_waker(&n2);
                while t2.poll_ready(&waker).is_pending() {
                    n2.wait();
                }
                ex2.lock().unwrap().push(2u64);
                drop(t2);
            });

            h0.join().unwrap();
            h1.join().unwrap();
            h2.join().unwrap();

            assert_eq!(*executed.lock().unwrap(), vec![0, 2]);
            assert!(turn.idle());
            assert!(net.is_quiesced());
        });
    }

    #[test]
    fn loom_accept_has_waitable_and_redirect_bind_never_deadlock() {
        let mut builder = loom::model::Builder::new();
        builder.preemption_bound = Some(2);
        builder.check(|| {
            let net = Arc::new(
                Net::new(NetworkPolicy::AllowAll, Some(ListenPorts::all()))
                    .with_listen_redirect(Some(IpAddr::V4(Ipv4Addr::LOCALHOST))),
            );
            let unspec = |port| SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), port);
            let srv = net.socket(AF_INET, SOCK_STREAM, 0).unwrap();
            net.bind(srv, unspec(18080)).unwrap();
            net.listen(srv, 4).unwrap();
            let (srv_handle, host_addr) = {
                let sock = net.table.get(srv).unwrap();
                let s = lock(&sock);
                (
                    std::sync::Arc::clone(&s.handle),
                    SocketAddr::try_from(net::getsockname(&s.handle).unwrap()).unwrap(),
                )
            };
            let raw_client = net::socket_with(
                AddressFamily::INET,
                SocketType::STREAM,
                SocketFlags::empty(),
                None,
            )
            .unwrap();
            net::connect(&raw_client, &host_addr).unwrap();
            assert_eq!(
                rustix::event::poll(
                    &mut [rustix::event::PollFd::new(&srv_handle, PollFlags::IN)],
                    Some(&rustix::event::Timespec {
                        tv_sec: 1,
                        tv_nsec: 0,
                    }),
                )
                .unwrap(),
                1
            );
            drop(srv_handle);
            let cand = net.socket(AF_INET, SOCK_STREAM, 0).unwrap();
            let ephem = net.socket(AF_INET, SOCK_STREAM, 0).unwrap();

            let n_accept = net.clone();
            let t_accept = loom::thread::spawn(move || {
                let (conn_fd, peer) = n_accept.accept(srv).unwrap();
                assert!(peer.is_some());
                conn_fd
            });

            let n_probe = net.clone();
            let t_probe = loom::thread::spawn(move || {
                let _ = n_probe.has_waitable();
                assert_eq!(n_probe.bind(cand, unspec(18080)), Err(errno::EADDRINUSE));
                n_probe.bind(cand, unspec(18081)).unwrap();
                n_probe.bind(ephem, unspec(0)).unwrap();
                n_probe.listen(ephem, 4).unwrap();
            });

            let conn_fd = t_accept.join().unwrap();
            t_probe.join().unwrap();
            drop(raw_client);
            net.close(conn_fd).unwrap();
            net.close(ephem).unwrap();
            net.close(cand).unwrap();
            net.close(srv).unwrap();
            assert!(net.is_quiesced());
        });
    }

    #[test]
    #[should_panic(expected = "deadlock")]
    fn loom_ab_ba_deadlock_negative_control_is_caught() {
        loom::model(|| {
            let net =
                std::mem::ManuallyDrop::new(Arc::new(Net::new(NetworkPolicy::AllowAll, None)));
            let srv = net.socket(AF_INET, SOCK_STREAM, 0).unwrap();

            // Negative control: Thread A holds `Mutex<Socket>` and acquires `table.write()`,
            // while Thread B holds `table.read()` and acquires `Mutex<Socket>`.
            // `ManuallyDrop` avoids running Loom Arc/guard destructors during generator
            // teardown after Loom detects the deadlock (`active_id == None`), while still
            // releasing all resources cleanly on non-deadlocking schedules.
            let n_a = std::mem::ManuallyDrop::new((*net).clone());
            let t_a = loom::thread::spawn(move || {
                let n_a = n_a;
                let sock = std::mem::ManuallyDrop::new(n_a.table.get(srv).unwrap());
                let sock_guard = std::mem::ManuallyDrop::new(lock(&sock));
                loom::thread::yield_now();
                let map_write = std::mem::ManuallyDrop::new(n_a.table.write());
                drop(std::mem::ManuallyDrop::into_inner(map_write));
                drop(std::mem::ManuallyDrop::into_inner(sock_guard));
                drop(std::mem::ManuallyDrop::into_inner(sock));
                drop(std::mem::ManuallyDrop::into_inner(n_a));
            });

            let n_b = std::mem::ManuallyDrop::new((*net).clone());
            let t_b = loom::thread::spawn(move || {
                let n_b = n_b;
                let map_read = std::mem::ManuallyDrop::new(n_b.table.read());
                loom::thread::yield_now();
                for s in map_read.sockets.values() {
                    let sock_guard = std::mem::ManuallyDrop::new(lock(s));
                    drop(std::mem::ManuallyDrop::into_inner(sock_guard));
                }
                drop(std::mem::ManuallyDrop::into_inner(map_read));
                drop(std::mem::ManuallyDrop::into_inner(n_b));
            });

            t_a.join().unwrap();
            t_b.join().unwrap();
            drop(std::mem::ManuallyDrop::into_inner(net));
        });
    }

    // ── HostSockRing Loom concurrency models ─────────────────────────

    const LOOM_HDR_WORDS: usize = 0x200 / 4;

    struct LoomRingScratch {
        base_gpa: u64,
        hdr: Box<[loom::sync::atomic::AtomicU32]>,
        payload: Box<[std::sync::atomic::AtomicU8]>,
        reclaimed: loom::sync::atomic::AtomicBool,
    }

    struct LoomRingScratchView<'a> {
        scratch: &'a LoomRingScratch,
    }

    impl LoomRingScratch {
        fn new(base_gpa: u64) -> Arc<Self> {
            let hdr: Vec<_> = (0..LOOM_HDR_WORDS)
                .map(|_| loom::sync::atomic::AtomicU32::new(0))
                .collect();
            let payload: Vec<_> = (0..HOSTSOCK_RING_BYTES)
                .map(|_| std::sync::atomic::AtomicU8::new(0))
                .collect();
            let s = Arc::new(Self {
                base_gpa,
                hdr: hdr.into_boxed_slice(),
                payload: payload.into_boxed_slice(),
                reclaimed: loom::sync::atomic::AtomicBool::new(false),
            });
            s.reset_header();
            s
        }

        fn reset_header(&self) {
            for w in &self.hdr {
                w.store(0, Ordering::Relaxed);
            }
            self.hdr[OFF_MAGIC / 4].store(RING_MAGIC, Ordering::Release);
            self.hdr[OFF_VERSION / 4].store(RING_VERSION, Ordering::Release);
            self.hdr[OFF_RX_CAP / 4].store(RING_RX_CAP, Ordering::Release);
            self.hdr[OFF_TX_CAP / 4].store(RING_TX_CAP, Ordering::Release);
        }

        fn check_live(&self) {
            assert!(
                !self.reclaimed.load(Ordering::SeqCst),
                "host touched unbound/closed ring scratch after unbind/close returned"
            );
        }

        fn hdr_load(&self, off: usize, ord: Ordering) -> u32 {
            self.hdr[off / 4].load(ord)
        }

        fn hdr_store(&self, off: usize, val: u32, ord: Ordering) {
            self.hdr[off / 4].store(val, ord);
        }
    }

    impl RingScratchView for LoomRingScratchView<'_> {
        fn load_u32(&self, rel_off: usize, ordering: Ordering) -> Res<u32> {
            self.scratch.check_live();
            Ok(self.scratch.hdr_load(rel_off, ordering))
        }

        fn store_u32(&self, rel_off: usize, val: u32, ordering: Ordering) -> Res<()> {
            self.scratch.check_live();
            self.scratch.hdr_store(rel_off, val, ordering);
            Ok(())
        }

        fn swap_zero_u32(&self, rel_off: usize, ordering: Ordering) -> Res<u32> {
            self.scratch.check_live();
            Ok(self.scratch.hdr[rel_off / 4].swap(0, ordering))
        }

        fn load_i32(&self, rel_off: usize, ordering: Ordering) -> Res<i32> {
            self.load_u32(rel_off, ordering).map(|v| v as i32)
        }

        fn store_i32(&self, rel_off: usize, val: i32, ordering: Ordering) -> Res<()> {
            self.store_u32(rel_off, val as u32, ordering)
        }

        fn read_bytes(&self, rel_off: usize, dst: &mut [u8]) -> Res<()> {
            self.scratch.check_live();
            for (i, out) in dst.iter_mut().enumerate() {
                *out = self.scratch.payload[rel_off + i].load(std::sync::atomic::Ordering::Acquire);
            }
            Ok(())
        }

        fn write_bytes(&self, rel_off: usize, src: &[u8]) -> Res<()> {
            self.scratch.check_live();
            for (i, &b) in src.iter().enumerate() {
                self.scratch.payload[rel_off + i].store(b, std::sync::atomic::Ordering::Release);
            }
            Ok(())
        }
    }

    impl UserScratchAccess for LoomRingScratch {
        fn user_scratch_gpa_bounds(&self) -> Option<(u64, usize)> {
            Some((self.base_gpa, HOSTSOCK_RING_BYTES))
        }

        fn with_user_scratch(
            &self,
            offset: usize,
            len: usize,
            f: &mut RingScratchCallback<'_>,
        ) -> Res<bool> {
            self.check_live();
            assert_eq!(offset, 0);
            assert_eq!(len, HOSTSOCK_RING_BYTES);
            f(&LoomRingScratchView { scratch: self }).map(|()| true)
        }
    }

    struct LoomMemIo {
        rx_in: std::sync::Mutex<std::collections::VecDeque<u8>>,
        tx_out: std::sync::Mutex<Vec<u8>>,
        shut_wr_count: std::sync::atomic::AtomicUsize,
    }

    impl LoomMemIo {
        fn new(initial_rx: &[u8]) -> std::sync::Arc<Self> {
            std::sync::Arc::new(Self {
                rx_in: std::sync::Mutex::new(initial_rx.iter().copied().collect()),
                tx_out: std::sync::Mutex::new(Vec::new()),
                shut_wr_count: std::sync::atomic::AtomicUsize::new(0),
            })
        }
    }

    impl TestStreamIo for LoomMemIo {
        fn try_write(&self, buf: &[u8]) -> Res<usize> {
            self.tx_out.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }

        fn try_read(&self, buf: &mut [u8]) -> Res<usize> {
            let mut q = self.rx_in.lock().unwrap();
            if q.is_empty() {
                return Err(errno::EAGAIN);
            }
            let n = buf.len().min(q.len());
            for slot in buf.iter_mut().take(n) {
                *slot = q.pop_front().unwrap();
            }
            Ok(n)
        }

        fn shutdown_write(&self) -> Res<()> {
            self.shut_wr_count
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        }
    }

    #[test]
    fn loom_stream_ring_rx_dekker_wakeup_never_lost() {
        let mut builder = loom::model::Builder::new();
        builder.preemption_bound = Some(2);
        builder.check(|| {
            let base_gpa = 0x1000_0000u64;
            let scratch = LoomRingScratch::new(base_gpa);
            let io = LoomMemIo::new(&[]);
            let net = Arc::new(Net::new(NetworkPolicy::AllowAll, None));
            net.set_user_scratch(Some(scratch.clone()));
            let fd = net.socket(AF_INET, SOCK_STREAM, 0).unwrap();
            net.stream_ring_bind_inner(fd, base_gpa, HOSTSOCK_RING_BYTES as u32, Some(io.clone()))
                .unwrap();

            // Enqueue incoming bytes after bind so RX starts empty (`rx_tail == 0`).
            io.rx_in.lock().unwrap().extend(*b"OK");

            let scratch_guest = scratch.clone();
            let guest = loom::thread::spawn(move || {
                let tail0 = scratch_guest.hdr_load(OFF_RX_TAIL, Ordering::Acquire);
                if tail0 != 0 {
                    return false; // saw data immediately, did not sleep
                }
                scratch_guest.hdr_store(OFF_GUEST_RX_NEED_WAKE, 1, Ordering::SeqCst);
                sync_prim::fence(Ordering::SeqCst);
                let tail1 = scratch_guest.hdr_load(OFF_RX_TAIL, Ordering::SeqCst);
                if tail1 != 0 {
                    scratch_guest.hdr_store(OFF_GUEST_RX_NEED_WAKE, 0, Ordering::Relaxed);
                    false // Dekker re-check caught the arrival, did not sleep!
                } else {
                    true // Guest decided to park and relies on host `0xf4` wakeup!
                }
            });

            let net_host = net.clone();
            let host = loom::thread::spawn(move || net_host.pump_rings_once().unwrap());

            let guest_parked = guest.join().unwrap();
            let host_signaled = host.join().unwrap();
            if guest_parked {
                let ep = net.pending_ring_irq_epoch();
                assert!(
                    host_signaled && ep.is_some(),
                    "guest parked on empty rx_buf, so host MUST signal 0xf4"
                );
                net.ack_ring_irq(ep.unwrap());
            }
            assert_eq!(scratch.hdr_load(OFF_RX_TAIL, Ordering::Acquire), 2);
            net.close(fd).unwrap();
        });
    }

    #[test]
    fn loom_stream_ring_tx_dekker_doorbell_never_strands_bytes() {
        let mut builder = loom::model::Builder::new();
        builder.preemption_bound = Some(2);
        builder.check(|| {
            let base_gpa = 0x2000_0000u64;
            let scratch = LoomRingScratch::new(base_gpa);
            let io = LoomMemIo::new(&[]);
            let net = Arc::new(Net::new(NetworkPolicy::AllowAll, None));
            net.set_user_scratch(Some(scratch.clone()));
            let fd = net.socket(AF_INET, SOCK_STREAM, 0).unwrap();
            net.stream_ring_bind_inner(fd, base_gpa, HOSTSOCK_RING_BYTES as u32, Some(io.clone()))
                .unwrap();

            // Seed chunk 1 (`b"A"`) so host TX pump enters active drain -> Dekker park.
            scratch.payload[OFF_TX_BUF].store(b'A', std::sync::atomic::Ordering::Release);
            scratch.hdr_store(OFF_TX_TAIL, 1, Ordering::SeqCst);

            let net_host = net.clone();
            let host = loom::thread::spawn(move || {
                net_host.pump_rings_once().unwrap();
            });

            let net_guest = net.clone();
            let scratch_guest = scratch.clone();
            let guest = loom::thread::spawn(move || {
                // Concurrently publish chunk 2 (`b"B"`) and check `host_tx_active`!
                scratch_guest.payload[OFF_TX_BUF + 1]
                    .store(b'B', std::sync::atomic::Ordering::Release);
                scratch_guest.hdr_store(OFF_TX_TAIL, 2, Ordering::SeqCst);
                sync_prim::fence(Ordering::SeqCst);
                if scratch_guest.hdr_load(OFF_HOST_TX_ACTIVE, Ordering::SeqCst) == 0 {
                    net_guest.stream_kick(fd).unwrap();
                }
            });

            host.join().unwrap();
            guest.join().unwrap();

            assert_eq!(scratch.hdr_load(OFF_TX_HEAD, Ordering::Acquire), 2);
            assert_eq!(scratch.hdr_load(OFF_HOST_TX_ACTIVE, Ordering::Acquire), 0);
            assert_eq!(&*io.tx_out.lock().unwrap(), b"AB");
            net.close(fd).unwrap();
        });
    }

    #[test]
    fn loom_stream_ring_full_rx_host_rx_parked_dekker_rearm() {
        let mut builder = loom::model::Builder::new();
        builder.preemption_bound = Some(2);
        builder.check(|| {
            let base_gpa = 0x3000_0000u64;
            let scratch = LoomRingScratch::new(base_gpa);
            // Start with `rx_buf` 100% full (`rx_head = 0, rx_tail = 32768`).
            scratch.hdr_store(OFF_RX_HEAD, 0, Ordering::Release);
            scratch.hdr_store(OFF_RX_TAIL, RING_RX_CAP, Ordering::Release);

            let io = LoomMemIo::new(&[]);
            let net = Arc::new(Net::new(NetworkPolicy::AllowAll, None));
            net.set_user_scratch(Some(scratch.clone()));
            let fd = net.socket(AF_INET, SOCK_STREAM, 0).unwrap();
            net.stream_ring_bind_inner(fd, base_gpa, HOSTSOCK_RING_BYTES as u32, Some(io.clone()))
                .unwrap();

            // Extra byte arrives in OS socket while `rx_buf` is full (`32768`).
            io.rx_in.lock().unwrap().push_back(b'Z');

            let net_host = net.clone();
            let host = loom::thread::spawn(move || {
                net_host.pump_rings_once().unwrap();
            });

            let net_guest = net.clone();
            let scratch_guest = scratch.clone();
            let guest = loom::thread::spawn(move || {
                // Guest drains 16 bytes from full `rx_buf` and checks `host_rx_parked` (`0x090`).
                scratch_guest.hdr_store(OFF_RX_HEAD, 16, Ordering::SeqCst);
                sync_prim::fence(Ordering::SeqCst);
                if scratch_guest.hdr_load(OFF_HOST_RX_PARKED, Ordering::SeqCst) != 0 {
                    net_guest.stream_kick(fd).unwrap();
                }
            });

            host.join().unwrap();
            guest.join().unwrap();

            assert_eq!(
                scratch.hdr_load(OFF_RX_TAIL, Ordering::Acquire),
                RING_RX_CAP + 1,
                "full-window Dekker re-arm must never strand unread OS TCP bytes"
            );
            assert_eq!(scratch.hdr_load(OFF_HOST_RX_PARKED, Ordering::Acquire), 0);
            net.close(fd).unwrap();
        });
    }

    #[test]
    fn loom_stream_ring_unbind_and_close_never_touch_unbound_scratch() {
        for use_close in [false, true] {
            let mut builder = loom::model::Builder::new();
            builder.preemption_bound = Some(2);
            builder.check(move || {
                let base_gpa = 0x4000_0000u64;
                let scratch = LoomRingScratch::new(base_gpa);
                let io = LoomMemIo::new(b"inbound");
                let net = Arc::new(Net::new(NetworkPolicy::AllowAll, None));
                net.set_user_scratch(Some(scratch.clone()));
                let fd1 = net.socket(AF_INET, SOCK_STREAM, 0).unwrap();
                let fd2 = net.socket(AF_INET, SOCK_STREAM, 0).unwrap();
                net.stream_ring_bind_inner(
                    fd1,
                    base_gpa,
                    HOSTSOCK_RING_BYTES as u32,
                    Some(io.clone()),
                )
                .unwrap();
                scratch.payload[OFF_TX_BUF].store(b'Q', std::sync::atomic::Ordering::Release);
                scratch.hdr_store(OFF_TX_TAIL, 1, Ordering::SeqCst);

                let net_reactor = net.clone();
                let reactor = loom::thread::spawn(move || {
                    let _ = net_reactor.pump_rings_once();
                });

                let net_guest = net.clone();
                let scratch_guest = scratch.clone();
                let guest = loom::thread::spawn(move || {
                    if use_close {
                        net_guest.close(fd1).unwrap();
                    } else {
                        net_guest.stream_ring_unbind(fd1).unwrap();
                    }
                    // Immediately mark frames reclaimed the instant unbind/close returns!
                    scratch_guest.reclaimed.store(true, Ordering::SeqCst);
                });

                reactor.join().unwrap();
                guest.join().unwrap();

                assert_eq!(
                    &*io.tx_out.lock().unwrap(),
                    b"Q",
                    "committed tx_buf byte must flush before unbind/close detaches ring"
                );
                // Reallocate the exact same `[0, 69_632)` pages to `fd2` and verify clean rebind.
                scratch.reclaimed.store(false, Ordering::SeqCst);
                scratch.reset_header();
                net.stream_ring_bind_inner(
                    fd2,
                    base_gpa,
                    HOSTSOCK_RING_BYTES as u32,
                    Some(LoomMemIo::new(&[])),
                )
                .unwrap();
                if !use_close {
                    net.close(fd1).unwrap();
                }
                net.close(fd2).unwrap();
                assert!(net.is_quiesced());
            });
        }
    }

    #[test]
    fn loom_stream_ring_irq_epoch_preserves_concurrent_kick_wakeup() {
        loom::model(|| {
            let net = Arc::new(Net::new(NetworkPolicy::AllowAll, None));
            // Reactor observed epoch 1 (`ep1 == 1`) and delivered `signal_pv_irq(0, 0xf4)`.
            let ep1 = net.record_ring_wakeup();
            assert_eq!(ep1, 1);

            let net_reactor = net.clone();
            let reactor = loom::thread::spawn(move || {
                // Before or during `ack_ring_irq(1)`, peer vCPU may trigger epoch 2.
                net_reactor.ack_ring_irq(ep1);
                net_reactor.pending_ring_irq_epoch()
            });

            let net_vcpu1 = net.clone();
            let vcpu1 = loom::thread::spawn(move || net_vcpu1.record_ring_wakeup());

            let reactor_next = reactor.join().unwrap();
            let ep2 = vcpu1.join().unwrap();
            assert_eq!(ep2, 2);

            // Regardless of interleaving, epoch 2 is NEVER wiped by `ack_ring_irq(1)`!
            assert_eq!(net.pending_ring_irq_epoch(), Some(2));
            if let Some(seen) = reactor_next {
                assert_eq!(seen, 2);
            }
            net.ack_ring_irq(ep2);
            assert_eq!(net.pending_ring_irq_epoch(), None);
        });
    }

    #[test]
    fn loom_stream_ring_hot_cooldown_dekker_never_strands_tx_or_shutdown() {
        for test_shutdown in [false, true] {
            let mut builder = loom::model::Builder::new();
            builder.preemption_bound = Some(2);
            builder.check(move || {
                let base_gpa = 0x5000_0000u64;
                let scratch = LoomRingScratch::new(base_gpa);
                let io = LoomMemIo::new(&[]);
                let net = Arc::new(Net::new(NetworkPolicy::AllowAll, None));
                net.set_user_scratch(Some(scratch.clone()));
                let fd = net.socket(AF_INET, SOCK_STREAM, 0).unwrap();
                net.stream_ring_bind_inner(
                    fd,
                    base_gpa,
                    HOSTSOCK_RING_BYTES as u32,
                    Some(io.clone()),
                )
                .unwrap();

                // Arm hot-poll retention (`OFF_HOST_TX_ACTIVE == 1` with `queued == 0`):
                net.set_reactor_step_active(true);
                scratch.payload[OFF_TX_BUF].store(b'1', std::sync::atomic::Ordering::Release);
                scratch.hdr_store(OFF_TX_TAIL, 1, Ordering::SeqCst);
                net.stream_kick(fd).unwrap();
                assert_eq!(scratch.hdr_load(OFF_TX_HEAD, Ordering::Acquire), 1);
                assert_eq!(scratch.hdr_load(OFF_HOST_TX_ACTIVE, Ordering::Acquire), 1);

                // Trigger `1 -> 0` `SeqCst` cool-down while guest concurrently
                // publishes either `OFF_TX_TAIL` or `OFF_TX_SHUTDOWN`!
                net.set_reactor_step_active(false);

                let net_host = net.clone();
                let host = loom::thread::spawn(move || {
                    net_host.pump_rings_once().unwrap();
                });

                let net_guest = net.clone();
                let scratch_guest = scratch.clone();
                let guest = loom::thread::spawn(move || {
                    if test_shutdown {
                        scratch_guest.hdr_store(OFF_TX_SHUTDOWN, 1, Ordering::SeqCst);
                    } else {
                        scratch_guest.payload[OFF_TX_BUF + 1]
                            .store(b'2', std::sync::atomic::Ordering::Release);
                        scratch_guest.hdr_store(OFF_TX_TAIL, 2, Ordering::SeqCst);
                    }
                    sync_prim::fence(Ordering::SeqCst);
                    if scratch_guest.hdr_load(OFF_HOST_TX_ACTIVE, Ordering::SeqCst) == 0 {
                        net_guest.stream_kick(fd).unwrap();
                    }
                });

                host.join().unwrap();
                guest.join().unwrap();

                assert_eq!(scratch.hdr_load(OFF_HOST_TX_ACTIVE, Ordering::Acquire), 0);
                if test_shutdown {
                    assert_eq!(
                        io.shut_wr_count.load(std::sync::atomic::Ordering::Acquire),
                        1,
                        "hot-poll cool-down must never drop a raced OFF_TX_SHUTDOWN"
                    );
                } else {
                    assert_eq!(scratch.hdr_load(OFF_TX_HEAD, Ordering::Acquire), 2);
                    assert_eq!(&*io.tx_out.lock().unwrap(), b"12");
                }
                net.stream_ring_unbind(fd).unwrap();
                assert!(
                    !lock(&net.table.get(fd).unwrap()).abandoned_ring_stream,
                    "drained ring after cool-down must never mark abandoned_ring_stream"
                );
                net.close(fd).unwrap();
                assert!(net.is_quiesced());
            });
        }
    }
}
