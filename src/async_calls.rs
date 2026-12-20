// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Instant;

use futures::future::{AbortHandle, Abortable, BoxFuture};
use futures::stream::{FuturesUnordered, Stream};

use crate::{CALL_PAYLOAD_MAX, H2G_BUFFER_SIZE, HOST_CALL_MAX, encode_host_reply};

#[cfg(not(loom))]
mod sync_prim {
    pub(super) use std::sync::Mutex;
}

#[cfg(loom)]
mod sync_prim {
    pub(super) use loom::sync::Mutex;
}

pub(crate) type InboxMutex = sync_prim::Mutex<Inbox>;

pub(crate) fn new_shared_inbox() -> Arc<InboxMutex> {
    Arc::new(InboxMutex::new(Inbox::default()))
}

pub(crate) const VERSION: u64 = 1;
pub(crate) const ASYNC_COMPLETE_VECTOR: u8 = 0xf4;

/// Cross-thread paravirtual completion interrupt sink (`SmpWakeHandle::signal_pv_irq`).
pub(crate) trait PvIrqWaker: Send + Sync + 'static {
    fn signal_pv_irq(&self, vcpu_id: usize, vector: u8) -> bool;
}

impl<F> PvIrqWaker for F
where
    F: Fn(usize, u8) -> bool + Send + Sync + 'static,
{
    fn signal_pv_irq(&self, vcpu_id: usize, vector: u8) -> bool {
        (self)(vcpu_id, vector)
    }
}

pub(crate) fn pending_reply(id: u64) -> Vec<u8> {
    let mut reply = vec![2];
    reply.extend_from_slice(&id.to_le_bytes());
    reply
}

const MAX_PENDING: usize = 1024;
const MAX_BATCH_COUNT: usize = 64;
// Leave a receive buffer for control traffic as well as the framing reserve.
const MAX_BATCH_BYTES: usize = CALL_PAYLOAD_MAX - H2G_BUFFER_SIZE;
const _: () = assert!(8 + 12 + HOST_CALL_MAX <= MAX_BATCH_BYTES);
enum CompletionEvent {
    Call(u64, Vec<u8>),
    Failed(std::io::Error),
}
type Operation = BoxFuture<'static, Result<CompletionEvent, futures::future::Aborted>>;
pub(crate) const GUEST_ID_BIT: u64 = 1 << 63;

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Wake {
    Calls,
    Timer,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ReactorStep {
    Pending,
    SignalNeeded(u64),
}

pub(crate) type Handler =
    Arc<dyn Fn(String) -> BoxFuture<'static, Result<String, String>> + Send + Sync>;

struct CancelCleanup(
    Option<Box<dyn FnOnce() + Send>>,
    Option<Box<dyn FnOnce() + Send>>,
);

impl Drop for CancelCleanup {
    fn drop(&mut self) {
        if let Some(cleanup) = self.0.take() {
            cleanup();
        }
    }
}

#[derive(Default)]
pub(crate) struct Inbox {
    pub negotiated: bool,
    next_id: u64,
    outstanding: HashMap<u64, AbortHandle>,
    queued: Vec<(u64, Operation)>,
    /// Completed `(id, reply)` pairs harvested by the concurrent reactor and
    /// awaiting consumption by `"AsyncHostCallPoll"` or the next `poll_batch`.
    /// Purged in place by [`Self::cancel`] so a cancelled ID is never delivered.
    ready_queue: VecDeque<(u64, Vec<u8>)>,
    /// Staged batch built by [`PendingCalls::poll_batch`] for `step_async`.
    staged_batch: Vec<u8>,
    staged_ids: Vec<u64>,
    /// IDs whose batch bytes were handed to `step_async` via `take_batch()`,
    /// kept isolated from concurrent `"AsyncHostCallPoll"` drains until `delivered()`.
    in_flight_step_ids: Vec<u64>,
    irq_signaled: bool,
    batch_epoch: u64,
    error: Option<std::io::Error>,
    cleanup: HashMap<u64, CancelCleanup>,
    poll_waker: Option<std::task::Waker>,
    active_waker: Option<Arc<dyn PvIrqWaker>>,
    #[cfg(not(loom))]
    reactor_runtime: Option<tokio::runtime::Handle>,
}

impl Inbox {
    #[cfg(not(loom))]
    pub(crate) fn set_reactor_runtime(&mut self, handle: tokio::runtime::Handle) {
        self.reactor_runtime = Some(handle);
    }

    #[cfg(not(loom))]
    pub(crate) fn reactor_runtime_handle(&self) -> Option<tokio::runtime::Handle> {
        self.reactor_runtime.clone()
    }

    #[cfg(loom)]
    pub(crate) fn reactor_runtime_handle(&self) -> Option<tokio::runtime::Handle> {
        None
    }

    pub(crate) fn check_capacity(&self, count: usize) -> Result<(), String> {
        self.check_capacity_after_cancel(count, &[])
    }

    pub(crate) fn check_capacity_after_cancel(
        &self,
        count: usize,
        cancelled: &[u64],
    ) -> Result<(), String> {
        if !self.negotiated {
            return Err("the kernel does not support async host calls version 1".into());
        }
        let released = cancelled
            .iter()
            .enumerate()
            .filter(|(i, id)| {
                !cancelled[..*i].contains(id)
                    && self.outstanding.contains_key(id)
                    && !self.in_flight_step_ids.contains(id)
            })
            .count();
        if count > MAX_PENDING - self.outstanding.len() + released {
            return Err("too many outstanding async host calls".into());
        }
        self.next_id
            .checked_add(count as u64)
            .filter(|id| *id < GUEST_ID_BIT)
            .ok_or("async request IDs exhausted")?;
        Ok(())
    }

    pub(crate) fn check_guest_ids(&self, ids: &[u64]) -> Result<(), String> {
        for (index, id) in ids.iter().enumerate() {
            if id & GUEST_ID_BIT == 0
                || ids[..index].contains(id)
                || self.outstanding.contains_key(id)
            {
                return Err("invalid or duplicate guest request ID".into());
            }
        }
        Ok(())
    }

    /// Halt-return submissions already have IDs in the guest. Keep the same
    /// abort/cleanup ownership while translating the newly queued completion.
    pub(crate) fn bind_guest_id(&mut self, id: u64, guest_id: u64) {
        let index = self
            .queued
            .iter()
            .position(|(queued, _)| *queued == id)
            .expect("new submission must be queued");
        let (_, operation) = self.queued.swap_remove(index);
        self.queued.push((
            guest_id,
            Box::pin(async move {
                Ok(match operation.await? {
                    CompletionEvent::Call(_, reply) => CompletionEvent::Call(guest_id, reply),
                    event => event,
                })
            }),
        ));
        let abort = self
            .outstanding
            .remove(&id)
            .expect("new submission must be outstanding");
        self.outstanding.insert(guest_id, abort);
        if let Some(cleanup) = self.cleanup.remove(&id) {
            self.cleanup.insert(guest_id, cleanup);
        }
    }

    pub fn submit(&mut self, name: String, args: String, handler: Handler) -> Result<u64, String> {
        self.submit_reply(async move { encode_host_reply(&name, handler(args).await) })
    }

    pub fn submit_reply(
        &mut self,
        reply: impl std::future::Future<Output = Vec<u8>> + Send + 'static,
    ) -> Result<u64, String> {
        self.submit_fallible_reply(async move { Ok(reply.await) })
    }

    pub fn submit_fallible_reply(
        &mut self,
        reply: impl std::future::Future<Output = std::io::Result<Vec<u8>>> + Send + 'static,
    ) -> Result<u64, String> {
        self.check_capacity(1)?;
        let id = self
            .next_id
            .checked_add(1)
            .ok_or("async request IDs exhausted")?;
        self.next_id = id;
        let (abort, registration) = AbortHandle::new_pair();
        self.outstanding.insert(id, abort);
        let operation: Operation = Box::pin(Abortable::new(
            async move {
                match reply.await {
                    Ok(reply) if reply.len() <= HOST_CALL_MAX => CompletionEvent::Call(id, reply),
                    Ok(reply) => CompletionEvent::Failed(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!(
                            "async reply exceeds the {HOST_CALL_MAX}-byte limit: {} bytes",
                            reply.len()
                        ),
                    )),
                    Err(error) => CompletionEvent::Failed(error),
                }
            },
            registration,
        ));
        self.queued.push((id, operation));
        if let Some(waker) = self.poll_waker.take() {
            waker.wake();
        }
        Ok(id)
    }

    pub fn is_pending(&self) -> bool {
        !self.outstanding.is_empty()
    }

    /// Keep newly created resources owned until the guest consumes the reply.
    pub fn submit_owned_reply(
        &mut self,
        reply: impl std::future::Future<Output = Vec<u8>> + Send + 'static,
        cleanup: impl FnOnce() + Send + 'static,
    ) -> Result<u64, String> {
        let cleanup = CancelCleanup(Some(Box::new(cleanup)), None);
        let id = self.submit_reply(reply)?;
        self.cleanup.insert(id, cleanup);
        Ok(id)
    }

    pub fn submit_tracked_reply(
        &mut self,
        reply: impl std::future::Future<Output = std::io::Result<Vec<u8>>> + Send + 'static,
        cancelled: impl FnOnce() + Send + 'static,
        delivered: impl FnOnce() + Send + 'static,
    ) -> Result<u64, String> {
        let cleanup = CancelCleanup(Some(Box::new(cancelled)), Some(Box::new(delivered)));
        let id = self.submit_fallible_reply(reply)?;
        self.cleanup.insert(id, cleanup);
        Ok(id)
    }

    fn take_cancel(&mut self, id: u64) -> (Vec<(u64, Operation)>, Option<CancelCleanup>) {
        if self.in_flight_step_ids.contains(&id) {
            return (Vec::new(), None);
        }
        let Some(abort) = self.outstanding.remove(&id) else {
            return (Vec::new(), None);
        };
        abort.abort();
        let mut removed_queued = Vec::new();
        for entry in std::mem::take(&mut self.queued) {
            if entry.0 == id {
                removed_queued.push(entry);
            } else {
                self.queued.push(entry);
            }
        }
        self.ready_queue.retain(|(ready_id, _)| *ready_id != id);
        if self.staged_ids.contains(&id) {
            self.prune_cancelled_staged();
        }
        let cleanup = self.cleanup.remove(&id);
        (removed_queued, cleanup)
    }

    fn collect_in_flight_step_delivered(&mut self, callbacks: &mut Vec<Box<dyn FnOnce() + Send>>) {
        for id in std::mem::take(&mut self.in_flight_step_ids) {
            if self.outstanding.remove(&id).is_some()
                && let Some(mut cleanup) = self.cleanup.remove(&id)
            {
                cleanup.0.take();
                if let Some(delivered) = cleanup.1.take() {
                    callbacks.push(delivered);
                }
            }
        }
    }

    fn prune_cancelled_staged(&mut self) {
        if self
            .staged_ids
            .iter()
            .all(|id| self.outstanding.contains_key(id))
        {
            return;
        }
        let mut rebuilt = Vec::with_capacity(self.staged_batch.len());
        rebuilt.extend_from_slice(&(VERSION as u32).to_le_bytes());
        rebuilt.extend_from_slice(&0u32.to_le_bytes());
        let mut kept_ids = Vec::with_capacity(self.staged_ids.len());
        let mut cursor = self.staged_batch.get(8..).unwrap_or(&[]);
        while cursor.len() >= 12 {
            let id = u64::from_le_bytes(cursor[..8].try_into().unwrap());
            let len = u32::from_le_bytes(cursor[8..12].try_into().unwrap()) as usize;
            let Some(rest) = cursor.get(12 + len..) else {
                break;
            };
            let payload = &cursor[12..12 + len];
            cursor = rest;
            if self.outstanding.contains_key(&id) {
                rebuilt.extend_from_slice(&id.to_le_bytes());
                rebuilt.extend_from_slice(&(len as u32).to_le_bytes());
                rebuilt.extend_from_slice(payload);
                kept_ids.push(id);
            }
        }
        if kept_ids.is_empty() {
            self.staged_batch.clear();
            self.staged_ids.clear();
        } else {
            rebuilt[4..8].copy_from_slice(&(kept_ids.len() as u32).to_le_bytes());
            self.staged_batch = rebuilt;
            self.staged_ids = kept_ids;
        }
    }

    fn take_clear(&mut self) -> (Vec<(u64, Operation)>, HashMap<u64, CancelCleanup>) {
        for (_, abort) in self.outstanding.drain() {
            abort.abort();
        }
        let queued = std::mem::take(&mut self.queued);
        self.ready_queue.clear();
        self.staged_batch.clear();
        self.staged_ids.clear();
        self.in_flight_step_ids.clear();
        self.irq_signaled = false;
        self.batch_epoch = self.batch_epoch.wrapping_add(1);
        self.error = None;
        self.poll_waker = None;
        self.active_waker = None;
        let cleanup = std::mem::take(&mut self.cleanup);
        (queued, cleanup)
    }
}

/// Lock-safe operations on [`InboxMutex`] that always drop removed futures and
/// [`CancelCleanup`] guards **after** releasing the inbox mutex.
pub(crate) trait SharedInboxExt {
    #[cfg(test)]
    fn cancel_id(&self, id: u64);
    fn cancel_batch(&self, count: usize, cancelled: &[u64]) -> Result<(), String>;
    fn clear_inbox(&self);
    fn retire_in_flight_step(&self);
}

impl SharedInboxExt for InboxMutex {
    #[cfg(test)]
    fn cancel_id(&self, id: u64) {
        let removed = self.lock().unwrap().take_cancel(id);
        drop(removed);
    }

    fn cancel_batch(&self, count: usize, cancelled: &[u64]) -> Result<(), String> {
        let removed = {
            let mut inbox = self.lock().unwrap();
            inbox.check_capacity_after_cancel(count, cancelled)?;
            let mut removed = Vec::with_capacity(cancelled.len());
            for &id in cancelled {
                let item = inbox.take_cancel(id);
                if !item.0.is_empty() || item.1.is_some() {
                    removed.push(item);
                }
            }
            removed
        };
        drop(removed);
        Ok(())
    }

    fn clear_inbox(&self) {
        let removed = self.lock().unwrap().take_clear();
        drop(removed);
    }

    fn retire_in_flight_step(&self) {
        let mut callbacks = Vec::new();
        self.lock()
            .unwrap()
            .collect_in_flight_step_delivered(&mut callbacks);
        for cb in callbacks {
            cb();
        }
    }
}

#[derive(Default)]
struct DriverState {
    running: FuturesUnordered<Operation>,
    /// The scheduler deadline to wake for, and the timer that waits for it.
    deadline: Option<Instant>,
    timer: crate::timer::DeadlineTimer,
}

/// Lock order: `driver` -> `inbox` (never `inbox` -> `driver`).
pub(crate) struct PendingCalls {
    pub inbox: Arc<InboxMutex>,
    driver: sync_prim::Mutex<DriverState>,
}

impl Default for PendingCalls {
    fn default() -> Self {
        Self::new(new_shared_inbox())
    }
}

impl PendingCalls {
    pub fn new(inbox: Arc<InboxMutex>) -> Self {
        Self {
            inbox,
            driver: sync_prim::Mutex::new(DriverState::default()),
        }
    }

    pub fn is_pending(&self) -> bool {
        self.inbox.lock().unwrap().is_pending()
    }

    /// Only the earliest scheduler deadline matters. Recording it costs
    /// nothing: the timer is armed only when a wait finds no completed call,
    /// so an entry whose replies are already there never touches it.
    pub fn set_timer(&self, deadline: Option<Instant>) {
        self.driver.lock().unwrap().deadline = deadline;
    }

    pub fn set_active_waker(&self, waker: Option<Arc<dyn PvIrqWaker>>) {
        self.inbox.lock().unwrap().active_waker = waker;
    }

    pub fn take_error(&self) -> Option<std::io::Error> {
        let mut inbox = self.inbox.lock().unwrap();
        if !inbox.ready_queue.is_empty() || !inbox.staged_ids.is_empty() {
            return None;
        }
        inbox.error.take()
    }

    pub fn mark_irq_signaled(&self, epoch: u64) {
        let mut inbox = self.inbox.lock().unwrap();
        if inbox.batch_epoch == epoch
            && (!inbox.ready_queue.is_empty()
                || !inbox.staged_ids.is_empty()
                || inbox.error.is_some())
        {
            inbox.irq_signaled = true;
        }
    }

    pub fn poll_batch(&self, cx: &mut Context<'_>) -> Poll<std::io::Result<Wake>> {
        let mut driver = self.driver.lock().unwrap();
        let (mut batch, mut batch_ids) = {
            let mut inbox = self.inbox.lock().unwrap();
            inbox.prune_cancelled_staged();
            if !inbox.staged_ids.is_empty() {
                return Poll::Ready(Ok(Wake::Calls));
            }
            if inbox.ready_queue.is_empty()
                && let Some(err) = inbox.error.take()
            {
                return Poll::Ready(Err(err));
            }
            inbox.poll_waker = Some(cx.waker().clone());
            for (_, operation) in inbox.queued.drain(..) {
                driver.running.push(operation);
            }
            let mut batch = Vec::new();
            batch.extend_from_slice(&(VERSION as u32).to_le_bytes());
            batch.extend_from_slice(&0u32.to_le_bytes());
            let mut batch_ids = Vec::new();
            while batch_ids.len() < MAX_BATCH_COUNT
                && let Some((_, reply)) = inbox.ready_queue.front()
                && batch.len() + 12 + reply.len() <= MAX_BATCH_BYTES
            {
                let (id, reply) = inbox.ready_queue.pop_front().unwrap();
                if !inbox.outstanding.contains_key(&id) {
                    continue;
                }
                batch.extend_from_slice(&id.to_le_bytes());
                batch.extend_from_slice(&(reply.len() as u32).to_le_bytes());
                batch.extend_from_slice(&reply);
                batch_ids.push(id);
            }
            (batch, batch_ids)
        };

        // Only consume another completion when even a maximum-size reply fits.
        while batch_ids.len() < MAX_BATCH_COUNT
            && batch.len() + 12 + HOST_CALL_MAX <= MAX_BATCH_BYTES
        {
            let (id, reply) = match std::pin::Pin::new(&mut driver.running).poll_next(cx) {
                Poll::Ready(Some(Err(_))) => continue,
                Poll::Ready(Some(Ok(CompletionEvent::Failed(error)))) => {
                    if batch_ids.is_empty() {
                        return Poll::Ready(Err(error));
                    }
                    self.inbox.lock().unwrap().error = Some(error);
                    break;
                }
                Poll::Ready(Some(Ok(CompletionEvent::Call(id, reply)))) => (id, reply),
                Poll::Ready(None) | Poll::Pending => break,
            };
            if !self.inbox.lock().unwrap().outstanding.contains_key(&id) {
                continue;
            }
            batch.extend_from_slice(&id.to_le_bytes());
            batch.extend_from_slice(&(reply.len() as u32).to_le_bytes());
            batch.extend_from_slice(&reply);
            batch_ids.push(id);
        }

        if batch_ids.is_empty() {
            let Some(deadline) = driver.deadline else {
                return Poll::Pending;
            };
            std::task::ready!(driver.timer.poll_until(deadline, cx));
            driver.deadline = None;
            Poll::Ready(Ok(Wake::Timer))
        } else {
            batch[4..8].copy_from_slice(&(batch_ids.len() as u32).to_le_bytes());
            // A completion entry runs the scheduler too, servicing an expired
            // timer or ready sockets without a second entry or wire record.
            if driver
                .deadline
                .is_some_and(|deadline| deadline <= Instant::now())
            {
                driver.deadline = None;
            }
            let mut inbox = self.inbox.lock().unwrap();
            inbox.staged_batch = batch;
            inbox.staged_ids = batch_ids;
            inbox.irq_signaled = false;
            inbox.batch_epoch = inbox.batch_epoch.wrapping_add(1);
            Poll::Ready(Ok(Wake::Calls))
        }
    }

    /// Poll `FuturesUnordered` from the concurrent SMP reactor while the guest
    /// is inside `step` / `step_async`. Ready completions are buffered in
    /// `Inbox::ready_queue` (purged automatically if cancelled before drain).
    pub fn poll_reactor_step(&self, cx: &mut Context<'_>) -> ReactorStep {
        let mut driver = self.driver.lock().unwrap();
        {
            let mut inbox = self.inbox.lock().unwrap();
            inbox.poll_waker = Some(cx.waker().clone());
            if inbox.error.is_some() {
                return if !inbox.irq_signaled {
                    ReactorStep::SignalNeeded(inbox.batch_epoch)
                } else {
                    ReactorStep::Pending
                };
            }
            for (_, operation) in inbox.queued.drain(..) {
                driver.running.push(operation);
            }
        }

        let mut harvested = Vec::new();
        let mut fatal_err = None;
        while harvested.len() < MAX_PENDING {
            match std::pin::Pin::new(&mut driver.running).poll_next(cx) {
                Poll::Ready(Some(Err(_))) => continue,
                Poll::Ready(Some(Ok(CompletionEvent::Failed(error)))) => {
                    fatal_err = Some(error);
                    break;
                }
                Poll::Ready(Some(Ok(CompletionEvent::Call(id, reply)))) => {
                    harvested.push((id, reply));
                }
                Poll::Ready(None) | Poll::Pending => break,
            }
        }

        let mut inbox = self.inbox.lock().unwrap();
        for (id, reply) in harvested {
            if inbox.outstanding.contains_key(&id) {
                if inbox.ready_queue.is_empty() && inbox.staged_ids.is_empty() {
                    inbox.batch_epoch = inbox.batch_epoch.wrapping_add(1);
                }
                inbox.ready_queue.push_back((id, reply));
            }
        }
        if let Some(err) = fatal_err {
            if inbox.ready_queue.is_empty() && inbox.staged_ids.is_empty() && inbox.error.is_none()
            {
                inbox.batch_epoch = inbox.batch_epoch.wrapping_add(1);
            }
            inbox.error = Some(err);
        }
        inbox.prune_cancelled_staged();
        if (!inbox.ready_queue.is_empty() || !inbox.staged_ids.is_empty() || inbox.error.is_some())
            && !inbox.irq_signaled
        {
            ReactorStep::SignalNeeded(inbox.batch_epoch)
        } else {
            ReactorStep::Pending
        }
    }

    #[cfg(not(loom))]
    pub(crate) fn record_reactor_error(&self, err: std::io::Error) {
        let mut inbox = self.inbox.lock().unwrap();
        if inbox.error.is_none() {
            if inbox.ready_queue.is_empty() && inbox.staged_ids.is_empty() {
                inbox.batch_epoch = inbox.batch_epoch.wrapping_add(1);
            }
            inbox.error = Some(err);
        }
    }

    /// Synchronous G2H `"AsyncHostCallPoll"` implementation: retires any
    /// `in_flight_step_ids` from the entering `step_async`, pops up to `64`
    /// non-cancelled completions (`<= MAX_BATCH_BYTES`) in `step_async` wire
    /// format, marks them delivered, re-arms `0xf4` coalescing, immediately
    /// re-signals `0xf4` when more ready entries or a sticky error remain, and
    /// surfaces any `CompletionEvent::Failed` once ready completions drain.
    pub fn poll_host_call(&self) -> Result<Vec<u8>, String> {
        let mut callbacks: Vec<Box<dyn FnOnce() + Send>> = Vec::new();
        let (result, resignal, poll_waker) = {
            let mut inbox = self.inbox.lock().unwrap();
            inbox.collect_in_flight_step_delivered(&mut callbacks);
            inbox.prune_cancelled_staged();
            let popped = if !inbox.staged_ids.is_empty() {
                for id in std::mem::take(&mut inbox.staged_ids) {
                    if inbox.outstanding.remove(&id).is_some()
                        && let Some(mut cleanup) = inbox.cleanup.remove(&id)
                    {
                        cleanup.0.take();
                        if let Some(delivered) = cleanup.1.take() {
                            callbacks.push(delivered);
                        }
                    }
                }
                Some(std::mem::take(&mut inbox.staged_batch))
            } else if inbox.ready_queue.is_empty() {
                None
            } else {
                let mut batch = Vec::new();
                batch.extend_from_slice(&(VERSION as u32).to_le_bytes());
                batch.extend_from_slice(&0u32.to_le_bytes());
                let mut count = 0u32;
                while (count as usize) < MAX_BATCH_COUNT
                    && let Some((_, reply)) = inbox.ready_queue.front()
                    && batch.len() + 12 + reply.len() <= MAX_BATCH_BYTES
                {
                    let (id, reply) = inbox.ready_queue.pop_front().unwrap();
                    if inbox.outstanding.remove(&id).is_none() {
                        continue;
                    }
                    if let Some(mut cleanup) = inbox.cleanup.remove(&id) {
                        cleanup.0.take();
                        if let Some(delivered) = cleanup.1.take() {
                            callbacks.push(delivered);
                        }
                    }
                    batch.extend_from_slice(&id.to_le_bytes());
                    batch.extend_from_slice(&(reply.len() as u32).to_le_bytes());
                    batch.extend_from_slice(&reply);
                    count += 1;
                }
                if count == 0 {
                    None
                } else {
                    batch[4..8].copy_from_slice(&count.to_le_bytes());
                    Some(batch)
                }
            };

            match popped {
                Some(batch) => {
                    inbox.irq_signaled = false;
                    inbox.batch_epoch = inbox.batch_epoch.wrapping_add(1);
                    let epoch = inbox.batch_epoch;
                    let more_ready = !inbox.ready_queue.is_empty()
                        || !inbox.staged_ids.is_empty()
                        || inbox.error.is_some();
                    let resignal = if more_ready {
                        inbox.active_waker.clone().map(|w| (w, epoch))
                    } else {
                        None
                    };
                    let poll_waker = inbox.poll_waker.take();
                    (Ok(batch), resignal, poll_waker)
                }
                None => {
                    if let Some(msg) = inbox.error.as_ref().map(ToString::to_string) {
                        inbox.irq_signaled = true;
                        (Err(msg), None, None)
                    } else {
                        inbox.irq_signaled = false;
                        inbox.batch_epoch = inbox.batch_epoch.wrapping_add(1);
                        let poll_waker = inbox.poll_waker.take();
                        (Ok(Vec::new()), None, poll_waker)
                    }
                }
            }
        };

        for cb in callbacks {
            cb();
        }
        if let Some((waker, epoch)) = resignal
            && waker.signal_pv_irq(0, ASYNC_COMPLETE_VECTOR)
        {
            self.mark_irq_signaled(epoch);
        }
        if let Some(waker) = poll_waker {
            waker.wake();
        }
        result
    }

    pub fn take_batch(&self) -> Vec<u8> {
        let mut inbox = self.inbox.lock().unwrap();
        inbox.irq_signaled = false;
        inbox.batch_epoch = inbox.batch_epoch.wrapping_add(1);
        let ids = std::mem::take(&mut inbox.staged_ids);
        inbox.in_flight_step_ids.extend(ids);
        std::mem::take(&mut inbox.staged_batch)
    }

    #[cfg(all(test, not(loom)))]
    pub(crate) fn batch(&self) -> Vec<u8> {
        self.inbox.lock().unwrap().staged_batch.clone()
    }

    #[cfg(all(test, not(loom)))]
    fn batch_ids(&self) -> Vec<u64> {
        self.inbox.lock().unwrap().staged_ids.clone()
    }

    #[cfg(all(test, not(loom)))]
    fn deadline(&self) -> Option<Instant> {
        self.driver.lock().unwrap().deadline
    }

    #[cfg(all(test, not(loom)))]
    fn running_len(&self) -> usize {
        self.driver.lock().unwrap().running.len()
    }

    pub fn delivered(&self) {
        let mut callbacks: Vec<Box<dyn FnOnce() + Send>> = Vec::new();
        {
            let mut inbox = self.inbox.lock().unwrap();
            if !inbox.in_flight_step_ids.is_empty() {
                inbox.collect_in_flight_step_delivered(&mut callbacks);
            } else if !inbox.staged_ids.is_empty() {
                inbox.irq_signaled = false;
                inbox.batch_epoch = inbox.batch_epoch.wrapping_add(1);
                inbox.staged_batch.clear();
                for id in std::mem::take(&mut inbox.staged_ids) {
                    if inbox.outstanding.remove(&id).is_some()
                        && let Some(mut cleanup) = inbox.cleanup.remove(&id)
                    {
                        cleanup.0.take();
                        if let Some(delivered) = cleanup.1.take() {
                            callbacks.push(delivered);
                        }
                    }
                }
            }
        }
        for cb in callbacks {
            cb();
        }
    }

    pub fn clear(&self) {
        let removed = {
            let mut driver = self.driver.lock().unwrap();
            driver.deadline = None;
            driver.timer.clear();
            let running = std::mem::take(&mut driver.running);
            let (queued, cleanup) = self.inbox.lock().unwrap().take_clear();
            (running, queued, cleanup)
        };
        drop(removed);
    }
}

#[cfg(not(loom))]
enum ReactorJob {
    Parked,
    WaitBatch {
        seq: u64,
        deadline: Option<Instant>,
        tx: futures::channel::oneshot::Sender<std::io::Result<Option<Wake>>>,
    },
    ActiveStep {
        seq: u64,
        waker: Arc<dyn PvIrqWaker>,
    },
    Shutdown,
}

#[cfg(not(loom))]
struct ReactorCtrl {
    job: ReactorJob,
    running_seq: u64,
    next_seq: u64,
    #[cfg(test)]
    pause_pickup: bool,
}

#[cfg(not(loom))]
struct ReactorShared {
    ctrl: std::sync::Mutex<ReactorCtrl>,
    work_cv: std::sync::Condvar,
    ack_cv: std::sync::Condvar,
    active_seq: std::sync::atomic::AtomicU64,
    stop_waker: futures::task::AtomicWaker,
}

/// Persistent single-threaded Tokio reactor owned by a multi-vCPU `AppSandbox`.
///
/// Runs on its own OS thread so synchronous `sandbox.call("step")` entries on
/// caller `current_thread` Tokio runtimes never starve background polling, and
/// keeps one stable `tokio::runtime::Id` across inter-step and intra-step waits.
#[cfg(not(loom))]
pub(crate) struct SmpReactor {
    shared: Arc<ReactorShared>,
    net: Arc<crate::hostnet::Net>,
    #[cfg(test)]
    runtime_handle: tokio::runtime::Handle,
    thread: Option<std::thread::JoinHandle<()>>,
}

#[cfg(not(loom))]
pub(crate) struct SmpReactorGuard<'a> {
    reactor: &'a SmpReactor,
    seq: u64,
    is_active_step: bool,
}

#[cfg(not(loom))]
impl Drop for SmpReactorGuard<'_> {
    fn drop(&mut self) {
        self.reactor
            .disarm_and_quiesce(self.seq, self.is_active_step);
    }
}

#[cfg(not(loom))]
impl SmpReactor {
    #[allow(dead_code)]
    pub fn new(calls: Arc<PendingCalls>) -> std::io::Result<Self> {
        Self::with_net(calls, Arc::new(crate::hostnet::Net::disabled()))
    }

    pub fn with_net(
        calls: Arc<PendingCalls>,
        net: Arc<crate::hostnet::Net>,
    ) -> std::io::Result<Self> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .event_interval(1)
            .enable_all()
            .build()?;
        let runtime_handle = runtime.handle().clone();
        calls
            .inbox
            .lock()
            .unwrap()
            .set_reactor_runtime(runtime_handle.clone());
        net.set_reactor_runtime(runtime_handle.clone());
        let shared = Arc::new(ReactorShared {
            ctrl: std::sync::Mutex::new(ReactorCtrl {
                job: ReactorJob::Parked,
                running_seq: 0,
                next_seq: 0,
                #[cfg(test)]
                pause_pickup: false,
            }),
            work_cv: std::sync::Condvar::new(),
            ack_cv: std::sync::Condvar::new(),
            active_seq: std::sync::atomic::AtomicU64::new(0),
            stop_waker: futures::task::AtomicWaker::new(),
        });
        let shared_thread = Arc::clone(&shared);
        let net_thread = Arc::clone(&net);
        let thread = std::thread::Builder::new()
            .name("hl-smp-reactor".into())
            .spawn(move || reactor_thread_main(runtime, calls, net_thread, shared_thread))?;
        Ok(Self {
            shared,
            net,
            #[cfg(test)]
            runtime_handle,
            thread: Some(thread),
        })
    }

    #[cfg(test)]
    pub fn runtime_handle(&self) -> &tokio::runtime::Handle {
        &self.runtime_handle
    }

    #[cfg(test)]
    pub(crate) fn set_pause_pickup_for_test(&self, pause: bool) {
        let mut ctrl = self.shared.ctrl.lock().unwrap_or_else(|e| e.into_inner());
        ctrl.pause_pickup = pause;
        if !pause {
            self.shared.work_cv.notify_all();
        }
    }

    /// Drive `PendingCalls::poll_batch` between VM entries on the reactor's
    /// runtime, optionally bounded by `deadline` (`Ok(None)` when `deadline`
    /// elapses with no wake); dropping the returned future cancels and
    /// quiesces the wait.
    pub async fn wait_batch(&self, deadline: Option<Instant>) -> std::io::Result<Option<Wake>> {
        let (tx, rx) = futures::channel::oneshot::channel();
        let seq = {
            let mut ctrl = self.shared.ctrl.lock().unwrap_or_else(|e| e.into_inner());
            debug_assert!(matches!(ctrl.job, ReactorJob::Parked) && ctrl.running_seq == 0);
            ctrl.next_seq = ctrl.next_seq.wrapping_add(1).max(1);
            let seq = ctrl.next_seq;
            self.shared
                .active_seq
                .store(seq, std::sync::atomic::Ordering::Release);
            ctrl.job = ReactorJob::WaitBatch { seq, deadline, tx };
            self.shared.work_cv.notify_one();
            seq
        };
        let _guard = SmpReactorGuard {
            reactor: self,
            seq,
            is_active_step: false,
        };
        rx.await
            .map_err(|_| std::io::Error::other("SMP reactor shut down during wait"))?
    }

    /// Arm concurrent background polling across `enter("step")` / `enter("step_async")`.
    /// Dropping the returned [`SmpReactorGuard`] stops and joins the active
    /// polling pass before returning.
    pub fn arm_step(&self, waker: Arc<dyn PvIrqWaker>) -> SmpReactorGuard<'_> {
        let seq = {
            let mut ctrl = self.shared.ctrl.lock().unwrap_or_else(|e| e.into_inner());
            debug_assert!(matches!(ctrl.job, ReactorJob::Parked) && ctrl.running_seq == 0);
            ctrl.next_seq = ctrl.next_seq.wrapping_add(1).max(1);
            let seq = ctrl.next_seq;
            self.shared
                .active_seq
                .store(seq, std::sync::atomic::Ordering::Release);
            self.net.set_reactor_step_active(true);
            ctrl.job = ReactorJob::ActiveStep { seq, waker };
            self.shared.work_cv.notify_one();
            seq
        };
        SmpReactorGuard {
            reactor: self,
            seq,
            is_active_step: true,
        }
    }

    fn disarm_and_quiesce(&self, seq: u64, is_active_step: bool) {
        let cancelled_unstarted_active = {
            let mut ctrl = self.shared.ctrl.lock().unwrap_or_else(|e| e.into_inner());
            let mut unstarted_active = false;
            if matches!(
                &ctrl.job,
                ReactorJob::WaitBatch { seq: g, .. } | ReactorJob::ActiveStep { seq: g, .. }
                    if *g == seq
            ) {
                unstarted_active = matches!(&ctrl.job, ReactorJob::ActiveStep { .. });
                ctrl.job = ReactorJob::Parked;
            }
            let _ = self.shared.active_seq.compare_exchange(
                seq,
                0,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Relaxed,
            );
            self.shared.stop_waker.wake();
            while ctrl.running_seq == seq {
                ctrl = self
                    .shared
                    .ack_cv
                    .wait(ctrl)
                    .unwrap_or_else(|e| e.into_inner());
            }
            if is_active_step {
                self.net.set_reactor_step_active(false);
            }
            unstarted_active
        };
        if cancelled_unstarted_active {
            self.net.flush_active_step_rings();
        }
    }
}

#[cfg(not(loom))]
impl Drop for SmpReactor {
    fn drop(&mut self) {
        {
            let mut ctrl = self.shared.ctrl.lock().unwrap_or_else(|e| e.into_inner());
            ctrl.job = ReactorJob::Shutdown;
            self.shared
                .active_seq
                .store(0, std::sync::atomic::Ordering::Release);
            self.shared.stop_waker.wake();
            self.shared.work_cv.notify_all();
        }
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
        self.net.set_reactor_step_active(false);
    }
}

#[cfg(not(loom))]
fn reactor_thread_main(
    runtime: tokio::runtime::Runtime,
    calls: Arc<PendingCalls>,
    net: Arc<crate::hostnet::Net>,
    shared: Arc<ReactorShared>,
) {
    loop {
        let job = {
            let mut ctrl = shared.ctrl.lock().unwrap_or_else(|e| e.into_inner());
            while matches!(ctrl.job, ReactorJob::Parked)
                || ({
                    #[cfg(test)]
                    {
                        ctrl.pause_pickup && !matches!(ctrl.job, ReactorJob::Shutdown)
                    }
                    #[cfg(not(test))]
                    {
                        false
                    }
                })
            {
                ctrl = shared.work_cv.wait(ctrl).unwrap_or_else(|e| e.into_inner());
            }
            match std::mem::replace(&mut ctrl.job, ReactorJob::Parked) {
                ReactorJob::Parked => unreachable!(),
                ReactorJob::Shutdown => break,
                ReactorJob::WaitBatch { seq, deadline, tx } => {
                    ctrl.running_seq = seq;
                    Ok((seq, deadline, tx))
                }
                ReactorJob::ActiveStep { seq, waker } => {
                    ctrl.running_seq = seq;
                    Err((seq, waker))
                }
            }
        };

        match job {
            Ok((seq, deadline, tx)) => {
                let mut wait_timer = crate::timer::DeadlineTimer::default();
                let res = runtime.block_on(futures::future::poll_fn(|cx| {
                    shared.stop_waker.register(cx.waker());
                    if shared.active_seq.load(std::sync::atomic::Ordering::Acquire) != seq {
                        return Poll::Ready(None);
                    }
                    match calls.poll_batch(cx) {
                        Poll::Ready(res) => Poll::Ready(Some(res.map(Some))),
                        Poll::Pending => match net.poll_stream_rings(cx) {
                            Ok(Some(_ep)) => Poll::Ready(Some(Ok(Some(Wake::Timer)))),
                            Ok(None) => match deadline {
                                Some(dl) if wait_timer.poll_until(dl, cx).is_ready() => {
                                    Poll::Ready(Some(Ok(None)))
                                }
                                _ => Poll::Pending,
                            },
                            Err(err) => Poll::Ready(Some(Err(err))),
                        },
                    }
                }));
                if let Some(outcome) = res {
                    let _ = tx.send(outcome);
                }
            }
            Err((seq, waker)) => {
                struct ActiveStepNetGuard<'a>(&'a crate::hostnet::Net);
                impl Drop for ActiveStepNetGuard<'_> {
                    fn drop(&mut self) {
                        self.0.set_reactor_step_active(false);
                    }
                }
                calls.set_active_waker(Some(Arc::clone(&waker)));
                net.set_reactor_step_active(true);
                {
                    let _net_guard = ActiveStepNetGuard(&net);
                    let calls_step = Arc::clone(&calls);
                    let net_step = Arc::clone(&net);
                    let waker_step = Arc::clone(&waker);
                    let shared_step = Arc::clone(&shared);
                    let _ = runtime.block_on(runtime.spawn(async move {
                        run_active_step_loop(
                            &calls_step,
                            &net_step,
                            &*waker_step,
                            &shared_step,
                            seq,
                        )
                        .await;
                    }));
                }
                net.flush_active_step_rings();
                calls.set_active_waker(None);
            }
        }

        let mut ctrl = shared.ctrl.lock().unwrap_or_else(|e| e.into_inner());
        ctrl.running_seq = 0;
        shared.ack_cv.notify_all();
    }
}

#[cfg(not(loom))]
async fn run_active_step_loop(
    calls: &PendingCalls,
    net: &crate::hostnet::Net,
    waker: &dyn PvIrqWaker,
    shared: &ReactorShared,
    seq: u64,
) {
    let mut retry_sleep: Option<std::pin::Pin<Box<tokio::time::Sleep>>> = None;
    loop {
        let should_yield = futures::future::poll_fn(|cx| {
            shared.stop_waker.register(cx.waker());
            loop {
                if shared.active_seq.load(std::sync::atomic::Ordering::Acquire) != seq {
                    return Poll::Ready(false);
                }
                let (ring_irq_ep, hot_yield) = match net.poll_stream_rings_for_reactor(cx) {
                    Ok(pair) => pair,
                    Err(err) => {
                        calls.record_reactor_error(err);
                        (None, false)
                    }
                };
                let step = calls.poll_reactor_step(cx);
                let signaled = match (ring_irq_ep, step) {
                    (None, ReactorStep::Pending) => {
                        retry_sleep = None;
                        if hot_yield {
                            return Poll::Ready(true);
                        }
                        return Poll::Pending;
                    }
                    (Some(ring_ep), ReactorStep::SignalNeeded(epoch)) => {
                        if waker.signal_pv_irq(0, ASYNC_COMPLETE_VECTOR) {
                            net.ack_ring_irq(ring_ep);
                            calls.mark_irq_signaled(epoch);
                            true
                        } else {
                            false
                        }
                    }
                    (Some(ring_ep), ReactorStep::Pending) => {
                        if waker.signal_pv_irq(0, ASYNC_COMPLETE_VECTOR) {
                            net.ack_ring_irq(ring_ep);
                            true
                        } else {
                            false
                        }
                    }
                    (None, ReactorStep::SignalNeeded(epoch)) => {
                        if waker.signal_pv_irq(0, ASYNC_COMPLETE_VECTOR) {
                            calls.mark_irq_signaled(epoch);
                            true
                        } else {
                            false
                        }
                    }
                };
                if signaled {
                    retry_sleep = None;
                    continue;
                }
                let deadline = tokio::time::Instant::now() + std::time::Duration::from_micros(200);
                let sleep = match &mut retry_sleep {
                    Some(s) => {
                        s.as_mut().reset(deadline);
                        s
                    }
                    None => retry_sleep.insert(Box::pin(tokio::time::sleep_until(deadline))),
                };
                if std::future::Future::poll(sleep.as_mut(), cx).is_ready() {
                    continue;
                }
                return Poll::Pending;
            }
        })
        .await;
        if !should_yield {
            break;
        }
        tokio::task::yield_now().await;
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;
    use futures::{FutureExt, future::poll_fn};
    use std::sync::Mutex;
    use std::time::Duration;

    #[tokio::test]
    async fn guest_ids_preserve_cancellation_and_delivery_ownership() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let engine = engine();
        let cancelled = Arc::new(AtomicUsize::new(0));
        let delivered = Arc::new(AtomicUsize::new(0));
        for (index, cancel) in [true, false].into_iter().enumerate() {
            let c = cancelled.clone();
            let d = delivered.clone();
            let guest_id = GUEST_ID_BIT + index as u64 + 1;
            {
                let mut inbox = engine.inbox.lock().unwrap();
                let host_id = inbox
                    .submit_tracked_reply(
                        async { Ok(vec![0, b'x']) },
                        move || {
                            c.fetch_add(1, Ordering::Relaxed);
                        },
                        move || {
                            d.fetch_add(1, Ordering::Relaxed);
                        },
                    )
                    .unwrap();
                assert!(inbox.check_guest_ids(&[host_id]).is_err());
                assert!(inbox.check_guest_ids(&[guest_id, guest_id]).is_err());
                inbox.check_guest_ids(&[guest_id]).unwrap();
                inbox.bind_guest_id(host_id, guest_id);
                assert!(inbox.check_guest_ids(&[guest_id]).is_err());
            }
            if cancel {
                engine.inbox.cancel_id(guest_id);
            }
            if !cancel {
                assert_eq!(
                    poll_fn(|cx| engine.poll_batch(cx)).await.unwrap(),
                    Wake::Calls
                );
                assert_eq!(&engine.batch()[8..16], &guest_id.to_le_bytes());
                engine.delivered();
            }
            assert!(!engine.is_pending());
            engine
                .inbox
                .lock()
                .unwrap()
                .check_guest_ids(&[guest_id])
                .unwrap();
        }
        assert_eq!(cancelled.load(Ordering::Relaxed), 1);
        assert_eq!(delivered.load(Ordering::Relaxed), 1);
        engine.clear();
        engine
            .inbox
            .lock()
            .unwrap()
            .check_guest_ids(&[GUEST_ID_BIT + 1])
            .unwrap();
    }

    #[tokio::test]
    async fn timer_replaces_retains_and_cancels_deadlines() {
        let engine = engine();
        let later = Instant::now() + Duration::from_secs(60);
        engine.set_timer(Some(later));
        engine.set_timer(Some(later));
        assert_eq!(engine.deadline(), Some(later));
        assert!(poll_fn(|cx| engine.poll_batch(cx)).now_or_never().is_none());
        let sooner = Instant::now() + Duration::from_millis(10);
        engine.set_timer(Some(sooner));
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(1), poll_fn(|cx| engine.poll_batch(cx)))
                .await
                .unwrap()
                .unwrap(),
            Wake::Timer
        );
        assert!(engine.deadline().is_none());
        assert!(
            !engine.is_pending(),
            "timers are not outstanding host calls"
        );

        engine.set_timer(Some(Instant::now()));
        engine.set_timer(None);
        tokio::time::sleep(Duration::from_millis(10)).await;
        assert!(poll_fn(|cx| engine.poll_batch(cx)).now_or_never().is_none());
    }

    #[tokio::test]
    async fn later_deadline_suppresses_old_expiry_and_clear_drops_timer() {
        let engine = engine();
        engine.set_timer(Some(Instant::now()));
        engine.set_timer(Some(Instant::now() + Duration::from_secs(60)));
        tokio::time::sleep(Duration::from_millis(10)).await;
        assert!(poll_fn(|cx| engine.poll_batch(cx)).now_or_never().is_none());
        engine.clear();
        assert!(engine.deadline().is_none());
        assert_eq!(engine.running_len(), 0);
        assert!(poll_fn(|cx| engine.poll_batch(cx)).now_or_never().is_none());
    }

    #[tokio::test]
    async fn expired_timer_counts_time_spent_outside_driver() {
        let engine = engine();
        let deadline = Instant::now();
        // Register only after the deadline: the sleep must not start a new delay.
        tokio::time::sleep(Duration::from_millis(10)).await;
        engine.set_timer(Some(deadline));
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(1), poll_fn(|cx| engine.poll_batch(cx)))
                .await
                .unwrap()
                .unwrap(),
            Wake::Timer
        );
        assert!(engine.batch_ids().is_empty());
    }

    #[tokio::test]
    async fn timer_and_ready_calls_share_a_wake_without_starvation() {
        let engine = engine();
        engine.set_timer(Some(Instant::now() + Duration::from_secs(60)));
        assert!(poll_fn(|cx| engine.poll_batch(cx)).now_or_never().is_none());
        engine.set_timer(Some(Instant::now() - Duration::from_millis(10)));
        for _ in 0..130 {
            submit(&engine, "ready");
        }
        let mut count = 0;
        for _ in 0..3 {
            assert_eq!(
                poll_fn(|cx| engine.poll_batch(cx)).await.unwrap(),
                Wake::Calls
            );
            count += engine.batch_ids().len();
            engine.delivered();
        }
        assert_eq!(count, 130);
        assert!(engine.deadline().is_none());
        assert!(poll_fn(|cx| engine.poll_batch(cx)).now_or_never().is_none());
    }

    #[tokio::test]
    async fn host_call_completion_retains_unchanged_timer() {
        let engine = engine();
        let deadline = Instant::now() + Duration::from_secs(60);
        engine.set_timer(Some(deadline));
        submit(&engine, "ready");
        assert_eq!(
            poll_fn(|cx| engine.poll_batch(cx)).await.unwrap(),
            Wake::Calls
        );
        engine.delivered();
        engine.set_timer(Some(deadline));
        assert_eq!(engine.deadline(), Some(deadline));
        assert!(!engine.is_pending());
        assert!(poll_fn(|cx| engine.poll_batch(cx)).now_or_never().is_none());
    }

    #[tokio::test]
    async fn timer_wakes_while_host_call_remains_pending() {
        let engine = engine();
        engine
            .inbox
            .lock()
            .unwrap()
            .submit(
                "pending".into(),
                String::new(),
                crate::closure_handler(|_| futures::future::pending().boxed()),
            )
            .unwrap();
        engine.set_timer(Some(Instant::now() + Duration::from_millis(10)));
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(1), poll_fn(|cx| engine.poll_batch(cx)))
                .await
                .unwrap()
                .unwrap(),
            Wake::Timer
        );
        assert!(engine.is_pending());
        assert!(engine.batch_ids().is_empty());
    }

    fn engine() -> PendingCalls {
        let engine = PendingCalls::default();
        engine.inbox.lock().unwrap().negotiated = true;
        engine
    }

    #[test]
    fn retained_timer_moves_to_a_new_runtime() {
        let engine = engine();
        let deadline = Instant::now() + Duration::from_millis(50);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            engine.set_timer(Some(deadline));
            assert!(poll_fn(|cx| engine.poll_batch(cx)).now_or_never().is_none());
        });
        drop(runtime);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            engine.set_timer(Some(deadline));
            assert_eq!(
                tokio::time::timeout(Duration::from_secs(1), poll_fn(|cx| engine.poll_batch(cx)))
                    .await
                    .unwrap()
                    .unwrap(),
                Wake::Timer
            );
            assert_eq!(engine.running_len(), 0);
        });
    }

    #[tokio::test]
    async fn saturated_calls_cancel_refill_and_deliver_once() {
        use std::collections::HashSet;

        let engine = engine();
        let mut previous = 0;
        for _ in 0..8 {
            let mut pending = Vec::new();
            for _ in 0..MAX_PENDING {
                let (send, recv) = futures::channel::oneshot::channel();
                let id = engine
                    .inbox
                    .lock()
                    .unwrap()
                    .submit_reply(async move { recv.await.unwrap() })
                    .unwrap();
                assert!(id > previous);
                previous = id;
                pending.push((id, send));
            }
            assert!(
                engine
                    .inbox
                    .lock()
                    .unwrap()
                    .submit_reply(async { vec![0] })
                    .is_err()
            );
            assert!(poll_fn(|cx| engine.poll_batch(cx)).now_or_never().is_none());
            assert_eq!(engine.running_len(), MAX_PENDING);

            for (i, (id, _)) in pending.iter().enumerate() {
                if i % 4 == 0 {
                    engine.inbox.cancel_id(*id);
                }
            }
            assert!(poll_fn(|cx| engine.poll_batch(cx)).now_or_never().is_none());
            assert_eq!(engine.running_len(), MAX_PENDING * 3 / 4);
            let mut expected = HashSet::new();
            for (i, (id, send)) in pending.into_iter().enumerate() {
                if i % 4 == 0 {
                    assert!(send.is_canceled());
                    let replacement = submit(&engine, "replacement");
                    assert!(replacement > previous);
                    previous = replacement;
                    expected.insert(replacement);
                } else {
                    expected.insert(id);
                    send.send(vec![0, b'7']).unwrap();
                }
            }
            assert_eq!(expected.len(), MAX_PENDING);
            let mut batches = 0;
            while !expected.is_empty() {
                assert_eq!(
                    poll_fn(|cx| engine.poll_batch(cx)).await.unwrap(),
                    Wake::Calls
                );
                let ids = engine.batch_ids();
                let batch = engine.batch();
                assert_eq!(ids.len(), MAX_BATCH_COUNT);
                assert!(batch.len() <= MAX_BATCH_BYTES);
                assert_eq!(
                    u32::from_le_bytes(batch[4..8].try_into().unwrap()) as usize,
                    MAX_BATCH_COUNT
                );
                for id in &ids {
                    assert!(expected.remove(id), "duplicate or cancelled ID {id}");
                }
                engine.delivered();
                batches += 1;
            }
            assert_eq!(batches, MAX_PENDING / MAX_BATCH_COUNT);
            assert!(!engine.is_pending());
            assert_eq!(engine.running_len(), 0);
            assert!(engine.inbox.lock().unwrap().queued.is_empty());
            engine.clear();
        }
    }

    #[tokio::test]
    async fn repeated_clear_drops_saturated_work_in_every_phase() {
        let engine = engine();
        let mut previous = 0;
        for phase in [0, 1, 2].into_iter().cycle().take(12) {
            let mut senders = Vec::new();
            for _ in 0..MAX_PENDING {
                let (send, recv) = futures::channel::oneshot::channel();
                let id = engine
                    .inbox
                    .lock()
                    .unwrap()
                    .submit_reply(async move { recv.await.unwrap() })
                    .unwrap();
                assert!(id > previous);
                previous = id;
                senders.push(send);
            }
            if phase > 0 {
                assert!(poll_fn(|cx| engine.poll_batch(cx)).now_or_never().is_none());
            }
            if phase == 2 {
                for send in senders.drain(..MAX_BATCH_COUNT) {
                    send.send(vec![0, b'7']).unwrap();
                }
                assert_eq!(
                    poll_fn(|cx| engine.poll_batch(cx)).await.unwrap(),
                    Wake::Calls
                );
                assert_eq!(engine.batch_ids().len(), MAX_BATCH_COUNT);
            }
            engine.clear();
            assert!(senders.iter().all(|send| send.is_canceled()));
            assert!(!engine.is_pending());
            assert_eq!(engine.running_len(), 0);
            assert!(engine.batch().is_empty());
            assert!(engine.batch_ids().is_empty());
            assert!(engine.inbox.lock().unwrap().queued.is_empty());
            assert!(poll_fn(|cx| engine.poll_batch(cx)).now_or_never().is_none());
        }
    }

    fn submit(engine: &PendingCalls, reply: &str) -> u64 {
        let reply = reply.to_string();
        engine
            .inbox
            .lock()
            .unwrap()
            .submit(
                "test".into(),
                String::new(),
                crate::closure_handler(move |_| futures::future::ready(Ok(reply.clone())).boxed()),
            )
            .unwrap()
    }

    #[tokio::test]
    async fn wire_vector_and_refill_after_empty() {
        let engine = engine();
        assert_eq!(submit(&engine, "7"), 1);
        poll_fn(|cx| engine.poll_batch(cx)).await.unwrap();
        assert_eq!(
            engine.batch(),
            vec![
                1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, b'7',
            ]
        );
        assert!(engine.is_pending());
        engine.delivered();
        assert!(!engine.is_pending());
        assert_eq!(submit(&engine, "8"), 2);
        poll_fn(|cx| engine.poll_batch(cx)).await.unwrap();
        assert_eq!(*engine.batch().last().unwrap(), b'8');
    }

    #[tokio::test]
    async fn out_of_order_and_cancelled_driver_preserve_work() {
        let engine = engine();
        let (send, recv) = futures::channel::oneshot::channel();
        let recv = Arc::new(Mutex::new(Some(recv)));
        engine
            .inbox
            .lock()
            .unwrap()
            .submit(
                "slow".into(),
                String::new(),
                crate::closure_handler(move |_| {
                    let recv = recv.lock().unwrap().take().unwrap();
                    async move { recv.await.map_err(|e| e.to_string()) }.boxed()
                }),
            )
            .unwrap();
        // Poll once and drop the driving future.
        assert!(poll_fn(|cx| engine.poll_batch(cx)).now_or_never().is_none());
        submit(&engine, "fast");
        poll_fn(|cx| engine.poll_batch(cx)).await.unwrap();
        assert_eq!(
            u64::from_le_bytes(engine.batch()[8..16].try_into().unwrap()),
            2
        );
        let batch = engine.batch();
        poll_fn(|cx| engine.poll_batch(cx)).await.unwrap();
        assert_eq!(engine.batch(), batch); // retained until acknowledged
        engine.delivered();
        send.send("slow".into()).unwrap();
        poll_fn(|cx| engine.poll_batch(cx)).await.unwrap();
        assert_eq!(
            u64::from_le_bytes(engine.batch()[8..16].try_into().unwrap()),
            1
        );
    }

    #[tokio::test]
    async fn batching_is_bounded_by_count_and_bytes() {
        let engine = engine();
        for _ in 0..65 {
            submit(&engine, "x");
        }
        poll_fn(|cx| engine.poll_batch(cx)).await.unwrap();
        assert_eq!(engine.batch_ids().len(), 64);
        engine.delivered();
        poll_fn(|cx| engine.poll_batch(cx)).await.unwrap();
        assert_eq!(engine.batch_ids().len(), 1);
        engine.delivered();
        let per_batch = (MAX_BATCH_BYTES - 8) / (12 + HOST_CALL_MAX);
        assert!(per_batch > 1);
        for _ in 0..2 * per_batch + 1 {
            submit(&engine, &"x".repeat(HOST_CALL_MAX - 1));
        }
        for count in [per_batch, per_batch, 1] {
            poll_fn(|cx| engine.poll_batch(cx)).await.unwrap();
            let batch = engine.batch();
            assert_eq!(engine.batch_ids().len(), count);
            assert_eq!(batch.len(), 8 + count * (12 + HOST_CALL_MAX));
            assert!(batch.len() <= MAX_BATCH_BYTES);
            if count == per_batch {
                assert!(batch.len() + 12 + HOST_CALL_MAX > MAX_BATCH_BYTES);
            }
            engine.delivered();
        }
        assert!(!engine.is_pending());
    }

    #[tokio::test]
    async fn mixed_replies_can_fill_the_exact_transport_budget() {
        let engine = engine();
        let full = (MAX_BATCH_BYTES - 8) / (12 + HOST_CALL_MAX);
        let padding = (MAX_BATCH_BYTES - 8) % (12 + HOST_CALL_MAX);
        assert!(padding > 12);
        let mut senders = Vec::new();
        for _ in 0..full {
            let (send, receive) = futures::channel::oneshot::channel();
            senders.push(send);
            engine
                .inbox
                .lock()
                .unwrap()
                .submit_reply(async move { receive.await.unwrap() })
                .unwrap();
        }
        engine
            .inbox
            .lock()
            .unwrap()
            .submit_reply(async move {
                for send in senders {
                    send.send(vec![0; HOST_CALL_MAX]).unwrap();
                }
                vec![0; padding - 12]
            })
            .unwrap();
        assert_eq!(
            poll_fn(|cx| engine.poll_batch(cx)).await.unwrap(),
            Wake::Calls
        );
        assert_eq!(engine.batch().len(), MAX_BATCH_BYTES);
        assert_eq!(engine.batch_ids().len(), full + 1);
        engine.delivered();
        assert!(!engine.is_pending());
        assert_eq!(engine.running_len(), 0);
    }

    #[tokio::test]
    async fn cancellation_and_clear_discard_unbatched_completions() {
        for cancel in [true, false] {
            let engine = engine();
            let per_batch = (MAX_BATCH_BYTES - 8) / (12 + HOST_CALL_MAX);
            let ids: Vec<_> = (0..=per_batch)
                .map(|_| submit(&engine, &"x".repeat(HOST_CALL_MAX - 1)))
                .collect();
            assert_eq!(
                poll_fn(|cx| engine.poll_batch(cx)).await.unwrap(),
                Wake::Calls
            );
            let staged_ids = engine.batch_ids();
            let remaining: Vec<_> = ids
                .into_iter()
                .filter(|id| !staged_ids.contains(id))
                .collect();
            assert_eq!(remaining.len(), 1);
            assert_eq!(engine.running_len(), 1);
            let batch = engine.take_batch();
            assert_eq!(batch.len(), 8 + per_batch * (12 + HOST_CALL_MAX));
            assert_eq!(
                u32::from_le_bytes(batch[4..8].try_into().unwrap()) as usize,
                per_batch
            );
            assert!(engine.batch_ids().is_empty());
            if cancel {
                engine.inbox.cancel_id(remaining[0]);
                engine.delivered();
                assert!(poll_fn(|cx| engine.poll_batch(cx)).now_or_never().is_none());
            } else {
                engine.clear();
            }
            assert_eq!(engine.running_len(), 0);
            assert!(engine.batch_ids().is_empty());
            assert!(!engine.is_pending());

            let id = submit(&engine, "next");
            assert_eq!(
                poll_fn(|cx| engine.poll_batch(cx)).await.unwrap(),
                Wake::Calls
            );
            assert_eq!(engine.batch_ids(), [id]);
            assert_eq!(
                u32::from_le_bytes(engine.batch()[4..8].try_into().unwrap()),
                1
            );
            engine.delivered();
            assert!(!engine.is_pending());
        }
    }

    #[tokio::test]
    async fn oversized_internal_reply_fails_instead_of_exceeding_the_batch_budget() {
        let engine = engine();
        engine
            .inbox
            .lock()
            .unwrap()
            .submit_reply(async { vec![0; HOST_CALL_MAX + 1] })
            .unwrap();
        let error = poll_fn(|cx| engine.poll_batch(cx)).await.unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
        assert!(engine.batch_ids().is_empty());
        engine.clear();
        assert!(!engine.is_pending());
    }

    #[tokio::test]
    async fn errors_limits_and_clear() {
        let engine = engine();
        submit(&engine, &"x".repeat(HOST_CALL_MAX));
        poll_fn(|cx| engine.poll_batch(cx)).await.unwrap();
        assert_eq!(engine.batch()[20], crate::HOST_CALL_ERR);
        engine.clear();
        assert!(!engine.is_pending());
        let previous = engine.inbox.lock().unwrap().next_id;
        assert!(submit(&engine, "next") > previous);
        engine.clear();
        let mut inbox = engine.inbox.lock().unwrap();
        inbox.negotiated = false;
        let f: Handler =
            crate::closure_handler(|_| futures::future::ready(Ok(String::new())).boxed());
        assert!(inbox.submit("f".into(), String::new(), f.clone()).is_err());
        inbox.negotiated = true;
        inbox.next_id = u64::MAX;
        assert!(inbox.submit("f".into(), String::new(), f.clone()).is_err());
        inbox.next_id = 0;
        for id in 1..=MAX_PENDING as u64 {
            inbox.outstanding.insert(id, AbortHandle::new_pair().0);
        }
        assert!(inbox.submit("f".into(), String::new(), f).is_err());
    }

    #[tokio::test]
    async fn cancellation_drops_running_future_without_delivery() {
        let engine = engine();
        let (send, recv) = futures::channel::oneshot::channel::<String>();
        let recv = Arc::new(Mutex::new(Some(recv)));
        let id = engine
            .inbox
            .lock()
            .unwrap()
            .submit(
                "wait".into(),
                String::new(),
                crate::closure_handler(move |_| {
                    let recv = recv.lock().unwrap().take().unwrap();
                    async move { recv.await.map_err(|e| e.to_string()) }.boxed()
                }),
            )
            .unwrap();
        assert!(poll_fn(|cx| engine.poll_batch(cx)).now_or_never().is_none());
        engine.inbox.cancel_id(id);
        engine.inbox.cancel_id(id);
        assert!(poll_fn(|cx| engine.poll_batch(cx)).now_or_never().is_none());
        assert!(!engine.is_pending());
        assert!(send.is_canceled());
    }

    #[test]
    fn cancelling_queued_work_releases_it_without_polling() {
        let engine = engine();
        let id = submit(&engine, "unused");
        engine.inbox.cancel_id(id);
        let inbox = engine.inbox.lock().unwrap();
        assert!(inbox.queued.is_empty());
        assert!(!inbox.is_pending());
    }

    #[tokio::test]
    async fn clear_drops_work_and_does_not_acknowledge_new_ids() {
        let engine = engine();
        submit(&engine, "before");
        poll_fn(|cx| engine.poll_batch(cx)).await.unwrap();
        engine.clear();
        submit(&engine, "after");
        poll_fn(|cx| engine.poll_batch(cx)).await.unwrap();
        assert_eq!(engine.batch_ids(), [2]);
        engine.delivered();
        assert!(!engine.is_pending());
    }

    // ── Inbox & PendingCalls property and Kani verification harnesses ────

    use proptest::strategy::Strategy;

    #[derive(Clone, Debug)]
    enum ModelAction {
        SubmitReady(u16),
        SubmitPending,
        BindLatestToGuest(u16),
        CompleteSlot(usize),
        CancelSlot(usize),
        PollAndDeliver,
        Clear,
    }

    proptest::proptest! {
        #[test]
        fn proptest_inbox_ids_batch_bounds_and_exact_single_disposition(
            actions in proptest::collection::vec(
                proptest::prop_oneof![
                    (0u16..512).prop_map(ModelAction::SubmitReady),
                    proptest::strategy::Just(ModelAction::SubmitPending),
                    (1u16..512).prop_map(ModelAction::BindLatestToGuest),
                    (0usize..16).prop_map(ModelAction::CompleteSlot),
                    (0usize..16).prop_map(ModelAction::CancelSlot),
                    proptest::strategy::Just(ModelAction::PollAndDeliver),
                    proptest::strategy::Just(ModelAction::Clear),
                ],
                1..48,
            )
        ) {
            use std::sync::atomic::{AtomicUsize, Ordering};

            struct TrackedCall {
                id: u64,
                tx: Option<futures::channel::oneshot::Sender<Vec<u8>>>,
                cancelled: Arc<std::sync::atomic::AtomicUsize>,
                delivered: Arc<std::sync::atomic::AtomicUsize>,
            }

            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            rt.block_on(async {
                let engine = engine();
                let mut tracked: Vec<TrackedCall> = Vec::new();
                let mut last_fresh_host_id: Option<usize> = None;

                for action in actions {
                    match action {
                        ModelAction::SubmitReady(len) => {
                            let c = Arc::new(AtomicUsize::new(0));
                            let d = Arc::new(AtomicUsize::new(0));
                            let (c2, d2) = (c.clone(), d.clone());
                            let payload = vec![0u8; usize::from(len) + 1];
                            if let Ok(id) = engine.inbox.lock().unwrap().submit_tracked_reply(
                                async move { Ok(payload) },
                                move || {
                                    c2.fetch_add(1, Ordering::SeqCst);
                                },
                                move || {
                                    d2.fetch_add(1, Ordering::SeqCst);
                                },
                            ) {
                                proptest::prop_assert!(id > 0 && id < GUEST_ID_BIT);
                                last_fresh_host_id = Some(tracked.len());
                                tracked.push(TrackedCall {
                                    id,
                                    tx: None,
                                    cancelled: c,
                                    delivered: d,
                                });
                            }
                        }
                        ModelAction::SubmitPending => {
                            let c = Arc::new(AtomicUsize::new(0));
                            let d = Arc::new(AtomicUsize::new(0));
                            let (c2, d2) = (c.clone(), d.clone());
                            let (tx, rx) = futures::channel::oneshot::channel::<Vec<u8>>();
                            if let Ok(id) = engine.inbox.lock().unwrap().submit_tracked_reply(
                                async move {
                                    rx.await.map_err(|_| std::io::Error::other("aborted"))
                                },
                                move || {
                                    c2.fetch_add(1, Ordering::SeqCst);
                                },
                                move || {
                                    d2.fetch_add(1, Ordering::SeqCst);
                                },
                            ) {
                                proptest::prop_assert!(id > 0 && id < GUEST_ID_BIT);
                                last_fresh_host_id = Some(tracked.len());
                                tracked.push(TrackedCall {
                                    id,
                                    tx: Some(tx),
                                    cancelled: c,
                                    delivered: d,
                                });
                            }
                        }
                        ModelAction::BindLatestToGuest(offset) => {
                            if let Some(slot) = last_fresh_host_id.take() {
                                let guest_id = GUEST_ID_BIT | u64::from(offset);
                                let mut inbox = engine.inbox.lock().unwrap();
                                if inbox.check_guest_ids(&[guest_id]).is_ok() {
                                    let host_id = tracked[slot].id;
                                    if inbox.queued.iter().any(|(qid, _)| *qid == host_id) {
                                        inbox.bind_guest_id(host_id, guest_id);
                                        tracked[slot].id = guest_id;
                                    }
                                }
                            }
                        }
                        ModelAction::CompleteSlot(idx) => {
                            if !tracked.is_empty() {
                                let i = idx % tracked.len();
                                if let Some(tx) = tracked[i].tx.take() {
                                    let _ = tx.send(vec![0, b'k']);
                                }
                            }
                        }
                        ModelAction::CancelSlot(idx) => {
                            if !tracked.is_empty() {
                                let id = tracked[idx % tracked.len()].id;
                                engine.inbox.cancel_id(id);
                                last_fresh_host_id = None;
                            }
                        }
                        ModelAction::PollAndDeliver => {
                            last_fresh_host_id = None;
                            if let Some(Ok(Wake::Calls)) =
                                poll_fn(|cx| engine.poll_batch(cx)).now_or_never()
                            {
                                proptest::prop_assert!(engine.batch_ids().len() <= MAX_BATCH_COUNT);
                                proptest::prop_assert!(engine.batch().len() <= MAX_BATCH_BYTES);
                                engine.delivered();
                            }
                        }
                        ModelAction::Clear => {
                            last_fresh_host_id = None;
                            engine.clear();
                        }
                    }
                    proptest::prop_assert!(
                        engine.inbox.lock().unwrap().outstanding.len() <= MAX_PENDING
                    );
                }

                // Settle all remaining items via clear and verify XOR disposition.
                engine.clear();
                proptest::prop_assert!(!engine.is_pending());
                for item in tracked {
                    let cancelled = item.cancelled.load(Ordering::SeqCst);
                    let delivered = item.delivered.load(Ordering::SeqCst);
                    proptest::prop_assert_eq!(
                        cancelled + delivered,
                        1,
                        "request id={} had cancelled={} delivered={}",
                        item.id,
                        cancelled,
                        delivered
                    );
                }
                Ok(())
            })?;
        }
    }

    #[cfg(kani)]
    mod kani_proofs {
        use super::*;

        #[kani::proof]
        fn kani_check_guest_ids_bit_and_uniqueness() {
            let mut inbox = Inbox {
                negotiated: true,
                ..Inbox::default()
            };
            let existing: u64 = kani::any();
            kani::assume(existing >= GUEST_ID_BIT);
            let (abort, _) = AbortHandle::new_pair();
            inbox.outstanding.insert(existing, abort);

            let a: u64 = kani::any();
            let b: u64 = kani::any();
            if inbox.check_guest_ids(&[a, b]).is_ok() {
                assert!(a & GUEST_ID_BIT != 0);
                assert!(b & GUEST_ID_BIT != 0);
                assert_ne!(a, b);
                assert_ne!(a, existing);
                assert_ne!(b, existing);
            }
        }

        #[kani::proof]
        fn kani_capacity_check_no_overflow() {
            let mut inbox = Inbox {
                negotiated: kani::any(),
                next_id: kani::any(),
                ..Inbox::default()
            };
            let count: usize = kani::any();
            kani::assume(count <= 128);
            let _ = inbox.check_capacity_after_cancel(count, &[]);
        }
    }

    fn decode_batch_ids(batch: &[u8]) -> Vec<(u64, Vec<u8>)> {
        if batch.is_empty() {
            return Vec::new();
        }
        assert!(batch.len() >= 8);
        assert_eq!(
            u32::from_le_bytes(batch[..4].try_into().unwrap()) as u64,
            VERSION
        );
        let count = u32::from_le_bytes(batch[4..8].try_into().unwrap()) as usize;
        let mut cursor = &batch[8..];
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let id = u64::from_le_bytes(cursor[..8].try_into().unwrap());
            let len = u32::from_le_bytes(cursor[8..12].try_into().unwrap()) as usize;
            out.push((id, cursor[12..12 + len].to_vec()));
            cursor = &cursor[12 + len..];
        }
        assert!(cursor.is_empty());
        out
    }

    #[test]
    fn poll_host_call_purges_cancelled_ready_entries_and_resignals_beyond_64() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingWaker {
            signals: AtomicUsize,
        }
        impl PvIrqWaker for CountingWaker {
            fn signal_pv_irq(&self, vcpu_id: usize, vector: u8) -> bool {
                assert_eq!(vcpu_id, 0);
                assert_eq!(vector, ASYNC_COMPLETE_VECTOR);
                self.signals.fetch_add(1, Ordering::SeqCst);
                true
            }
        }

        let engine = engine();
        let waker = Arc::new(CountingWaker {
            signals: AtomicUsize::new(0),
        });
        engine.set_active_waker(Some(waker.clone()));

        let mut records = Vec::new();
        for idx in 0..150usize {
            let c = Arc::new(AtomicUsize::new(0));
            let d = Arc::new(AtomicUsize::new(0));
            let (c2, d2) = (c.clone(), d.clone());
            let payload = vec![0, (idx & 0xff) as u8];
            let id = engine
                .inbox
                .lock()
                .unwrap()
                .submit_tracked_reply(
                    async move { Ok(payload) },
                    move || {
                        c2.fetch_add(1, Ordering::SeqCst);
                    },
                    move || {
                        d2.fetch_add(1, Ordering::SeqCst);
                    },
                )
                .unwrap();
            records.push((id, c, d));
        }

        // Harvest all 150 completions into `ready_queue`.
        let noop = futures::task::noop_waker();
        let mut cx = Context::from_waker(&noop);
        let ReactorStep::SignalNeeded(epoch) = engine.poll_reactor_step(&mut cx) else {
            panic!("expected SignalNeeded after harvesting 150 completions");
        };
        engine.mark_irq_signaled(epoch);
        assert_eq!(engine.poll_reactor_step(&mut cx), ReactorStep::Pending);

        // Cancel 10 IDs that are already buffered inside `ready_queue`.
        let cancelled_set: std::collections::HashSet<u64> = records
            .iter()
            .step_by(15)
            .map(|(id, _, _)| {
                engine.inbox.cancel_id(*id);
                *id
            })
            .collect();
        assert_eq!(cancelled_set.len(), 10);

        // Pop #1: 64 delivered, 76 remain -> immediate `0xf4` re-signal #1!
        let batch1 = decode_batch_ids(&engine.poll_host_call().unwrap());
        assert_eq!(batch1.len(), MAX_BATCH_COUNT);
        assert_eq!(waker.signals.load(Ordering::SeqCst), 1);

        // Pop #2: 64 delivered, 12 remain -> immediate `0xf4` re-signal #2!
        let batch2 = decode_batch_ids(&engine.poll_host_call().unwrap());
        assert_eq!(batch2.len(), MAX_BATCH_COUNT);
        assert_eq!(waker.signals.load(Ordering::SeqCst), 2);

        // Pop #3: remaining 12 delivered, 0 remain -> no extra `0xf4`!
        let batch3 = decode_batch_ids(&engine.poll_host_call().unwrap());
        assert_eq!(batch3.len(), 12);
        assert_eq!(waker.signals.load(Ordering::SeqCst), 2);
        assert!(engine.poll_host_call().unwrap().is_empty());
        assert!(!engine.is_pending());

        let delivered_ids: std::collections::HashSet<u64> = batch1
            .into_iter()
            .chain(batch2)
            .chain(batch3)
            .map(|(id, _)| id)
            .collect();
        assert_eq!(delivered_ids.len(), 140);
        assert!(delivered_ids.is_disjoint(&cancelled_set));

        for (id, c, d) in records {
            if cancelled_set.contains(&id) {
                assert_eq!((c.load(Ordering::SeqCst), d.load(Ordering::SeqCst)), (1, 0));
            } else {
                assert_eq!((c.load(Ordering::SeqCst), d.load(Ordering::SeqCst)), (0, 1));
            }
        }
    }

    #[test]
    fn smp_reactor_drives_completions_while_caller_current_thread_runtime_blocks() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        // Simulates `#[tokio::test]` / `hyperlight-postgres-demo` calling synchronous
        // `sandbox.call("step")` from inside a `new_current_thread()` Tokio runtime,
        // plus startup-window `signal_pv_irq -> false` retry and panic-unwind RAII quiescence.
        struct ChannelWaker {
            attempts: AtomicUsize,
            tx: std::sync::mpsc::Sender<u8>,
        }
        impl PvIrqWaker for ChannelWaker {
            fn signal_pv_irq(&self, vcpu_id: usize, vector: u8) -> bool {
                assert_eq!(vcpu_id, 0);
                let n = self.attempts.fetch_add(1, Ordering::SeqCst);
                if n < 2 {
                    // Simulate startup window before `run_bsp` installs epoch handle.
                    return false;
                }
                let _ = self.tx.send(vector);
                true
            }
        }

        let caller_rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        caller_rt.block_on(async {
            let calls = Arc::new(engine());
            let reactor = SmpReactor::new(Arc::clone(&calls)).unwrap();
            let reactor_rt = reactor.runtime_handle().clone();

            let (tx, rx) = std::sync::mpsc::channel();
            let waker: Arc<dyn PvIrqWaker> = Arc::new(ChannelWaker {
                attempts: AtomicUsize::new(0),
                tx,
            });

            let expected_id = {
                let guard = reactor.arm_step(Arc::clone(&waker));
                let id = {
                    let _enter = reactor_rt.enter();
                    calls
                        .inbox
                        .lock()
                        .unwrap()
                        .submit_reply(async {
                            tokio::time::sleep(Duration::from_millis(10)).await;
                            vec![0, b'R']
                        })
                        .unwrap()
                };
                // Caller thread blocks synchronously without yielding to `caller_rt`!
                let vec = rx
                    .recv_timeout(Duration::from_secs(2))
                    .expect("hl-smp-reactor must signal 0xf4 while caller_rt thread is blocked");
                assert_eq!(vec, ASYNC_COMPLETE_VECTOR);
                let decoded = decode_batch_ids(&calls.poll_host_call().unwrap());
                assert_eq!(decoded, vec![(id, vec![0, b'R'])]);
                drop(guard);
                id
            };
            assert_eq!(expected_id, 1);
            assert!(!calls.is_pending());

            // Verify panic-unwind RAII quiescence leaves reactor reusable for `wait_batch`.
            let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _guard = reactor.arm_step(Arc::clone(&waker));
                panic!("simulated guest exit panic");
            }));
            assert!(unwind.is_err());

            let id2 = calls
                .inbox
                .lock()
                .unwrap()
                .submit_reply(async { vec![0, b'W'] })
                .unwrap();
            assert_eq!(reactor.wait_batch(None).await.unwrap(), Some(Wake::Calls));
            let staged = decode_batch_ids(&calls.take_batch());
            assert_eq!(staged, vec![(id2, vec![0, b'W'])]);
            calls.delivered();
            assert!(!calls.is_pending());

            // Bounded `wait_batch(Some(deadline))` returns `Ok(None)` when the
            // wait deadline elapses first while preserving pending calls.
            let (slow_tx, slow_rx) = futures::channel::oneshot::channel::<()>();
            let id3 = calls
                .inbox
                .lock()
                .unwrap()
                .submit_reply(async move {
                    let _ = slow_rx.await;
                    vec![0, b'D']
                })
                .unwrap();
            assert_eq!(
                reactor
                    .wait_batch(Some(Instant::now() + Duration::from_millis(15)))
                    .await
                    .unwrap(),
                None
            );
            assert!(calls.is_pending());
            let _ = slow_tx.send(());
            assert_eq!(
                reactor
                    .wait_batch(Some(Instant::now() + Duration::from_secs(2)))
                    .await
                    .unwrap(),
                Some(Wake::Calls)
            );
            let staged = decode_batch_ids(&calls.take_batch());
            assert_eq!(staged, vec![(id3, vec![0, b'D'])]);
            calls.delivered();
            assert!(!calls.is_pending());
        });
    }

    #[test]
    fn concurrent_threads_submit_cancel_and_poll_host_call_preserve_xor_disposition() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        struct NotifyWaker {
            cv: Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>,
        }
        impl PvIrqWaker for NotifyWaker {
            fn signal_pv_irq(&self, _vcpu_id: usize, _vector: u8) -> bool {
                let (lock, cvar) = &*self.cv;
                let mut ready = lock.lock().unwrap();
                *ready = true;
                cvar.notify_one();
                true
            }
        }

        let calls = Arc::new(engine());
        let reactor = SmpReactor::new(Arc::clone(&calls)).unwrap();
        let cv = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let waker: Arc<dyn PvIrqWaker> = Arc::new(NotifyWaker {
            cv: Arc::clone(&cv),
        });
        let guard = reactor.arm_step(waker);

        let producers_done = Arc::new(AtomicBool::new(false));
        let all_records = Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut handles = Vec::new();
        for t in 0..4usize {
            let calls_cl = Arc::clone(&calls);
            let recs_cl = Arc::clone(&all_records);
            handles.push(std::thread::spawn(move || {
                let mut local = Vec::new();
                for i in 0..250usize {
                    let c = Arc::new(AtomicUsize::new(0));
                    let d = Arc::new(AtomicUsize::new(0));
                    let fast = (i + t) % 2 == 0;
                    let id = loop {
                        let mut inbox = calls_cl.inbox.lock().unwrap();
                        if inbox.check_capacity(1).is_ok() {
                            let (c2, d2) = (c.clone(), d.clone());
                            break inbox
                                .submit_tracked_reply(
                                    async move {
                                        if !fast {
                                            futures::future::ready(()).await;
                                        }
                                        Ok(vec![0, (i & 0xff) as u8])
                                    },
                                    move || {
                                        c2.fetch_add(1, Ordering::SeqCst);
                                    },
                                    move || {
                                        d2.fetch_add(1, Ordering::SeqCst);
                                    },
                                )
                                .unwrap();
                        }
                        drop(inbox);
                        std::thread::yield_now();
                    };
                    if (i + t) % 5 == 0 {
                        calls_cl.inbox.cancel_id(id);
                    }
                    local.push((id, (i + t) % 5 == 0, c, d));
                }
                recs_cl.lock().unwrap().extend(local);
            }));
        }

        let calls_consumer = Arc::clone(&calls);
        let done_consumer = Arc::clone(&producers_done);
        let cv_consumer = Arc::clone(&cv);
        let consumer = std::thread::spawn(move || {
            let mut seen = std::collections::HashSet::new();
            loop {
                loop {
                    let batch = calls_consumer.poll_host_call().unwrap();
                    if batch.is_empty() {
                        break;
                    }
                    for (id, _) in decode_batch_ids(&batch) {
                        assert!(seen.insert(id), "duplicate delivery for id={id}");
                    }
                }
                if done_consumer.load(Ordering::Acquire) && !calls_consumer.is_pending() {
                    let tail = calls_consumer.poll_host_call().unwrap();
                    for (id, _) in decode_batch_ids(&tail) {
                        assert!(seen.insert(id), "duplicate delivery for id={id}");
                    }
                    if !calls_consumer.is_pending() {
                        break;
                    }
                }
                let (lock, cvar) = &*cv_consumer;
                let mut ready = lock.lock().unwrap();
                if !*ready {
                    let (g, _) = cvar.wait_timeout(ready, Duration::from_millis(5)).unwrap();
                    ready = g;
                }
                *ready = false;
            }
            seen
        });

        for h in handles {
            h.join().unwrap();
        }
        producers_done.store(true, Ordering::Release);
        {
            let (lock, cvar) = &*cv;
            *lock.lock().unwrap() = true;
            cvar.notify_all();
        }
        let seen = consumer.join().unwrap();
        drop(guard);
        assert!(!calls.is_pending());

        let records = all_records.lock().unwrap();
        assert_eq!(records.len(), 1000);
        for (id, was_cancelled, c, d) in records.iter() {
            let (cc, dd) = (c.load(Ordering::SeqCst), d.load(Ordering::SeqCst));
            assert_eq!(cc + dd, 1, "XOR disposition violated for id={id}");
            assert_eq!(dd == 1, seen.contains(id));
            if *was_cancelled && seen.contains(id) {
                // Only valid if `poll_host_call` popped `id` BEFORE `cancel(id)` ran!
                assert_eq!((cc, dd), (0, 1));
            }
        }
    }

    #[test]
    fn poll_host_call_propagates_reactor_failure_after_ready_completions_and_retains_take_error() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingWaker {
            signals: AtomicUsize,
        }
        impl PvIrqWaker for CountingWaker {
            fn signal_pv_irq(&self, vcpu_id: usize, vector: u8) -> bool {
                assert_eq!(vcpu_id, 0);
                assert_eq!(vector, ASYNC_COMPLETE_VECTOR);
                self.signals.fetch_add(1, Ordering::SeqCst);
                true
            }
        }

        let engine = engine();
        let waker = Arc::new(CountingWaker {
            signals: AtomicUsize::new(0),
        });
        engine.set_active_waker(Some(waker.clone()));

        let id_ok = engine
            .inbox
            .lock()
            .unwrap()
            .submit_reply(async { vec![0, b'k'] })
            .unwrap();
        let _id_fail = engine
            .inbox
            .lock()
            .unwrap()
            .submit_reply(async { vec![0; HOST_CALL_MAX + 1] })
            .unwrap();

        let noop = futures::task::noop_waker();
        let mut cx = Context::from_waker(&noop);
        let ReactorStep::SignalNeeded(epoch) = engine.poll_reactor_step(&mut cx) else {
            panic!("expected SignalNeeded after harvesting ready + failed events");
        };
        engine.mark_irq_signaled(epoch);

        // `take_error()` withholds the error while `ready_queue` still holds `id_ok`.
        assert!(engine.take_error().is_none());

        // First `"AsyncHostCallPoll"` delivers `id_ok` and re-signals `0xf4` because `inbox.error` remains!
        let batch = decode_batch_ids(&engine.poll_host_call().unwrap());
        assert_eq!(batch, vec![(id_ok, vec![0, b'k'])]);
        assert_eq!(waker.signals.load(Ordering::SeqCst), 1);

        // Second `"AsyncHostCallPoll"` surfaces `Err(...)` and sets `irq_signaled = true` (`0` spin).
        let err_msg = engine.poll_host_call().unwrap_err();
        assert!(err_msg.contains("exceeds"), "{err_msg}");
        assert_eq!(waker.signals.load(Ordering::SeqCst), 1);
        assert_eq!(engine.poll_reactor_step(&mut cx), ReactorStep::Pending);

        // Original typed `std::io::Error` remains available for `take_error()` on VM exit.
        let taken = engine
            .take_error()
            .expect("typed io::Error must remain intact for VM-exit Error::Wait");
        assert_eq!(taken.kind(), std::io::ErrorKind::InvalidData);
        assert!(engine.take_error().is_none());
        engine.clear();
        assert!(!engine.is_pending());
    }

    #[tokio::test]
    async fn in_flight_step_ids_ignore_cancel_retire_on_mid_epoch_calls_and_drop_cleanup_unlocked()
    {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let engine = engine();

        // 1. Verify `CancelCleanup` drops strictly OUTSIDE `inbox.lock()` across
        //    `cancel_id`, `cancel_batch`, `clear_inbox`, and `PendingCalls::clear`.
        for mode in 0..4 {
            let ran = Arc::new(AtomicUsize::new(0));
            let ran_cb = Arc::clone(&ran);
            let inbox_cb = Arc::clone(&engine.inbox);
            let id = engine
                .inbox
                .lock()
                .unwrap()
                .submit_owned_reply(std::future::pending(), move || {
                    // Would deadlock immediately if `inbox.lock()` were still held!
                    let guard = inbox_cb.lock().unwrap();
                    assert!(!guard.outstanding.contains_key(&1));
                    ran_cb.fetch_add(1, Ordering::SeqCst);
                })
                .unwrap();
            match mode {
                0 => engine.inbox.cancel_id(id),
                1 => engine.inbox.cancel_batch(0, &[id]).unwrap(),
                2 => engine.inbox.clear_inbox(),
                3 => engine.clear(),
                _ => unreachable!(),
            }
            assert_eq!(ran.load(Ordering::SeqCst), 1);
            engine.inbox.lock().unwrap().negotiated = true;
        }

        // 2. Verify `in_flight_step_ids` ignores `cancel` and retires on first `poll_host_call`.
        let cancelled = Arc::new(AtomicUsize::new(0));
        let delivered = Arc::new(AtomicUsize::new(0));
        let (c_cb, d_cb) = (Arc::clone(&cancelled), Arc::clone(&delivered));
        let step_id = engine
            .inbox
            .lock()
            .unwrap()
            .submit_tracked_reply(
                async { Ok(vec![0, b's']) },
                move || {
                    c_cb.fetch_add(1, Ordering::SeqCst);
                },
                move || {
                    d_cb.fetch_add(1, Ordering::SeqCst);
                },
            )
            .unwrap();
        assert_eq!(
            poll_fn(|cx| engine.poll_batch(cx)).await.unwrap(),
            Wake::Calls
        );
        let step_bytes = engine.take_batch();
        assert_eq!(
            decode_batch_ids(&step_bytes),
            vec![(step_id, vec![0, b's'])]
        );

        engine.inbox.cancel_id(step_id);
        engine.inbox.cancel_batch(0, &[step_id]).unwrap();
        assert_eq!(cancelled.load(Ordering::SeqCst), 0);
        assert_eq!(delivered.load(Ordering::SeqCst), 0);
        assert!(engine.is_pending());

        assert!(engine.poll_host_call().unwrap().is_empty());
        assert_eq!(cancelled.load(Ordering::SeqCst), 0);
        assert_eq!(delivered.load(Ordering::SeqCst), 1);
        assert!(!engine.is_pending());

        // Subsequent `delivered()` and `clear()` are idempotent and never fire `cancelled`.
        engine.delivered();
        engine.clear();
        assert_eq!(cancelled.load(Ordering::SeqCst), 0);
        assert_eq!(delivered.load(Ordering::SeqCst), 1);

        // 3. Verify non-yielding `async_batch::submit` retires `in_flight_step_ids` and frees
        //    its 64 `MAX_PENDING` slots for mid-epoch submissions.
        engine.inbox.lock().unwrap().negotiated = true;
        let retired_delivered = Arc::new(AtomicUsize::new(0));
        let retired_cancelled = Arc::new(AtomicUsize::new(0));
        for i in 0..MAX_PENDING {
            let (rc, rd) = (
                Arc::clone(&retired_cancelled),
                Arc::clone(&retired_delivered),
            );
            if i < MAX_BATCH_COUNT {
                engine
                    .inbox
                    .lock()
                    .unwrap()
                    .submit_tracked_reply(
                        async { Ok(vec![0, b'r']) },
                        move || {
                            rc.fetch_add(1, Ordering::SeqCst);
                        },
                        move || {
                            rd.fetch_add(1, Ordering::SeqCst);
                        },
                    )
                    .unwrap();
            } else {
                engine
                    .inbox
                    .lock()
                    .unwrap()
                    .submit_reply(std::future::pending())
                    .unwrap();
            }
        }
        assert_eq!(
            poll_fn(|cx| engine.poll_batch(cx)).await.unwrap(),
            Wake::Calls
        );
        let taken = engine.take_batch();
        let taken_ids = decode_batch_ids(&taken);
        assert_eq!(taken_ids.len(), MAX_BATCH_COUNT);
        // Valid v2 non-yielding `AsyncHostCallBatch` (`[version=2, count=0, cancel_count=1, id]`)
        // retires all 64 `in_flight_step_ids` first so even cancelling `taken_ids[0]` is a harmless no-op!
        let mut non_yielding_batch = Vec::with_capacity(20);
        non_yielding_batch.extend_from_slice(&2u32.to_le_bytes());
        non_yielding_batch.extend_from_slice(&0u32.to_le_bytes());
        non_yielding_batch.extend_from_slice(&1u32.to_le_bytes());
        non_yielding_batch.extend_from_slice(&taken_ids[0].0.to_le_bytes());
        crate::async_batch::submit(
            &non_yielding_batch,
            &Arc::default(),
            &Arc::new(crate::hostnet::Net::disabled()),
            &engine.inbox,
            &crate::hostfs::BatchFunctions::new(),
            &Arc::new(crate::Console::new(1024, false, false)),
            &crate::profile::Profile::new(),
            false,
        )
        .unwrap();
        assert_eq!(retired_delivered.load(Ordering::SeqCst), MAX_BATCH_COUNT);
        assert_eq!(retired_cancelled.load(Ordering::SeqCst), 0);
        assert!(
            engine
                .inbox
                .lock()
                .unwrap()
                .check_capacity(MAX_BATCH_COUNT)
                .is_ok()
        );
        engine.clear();
        assert_eq!(retired_cancelled.load(Ordering::SeqCst), 0);
    }
}

#[cfg(all(test, loom))]
mod loom_tests {
    use super::*;
    use loom::sync::atomic::{AtomicUsize, Ordering};

    fn decode_ids(batch: &[u8]) -> Vec<u64> {
        if batch.is_empty() {
            return Vec::new();
        }
        let count = u32::from_le_bytes(batch[4..8].try_into().unwrap()) as usize;
        let mut cursor = &batch[8..];
        let mut ids = Vec::with_capacity(count);
        for _ in 0..count {
            let id = u64::from_le_bytes(cursor[..8].try_into().unwrap());
            let len = u32::from_le_bytes(cursor[8..12].try_into().unwrap()) as usize;
            ids.push(id);
            cursor = &cursor[12 + len..];
        }
        ids
    }

    #[test]
    fn loom_reactor_poll_cancel_and_host_poll_preserve_xor_disposition() {
        let mut builder = loom::model::Builder::new();
        builder.preemption_bound = Some(2);
        builder.check(|| {
            let calls = Arc::new(PendingCalls::default());
            calls.inbox.lock().unwrap().negotiated = true;

            let c1 = std::sync::Arc::new(AtomicUsize::new(0));
            let d1 = std::sync::Arc::new(AtomicUsize::new(0));
            let c2 = std::sync::Arc::new(AtomicUsize::new(0));
            let d2 = std::sync::Arc::new(AtomicUsize::new(0));

            let (c1_cb, d1_cb) = (c1.clone(), d1.clone());
            let (c2_cb, d2_cb) = (c2.clone(), d2.clone());
            let id1 = calls
                .inbox
                .lock()
                .unwrap()
                .submit_tracked_reply(
                    async { Ok(vec![0, b'1']) },
                    move || {
                        c1_cb.fetch_add(1, Ordering::SeqCst);
                    },
                    move || {
                        d1_cb.fetch_add(1, Ordering::SeqCst);
                    },
                )
                .unwrap();
            let id2 = calls
                .inbox
                .lock()
                .unwrap()
                .submit_tracked_reply(
                    async { Ok(vec![0, b'2']) },
                    move || {
                        c2_cb.fetch_add(1, Ordering::SeqCst);
                    },
                    move || {
                        d2_cb.fetch_add(1, Ordering::SeqCst);
                    },
                )
                .unwrap();

            let calls_reactor = Arc::clone(&calls);
            let reactor = loom::thread::spawn(move || {
                let noop = futures::task::noop_waker();
                let mut cx = Context::from_waker(&noop);
                if let ReactorStep::SignalNeeded(epoch) = calls_reactor.poll_reactor_step(&mut cx) {
                    loom::thread::yield_now();
                    calls_reactor.mark_irq_signaled(epoch);
                }
            });

            let calls_vcpu = Arc::clone(&calls);
            let vcpu = loom::thread::spawn(move || {
                calls_vcpu.inbox.cancel_id(id1);
                loom::thread::yield_now();
                decode_ids(&calls_vcpu.poll_host_call().unwrap())
            });

            reactor.join().unwrap();
            let mut delivered = vcpu.join().unwrap();

            // Final settle pass after both threads join.
            let noop = futures::task::noop_waker();
            let mut cx = Context::from_waker(&noop);
            let _ = calls.poll_reactor_step(&mut cx);
            delivered.extend(decode_ids(&calls.poll_host_call().unwrap()));

            assert!(
                !delivered.contains(&id1),
                "cancelled id1 must never be delivered by AsyncHostCallPoll"
            );
            assert_eq!(delivered, vec![id2]);
            assert_eq!(
                (c1.load(Ordering::SeqCst), d1.load(Ordering::SeqCst)),
                (1, 0)
            );
            assert_eq!(
                (c2.load(Ordering::SeqCst), d2.load(Ordering::SeqCst)),
                (0, 1)
            );
            assert!(!calls.is_pending());
        });
    }

    #[test]
    fn loom_epoch_guard_never_suppresses_subsequent_batch_irq() {
        struct LoomWaker(std::sync::Arc<AtomicUsize>);
        impl PvIrqWaker for LoomWaker {
            fn signal_pv_irq(&self, _vcpu_id: usize, _vector: u8) -> bool {
                self.0.fetch_add(1, Ordering::SeqCst);
                true
            }
        }

        let mut builder = loom::model::Builder::new();
        builder.preemption_bound = Some(2);
        builder.check(|| {
            let calls = Arc::new(PendingCalls::default());
            calls.inbox.lock().unwrap().negotiated = true;
            let resignals = std::sync::Arc::new(AtomicUsize::new(0));
            calls.set_active_waker(Some(Arc::new(LoomWaker(resignals.clone()))));
            calls
                .inbox
                .lock()
                .unwrap()
                .submit_reply(async { vec![0, b'a'] })
                .unwrap();

            let noop = futures::task::noop_waker();
            let mut cx = Context::from_waker(&noop);
            let ReactorStep::SignalNeeded(epoch1) = calls.poll_reactor_step(&mut cx) else {
                panic!("batch 1 must request SignalNeeded");
            };

            let calls_reactor = Arc::clone(&calls);
            let reactor = loom::thread::spawn(move || {
                // Late `mark_irq_signaled` from batch 1 racing with vCPU 0 draining batch 1
                // and submitting batch 2!
                calls_reactor.mark_irq_signaled(epoch1);
                let noop = futures::task::noop_waker();
                let mut cx = Context::from_waker(&noop);
                calls_reactor.poll_reactor_step(&mut cx)
            });

            let calls_vcpu = Arc::clone(&calls);
            let vcpu = loom::thread::spawn(move || {
                let first = decode_ids(&calls_vcpu.poll_host_call().unwrap());
                assert_eq!(first, vec![1]);
                calls_vcpu
                    .inbox
                    .lock()
                    .unwrap()
                    .submit_reply(async { vec![0, b'b'] })
                    .unwrap()
            });

            let step2 = reactor.join().unwrap();
            let id2 = vcpu.join().unwrap();

            if !calls.inbox.lock().unwrap().ready_queue.is_empty() {
                assert!(
                    matches!(step2, ReactorStep::SignalNeeded(_)),
                    "late mark_irq_signaled(epoch1) suppressed 0xf4 for batch 2!"
                );
            } else {
                let noop = futures::task::noop_waker();
                let mut cx = Context::from_waker(&noop);
                assert!(matches!(
                    calls.poll_reactor_step(&mut cx),
                    ReactorStep::SignalNeeded(_)
                ));
            }
            assert_eq!(decode_ids(&calls.poll_host_call().unwrap()), vec![id2]);
            calls.set_active_waker(None);
            assert_eq!(resignals.load(Ordering::SeqCst), 0);
            assert!(!calls.is_pending());
        });
    }

    #[test]
    fn loom_in_flight_step_ignores_cancel_and_retires_once_unlocked() {
        let mut builder = loom::model::Builder::new();
        builder.preemption_bound = Some(2);
        builder.check(|| {
            let calls = Arc::new(PendingCalls::default());
            calls.inbox.lock().unwrap().negotiated = true;

            let cancelled = std::sync::Arc::new(AtomicUsize::new(0));
            let delivered = std::sync::Arc::new(AtomicUsize::new(0));
            let (c_cb, d_cb) = (cancelled.clone(), delivered.clone());
            let inbox_for_c = Arc::clone(&calls.inbox);
            let inbox_for_d = Arc::clone(&calls.inbox);

            let step_id = calls
                .inbox
                .lock()
                .unwrap()
                .submit_tracked_reply(
                    async { Ok(vec![0, b's']) },
                    move || {
                        // Must execute with `inbox` unlocked!
                        let _g = inbox_for_c.lock().unwrap();
                        c_cb.fetch_add(1, Ordering::SeqCst);
                    },
                    move || {
                        // Must execute with `inbox` unlocked!
                        let _g = inbox_for_d.lock().unwrap();
                        d_cb.fetch_add(1, Ordering::SeqCst);
                    },
                )
                .unwrap();

            let noop = futures::task::noop_waker();
            let mut cx = Context::from_waker(&noop);
            assert_eq!(
                calls.poll_batch(&mut cx).map(|r| r.unwrap()),
                Poll::Ready(Wake::Calls)
            );
            assert_eq!(decode_ids(&calls.take_batch()), vec![step_id]);

            let calls_a = Arc::clone(&calls);
            let t_a = loom::thread::spawn(move || {
                calls_a.inbox.cancel_id(step_id);
                loom::thread::yield_now();
                assert!(calls_a.poll_host_call().unwrap().is_empty());
            });

            let calls_b = Arc::clone(&calls);
            let t_b = loom::thread::spawn(move || {
                calls_b.delivered();
            });

            t_a.join().unwrap();
            t_b.join().unwrap();
            calls.clear();

            assert_eq!(cancelled.load(Ordering::SeqCst), 0);
            assert_eq!(delivered.load(Ordering::SeqCst), 1);
            assert!(!calls.is_pending());
        });
    }

    #[test]
    fn loom_reactor_failure_surfaces_err_to_poll_host_call_and_preserves_take_error() {
        let mut builder = loom::model::Builder::new();
        builder.preemption_bound = Some(2);
        builder.check(|| {
            let calls = Arc::new(PendingCalls::default());
            calls.inbox.lock().unwrap().negotiated = true;
            calls
                .inbox
                .lock()
                .unwrap()
                .submit_reply(async { vec![0; HOST_CALL_MAX + 1] })
                .unwrap();

            let calls_reactor = Arc::clone(&calls);
            let reactor = loom::thread::spawn(move || {
                let noop = futures::task::noop_waker();
                let mut cx = Context::from_waker(&noop);
                if let ReactorStep::SignalNeeded(epoch) = calls_reactor.poll_reactor_step(&mut cx) {
                    calls_reactor.mark_irq_signaled(epoch);
                }
            });

            let calls_vcpu = Arc::clone(&calls);
            let vcpu = loom::thread::spawn(move || calls_vcpu.poll_host_call());

            reactor.join().unwrap();
            let poll_res = vcpu.join().unwrap();
            match poll_res {
                Err(msg) => assert!(msg.contains("exceeds")),
                Ok(empty) => {
                    assert!(empty.is_empty());
                    assert!(calls.poll_host_call().unwrap_err().contains("exceeds"));
                }
            }
            let noop = futures::task::noop_waker();
            let mut cx = Context::from_waker(&noop);
            assert_eq!(calls.poll_reactor_step(&mut cx), ReactorStep::Pending);
            assert_eq!(
                calls.take_error().unwrap().kind(),
                std::io::ErrorKind::InvalidData
            );
            calls.clear();
        });
    }
}
