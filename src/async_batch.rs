// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

use std::sync::{Arc, Mutex};

use hyperlight_common::flatbuffer_wrappers::{
    ExternalValueSource,
    function_call::{FunctionCall, FunctionCallType},
    function_types::{Bytes, Value, ValueType},
};
use hyperlight_common::stream::{DEFAULT_WINDOW, Mux, Side};

use crate::{HostFunctionTable, async_calls, hostconsole, hostfs, hostnet};

pub(crate) const MAX_COUNT: usize = 64;

struct External<'a>(&'a [u8]);

impl ExternalValueSource for External<'_> {
    fn take_bytes(&mut self, length: usize) -> anyhow::Result<Vec<u8>> {
        anyhow::ensure!(length <= self.0.len(), "truncated batch argument");
        let (value, rest) = self.0.split_at(length);
        self.0 = rest;
        Ok(value.to_vec())
    }

    fn take_chunks(&mut self, length: usize) -> anyhow::Result<Vec<Bytes>> {
        Ok(vec![Bytes::from(self.take_bytes(length)?)])
    }

    fn finish(&mut self) -> anyhow::Result<()> {
        anyhow::ensure!(self.0.is_empty(), "trailing batch argument bytes");
        Ok(())
    }
}

enum Request {
    Host(String, Vec<u8>),
    Net(hostnet::AsyncRequest),
    Filesystem(hostfs::BatchOperation),
    Console(hostconsole::Request),
    Entropy(usize),
}

struct Batch {
    requests: Vec<Request>,
    cancelled: Vec<u64>,
}

fn take_u32(bytes: &mut &[u8]) -> anyhow::Result<usize> {
    anyhow::ensure!(bytes.len() >= 4, "truncated batch header");
    let (value, rest) = bytes.split_at(4);
    *bytes = rest;
    Ok(u32::from_le_bytes(value.try_into()?) as usize)
}

fn decode(mut bytes: &[u8], filesystem: &hostfs::BatchFunctions) -> anyhow::Result<Batch> {
    anyhow::ensure!(bytes.len() <= crate::HOST_CALL_MAX, "batch too large");
    anyhow::ensure!(take_u32(&mut bytes)? == 2, "unsupported batch version");
    let count = take_u32(&mut bytes)?;
    let cancel_count = take_u32(&mut bytes)?;
    anyhow::ensure!(
        count <= MAX_COUNT && cancel_count <= MAX_COUNT && count + cancel_count > 0,
        "invalid batch count"
    );
    let mut requests = Vec::with_capacity(count);
    for _ in 0..count {
        let length = take_u32(&mut bytes)?;
        let control = take_u32(&mut bytes)?;
        anyhow::ensure!(
            control <= length && length <= bytes.len(),
            "invalid batch length"
        );
        let (record, rest) = bytes.split_at(length);
        bytes = rest;
        let mut mux = Mux::new(Side::Host, DEFAULT_WINDOW);
        let call = FunctionCall::decode(
            &record[..control],
            &mut External(&record[control..]),
            &mut mux,
        )?;
        anyhow::ensure!(
            call.function_call_type() == FunctionCallType::Host
                && call.return_types.as_slice() == [ValueType::VecBytes],
            "invalid batch call type"
        );
        let params = call.parameters;
        let request = if call.function_name == "HostCall" {
            match params.as_slice() {
                [Value::String(name), Value::VecBytes(args)] => {
                    Request::Host(name.clone(), args.clone())
                }
                _ => anyhow::bail!("invalid batch HostCall arguments"),
            }
        } else if matches!(
            call.function_name.as_str(),
            "ReadStdin" | "HostWrite" | "HostWriteErr" | "ConsoleIsTerminal"
        ) {
            Request::Console(hostconsole::Request::decode(&call.function_name, params)?)
        } else if call.function_name == "GetRandomBytes" {
            match params.as_slice() {
                [Value::ULong(len)] if (1..=crate::RANDOM_BYTES_MAX).contains(len) => {
                    Request::Entropy(*len as usize)
                }
                _ => anyhow::bail!("invalid entropy request length"),
            }
        } else if let Some(prepare) = filesystem.get(call.function_name.as_str()) {
            Request::Filesystem(prepare(params)?)
        } else {
            Request::Net(hostnet::AsyncRequest::decode(&call.function_name, params)?)
        };
        requests.push(request);
    }
    anyhow::ensure!(
        bytes.len() == cancel_count * 8,
        "invalid cancellation records"
    );
    let mut cancelled = Vec::with_capacity(cancel_count);
    for bytes in bytes.as_chunks::<8>().0 {
        let id = u64::from_le_bytes(*bytes);
        anyhow::ensure!(
            id != 0 && !cancelled.contains(&id),
            "invalid cancellation ID"
        );
        cancelled.push(id);
    }
    Ok(Batch {
        requests,
        cancelled,
    })
}

pub(crate) struct HaltReport<'a> {
    pub ns: u64,
    pub flags: i32,
    pub status: i32,
    pub result: &'a [u8],
    pub batch: &'a [u8],
    pub ids: Vec<u64>,
}

impl<'a> HaltReport<'a> {
    pub fn decode(mut bytes: &'a [u8]) -> anyhow::Result<Self> {
        anyhow::ensure!(bytes.len() <= crate::HOST_CALL_MAX, "halt report too large");
        anyhow::ensure!(
            take_u32(&mut bytes)? == 1,
            "unsupported halt report version"
        );
        anyhow::ensure!(bytes.len() >= 8, "truncated halt deadline");
        let ns = u64::from_le_bytes(bytes[..8].try_into()?);
        bytes = &bytes[8..];
        let flags = take_u32(&mut bytes)? as i32;
        let status = take_u32(&mut bytes)? as i32;
        anyhow::ensure!(
            flags == 0 || flags == crate::YIELD_CALL_STARTED || flags == crate::YIELD_CALL_DONE,
            "invalid halt flags"
        );
        let result_len = take_u32(&mut bytes)?;
        let batch_len = take_u32(&mut bytes)?;
        let count = take_u32(&mut bytes)?;
        anyhow::ensure!(
            count <= MAX_COUNT
                && result_len <= bytes.len()
                && batch_len <= bytes.len() - result_len
                && bytes.len() - result_len - batch_len == count * 8,
            "invalid halt report lengths"
        );
        anyhow::ensure!(
            flags == crate::YIELD_CALL_DONE || (result_len == 0 && status == 0),
            "result without call completion"
        );
        let (result, rest) = bytes.split_at(result_len);
        let (batch, ids) = rest.split_at(batch_len);
        if batch.is_empty() {
            anyhow::ensure!(count == 0, "IDs without submissions");
        } else {
            anyhow::ensure!(
                batch.len() >= 12 && u32::from_le_bytes(batch[4..8].try_into()?) as usize == count,
                "submission ID count mismatch"
            );
        }
        let ids = ids
            .as_chunks::<8>()
            .0
            .iter()
            .map(|id| u64::from_le_bytes(*id))
            .collect();
        Ok(Self {
            ns,
            flags,
            status,
            result,
            batch,
            ids,
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn submit(
    bytes: &[u8],
    table: &HostFunctionTable,
    net: &Arc<hostnet::Net>,
    inbox: &Arc<Mutex<async_calls::Inbox>>,
    filesystem: &hostfs::BatchFunctions,
    console: &Arc<crate::Console>,
    profile: &Arc<crate::profile::Profile>,
    yielding: bool,
) -> anyhow::Result<Vec<u8>> {
    // Validate the entire batch and reserve capacity before any side effect.
    let Batch {
        requests,
        cancelled,
    } = decode(bytes, filesystem)?;
    {
        let mut inbox = inbox.lock().unwrap();
        inbox
            .check_capacity_after_cancel(requests.len(), &cancelled)
            .map_err(anyhow::Error::msg)?;
        for id in cancelled {
            inbox.cancel(id);
        }
    }
    let mut ids = Vec::with_capacity(requests.len() * 12);
    for request in requests {
        let network = matches!(request, Request::Net(_));
        let reply = match request {
            Request::Host(name, args) => crate::dispatch_host_call(table, inbox, &name, &args),
            Request::Net(request) => match request {
                hostnet::AsyncRequest::Socket(_) => net.async_reply(request, inbox, profile),
                _ => profile.time(request.profile_label(), || {
                    net.async_reply(request, inbox, profile)
                }),
            },
            Request::Filesystem(operation) => {
                let id = inbox
                    .lock()
                    .unwrap()
                    .submit_fallible_reply(operation)
                    .map_err(anyhow::Error::msg)?;
                ids.extend_from_slice(&id.to_le_bytes());
                ids.extend_from_slice(&0i32.to_le_bytes());
                continue;
            }
            Request::Console(request) => {
                let id = request.submit(console, inbox, profile)?;
                ids.extend_from_slice(&id.to_le_bytes());
                ids.extend_from_slice(&0i32.to_le_bytes());
                continue;
            }
            Request::Entropy(len) => {
                let profile = profile.clone();
                let id = inbox
                    .lock()
                    .unwrap()
                    .submit_fallible_reply(async move {
                        tokio::task::spawn_blocking(move || {
                            profile.time("batch GetRandomBytes", || {
                                let mut reply = vec![crate::HOST_CALL_OK; len + 1];
                                getrandom::fill(&mut reply[1..]).map_err(std::io::Error::other)?;
                                Ok(reply)
                            })
                        })
                        .await
                        .map_err(std::io::Error::other)?
                    })
                    .map_err(anyhow::Error::msg)?;
                ids.extend_from_slice(&id.to_le_bytes());
                ids.extend_from_slice(&0i32.to_le_bytes());
                continue;
            }
        };
        if !yielding && network && reply.len() == 5 && reply[0] == 0 {
            ids.extend_from_slice(&0u64.to_le_bytes());
            ids.extend_from_slice(&reply[1..]);
            continue;
        }
        let id = if reply.first() == Some(&2) {
            anyhow::ensure!(reply.len() == 9, "invalid pending batch reply");
            u64::from_le_bytes(reply[1..].try_into()?)
        } else {
            inbox
                .lock()
                .unwrap()
                .submit_reply(async move { reply })
                .map_err(anyhow::Error::msg)?
        };
        ids.extend_from_slice(&id.to_le_bytes());
        ids.extend_from_slice(&0i32.to_le_bytes());
    }
    Ok(ids)
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;

    #[test]
    fn halt_report_validates_lengths_flags_and_submission_ids() {
        let payload = batch(vec![record("net_wait_async")], &[]);
        let mut bytes = 1u32.to_le_bytes().to_vec();
        bytes.extend_from_slice(&123u64.to_le_bytes());
        bytes.extend_from_slice(&crate::YIELD_CALL_DONE.to_le_bytes());
        bytes.extend_from_slice(&7i32.to_le_bytes());
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(b"abc");
        bytes.extend_from_slice(&payload);
        bytes.extend_from_slice(&(async_calls::GUEST_ID_BIT + 1).to_le_bytes());
        let report = HaltReport::decode(&bytes).unwrap();
        assert_eq!(
            (report.ns, report.flags, report.status),
            (123, crate::YIELD_CALL_DONE, 7)
        );
        assert_eq!(report.result, b"abc");
        assert_eq!(report.batch, payload);
        assert_eq!(report.ids, vec![async_calls::GUEST_ID_BIT + 1]);
        for end in 0..bytes.len() {
            assert!(HaltReport::decode(&bytes[..end]).is_err());
        }
        for (offset, value) in [
            (0, 2),
            (12, 0),
            (12, 3),
            (20, u32::MAX),
            (24, u32::MAX),
            (28, 0),
            (28, 65),
        ] {
            let mut bad = bytes.clone();
            bad[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
            assert!(HaltReport::decode(&bad).is_err());
        }
        bytes.push(0);
        assert!(HaltReport::decode(&bytes).is_err());
    }

    fn record_with_params(name: &str, params: Vec<Value>) -> Vec<u8> {
        use hyperlight_common::flatbuffer_wrappers::function_types::Values;
        use hyperlight_common::transport::PendingMessage;

        let call = FunctionCall::new(
            name.into(),
            Values::from_vec(params),
            FunctionCallType::Host,
            &[ValueType::VecBytes],
        );
        let mut mux = Mux::new(Side::Guest, DEFAULT_WINDOW);
        let mut buffer = Vec::new();
        let pending = PendingMessage::new_call(call, 1, &mut mux).unwrap();
        let message = pending.encode(&mut buffer).unwrap();
        let control_len = message.control().len();
        let payload: Vec<_> = message
            .control()
            .iter()
            .copied()
            .chain(message.external_chunks().flatten().copied())
            .collect();
        drop(message);
        let _ = pending.settle(Ok(()));
        let mut record = (payload.len() as u32).to_le_bytes().to_vec();
        record.extend_from_slice(&(control_len as u32).to_le_bytes());
        record.extend_from_slice(&payload);
        record
    }

    fn record(name: &str) -> Vec<u8> {
        record_with_params(name, vec![])
    }

    fn batch(records: Vec<Vec<u8>>, cancelled: &[u64]) -> Vec<u8> {
        let mut bytes = 2u32.to_le_bytes().to_vec();
        bytes.extend_from_slice(&(records.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&(cancelled.len() as u32).to_le_bytes());
        for record in records {
            bytes.extend(record);
        }
        for id in cancelled {
            bytes.extend_from_slice(&id.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn malformed_or_unapproved_requests_do_not_partially_submit() {
        let table = Arc::default();
        let net = Arc::new(hostnet::Net::disabled());
        let inbox = Arc::new(Mutex::new(async_calls::Inbox::default()));
        inbox.lock().unwrap().negotiated = true;
        let mut batch = batch(vec![record("net_wait_async"), record("net_close")], &[]);
        assert!(
            submit(
                &batch,
                &table,
                &net,
                &inbox,
                &hostfs::BatchFunctions::new(),
                &Arc::new(crate::Console::new(1024, false, false)),
                &crate::profile::Profile::new(),
                false
            )
            .is_err()
        );
        assert!(!inbox.lock().unwrap().is_pending());
        batch.truncate(batch.len() - 1);
        assert!(decode(&batch, &hostfs::BatchFunctions::new()).is_err());
    }

    #[test]
    fn yielding_batches_turn_immediate_network_results_into_completions() {
        let table = Arc::default();
        let net = Arc::new(hostnet::Net::disabled());
        let filesystem = hostfs::BatchFunctions::new();
        let profile = crate::profile::Profile::new();
        let batch = batch(vec![record("net_wait_async")], &[]);
        for yielding in [false, true] {
            let inbox = Arc::new(Mutex::new(async_calls::Inbox::default()));
            inbox.lock().unwrap().negotiated = true;
            let reply = submit(
                &batch,
                &table,
                &net,
                &inbox,
                &filesystem,
                &Arc::new(crate::Console::new(1024, false, false)),
                &profile,
                yielding,
            )
            .unwrap();
            assert_eq!(reply.len(), 12);
            let id = u64::from_le_bytes(reply[..8].try_into().unwrap());
            assert_eq!(id != 0, yielding);
            assert_eq!(inbox.lock().unwrap().is_pending(), yielding);
        }
    }

    #[test]
    fn batch_capacity_is_checked_before_submission() {
        let table = Arc::default();
        let net = Arc::new(hostnet::Net::disabled());
        let inbox = Arc::new(Mutex::new(async_calls::Inbox::default()));
        inbox.lock().unwrap().negotiated = true;
        for _ in 0..1023 {
            inbox
                .lock()
                .unwrap()
                .submit_reply(std::future::pending())
                .unwrap();
        }
        let batch = batch(
            vec![record("net_wait_async"), record("net_wait_async")],
            &[],
        );
        assert!(
            submit(
                &batch,
                &table,
                &net,
                &inbox,
                &hostfs::BatchFunctions::new(),
                &Arc::new(crate::Console::new(1024, false, false)),
                &crate::profile::Profile::new(),
                false
            )
            .is_err()
        );
        assert!(inbox.lock().unwrap().check_capacity(1).is_ok());
    }

    #[tokio::test]
    async fn sync_calls_are_lazy_and_cancelled_before_polling() {
        use futures::{FutureExt, future::poll_fn};
        use std::sync::atomic::{AtomicUsize, Ordering};

        let called = Arc::new(AtomicUsize::new(0));
        let seen = called.clone();
        let table = Arc::new(std::collections::BTreeMap::from([(
            "sync".into(),
            crate::RegisteredHostFunction::Sync(Arc::new(move |_| {
                seen.fetch_add(1, Ordering::Relaxed);
                Ok("done".into())
            })),
        )]));
        let mut engine = async_calls::PendingCalls::default();
        engine.inbox.lock().unwrap().negotiated = true;
        let net = Arc::new(hostnet::Net::disabled());
        let filesystem = hostfs::BatchFunctions::new();
        let console = Arc::new(crate::Console::new(1024, false, false));
        let profile = crate::profile::Profile::new();
        let request = || {
            record_with_params(
                "HostCall",
                vec![Value::String("sync".into()), Value::VecBytes(vec![])],
            )
        };
        let ids = submit(
            &batch(vec![request()], &[]),
            &table,
            &net,
            &engine.inbox,
            &filesystem,
            &console,
            &profile,
            true,
        )
        .unwrap();
        let id = u64::from_le_bytes(ids[..8].try_into().unwrap());
        assert_eq!(called.load(Ordering::Relaxed), 0);
        let reply = submit(
            &batch(vec![], &[id]),
            &table,
            &net,
            &engine.inbox,
            &filesystem,
            &console,
            &profile,
            true,
        )
        .unwrap();
        assert!(reply.is_empty());
        assert!(poll_fn(|cx| engine.poll_batch(cx)).now_or_never().is_none());
        assert_eq!(called.load(Ordering::Relaxed), 0);
        submit(
            &batch(vec![request()], &[]),
            &table,
            &net,
            &engine.inbox,
            &filesystem,
            &console,
            &profile,
            true,
        )
        .unwrap();
        assert_eq!(
            poll_fn(|cx| engine.poll_batch(cx)).await.unwrap(),
            async_calls::Wake::Calls
        );
        assert_eq!(called.load(Ordering::Relaxed), 1);
        assert!(engine.take_batch().ends_with(b"\0done"));
    }

    #[test]
    fn cancellations_are_validated_before_effects_and_release_batch_capacity() {
        let table = Arc::default();
        let net = Arc::new(hostnet::Net::disabled());
        let inbox = Arc::new(Mutex::new(async_calls::Inbox::default()));
        let filesystem = hostfs::BatchFunctions::new();
        let console = Arc::new(crate::Console::new(1024, false, false));
        let profile = crate::profile::Profile::new();
        inbox.lock().unwrap().negotiated = true;
        let mut ids = vec![];
        for _ in 0..1024 {
            ids.push(
                inbox
                    .lock()
                    .unwrap()
                    .submit_reply(std::future::pending())
                    .unwrap(),
            );
        }
        for bad in [
            batch(vec![record("net_close")], &[ids[0]]),
            batch(vec![], &[ids[0], ids[0]]),
            batch(vec![], &[0]),
        ] {
            assert!(
                submit(
                    &bad,
                    &table,
                    &net,
                    &inbox,
                    &filesystem,
                    &console,
                    &profile,
                    true,
                )
                .is_err()
            );
            assert!(inbox.lock().unwrap().check_capacity(1).is_err());
        }
        submit(
            &batch(vec![record("net_wait_async")], &ids[..64]),
            &table,
            &net,
            &inbox,
            &filesystem,
            &console,
            &profile,
            true,
        )
        .unwrap();
        assert!(inbox.lock().unwrap().check_capacity(63).is_ok());
        assert!(inbox.lock().unwrap().check_capacity(64).is_err());
    }

    #[tokio::test]
    async fn platform_queries_return_typed_completions() {
        use futures::future::poll_fn;

        let mut engine = async_calls::PendingCalls::default();
        engine.inbox.lock().unwrap().negotiated = true;
        let requests = batch(
            vec![
                record_with_params("ConsoleIsTerminal", vec![Value::Int(1)]),
                record_with_params("GetRandomBytes", vec![Value::ULong(256)]),
                record_with_params("GetRandomBytes", vec![Value::ULong(256)]),
            ],
            &[],
        );
        let ids = submit(
            &requests,
            &Arc::default(),
            &Arc::new(hostnet::Net::disabled()),
            &engine.inbox,
            &hostfs::BatchFunctions::new(),
            &Arc::new(crate::Console::new(1024, false, false)),
            &crate::profile::Profile::new(),
            true,
        )
        .unwrap();
        let mut replies = std::collections::BTreeMap::new();
        while engine.is_pending() {
            poll_fn(|cx| engine.poll_batch(cx)).await.unwrap();
            let bytes = engine.take_batch();
            let mut remaining = &bytes[8..];
            while !remaining.is_empty() {
                let id = u64::from_le_bytes(remaining[..8].try_into().unwrap());
                remaining = &remaining[8..];
                let len = take_u32(&mut remaining).unwrap();
                replies.insert(id, remaining[..len].to_vec());
                remaining = &remaining[len..];
            }
            engine.delivered();
        }
        let ids: Vec<_> = ids
            .as_chunks::<12>()
            .0
            .iter()
            .map(|id| u64::from_le_bytes(id[..8].try_into().unwrap()))
            .collect();
        assert_eq!(replies[&ids[0]], vec![0; 5]);
        for id in &ids[1..] {
            assert_eq!(replies[id].len(), 257);
            assert_eq!(replies[id][0], crate::HOST_CALL_OK);
        }
        assert_ne!(replies[&ids[1]], replies[&ids[2]]);
        for params in [vec![], vec![Value::ULong(4097)]] {
            assert!(
                decode(
                    &batch(vec![record_with_params("GetRandomBytes", params)], &[]),
                    &hostfs::BatchFunctions::new(),
                )
                .is_err()
            );
        }
    }

    // ── Untrusted HaltReport & AsyncHostCallBatch wire-decoder proofs ────

    fn encode_halt_report(
        version: u32,
        ns: u64,
        flags: i32,
        status: i32,
        result: &[u8],
        batch_bytes: &[u8],
        ids: &[u64],
    ) -> Vec<u8> {
        let mut out = Vec::with_capacity(32 + result.len() + batch_bytes.len() + ids.len() * 8);
        out.extend_from_slice(&version.to_le_bytes());
        out.extend_from_slice(&ns.to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&status.to_le_bytes());
        out.extend_from_slice(&(result.len() as u32).to_le_bytes());
        out.extend_from_slice(&(batch_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&(ids.len() as u32).to_le_bytes());
        out.extend_from_slice(result);
        out.extend_from_slice(batch_bytes);
        for id in ids {
            out.extend_from_slice(&id.to_le_bytes());
        }
        out
    }

    proptest::proptest! {
        #[test]
        fn proptest_halt_report_decode_never_panics_and_enforces_invariants(
            raw in proptest::collection::vec(proptest::num::u8::ANY, 0..512),
            version in proptest::prop_oneof![proptest::strategy::Just(1u32), proptest::num::u32::ANY],
            ns in proptest::num::u64::ANY,
            flags in proptest::prop_oneof![
                proptest::strategy::Just(0i32),
                proptest::strategy::Just(crate::YIELD_CALL_STARTED),
                proptest::strategy::Just(crate::YIELD_CALL_DONE),
                proptest::num::i32::ANY,
            ],
            status in proptest::num::i32::ANY,
            rlen in proptest::prop_oneof![0u32..64, proptest::num::u32::ANY],
            blen in proptest::prop_oneof![0u32..64, proptest::num::u32::ANY],
            cnt in proptest::prop_oneof![0u32..70, proptest::num::u32::ANY],
        ) {
            for candidate in [
                raw.clone(),
                {
                    let mut hdr = Vec::with_capacity(32 + raw.len());
                    hdr.extend_from_slice(&version.to_le_bytes());
                    hdr.extend_from_slice(&ns.to_le_bytes());
                    hdr.extend_from_slice(&flags.to_le_bytes());
                    hdr.extend_from_slice(&status.to_le_bytes());
                    hdr.extend_from_slice(&rlen.to_le_bytes());
                    hdr.extend_from_slice(&blen.to_le_bytes());
                    hdr.extend_from_slice(&cnt.to_le_bytes());
                    hdr.extend_from_slice(&raw);
                    hdr
                },
            ] {
                if let Ok(rep) = HaltReport::decode(&candidate) {
                    proptest::prop_assert!(candidate.len() <= crate::HOST_CALL_MAX);
                    proptest::prop_assert!(
                        rep.flags == 0
                            || rep.flags == crate::YIELD_CALL_STARTED
                            || rep.flags == crate::YIELD_CALL_DONE
                    );
                    if rep.flags != crate::YIELD_CALL_DONE {
                        proptest::prop_assert!(rep.result.is_empty());
                        proptest::prop_assert_eq!(rep.status, 0);
                    }
                    if rep.batch.is_empty() {
                        proptest::prop_assert!(rep.ids.is_empty());
                    } else {
                        proptest::prop_assert!(rep.batch.len() >= 12);
                        let sub_cnt =
                            u32::from_le_bytes(rep.batch[4..8].try_into().unwrap()) as usize;
                        proptest::prop_assert_eq!(sub_cnt, rep.ids.len());
                    }
                    proptest::prop_assert!(rep.ids.len() <= MAX_COUNT);
                    proptest::prop_assert_eq!(
                        32 + rep.result.len() + rep.batch.len() + rep.ids.len() * 8,
                        candidate.len()
                    );
                }
            }
        }

        #[test]
        fn proptest_valid_halt_reports_round_trip(
            ns in proptest::num::u64::ANY,
            flag_idx in 0usize..3,
            status in proptest::num::i32::ANY,
            result in proptest::collection::vec(proptest::num::u8::ANY, 0..64),
            sub_count in 0usize..8,
        ) {
            let flags = [0, crate::YIELD_CALL_STARTED, crate::YIELD_CALL_DONE][flag_idx];
            let eff_status = if flags == crate::YIELD_CALL_DONE { status } else { 0 };
            let eff_result: &[u8] = if flags == crate::YIELD_CALL_DONE { &result } else { &[] };
            let records: Vec<Vec<u8>> = (0..sub_count)
                .map(|_| record("net_wait_async"))
                .collect();
            let batch_bytes = if sub_count == 0 {
                Vec::new()
            } else {
                batch(records, &[])
            };
            let ids: Vec<u64> = (0..sub_count)
                .map(|i| async_calls::GUEST_ID_BIT + 1 + i as u64)
                .collect();

            let encoded = encode_halt_report(1, ns, flags, eff_status, eff_result, &batch_bytes, &ids);
            let decoded = HaltReport::decode(&encoded).unwrap();
            proptest::prop_assert_eq!(decoded.ns, ns);
            proptest::prop_assert_eq!(decoded.flags, flags);
            proptest::prop_assert_eq!(decoded.status, eff_status);
            proptest::prop_assert_eq!(decoded.result, eff_result);
            proptest::prop_assert_eq!(decoded.batch, batch_bytes.as_slice());
            proptest::prop_assert_eq!(decoded.ids, ids);
        }

        #[test]
        fn proptest_submit_is_all_or_nothing_on_invalid_batches(
            raw in proptest::collection::vec(proptest::num::u8::ANY, 0..256),
            dup_cancel in 1u64..8,
        ) {
            let table = HostFunctionTable::default();
            let net = Arc::new(hostnet::Net::disabled());
            let fs = hostfs::BatchFunctions::new();
            let console = Arc::new(crate::Console::default());
            let profile = crate::profile::Profile::new();
            let inbox = Arc::new(Mutex::new(async_calls::Inbox::default()));
            inbox.lock().unwrap().negotiated = true;
            let pre_id = inbox
                .lock()
                .unwrap()
                .submit_reply(std::future::pending())
                .unwrap();

            // Duplicate or zero cancellation IDs must fail before cancelling `pre_id`.
            let bad_dup = batch(vec![record("net_wait_async")], &[pre_id, dup_cancel, pre_id]);
            let bad_zero = batch(vec![record("net_wait_async")], &[pre_id, 0]);
            for candidate in [&raw[..], &bad_dup[..], &bad_zero[..]] {
                if submit(
                    candidate,
                    &table,
                    &net,
                    &inbox,
                    &fs,
                    &console,
                    &profile,
                    false,
                )
                .is_err()
                {
                    proptest::prop_assert!(inbox.lock().unwrap().is_pending());
                }
            }
        }
    }

    #[cfg(kani)]
    mod kani_proofs {
        use super::*;

        #[kani::proof]
        #[kani::unwind(9)]
        fn kani_halt_report_decode_bounded_slice() {
            let buf: [u8; 64] = kani::any();
            let len: usize = kani::any();
            kani::assume(len <= buf.len());
            let slice = &buf[..len];
            if let Ok(rep) = HaltReport::decode(slice) {
                assert!(
                    rep.flags == 0
                        || rep.flags == crate::YIELD_CALL_STARTED
                        || rep.flags == crate::YIELD_CALL_DONE
                );
                assert_eq!(
                    32 + rep.result.len() + rep.batch.len() + rep.ids.len() * 8,
                    len
                );
            }
        }

        #[kani::proof]
        fn kani_external_value_source_partition() {
            let buf: [u8; 16] = kani::any();
            let a: usize = kani::any();
            let b: usize = kani::any();
            let mut ext = External(&buf);
            if let (Ok(va), Ok(vb)) = (ext.take_bytes(a), ext.take_bytes(b)) {
                if ext.finish().is_ok() {
                    assert_eq!(va.len() + vb.len(), buf.len());
                }
            }
        }
    }
}
