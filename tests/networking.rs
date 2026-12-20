// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.
mod common;

use common::{UNUSED_PORT, host_ip, net_probe, require_rootfs};
use hyperlight_unikraft::{
    AllowList, AppSandbox, BlockList, Destination, Filter, ListenPorts, NetworkFilter,
    NetworkPolicy, SandboxBuilder,
};

/// Networking disabled by default — guest socket calls fail because
/// every socket() is refused with EACCES, as a policy refuses a destination.
#[tokio::test]
async fn net_policy_disabled_by_default() {
    let rootfs = require_rootfs("python");
    let mut sandbox = SandboxBuilder::from_initrd(rootfs)
        .scratch_mb(256)
        .boot()
        .unwrap();
    sandbox.run(SOCKET_PROBE).await.unwrap();
    let output = sandbox.drain_output();
    assert!(
        output.contains("socket: errno 13"),
        "expected socket creation to fail with EACCES when networking is disabled, got: {output:?}",
    );
}

/// Prints whether a socket can be made, and its errno when it cannot.
const SOCKET_PROBE: &str = r#"
import socket
try:
    socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    print('socket: ok')
except OSError as e:
    print('socket: errno', e.errno)
"#;

#[tokio::test]
async fn nonblocking_udp_sends_do_not_require_cached_writability() {
    let peer = std::net::UdpSocket::bind(("127.0.0.1", 0)).unwrap();
    peer.set_read_timeout(Some(std::time::Duration::from_secs(2)))
        .unwrap();
    let port = peer.local_addr().unwrap().port();
    let mut sandbox = SandboxBuilder::from_initrd(require_rootfs("python"))
        .scratch_mb(256)
        .network(NetworkPolicy::AllowAll)
        .echo_output(false)
        .boot()
        .unwrap();
    sandbox
        .run(format!(
            r#"
import socket
for i in range(8):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setblocking(False)
    assert s.sendto(b'first', ('127.0.0.1', {port})) == 5
    s.connect(('127.0.0.1', {port}))
    assert s.send(b'next') == 4
    s.close()
"#
        ))
        .await
        .unwrap();
    let mut buf = [0; 16];
    for _ in 0..8 {
        let (len, _) = peer.recv_from(&mut buf).unwrap();
        assert_eq!(&buf[..len], b"first");
        let (len, _) = peer.recv_from(&mut buf).unwrap();
        assert_eq!(&buf[..len], b"next");
    }
}

#[tokio::test]
async fn snapshot_does_not_replay_an_unfinished_socket_option() {
    let mut original = SandboxBuilder::from_initrd(require_rootfs("python"))
        .scratch_mb(256)
        .network(NetworkPolicy::AllowAll)
        .listen_ports(ListenPorts::all())
        .boot()
        .unwrap();
    original
        .run(
            "import socket\ns = socket.socket()\n\
         s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 0)",
        )
        .await
        .unwrap();
    original
        .submit(
            "try:\n    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n\
         except OSError as e:\n    print('option interrupted', e.errno)\n\
         print('option', s.getsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR))",
        )
        .unwrap();
    let snapshot = original.snapshot().unwrap();
    drop(original);
    let mut restored = SandboxBuilder::from_snapshot(snapshot)
        .network(NetworkPolicy::AllowAll)
        .listen_ports(ListenPorts::all())
        .boot()
        .unwrap();
    loop {
        match restored.step().await.unwrap() {
            hyperlight_unikraft::Yield::CallDone => break,
            hyperlight_unikraft::Yield::Blocked { .. } => {}
            other => panic!("unexpected restore result: {other:?}"),
        }
    }
    let output = restored.drain_output();
    assert!(output.contains("option interrupted 4"), "{output}");
    assert!(output.contains("option 0"), "{output}");
}

#[tokio::test]
async fn snapshot_of_pending_close_does_not_recreate_listener() {
    let mut sandbox = SandboxBuilder::from_initrd(require_rootfs("python"))
        .scratch_mb(256)
        .network(NetworkPolicy::AllowAll)
        .listen_ports(ListenPorts::all())
        .echo_output(false)
        .boot()
        .unwrap();
    sandbox.run("import socket\ns = socket.socket(); s.bind(('127.0.0.1', 0)); s.listen(1)\nprint(s.getsockname()[1])").await.unwrap();
    let port = sandbox.drain_output().trim().parse::<u16>().unwrap();
    assert!(sandbox.listen_addr(port).is_some());
    sandbox.submit("s.close()").unwrap();
    let snapshot = sandbox.snapshot().unwrap();
    drop(sandbox);
    let mut restored = SandboxBuilder::from_snapshot(snapshot)
        .network(NetworkPolicy::AllowAll)
        .listen_ports(ListenPorts::all())
        .echo_output(false)
        .boot()
        .unwrap();
    assert!(restored.listen_addr(port).is_none());
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        loop {
            match restored.step().await.unwrap() {
                hyperlight_unikraft::Yield::CallDone => break,
                hyperlight_unikraft::Yield::Blocked { .. } => {}
                other => panic!("unexpected restore result: {other:?}"),
            }
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn socket_batches_preserve_concurrent_receives_and_setup_results() {
    let mut sandbox = SandboxBuilder::from_initrd(require_rootfs("python"))
        .scratch_mb(256)
        .network(NetworkPolicy::AllowAll)
        .listen_ports(ListenPorts::all())
        .profile(true)
        .boot()
        .unwrap();
    sandbox.profile().reset();
    sandbox
        .run(
            r#"
import socket, threading
listener = socket.socket()
listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
listener.bind(('127.0.0.1', 0))
listener.listen(4)
port = listener.getsockname()[1]
errors = []
def client(value):
    try:
        with socket.create_connection(('127.0.0.1', port)) as s:
            assert s.getpeername()[1] == port
            assert s.getsockopt(socket.SOL_SOCKET, socket.SO_TYPE) == socket.SOCK_STREAM
            s.sendall(bytes([value]) * 150000)
            s.shutdown(socket.SHUT_WR)
    except BaseException as e:
        errors.append(str(e))
def receive(s):
    try:
        with s:
            data = bytearray()
            while True:
                chunk = s.recv(65536)
                if not chunk: break
                data.extend(chunk)
            assert len(data) == 150000, len(data)
            assert data == bytes([data[0]]) * 150000
            results.append(data[0])
    except BaseException as e:
        errors.append(str(e))
results = []
clients = [threading.Thread(target=client, args=(value,)) for value in (65, 66, 67, 68)]
for t in clients: t.start()
readers = []
for _ in clients:
    connection, _ = listener.accept()
    t = threading.Thread(target=receive, args=(connection,))
    t.start()
    readers.append(t)
for t in clients + readers: t.join()
listener.close()
u_rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
u_rx.bind(('127.0.0.1', 0))
u_port = u_rx.getsockname()[1]
u_tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
for tag in (b'u0', b'u1', b'u2', b'u3'):
    u_tx.sendto(tag, ('127.0.0.1', u_port))
    assert u_rx.recv(16) == tag
u_tx.close()
u_rx.close()
assert not errors, errors
assert sorted(results) == [65, 66, 67, 68], results
print('socket batches ok')
"#,
        )
        .await
        .unwrap();
    assert!(sandbox.drain_output().contains("socket batches ok"));
    let report = sandbox.profile().report();
    assert!(
        report.contains("host net_stream_ring_bind "),
        "TCP streams must bind HostSockRing:\n{report}"
    );
    for name in [
        "net_socket",
        "net_bind",
        "net_listen",
        "net_accept",
        "net_recvfrom",
        "net_shutdown",
        "net_getsockname",
        "net_getpeername",
        "net_getsockopt",
        "net_setsockopt",
        "net_close",
        "net_poll",
    ] {
        assert!(
            report.contains(&format!("batch {name} ")),
            "{name}: {report}"
        );
        assert!(
            !report.contains(&format!("host {name} ")),
            "{name}: {report}"
        );
    }
    assert!(report.contains("batch net_wait_async "), "{report}");
    assert!(!report.contains("host net_wait_async "), "{report}");
}

/// The net_* host functions exist on every path, so a snapshot saved under
/// a policy restores without one: the restore is accepted and the guest
/// simply has no network.
#[tokio::test]
async fn snapshot_under_a_policy_restores_without_one() {
    let dir = common::temp_dir("net-then-none");
    let snap = dir.path().join("snap");
    let mut sandbox = SandboxBuilder::from_initrd(require_rootfs("python"))
        .scratch_mb(256)
        .network(NetworkPolicy::AllowAll)
        .boot()
        .unwrap();
    sandbox.run(SOCKET_PROBE).await.unwrap();
    assert!(sandbox.drain_output().contains("socket: ok"));
    sandbox.snapshot_to(&snap).unwrap();
    drop(sandbox);

    let mut sandbox = SandboxBuilder::from_snapshot_dir(&snap)
        .unwrap()
        .boot()
        .unwrap();
    sandbox.run(SOCKET_PROBE).await.unwrap();
    let output = sandbox.drain_output();
    assert!(
        output.contains("socket: errno 13"),
        "expected no network after a restore without a policy, got: {output:?}",
    );
}

/// And the other way round: a warm snapshot saved without a policy gets
/// the network the restore names.
#[tokio::test]
async fn snapshot_without_a_policy_restores_under_one() {
    let dir = common::temp_dir("none-then-net");
    let snap = dir.path().join("snap");
    let mut sandbox = SandboxBuilder::from_initrd(require_rootfs("python"))
        .scratch_mb(256)
        .boot()
        .unwrap();
    sandbox.snapshot_to(&snap).unwrap();
    drop(sandbox);

    let mut sandbox = SandboxBuilder::from_snapshot_dir(&snap)
        .unwrap()
        .network(NetworkPolicy::AllowAll)
        .boot()
        .unwrap();
    sandbox.run(SOCKET_PROBE).await.unwrap();
    let output = sandbox.drain_output();
    assert!(
        output.contains("socket: ok"),
        "expected the network given at restore, got: {output:?}",
    );
}

/// AllowAll blocks link-local addresses (cloud metadata service).
#[tokio::test]
async fn net_policy_allowall_blocks_link_local() {
    let output = net_probe(Some(NetworkPolicy::AllowAll), None, "169.254.169.254", 80).await;
    assert!(
        output.contains("TCP_BLOCKED"),
        "expected link-local 169.254.169.254 to be TCP-blocked even with AllowAll, got: {output:?}",
    );
    assert!(
        output.contains("UDP_BLOCKED"),
        "expected link-local 169.254.169.254 to be UDP-blocked even with AllowAll, got: {output:?}",
    );
}

/// AllowAll permits loopback — needed for intra-guest server+client
/// patterns.  In the hostsock model all guest sockets are host sockets,
/// so blocking loopback would prevent guest-internal networking.
/// AllowList/BlockList still block loopback (defense in depth).
#[tokio::test]
async fn net_policy_allowall_permits_loopback() {
    let output = net_probe(
        Some(NetworkPolicy::AllowAll),
        None,
        "127.0.0.1",
        UNUSED_PORT,
    )
    .await;
    // Loopback should pass the policy check.  TCP gives ECONNREFUSED
    // (nothing listening), not EACCES.  UDP sendto succeeds.
    assert!(
        !output.contains("TCP_BLOCKED"),
        "expected loopback 127.0.0.1 to be TCP-permitted by AllowAll, got: {output:?}",
    );
    assert!(
        !output.contains("UDP_BLOCKED"),
        "expected loopback 127.0.0.1 to be UDP-permitted by AllowAll, got: {output:?}",
    );
}

/// AllowList permits connections to a listed IP.
///
/// Uses the host's own IP on a non-listening port — the kernel RSTs
/// immediately (ECONNREFUSED), proving the policy check passed without
/// waiting for a remote TCP handshake.
#[tokio::test]
async fn net_policy_allowlist_permits() {
    let ip = host_ip();
    let al = AllowList::from_hosts(&[ip.as_str()]).unwrap();
    let output = net_probe(Some(NetworkPolicy::AllowList(al)), None, &ip, UNUSED_PORT).await;
    assert!(
        !output.contains("TCP_BLOCKED"),
        "expected allowlisted IP {ip} to pass TCP policy check, got: {output:?}",
    );
    assert!(
        !output.contains("UDP_BLOCKED"),
        "expected allowlisted IP {ip} to pass UDP policy check, got: {output:?}",
    );
}

/// AllowList blocks connections to an unlisted IP.
#[tokio::test]
async fn net_policy_allowlist_blocks() {
    let al = AllowList::from_hosts(&["93.184.216.34"]).unwrap();
    let output = net_probe(Some(NetworkPolicy::AllowList(al)), None, "1.2.3.4", 80).await;
    assert!(
        output.contains("TCP_BLOCKED"),
        "expected unlisted IP 1.2.3.4 to be TCP-blocked by AllowList, got: {output:?}",
    );
    assert!(
        output.contains("UDP_BLOCKED"),
        "expected unlisted IP 1.2.3.4 to be UDP-blocked by AllowList, got: {output:?}",
    );
}

#[tokio::test]
async fn restricted_datagram_probes_cannot_reach_host_services() {
    use std::net::{TcpListener, UdpSocket};

    let mut receivers = Vec::new();
    let mut listeners = Vec::new();
    let mut targets = Vec::new();
    for (family, ip) in [(2, "127.0.0.1"), (10, "::1")] {
        let receiver = match UdpSocket::bind((ip, 0)) {
            Ok(s) => s,
            Err(e) if family == 10 => {
                eprintln!("SKIP: no IPv6 loopback: {e}");
                continue;
            }
            Err(e) => panic!("bind IPv4 loopback: {e}"),
        };
        let listener = TcpListener::bind((ip, 0)).unwrap();
        receiver.set_nonblocking(true).unwrap();
        listener.set_nonblocking(true).unwrap();
        targets.push((
            family,
            ip,
            receiver.local_addr().unwrap().port(),
            listener.local_addr().unwrap().port(),
        ));
        receivers.push(receiver);
        listeners.push(listener);
    }
    let code = format!(
        r#"
import errno, os, socket
for family, ip, udp_port, tcp_port in {targets:?}:
    s = socket.socket(family, socket.SOCK_DGRAM)
    peer = (ip, udp_port)
    s.connect(peer)
    for send in (
        lambda: s.send(b'send'),
        lambda: os.write(s.fileno(), b'write'),
        lambda: s.sendto(b'sendto', peer),
        lambda: s.sendmsg([b'send', b'msg']),
        lambda: s.sendmsg([b'named'], [], 0, peer),
    ):
        try:
            send()
        except OSError as e:
            assert e.errno == errno.EACCES, repr(e)
        else:
            raise AssertionError('host loopback UDP payload permitted')
    s.close()
    t = socket.socket(family, socket.SOCK_STREAM)
    try:
        t.connect((ip, tcp_port))
    except OSError as e:
        assert e.errno == errno.EACCES, repr(e)
    else:
        raise AssertionError('host loopback TCP permitted')
    t.close()
print('loopback probes ok; all payload paths refused')
"#
    );
    let snap = common::temp_dir("restricted-loopback");
    let mut sandbox = SandboxBuilder::from_initrd(require_rootfs("python"))
        .scratch_mb(256)
        .network(NetworkPolicy::AllowList(AllowList::empty()))
        .boot()
        .unwrap();
    sandbox.snapshot_to(snap.path()).unwrap();
    sandbox.run(code.as_str()).await.unwrap();
    let output = sandbox.drain_output();
    assert!(
        output.contains("loopback probes ok; all payload paths refused"),
        "{output:?}"
    );
    drop(sandbox);
    let mut sandbox = SandboxBuilder::from_snapshot_dir(snap.path())
        .unwrap()
        .network(NetworkPolicy::AllowList(AllowList::empty()))
        .boot()
        .unwrap();
    sandbox.run(code.as_str()).await.unwrap();
    let output = sandbox.drain_output();
    assert!(
        output.contains("loopback probes ok; all payload paths refused"),
        "{output:?}"
    );
    for receiver in receivers {
        assert_eq!(
            receiver.recv_from(&mut [0u8; 64]).unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock
        );
    }
    for listener in listeners {
        assert_eq!(
            listener.accept().unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock
        );
    }
}

/// BlockList blocks connections to a listed IP.
#[tokio::test]
async fn net_policy_blocklist_blocks() {
    let bl = BlockList::from_hosts(&["1.2.3.4"]).unwrap();
    let output = net_probe(Some(NetworkPolicy::BlockList(bl)), None, "1.2.3.4", 80).await;
    assert!(
        output.contains("TCP_BLOCKED"),
        "expected listed IP 1.2.3.4 to be TCP-blocked by BlockList, got: {output:?}",
    );
    assert!(
        output.contains("UDP_BLOCKED"),
        "expected listed IP 1.2.3.4 to be UDP-blocked by BlockList, got: {output:?}",
    );
}

/// BlockList permits connections to an unlisted IP.
///
/// Uses the host's own IP (same as allowlist_permits) for instant response.
#[tokio::test]
async fn net_policy_blocklist_permits() {
    let ip = host_ip();
    let bl = BlockList::from_hosts(&["1.2.3.4"]).unwrap();
    let output = net_probe(Some(NetworkPolicy::BlockList(bl)), None, &ip, UNUSED_PORT).await;
    assert!(
        !output.contains("TCP_BLOCKED"),
        "expected unlisted IP {ip} to pass TCP BlockList policy check, got: {output:?}",
    );
    assert!(
        !output.contains("UDP_BLOCKED"),
        "expected unlisted IP {ip} to pass UDP BlockList policy check, got: {output:?}",
    );
}

/// A guest under an allow list of one name can resolve and reach that
/// name; it cannot ask DNS about another name, and it cannot connect to
/// an address it was never given.  Needs the internet, as
/// `python_http_get` does.
#[tokio::test]
async fn net_policy_allowlist_by_name_end_to_end() {
    let rootfs = require_rootfs("python");
    let al = AllowList::from_hosts(&["example.com"]).unwrap();
    let mut sandbox = SandboxBuilder::from_initrd(rootfs)
        .scratch_mb(256)
        .network(NetworkPolicy::AllowList(al))
        .boot()
        .unwrap();
    sandbox
        .run(concat!(
            "import errno, socket, urllib.request\n",
            "print('listed', urllib.request.urlopen('http://example.com', timeout=15).status)\n",
            "try:\n",
            "    socket.getaddrinfo('github.com', 80)\n",
            "    print('unlisted resolved')\n",
            "except OSError:\n",
            "    print('unlisted refused')\n",
            "s = socket.socket()\n",
            "s.settimeout(5)\n",
            "try:\n",
            "    s.connect(('1.1.1.1', 80))\n",
            "    print('literal connected')\n",
            "except OSError as e:\n",
            "    print('literal', 'refused' if e.errno == errno.EACCES else e)\n",
        ))
        .await
        .unwrap();
    let out = sandbox.drain_output();
    assert!(out.contains("listed 200"), "{out:?}");
    assert!(out.contains("unlisted refused"), "{out:?}");
    assert!(out.contains("literal refused"), "{out:?}");
}

/// A filter that allows one name on one port, while `on`.
struct OneNameOnePort {
    name: &'static str,
    port: u16,
    on: std::sync::atomic::AtomicBool,
}

impl NetworkFilter for OneNameOnePort {
    fn allows_name(&self, name: &str) -> bool {
        self.on.load(std::sync::atomic::Ordering::Relaxed) && name == self.name
    }
    fn allows(&self, d: &Destination<'_>) -> bool {
        d.addr.port() == self.port && d.names.iter().any(|n| self.allows_name(n))
    }
}

/// A guest under a filter reaches the name it allows on the port it
/// allows, and nothing else: not that name on another port, not another
/// name, not a literal address.  Turning the filter off applies at the
/// next run, without booting again.  Needs the internet.
#[tokio::test]
async fn net_policy_filter_end_to_end() {
    let rootfs = require_rootfs("python");
    let filter = std::sync::Arc::new(OneNameOnePort {
        name: "example.com",
        port: 80,
        on: true.into(),
    });
    let mut sandbox = SandboxBuilder::from_initrd(rootfs)
        .scratch_mb(256)
        .network(NetworkPolicy::Filter(Filter::from_arc(filter.clone())))
        .boot()
        .unwrap();
    sandbox
        .run(concat!(
            "import errno, socket, urllib.request\n",
            "print('allowed', urllib.request.urlopen('http://example.com', timeout=15).status)\n",
            "def connect(host, port):\n",
            "    s = socket.socket()\n",
            "    s.settimeout(5)\n",
            "    try:\n",
            "        s.connect((host, port))\n",
            "        return 'connected'\n",
            "    except OSError as e:\n",
            "        return 'refused' if e.errno == errno.EACCES else repr(e)\n",
            "    finally:\n",
            "        s.close()\n",
            "print('other port', connect('example.com', 443))\n",
            "print('literal', connect('1.1.1.1', 80))\n",
            "try:\n",
            "    socket.getaddrinfo('github.com', 80)\n",
            "    print('other name resolved')\n",
            "except OSError:\n",
            "    print('other name refused')\n",
        ))
        .await
        .unwrap();
    let out = sandbox.drain_output();
    assert!(out.contains("allowed 200"), "{out:?}");
    assert!(out.contains("other port refused"), "{out:?}");
    assert!(out.contains("literal refused"), "{out:?}");
    assert!(out.contains("other name refused"), "{out:?}");

    filter.on.store(false, std::sync::atomic::Ordering::Relaxed);
    sandbox
        .run(concat!(
            "import urllib.request\n",
            "try:\n",
            "    urllib.request.urlopen('http://example.com', timeout=15)\n",
            "    print('still reached')\n",
            "except OSError:\n",
            "    print('now refused')\n",
        ))
        .await
        .unwrap();
    let out = sandbox.drain_output();
    assert!(out.contains("now refused"), "{out:?}");
}

/// A guest under a block list of one name cannot resolve it, cannot
/// connect to the address it has now even without resolving, and can
/// reach anything else.  Needs the internet.
#[tokio::test]
async fn net_policy_blocklist_by_name_end_to_end() {
    use std::net::ToSocketAddrs;
    let rootfs = require_rootfs("python");
    // What the name resolves to right now, for the guest that has the
    // address without asking.
    let blocked_ip = ("example.com", 80)
        .to_socket_addrs()
        .unwrap()
        .find(|a| a.is_ipv4())
        .unwrap()
        .ip();
    let bl = BlockList::from_hosts(&["example.com"]).unwrap();
    let mut sandbox = SandboxBuilder::from_initrd(rootfs)
        .scratch_mb(256)
        .network(NetworkPolicy::BlockList(bl))
        .boot()
        .unwrap();
    let code = format!(
        concat!(
            "import errno, socket, urllib.request\n",
            "try:\n",
            "    urllib.request.urlopen('http://example.com', timeout=15)\n",
            "    print('blocked name reached')\n",
            "except Exception as e:\n",
            "    print('blocked name failed:', type(e).__name__)\n",
            "def connect(ip):\n",
            "    s = socket.socket()\n",
            "    s.settimeout(5)\n",
            "    try:\n",
            "        s.connect((ip, 80))\n",
            "        return 'connected'\n",
            "    except OSError as e:\n",
            "        return 'refused' if e.errno == errno.EACCES else repr(e)\n",
            "print('blocked address', connect('{ip}'))\n",
            "print('other address', connect('1.1.1.1'))\n",
        ),
        ip = blocked_ip
    );
    sandbox.run(&*code).await.unwrap();
    let out = sandbox.drain_output();
    assert!(out.contains("blocked name failed"), "{out:?}");
    assert!(out.contains("blocked address refused"), "{out:?}");
    assert!(out.contains("other address connected"), "{out:?}");
}

/// Defines `probe(host, port)`: "refused" when the policy refuses the
/// connect (EACCES), "unresolved" when a name does not resolve (a refused
/// DNS question among them: `gaierror` is an `OSError`, and would
/// otherwise count as passed with no connect tried), "passed" whatever
/// else happens.
const PROBE: &str = r#"
import errno, socket
def probe(host, port):
    s = socket.socket()
    s.settimeout(5)
    try:
        s.connect((host, port))
        return 'passed'
    except socket.gaierror:
        return 'unresolved'
    except OSError as e:
        return 'refused' if e.errno == errno.EACCES else 'passed'
    finally:
        s.close()
"#;

async fn probe(sandbox: &mut AppSandbox, host: &str, port: u16) -> String {
    sandbox
        .run(format!(
            "{PROBE}
print(probe('{host}', {port}))"
        ))
        .await
        .unwrap();
    sandbox.drain_output().trim().to_string()
}

/// A sandbox reused across runs gives each run its own policy: what one
/// run's policy lists is reachable in that run only, as the restore that
/// starts the next puts the boot policy back.  A run whose list cannot be
/// built, because a host no longer resolves, keeps the boot policy, so it
/// reaches nothing.  Uses the host's own address on a port nothing listens
/// on, as `net_policy_allowlist_permits` does.
#[tokio::test]
async fn net_policy_set_for_a_run_does_not_cross_a_restore() {
    let ip = host_ip();
    let mut sandbox = SandboxBuilder::from_initrd(require_rootfs("python"))
        .scratch_mb(256)
        .network(NetworkPolicy::AllowList(AllowList::empty()))
        .echo_output(false)
        .boot()
        .unwrap();
    let base = sandbox.snapshot().unwrap();
    assert_eq!(probe(&mut sandbox, &ip, UNUSED_PORT).await, "refused");

    let run = AllowList::from_hosts(&[ip.as_str()]).unwrap();
    sandbox
        .set_network_policy(NetworkPolicy::AllowList(run))
        .unwrap();
    assert_eq!(probe(&mut sandbox, &ip, UNUSED_PORT).await, "passed");

    // The next run's target is gone: its list fails to build, and the run
    // keeps the boot policy, so nothing the last run could reach is.
    sandbox.restore(base.clone()).unwrap();
    assert!(AllowList::from_hosts(&[ip.as_str(), "gone.invalid"]).is_err());
    assert_eq!(probe(&mut sandbox, &ip, UNUSED_PORT).await, "refused");

    // A policy listing something else does not reach the last run's.
    sandbox.restore(base).unwrap();
    let other = AllowList::from_hosts(&["192.0.2.1"]).unwrap();
    sandbox
        .set_network_policy(NetworkPolicy::AllowList(other))
        .unwrap();
    assert_eq!(probe(&mut sandbox, &ip, UNUSED_PORT).await, "refused");
}

/// A run's policy, like the boot one, lets the guest ask the nameservers
/// of the `resolv.conf` it was given about a listed name.  The nameserver
/// is a documentation address nothing answers at: the question is sent or
/// refused, which is all the guest can tell.
#[tokio::test]
async fn net_policy_set_for_a_run_keeps_the_resolv_conf_nameservers() {
    const ASK: &str = r#"
import errno, socket, struct
def ask(name, server):
    q = struct.pack('>HHHHHH', 1, 0x100, 1, 0, 0, 0)
    q += b''.join(bytes([len(p)]) + p.encode() for p in name.split('.')) + b'\0'
    q += struct.pack('>HH', 1, 1)
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.sendto(q, (server, 53))
        return 'sent'
    except OSError as e:
        return 'refused' if e.errno == errno.EACCES else repr(e)
    finally:
        s.close()
"#;
    let mut sandbox = SandboxBuilder::from_initrd(require_rootfs("python"))
        .scratch_mb(256)
        .network(NetworkPolicy::AllowList(AllowList::empty()))
        .resolv_conf("nameserver 192.0.2.53\n")
        .echo_output(false)
        .boot()
        .unwrap();
    let listed = AllowList::from_hosts(&["localhost"]).unwrap();
    sandbox
        .set_network_policy(NetworkPolicy::AllowList(listed))
        .unwrap();
    sandbox
        .run(format!(
            "{ASK}\nprint(ask('localhost', '192.0.2.53'), ask('localhost', '192.0.2.54'))"
        ))
        .await
        .unwrap();
    assert_eq!(sandbox.drain_output().trim(), "sent refused");
}

/// A sandbox booted with listen ports and no policy (so an allow list of
/// nothing) can be given an outbound policy for a run; the restore that
/// ends the run binds the guest's listener again and takes the outbound
/// policy back to nothing.
#[tokio::test]
async fn net_policy_set_for_a_run_on_a_listen_ports_sandbox() {
    let ip = host_ip();
    let mut sandbox = SandboxBuilder::from_initrd(require_rootfs("python"))
        .scratch_mb(256)
        .listen_ports(ListenPorts::all())
        .echo_output(false)
        .boot()
        .unwrap();
    // A port of the guest's choosing: one bound to port 0 is given another
    // on restore.
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    sandbox
        .run(format!(
            "import socket\nsrv = socket.socket()\nsrv.bind(('127.0.0.1', {port}))\nsrv.listen(4)"
        ))
        .await
        .unwrap();
    let base = sandbox.snapshot().unwrap();
    assert_eq!(probe(&mut sandbox, &ip, UNUSED_PORT).await, "refused");

    let run = AllowList::from_hosts(&[ip.as_str()]).unwrap();
    sandbox
        .set_network_policy(NetworkPolicy::AllowList(run))
        .unwrap();
    assert_eq!(probe(&mut sandbox, &ip, UNUSED_PORT).await, "passed");

    sandbox.restore(base).unwrap();
    let listener = sandbox.listen_addr(port).expect("listener bound again");
    std::net::TcpStream::connect_timeout(&listener, std::time::Duration::from_secs(5))
        .expect("the restored listener takes connections");
    assert_eq!(probe(&mut sandbox, &ip, UNUSED_PORT).await, "refused");
}

/// Without a restore between, a DNS answer the guest reads after its
/// policy was replaced, to a question asked before, teaches the new policy
/// nothing: under a filter, the address it gives stays unreachable until
/// the guest asks again.  Needs the internet (a question to 8.8.8.8).
#[tokio::test]
async fn net_policy_set_between_question_and_answer_learns_nothing() {
    const ASK: &str = r#"
import socket, struct, time
q = struct.pack('>HHHHHH', 0x3638, 0x100, 1, 0, 0, 0)
q += b''.join(bytes([len(p)]) + p.encode() for p in 'example.com'.split('.')) + b'\0'
q += struct.pack('>HH', 1, 1)
dns = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
dns.sendto(q, ('8.8.8.8', 53))
time.sleep(2)
"#;
    // The address is read out of the answer section, record by record,
    // not off the end of the reply: a forwarder between the guest and
    // 8.8.8.8 may write names in full and append an OPT record, and an
    // empty or failed reply ends in the question's type and class, which
    // read as an address too and would prove nothing.
    const READ: &str = r#"
def skip_name(m, i):
    while m[i]:
        if m[i] & 0xC0:
            return i + 2
        i += m[i] + 1
    return i + 1
dns.settimeout(10)
answer, _ = dns.recvfrom(512)
rcode = answer[3] & 0xF
asked, count = struct.unpack('>HH', answer[4:8])
i, told = 12, None
for _ in range(asked):
    i = skip_name(answer, i) + 4
for _ in range(count):
    i = skip_name(answer, i)
    rtype, rdlen = struct.unpack('>H', answer[i:i + 2])[0], struct.unpack('>H', answer[i + 8:i + 10])[0]
    i += 10
    if rtype == 1 and rdlen == 4:
        told = socket.inet_ntoa(answer[i:i + 4])
    i += rdlen
assert rcode == 0 and told, (rcode, count, answer.hex())
print(told)
"#;
    let filter = std::sync::Arc::new(OneNameOnePort {
        name: "example.com",
        port: 80,
        on: true.into(),
    });
    let policy = || NetworkPolicy::Filter(Filter::from_arc(filter.clone()));
    let mut sandbox = SandboxBuilder::from_initrd(require_rootfs("python"))
        .scratch_mb(256)
        .network(policy())
        .echo_output(false)
        .boot()
        .unwrap();
    sandbox.run(ASK).await.unwrap();
    sandbox.set_network_policy(policy()).unwrap();
    sandbox.run(READ).await.unwrap();
    let told = sandbox.drain_output().trim().to_string();
    assert!(told.parse::<std::net::Ipv4Addr>().is_ok(), "{told:?}");
    assert_eq!(probe(&mut sandbox, &told, 80).await, "refused");
    assert_eq!(probe(&mut sandbox, "example.com", 80).await, "passed");
}

/// A sandbox booted without a network gets none from a policy.
#[tokio::test]
async fn net_policy_cannot_be_set_without_a_network() {
    let mut sandbox = SandboxBuilder::from_initrd(require_rootfs("python"))
        .scratch_mb(256)
        .boot()
        .unwrap();
    assert!(matches!(
        sandbox.set_network_policy(NetworkPolicy::AllowAll),
        Err(hyperlight_unikraft::Error::NetworkDisabled)
    ));
}

/// The DNS answers a guest was given in one run allow nothing in the next.
/// A filter allows an address only by the names DNS gave it, so a guest
/// that connects to an address it was told in an earlier run, without
/// asking again, is refused: after a restore under the boot policy, and
/// under a clone of the policy that learned it, which shares what it
/// learned; asking again reaches it.  Needs the internet.
#[tokio::test]
async fn net_policy_dns_answers_do_not_cross_a_restore() {
    let filter = std::sync::Arc::new(OneNameOnePort {
        name: "example.com",
        port: 80,
        on: true.into(),
    });
    let policy = NetworkPolicy::Filter(Filter::from_arc(filter));
    let mut sandbox = SandboxBuilder::from_initrd(require_rootfs("python"))
        .scratch_mb(256)
        .network(policy.clone())
        .echo_output(false)
        .boot()
        .unwrap();
    let base = sandbox.snapshot().unwrap();
    sandbox
        .run("import socket\nprint(socket.gethostbyname('example.com'))")
        .await
        .unwrap();
    let told = sandbox.drain_output().trim().to_string();
    assert!(told.parse::<std::net::Ipv4Addr>().is_ok(), "{told:?}");
    assert_eq!(probe(&mut sandbox, &told, 80).await, "passed");

    sandbox.restore(base.clone()).unwrap();
    assert_eq!(probe(&mut sandbox, &told, 80).await, "refused");

    sandbox.restore(base).unwrap();
    sandbox.set_network_policy(policy).unwrap();
    assert_eq!(probe(&mut sandbox, &told, 80).await, "refused");
    assert_eq!(probe(&mut sandbox, "example.com", 80).await, "passed");
}

/// glibc's getaddrinfo() sorts a dual-stack answer by probing every
/// candidate through one IPv6 UDP socket, disconnecting it with an
/// AF_UNSPEC connect in between.  A passive lookup, what `http.server`
/// does to bind, is the shortest path to that: it must not abort the guest.
#[tokio::test]
async fn net_getaddrinfo_dual_stack_passive() {
    let rootfs = require_rootfs("python");
    let mut sandbox = SandboxBuilder::from_initrd(rootfs)
        .scratch_mb(256)
        .network(NetworkPolicy::AllowAll)
        .boot()
        .unwrap();
    let result = sandbox.run(
        "import socket\n\
         ai = socket.getaddrinfo(None, 8000, socket.AF_UNSPEC, socket.SOCK_STREAM, 0, socket.AI_PASSIVE)\n\
         print('FAMILIES', sorted({a[0] for a in ai}))\n\
         print('GAI_OK')",
    ).await;
    let output = sandbox.drain_output();
    assert!(
        result.is_ok() && output.contains("GAI_OK"),
        "expected the dual-stack passive lookup to succeed, got result={result:?}, output={output:?}",
    );
}

/// A stream that arrives in two parts is read as fast as it arrives, with
/// a socket timeout set (Python then polls before each read): the second
/// part must wake the guest, not wait out the timeout.
#[tokio::test]
async fn net_recv_wakes_for_data_after_a_short_read() {
    use std::io::Write;
    use std::net::TcpListener;
    use std::time::Duration;

    let rootfs = require_rootfs("python");
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = std::thread::spawn(move || {
        let (mut conn, _) = listener.accept().unwrap();
        conn.write_all(&[b'a'; 4096]).unwrap();
        std::thread::sleep(Duration::from_millis(300));
        conn.write_all(&[b'b'; 4096]).unwrap();
    });
    let mut sandbox = SandboxBuilder::from_initrd(rootfs)
        .scratch_mb(256)
        .network(NetworkPolicy::AllowAll)
        .boot()
        .unwrap();
    let code = format!(
        "import socket, time\n\
         s = socket.create_connection(('127.0.0.1', {port}), timeout=10)\n\
         t, n = time.time(), 0\n\
         while (b := s.recv(65536)):\n\
         \x20   n += len(b)\n\
         print('read', n, 'in', round(time.time() - t, 1))\n"
    );
    sandbox.run(code.as_str()).await.unwrap();
    server.join().unwrap();
    let output = sandbox.drain_output();
    let secs: f64 = output
        .trim()
        .rsplit(' ')
        .next()
        .and_then(|s| s.parse().ok())
        .unwrap_or(f64::MAX);
    assert!(
        output.starts_with("read 8192 in") && secs < 5.0,
        "expected both parts well before the 10 s timeout, got: {output:?}",
    );
}

/// Under `redirect_listeners` a guest serving on `0.0.0.0:PORT` listens at
/// the redirect address, on a port of the host's, though `PORT` is taken
/// on the host, and sees the address it bound; every sandbox restored from
/// its snapshot binds the listener again on a port of its own and serves.
#[tokio::test]
async fn redirected_listener_serves_from_every_restore() {
    use std::io::{Read, Write};
    use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};

    let taken = TcpListener::bind("0.0.0.0:0").unwrap();
    let port = taken.local_addr().unwrap().port();
    let builder = |b: SandboxBuilder| {
        b.listen_ports(ListenPorts::from_ports([port]))
            .redirect_listeners(Ipv4Addr::LOCALHOST)
    };
    let mut sandbox = builder(SandboxBuilder::from_initrd(require_rootfs("python")))
        .scratch_mb(256)
        .boot()
        .unwrap();
    let listen = format!(
        "import socket\n\
         s = socket.socket()\n\
         s.bind(('0.0.0.0', {port}))\n\
         s.listen(4)\n\
         print('listening', s.getsockname())\n"
    );
    sandbox.run(listen.as_str()).await.unwrap();
    let output = sandbox.drain_output();
    assert!(
        output.contains(&format!("listening ('0.0.0.0', {port})")),
        "expected the guest to see the address it bound, got: {output:?}",
    );
    let snapshot = sandbox.snapshot().unwrap();

    // Accept one connection, and say where the guest thinks it is.
    async fn serve(sandbox: &mut AppSandbox, port: u16) -> SocketAddr {
        let at = sandbox
            .listen_addr(port)
            .expect("the guest listens on its port");
        assert_eq!(at.ip(), Ipv4Addr::LOCALHOST);
        assert_ne!(at.port(), port);
        let mut client = TcpStream::connect(at).unwrap();
        client.write_all(b"ping").unwrap();
        sandbox
            .run(
                "c, _ = s.accept()\n\
                 c.sendall(c.recv(4) + b' at ' + repr(c.getsockname()).encode())\n\
                 c.close()\n",
            )
            .await
            .unwrap();
        let mut reply = String::new();
        client.read_to_string(&mut reply).unwrap();
        assert_eq!(reply, format!("ping at ('127.0.0.1', {port})"));
        at
    }
    let first = serve(&mut sandbox, port).await;
    // Both restored sandboxes are alive at once, on one guest port.
    let mut restored = Vec::new();
    for _ in 0..2 {
        let mut sandbox = builder(SandboxBuilder::from_snapshot(snapshot.clone()))
            .boot()
            .unwrap();
        restored.push((serve(&mut sandbox, port).await, sandbox));
    }
    let (a, b) = (restored[0].0, restored[1].0);
    assert!(
        first != a && first != b && a != b,
        "expected a port per sandbox, got {first}, {a} and {b}",
    );
    // An in-place restore binds the listener again too.
    sandbox.restore(snapshot).unwrap();
    serve(&mut sandbox, port).await;
    drop(taken);
}

fn profile_host_count(report: &str, func: &str) -> u64 {
    let prefix = format!("host {func}");
    report
        .lines()
        .find_map(|line| {
            let rest = line.strip_prefix(&prefix)?;
            if !rest.starts_with(' ') {
                return None;
            }
            rest.split_whitespace().next()?.parse::<u64>().ok()
        })
        .unwrap_or(0)
}

#[tokio::test]
async fn hostsock_stream_ring_1vcpu_pipeline_backpressure_shutdown_and_snapshot_restore() {
    use std::io::{Read, Write};
    use std::net::{Shutdown, TcpListener};

    fn spawn_stream_peer(rounds: usize, bulk_len: usize) -> (u16, std::thread::JoinHandle<()>) {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = std::thread::spawn(move || {
            let (mut conn, _) = listener.accept().unwrap();
            conn.set_nodelay(true).unwrap();
            conn.set_read_timeout(Some(std::time::Duration::from_secs(10)))
                .unwrap();
            conn.set_write_timeout(Some(std::time::Duration::from_secs(10)))
                .unwrap();

            // 1. Synchronous request-response echo roundtrips.
            let mut frame = [0u8; 16];
            for i in 0..rounds {
                conn.read_exact(&mut frame).unwrap();
                assert_eq!(&frame[..4], &(i as u32).to_le_bytes());
                conn.write_all(&frame).unwrap();
            }

            // 2. Pipelined burst (400 * 64-byte individual frames).
            let mut burst = vec![0u8; 400 * 64];
            conn.read_exact(&mut burst).unwrap();
            conn.write_all(&burst).unwrap();

            // 3. > 32 KiB inbound + outbound backpressure transfer.
            let server_bulk: Vec<u8> = (0..bulk_len).map(|i| ((i * 13 + 7) % 251) as u8).collect();
            let write_bulk = server_bulk.clone();
            let mut reader = conn.try_clone().unwrap();
            let writer = std::thread::spawn(move || {
                conn.write_all(&write_bulk).unwrap();
                conn
            });
            let mut echoed = vec![0u8; bulk_len];
            reader.read_exact(&mut echoed).unwrap();
            assert_eq!(echoed, server_bulk);
            let mut conn = writer.join().unwrap();

            // 4. Guest `shutdown(SHUT_WR)` half-close -> server reads to EOF and sends ACK.
            let mut tail = Vec::new();
            conn.read_to_end(&mut tail).unwrap();
            assert_eq!(tail, b"GUEST-FIN");
            conn.write_all(b"HOST-EOF-ACK").unwrap();
            conn.shutdown(Shutdown::Write).unwrap();
        });
        (port, handle)
    }

    let guest_script = |port: u16, rounds: usize, bulk_len: usize| {
        format!(
            r#"
import socket, struct

def recv_exact(s, n):
    chunks = []
    rem = n
    while rem > 0:
        b = s.recv(rem)
        assert b, f"unexpected EOF with {{rem}} bytes remaining"
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)

s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
s.connect(("127.0.0.1", {port}))

for i in range({rounds}):
    msg = struct.pack("<I12s", i, b"ring-echo-1v")
    s.sendall(msg)
    got = recv_exact(s, 16)
    assert got == msg, (i, got)

for i in range(400):
    s.sendall(struct.pack("<I60s", i, b"P" * 60))
for i in range(400):
    exp = struct.pack("<I60s", i, b"P" * 60)
    assert recv_exact(s, 64) == exp

# Drain and echo `> 32 KiB` (`{bulk_len}` B) across full-ring backpressure.
rem = {bulk_len}
total = 0
while rem > 0:
    chunk = s.recv(min(8192, rem))
    assert chunk
    s.sendall(chunk)
    total += len(chunk)
    rem -= len(chunk)
assert total == {bulk_len}

s.sendall(b"GUEST-FIN")
s.shutdown(socket.SHUT_WR)
ack = []
while True:
    b = s.recv(64)
    if not b:
        break
    ack.append(b)
assert b"".join(ack) == b"HOST-EOF-ACK"
s.close()
print("RING_1V_OK", flush=True)
"#
        )
    };

    let mut sandbox = SandboxBuilder::from_initrd(require_rootfs("python"))
        .scratch_mb(256)
        .network(NetworkPolicy::AllowAll)
        .profile(true)
        .echo_output(false)
        .boot()
        .unwrap();
    sandbox.run("import socket, struct").await.unwrap();
    sandbox.profile().reset();

    let rounds = 32usize;
    let bulk_len = 96 * 1024usize;
    let (port1, peer1) = spawn_stream_peer(rounds, bulk_len);
    sandbox
        .run(guest_script(port1, rounds, bulk_len))
        .await
        .unwrap_or_else(|e| {
            panic!(
                "1v HostSockRing failed ({e:?}):\nstdout: {}\nstderr: {}\n{}",
                sandbox.drain_output(),
                sandbox.take_stderr().text,
                sandbox.profile().report()
            )
        });
    peer1.join().unwrap();
    assert!(sandbox.drain_output().contains("RING_1V_OK"));

    let report1 = sandbox.profile().report();
    assert_eq!(
        profile_host_count(&report1, "net_stream_ring_bind"),
        1,
        "expected HostSockRing bind on 1-vCPU:\n{report1}"
    );
    assert_eq!(
        profile_host_count(&report1, "net_stream_ring_unbind"),
        1,
        "expected HostSockRing unbind on close:\n{report1}"
    );
    assert_eq!(
        profile_host_count(&report1, "net_send")
            + profile_host_count(&report1, "net_send_async")
            + profile_host_count(&report1, "net_recvfrom"),
        0,
        "all TCP stream bytes must flow through HostSockRing:\n{report1}"
    );
    let ring_exits = profile_host_count(&report1, "net_stream_ring_bind")
        + profile_host_count(&report1, "net_stream_ring_unbind")
        + profile_host_count(&report1, "net_stream_kick")
        + profile_host_count(&report1, "net_poll");
    // Without HostSockRing, 32 sync + 400 pipelined 64B sends/recvs + 96 KiB
    // bulk requires >= 880 `net_send`/`net_recvfrom` exits.
    let baseline_exits = ((rounds + 400) as u64) * 2 + 24;
    assert!(
        ring_exits * 5 < baseline_exits,
        "expected >80% stream exit reduction on 1-vCPU: ring_exits={ring_exits} vs baseline={baseline_exits}\n{report1}"
    );

    // Snapshot after socket close, then verify both in-place `restore()` (`scratch_mem`
    // swap -> `UserScratchHandle` rebind) and fresh `from_snapshot()` boot!
    let snapshot = sandbox.snapshot().unwrap();
    sandbox.restore(snapshot.clone()).unwrap();
    sandbox.profile().reset();

    let (port2, peer2) = spawn_stream_peer(64, 64 * 1024);
    sandbox
        .run(guest_script(port2, 64, 64 * 1024))
        .await
        .unwrap();
    peer2.join().unwrap();
    assert!(sandbox.drain_output().contains("RING_1V_OK"));
    let report2 = sandbox.profile().report();
    assert_eq!(
        profile_host_count(&report2, "net_stream_ring_bind"),
        1,
        "in-place Snapshot::restore must rebind UserScratchHandle cleanly:\n{report2}"
    );
    assert_eq!(
        profile_host_count(&report2, "net_send") + profile_host_count(&report2, "net_recvfrom"),
        0,
        "{report2}"
    );

    let mut from_snap = SandboxBuilder::from_snapshot(snapshot)
        .network(NetworkPolicy::AllowAll)
        .profile(true)
        .echo_output(false)
        .boot()
        .unwrap();
    from_snap.profile().reset();
    let (port3, peer3) = spawn_stream_peer(64, 64 * 1024);
    from_snap
        .run(guest_script(port3, 64, 64 * 1024))
        .await
        .unwrap();
    peer3.join().unwrap();
    assert!(from_snap.drain_output().contains("RING_1V_OK"));
    let report3 = from_snap.profile().report();
    assert_eq!(profile_host_count(&report3, "net_stream_ring_bind"), 1);
    assert_eq!(
        profile_host_count(&report3, "net_send") + profile_host_count(&report3, "net_recvfrom"),
        0
    );
}
