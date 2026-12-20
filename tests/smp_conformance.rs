// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Hyperlight Authors.

//! CPython 3.12 test execution on fresh multi-vCPU boots through the unchanged
//! `conformance/python/run_tests.py`:
//! - `smp_python_conformance_module`: runs one named `HLUK_CONF_MODULE`.
//! - `smp_python_conformance_all_modules`: discovers `test_*.py` and verified
//!   stdlib package tests directly from `HLUK_CONF_ROOTFS` (`python-conformance.cpio`),
//!   filters `conformance/python/known_failures.toml` (`KNOWN_FAILURES`) plus
//!   `CONFORMANCE_SKIP`, executes modules across bounded parallel host workers
//!   (`HLUK_CONF_JOBS`, default `4` × `2` vCPUs), emits a structured summary
//!   table, and asserts zero `FAIL`, `ERROR`, or `TIMEOUT` modules.

#![cfg(all(
    feature = "smp",
    any(
        all(target_os = "linux", target_arch = "x86_64"),
        all(target_os = "windows", target_arch = "x86_64"),
        all(target_os = "macos", target_arch = "aarch64")
    )
))]

use std::collections::{BTreeSet, HashSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use hyperlight_unikraft::{ListenPorts, NetworkPolicy, SandboxBuilder, SealedSmpInitrd};

const RUNNER: &str = include_str!("../conformance/python/run_tests.py");
const KNOWN_FAILURES: &str = include_str!("../conformance/python/known_failures.toml");

/// In-process CPython stdlib test packages verified free of `os.fork()`,
/// CLI subprocess spawning, GUI toolkits, and missing native `.so` imports.
/// (`Justfile` only scans top-level `test_*.py`; `HLUK_CONF_PACKAGES=all|none`
/// overrides this default package set.)
const VERIFIED_PACKAGE_MODULES: &[&str] = &[
    "test_dataclasses",
    "test_email",
    "test_future_stmt",
    "test_json",
];

const PERTEST: &str = "import time, unittest\n_o = unittest.TestCase.run\ndef _r(self, result=None):\n    t = time.monotonic()\n    try:\n        return _o(self, result)\n    finally:\n        print('PERTEST %.1f %s' % ((time.monotonic() - t) * 1000, self.id()))\nunittest.TestCase.run = _r\n";

fn quarantined_set() -> HashSet<String> {
    let mut set = HashSet::new();
    for line in KNOWN_FAILURES.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix('"')
            && let Some((name, _)) = rest.split_once('"')
            && name.starts_with("test_")
        {
            set.insert(name.to_string());
        }
    }
    if let Ok(extra) = std::env::var("CONFORMANCE_SKIP") {
        for item in extra.split(|c: char| c.is_ascii_whitespace() || c == ',') {
            let item = item.trim();
            if !item.is_empty() {
                set.insert(item.to_string());
            }
        }
    }
    set
}

fn kernel_builder() -> SandboxBuilder {
    match std::env::var_os("HLUK_SMP_SYSCALL_KERNEL") {
        Some(kernel) => SandboxBuilder::from_kernel(kernel).smp_cpl0_syscalls(true),
        #[cfg(feature = "smp-embedded-guest")]
        None => SandboxBuilder::from_embedded_smp_elf(),
        #[cfg(not(feature = "smp-embedded-guest"))]
        None => panic!(
            "HLUK_SMP_SYSCALL_KERNEL must name the SMP elfloader \
             (or enable `smp-embedded-guest`)"
        ),
    }
}

fn valid_module_name(name: &str) -> bool {
    name.starts_with("test_") && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PackageMode {
    Safe,
    All,
    None,
}

fn package_mode() -> PackageMode {
    match std::env::var("HLUK_CONF_PACKAGES")
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "all" => PackageMode::All,
        "none" | "0" => PackageMode::None,
        "" | "safe" | "curated" => PackageMode::Safe,
        other => panic!("unsupported HLUK_CONF_PACKAGES={other:?} (expected safe|all|none)"),
    }
}

/// Walk a `newc` CPIO archive (`070701`/`070702`) without reading file payloads
/// into memory and return all top-level CPython test modules under
/// `usr/local/lib/python3.<minor>/test/`.
fn discover_cpio_test_modules(cpio_path: &Path, pkg_mode: PackageMode) -> BTreeSet<String> {
    let mut file = File::open(cpio_path)
        .unwrap_or_else(|e| panic!("failed to open {}: {e}", cpio_path.display()));
    let mut header = [0u8; 110];
    let mut modules = BTreeSet::new();

    loop {
        if file.read_exact(&mut header).is_err() {
            break;
        }
        let magic = std::str::from_utf8(&header[0..6]).expect("invalid CPIO magic UTF-8");
        assert!(
            magic == "070701" || magic == "070702",
            "unsupported CPIO header magic {magic:?} in {}",
            cpio_path.display()
        );
        let namesize = u32::from_str_radix(std::str::from_utf8(&header[94..102]).unwrap(), 16)
            .expect("bad CPIO namesize") as usize;
        let filesize = u64::from_str_radix(std::str::from_utf8(&header[54..62]).unwrap(), 16)
            .expect("bad CPIO filesize");

        let mut name_buf = vec![0u8; namesize];
        file.read_exact(&mut name_buf)
            .expect("truncated CPIO entry name");
        let raw_name = std::str::from_utf8(&name_buf)
            .expect("non-UTF-8 CPIO entry name")
            .trim_end_matches('\0');
        if raw_name == "TRAILER!!!" {
            break;
        }

        let name_pad = (4 - ((110 + namesize) % 4)) % 4;
        let data_pad = ((4 - (filesize % 4)) % 4) as u64;
        file.seek(SeekFrom::Current(
            (name_pad as i64) + (filesize + data_pad) as i64,
        ))
        .expect("truncated CPIO entry payload");

        let norm = raw_name.trim_start_matches("./").trim_start_matches('/');
        let Some(after_py) = norm.strip_prefix("usr/local/lib/python3.") else {
            continue;
        };
        let Some((_, after_ver)) = after_py.split_once('/') else {
            continue;
        };
        let Some(rel) = after_ver.strip_prefix("test/") else {
            continue;
        };

        if let Some(stem) = rel.strip_suffix(".py") {
            if !stem.contains('/') && valid_module_name(stem) {
                modules.insert(stem.to_string());
            }
        } else if let Some(pkg) = rel.strip_suffix("/__init__.py")
            && !pkg.contains('/')
            && valid_module_name(pkg)
        {
            match pkg_mode {
                PackageMode::None => {}
                PackageMode::All => {
                    modules.insert(pkg.to_string());
                }
                PackageMode::Safe => {
                    if VERIFIED_PACKAGE_MODULES.contains(&pkg) {
                        modules.insert(pkg.to_string());
                    }
                }
            }
        }
    }

    modules
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ModuleOutcome {
    Pass,
    SkipImport,
    Fail,
    Error,
    TimeoutOrCrash,
}

impl ModuleOutcome {
    fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::SkipImport => "SKIP",
            Self::Fail => "FAIL",
            Self::Error => "ERROR",
            Self::TimeoutOrCrash => "TIMEOUT",
        }
    }
}

struct ModuleReport {
    module: String,
    outcome: ModuleOutcome,
    tests: u32,
    fail: u32,
    error: u32,
    skip: u32,
    boot_ms: f64,
    run_ms: f64,
    result_line: String,
    failure_log: String,
}

fn parse_u32_field(line: &str, key: &str) -> u32 {
    let prefix = format!("{key}=");
    line.split_whitespace()
        .find_map(|w| w.strip_prefix(&prefix))
        .and_then(|v| v.parse().ok())
        .unwrap_or(0)
}

fn conformance_timeout_secs() -> u64 {
    let secs = std::env::var("HLUK_SMP_CONFORMANCE_TIMEOUT_SECS")
        .ok()
        .or_else(|| std::env::var("HLUK_CONF_TIMEOUT_SECS").ok())
        .and_then(|v| v.parse().ok())
        .unwrap_or(60);
    assert!(
        secs >= 1,
        "HLUK_SMP_CONFORMANCE_TIMEOUT_SECS must be >= 1, got {secs}"
    );
    secs
}

fn conformance_scratch_mb() -> usize {
    // Fresh-boot SMP extracts the 71.4 MiB `python-conformance.cpio` into `ramfs`
    // inside `scratch_mb` (unlike 1-vCPU `just conformance`, which gets 256 MiB of
    // scratch on top of a pre-extracted snapshot image), so 512 MiB preserves full
    // CPython heap headroom for heavy modules (`test_unicode`, `test_email`).
    let mb = std::env::var("HLUK_CONF_SCRATCH_MB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(512);
    assert!(mb >= 128, "HLUK_CONF_SCRATCH_MB must be >= 128, got {mb}");
    mb
}

#[derive(Clone, Copy)]
struct ExecOpts {
    enable_net: bool,
    profile: bool,
    per_test: bool,
}

async fn execute_one_module(
    rootfs: &Path,
    sealed_rootfs: Option<&SealedSmpInitrd>,
    module: &str,
    vcpus: u32,
    scratch_mb: usize,
    opts: ExecOpts,
    timeout_secs: u64,
) -> ModuleReport {
    let timeout = Duration::from_secs(timeout_secs);
    let t_boot = Instant::now();
    let base = match sealed_rootfs {
        Some(sealed) => kernel_builder()
            .sealed_smp_initrd(sealed.clone())
            .entry("/usr/local/bin/hl_pydriver"),
        None => kernel_builder().initrd(rootfs),
    };
    let mut builder = base
        .scratch_mb(scratch_mb)
        .vcpus(vcpus)
        .smp_timeout(timeout)
        .profile(opts.profile)
        .echo_output(false);
    if opts.enable_net {
        builder = builder
            .network(NetworkPolicy::AllowAll)
            .listen_ports(ListenPorts::all());
    }
    let mut sb = match builder.boot() {
        Ok(sb) => sb,
        Err(e) => {
            return ModuleReport {
                module: module.to_string(),
                outcome: ModuleOutcome::Error,
                tests: 0,
                fail: 0,
                error: 1,
                skip: 0,
                boot_ms: t_boot.elapsed().as_secs_f64() * 1e3,
                run_ms: 0.0,
                result_line: format!("RESULT {module} status=BOOT_ERROR"),
                failure_log: format!("boot failed: {e:?}"),
            };
        }
    };
    if opts.profile {
        sb.profile().reset();
    }
    let boot_ms = t_boot.elapsed().as_secs_f64() * 1e3;

    let timing = if opts.per_test { PERTEST } else { "" };
    let interrupt = sb.interrupt_handle();
    let code = format!("MODULE='{module}'\n{timing}{RUNNER}");
    let t_run = Instant::now();
    let ran = tokio::time::timeout(timeout, sb.run(code)).await;
    let run_ms = t_run.elapsed().as_secs_f64() * 1e3;
    if ran.is_err() {
        let _ = interrupt.kill();
    }
    if opts.profile {
        for l in sb.profile().report().lines() {
            println!("PROFILE {l}");
        }
    }
    let out = sb.drain_output() + &sb.drain_stderr();
    let result_line = out
        .lines()
        .rev()
        .find(|l| l.starts_with("RESULT "))
        .unwrap_or("")
        .to_string();

    match ran {
        Err(_) => ModuleReport {
            module: module.to_string(),
            outcome: ModuleOutcome::TimeoutOrCrash,
            tests: 0,
            fail: 0,
            error: 0,
            skip: 0,
            boot_ms,
            run_ms,
            result_line: format!("RESULT {module} status=TIMEOUT after {timeout_secs}s"),
            failure_log: out,
        },
        Ok(Err(e)) => ModuleReport {
            module: module.to_string(),
            outcome: ModuleOutcome::TimeoutOrCrash,
            tests: 0,
            fail: 0,
            error: 1,
            skip: 0,
            boot_ms,
            run_ms,
            result_line: format!("RESULT {module} status=CRASH err={e:?}"),
            failure_log: out,
        },
        Ok(Ok(())) => {
            let tests = parse_u32_field(&result_line, "tests");
            let fail = parse_u32_field(&result_line, "fail");
            let error = parse_u32_field(&result_line, "error");
            let skip = parse_u32_field(&result_line, "skip");
            let status = result_line
                .split_whitespace()
                .find_map(|w| w.strip_prefix("status="))
                .unwrap_or("MISSING");
            let outcome = match status {
                "PASS" if fail == 0 && error == 0 => ModuleOutcome::Pass,
                "SKIP" => ModuleOutcome::SkipImport,
                "FAIL" => ModuleOutcome::Fail,
                "ERROR" => ModuleOutcome::Error,
                _ => ModuleOutcome::TimeoutOrCrash,
            };
            ModuleReport {
                module: module.to_string(),
                outcome,
                tests,
                fail,
                error,
                skip,
                boot_ms,
                run_ms,
                result_line: if result_line.is_empty() {
                    format!("RESULT {module} status=MISSING")
                } else {
                    result_line
                },
                failure_log: if matches!(outcome, ModuleOutcome::Pass | ModuleOutcome::SkipImport)
                    && !opts.per_test
                {
                    String::new()
                } else {
                    out
                },
            }
        }
    }
}

#[tokio::test]
async fn smp_python_conformance_module() {
    let rootfs = PathBuf::from(std::env::var_os("HLUK_CONF_ROOTFS").expect("HLUK_CONF_ROOTFS"));
    let module = std::env::var("HLUK_CONF_MODULE").expect("HLUK_CONF_MODULE");
    let vcpus: u32 = std::env::var("HLUK_SMP_VCPUS")
        .ok()
        .and_then(|v| v.parse().ok())
        .expect("HLUK_SMP_VCPUS");
    assert!(valid_module_name(&module), "module name {module:?}");
    assert!(
        !quarantined_set().contains(&module),
        "{module} is a known failure"
    );

    let enable_net = std::env::var("HLUK_CONF_NO_NET")
        .ok()
        .is_none_or(|v| v == "0" || v.is_empty());
    let per_test = std::env::var_os("HLUK_CONF_PERTEST").is_some();
    let report = execute_one_module(
        &rootfs,
        None,
        &module,
        vcpus,
        conformance_scratch_mb(),
        ExecOpts {
            enable_net,
            profile: std::env::var_os("HLUK_CONF_PROFILE").is_some(),
            per_test,
        },
        conformance_timeout_secs(),
    )
    .await;
    if per_test && !report.failure_log.is_empty() {
        print!("{}", report.failure_log);
    }
    println!(
        "CONFTIME boot_ms={:.1} run_ms={:.1}",
        report.boot_ms, report.run_ms
    );
    println!("vcpus={vcpus} {}", report.result_line);
    assert!(
        report.outcome == ModuleOutcome::Pass && report.tests > 0,
        "{}\n{}",
        report.result_line,
        report.failure_log
    );
}

/// Discover all non-quarantined CPython 3.12 test modules inside `HLUK_CONF_ROOTFS`
/// (`python-conformance.cpio`), run them across `HLUK_CONF_JOBS` parallel fresh-boot
/// SMP sandboxes (default `4` jobs × `2` vCPUs), print a structured summary table,
/// and assert zero `FAIL`, `ERROR`, or `TIMEOUT` modules.
#[test]
fn smp_python_conformance_all_modules() {
    let rootfs = PathBuf::from(std::env::var_os("HLUK_CONF_ROOTFS").expect("HLUK_CONF_ROOTFS"));
    let vcpus: u32 = std::env::var("HLUK_SMP_VCPUS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2);
    assert!(vcpus >= 2, "HLUK_SMP_VCPUS must be >= 2, got {vcpus}");

    let default_jobs = if cfg!(target_os = "macos") {
        // Apple Hypervisor.framework shares one VM address space per process.
        1
    } else {
        let host_cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        (host_cpus / vcpus as usize).clamp(1, 4)
    };
    let jobs: usize = std::env::var("HLUK_CONF_JOBS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default_jobs);
    assert!(jobs >= 1, "HLUK_CONF_JOBS must be >= 1");

    let timeout_secs = conformance_timeout_secs();
    let scratch_mb = conformance_scratch_mb();
    let enable_net = std::env::var("HLUK_CONF_NO_NET")
        .ok()
        .is_none_or(|v| v == "0" || v.is_empty());

    let discovered = discover_cpio_test_modules(&rootfs, package_mode());
    let sealed_rootfs = SealedSmpInitrd::from_file(&rootfs).expect("seal HLUK_CONF_ROOTFS");
    assert!(
        !discovered.is_empty(),
        "no CPython test modules discovered in {}",
        rootfs.display()
    );

    let skip_set = quarantined_set();
    let explicit_filter: Option<HashSet<String>> =
        std::env::var("HLUK_CONF_MODULES").ok().map(|s| {
            s.split(|c: char| c.is_ascii_whitespace() || c == ',')
                .map(str::trim)
                .filter(|m| !m.is_empty())
                .map(String::from)
                .collect()
        });

    let mut quarantined_count = 0usize;
    let mut runnable = Vec::with_capacity(discovered.len());
    for module in &discovered {
        if let Some(only) = &explicit_filter
            && !only.contains(module)
        {
            continue;
        }
        if skip_set.contains(module) {
            quarantined_count += 1;
            continue;
        }
        runnable.push(module.clone());
    }
    if let Some(limit) = std::env::var("HLUK_CONF_LIMIT")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        runnable.truncate(limit);
    }
    assert!(
        !runnable.is_empty(),
        "zero runnable CPython test modules after filtering"
    );

    let total = runnable.len();
    let worker_count = jobs.min(total);
    println!(
        "==> SMP CPython conformance sweep: discovered={} quarantined={} runnable={} vcpus={} jobs={} net={}",
        discovered.len(),
        quarantined_count,
        total,
        vcpus,
        worker_count,
        enable_net
    );

    let t_sweep = Instant::now();
    let next_idx = AtomicUsize::new(0);
    let reports: Mutex<Vec<ModuleReport>> = Mutex::new(Vec::with_capacity(total));

    std::thread::scope(|scope| {
        for _ in 0..worker_count {
            let rootfs = &rootfs;
            let sealed_rootfs = &sealed_rootfs;
            let runnable = &runnable;
            let next_idx = &next_idx;
            let reports = &reports;
            scope.spawn(move || {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("failed to build worker Tokio runtime");
                loop {
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= runnable.len() {
                        break;
                    }
                    let module = &runnable[idx];
                    let report = rt.block_on(execute_one_module(
                        rootfs,
                        Some(sealed_rootfs),
                        module,
                        vcpus,
                        scratch_mb,
                        ExecOpts {
                            enable_net,
                            profile: false,
                            per_test: false,
                        },
                        timeout_secs,
                    ));
                    println!(
                        "[{:>3}/{:>3}] vcpus={vcpus} {} (boot={:.1}ms run={:.1}ms)",
                        idx + 1,
                        total,
                        report.result_line,
                        report.boot_ms,
                        report.run_ms
                    );
                    reports.lock().unwrap().push(report);
                }
            });
        }
    });

    let wall_s = t_sweep.elapsed().as_secs_f64();
    let mut reports = reports.into_inner().unwrap();
    reports.sort_by(|a, b| a.module.cmp(&b.module));

    let mut pass_mods = 0usize;
    let mut skip_mods = 0usize;
    let mut fail_mods = 0usize;
    let mut error_mods = 0usize;
    let mut timeout_mods = 0usize;
    let mut total_tests = 0u64;

    println!();
    println!(
        "{:<34} {:<8} {:>6} {:>5} {:>5} {:>5} {:>9} {:>9}",
        "MODULE", "STATUS", "TESTS", "FAIL", "ERROR", "SKIP", "BOOT_MS", "RUN_MS"
    );
    println!("{}", "-".repeat(90));
    for r in &reports {
        total_tests += u64::from(r.tests);
        match r.outcome {
            ModuleOutcome::Pass => pass_mods += 1,
            ModuleOutcome::SkipImport => skip_mods += 1,
            ModuleOutcome::Fail => fail_mods += 1,
            ModuleOutcome::Error => error_mods += 1,
            ModuleOutcome::TimeoutOrCrash => timeout_mods += 1,
        }
        println!(
            "{:<34} {:<8} {:>6} {:>5} {:>5} {:>5} {:>9.1} {:>9.1}",
            r.module,
            r.outcome.as_str(),
            r.tests,
            r.fail,
            r.error,
            r.skip,
            r.boot_ms,
            r.run_ms
        );
    }
    println!("{}", "=".repeat(90));
    println!(
        "SUMMARY vcpus={vcpus} jobs={worker_count} discovered={} quarantined={quarantined_count} ran={total} pass={pass_mods} skip={skip_mods} fail={fail_mods} error={error_mods} timeout={timeout_mods} total_tests={total_tests} wall_s={wall_s:.2}",
        discovered.len()
    );
    println!("{}", "=".repeat(90));

    for r in &reports {
        if !r.failure_log.is_empty() {
            eprintln!(
                "--- FAILURE OUTPUT: {} ({}) ---\n{}",
                r.module, r.result_line, r.failure_log
            );
        }
    }

    assert_eq!(
        (fail_mods, error_mods, timeout_mods),
        (0, 0, 0),
        "SMP CPython conformance failed: fail={fail_mods} error={error_mods} timeout={timeout_mods}"
    );
    assert!(pass_mods > 0, "expected at least one passing module");
}

#[test]
fn cpio_discovery_finds_py_and_verified_package_modules_and_filters_quarantine() {
    fn push_entry(out: &mut Vec<u8>, mode: u32, name: &str, data: &[u8]) {
        let fields = [
            1u32,
            mode,
            0,
            0,
            1,
            0,
            data.len() as u32,
            0,
            0,
            0,
            0,
            name.len() as u32 + 1,
            0,
        ];
        out.extend_from_slice(b"070701");
        for f in fields {
            out.extend_from_slice(format!("{f:08X}").as_bytes());
        }
        out.extend_from_slice(name.as_bytes());
        out.push(0);
        while !out.len().is_multiple_of(4) {
            out.push(0);
        }
        out.extend_from_slice(data);
        while !out.len().is_multiple_of(4) {
            out.push(0);
        }
    }

    let tmp = tempfile::tempdir().unwrap();
    let cpio_path = tmp.path().join("mini-conf.cpio");
    let mut cpio = Vec::new();
    push_entry(
        &mut cpio,
        0o100644,
        "usr/local/lib/python3.12/test/test_hmac.py",
        b"# hmac\n",
    );
    push_entry(
        &mut cpio,
        0o100644,
        "usr/local/lib/python3.12/test/test_threading.py",
        b"# quarantined\n",
    );
    push_entry(
        &mut cpio,
        0o100644,
        "usr/local/lib/python3.12/test/test_json/__init__.py",
        b"# verified package\n",
    );
    push_entry(
        &mut cpio,
        0o100644,
        "usr/local/lib/python3.12/test/test_json/test_decode.py",
        b"# nested submodule ignored\n",
    );
    push_entry(
        &mut cpio,
        0o100644,
        "usr/local/lib/python3.12/test/test_asyncio/__init__.py",
        b"# uncurated package\n",
    );
    push_entry(&mut cpio, 0, "TRAILER!!!", b"");
    std::fs::write(&cpio_path, cpio).unwrap();

    let safe = discover_cpio_test_modules(&cpio_path, PackageMode::Safe);
    assert_eq!(
        safe.iter().map(String::as_str).collect::<Vec<_>>(),
        vec!["test_hmac", "test_json", "test_threading"]
    );
    let all = discover_cpio_test_modules(&cpio_path, PackageMode::All);
    assert!(all.contains("test_asyncio"));
    let none = discover_cpio_test_modules(&cpio_path, PackageMode::None);
    assert!(!none.contains("test_json"));

    let skip = quarantined_set();
    assert!(skip.contains("test_threading"));
    assert!(!skip.contains("test_hmac"));
}
