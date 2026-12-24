#![cfg(all(
    feature = "linux-native-guard",
    target_os = "linux",
    target_pointer_width = "64",
    target_env = "gnu",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[path = "../native_memory.rs"]
mod native_memory;

#[test]
fn ceiling_in_disposable_process() {
    if std::env::var_os("ASKSOLVER_TEST_RLIMIT_CHILD").is_none() {
        return;
    }
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let kib: usize = status
        .lines()
        .find_map(|s| s.strip_prefix("VmSize:"))
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .unwrap();
    let target = kib.checked_mul(1024).unwrap() + (32 << 20);
    assert!(native_memory::Limit::install(1).is_err());
    let _guard = native_memory::Limit::install(target).unwrap();
    assert!(Vec::<u8>::new().try_reserve_exact(4096).is_ok());
    assert!(Vec::<u8>::new().try_reserve_exact(target + 4096).is_err());
    assert!(native_memory::Limit::install(target + 4096).is_err());
}

#[test]
fn parent_ceiling_is_unchanged_after_worker_exit() {
    let limit_line = || {
        std::fs::read_to_string("/proc/self/limits")
            .unwrap()
            .lines()
            .find(|l| l.starts_with("Max address space"))
            .unwrap()
            .to_owned()
    };
    let before = limit_line();
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "ceiling_in_disposable_process",
            "--test-threads=1",
        ])
        .env("ASKSOLVER_TEST_RLIMIT_CHILD", "1")
        .output()
        .unwrap();
    assert!(
        child.status.success(),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&child.stdout),
        String::from_utf8_lossy(&child.stderr)
    );
    assert!(String::from_utf8_lossy(&child.stdout).contains("1 passed"));
    assert_eq!(before, limit_line());
}
