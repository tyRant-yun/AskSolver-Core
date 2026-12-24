//! Opt-in hard ceiling for an isolated Linux LP64 GNU worker, not a physical RAM probe.

#[derive(Clone, Copy, PartialEq, Debug)]
#[repr(C)]
struct Limits {
    soft: u64,
    hard: u64,
}

fn vm_size_bytes(status: &str) -> Result<u64, String> {
    let mut fields = status.lines().filter_map(|l| l.strip_prefix("VmSize:"));
    let bad = || "memory-limit: unknown /proc/self/status VmSize".to_string();
    let mut words = fields.next().ok_or_else(bad)?.split_ascii_whitespace();
    let kib = words
        .next()
        .ok_or_else(bad)?
        .parse::<u64>()
        .map_err(|_| bad())?;
    if kib == 0 || words.next() != Some("kB") || words.next().is_some() || fields.next().is_some() {
        return Err(bad());
    }
    kib.checked_mul(1024).ok_or_else(bad)
}

// Refuse to enlarge an inherited soft limit even if the inherited hard limit permits it.
fn plan(bytes: u64, vm_size: u64, inherited: Limits) -> Result<Limits, String> {
    if bytes < 4 * 1024 * 1024 || bytes <= vm_size {
        return Err("memory-limit: requested ceiling below native startup footprint".into());
    }
    if bytes > inherited.soft || inherited.soft > inherited.hard {
        return Err("memory-limit: requested ceiling exceeds inherited address-space limit".into());
    }
    Ok(Limits {
        soft: bytes,
        hard: bytes,
    })
}

#[cfg(all(
    feature = "linux-native-guard",
    target_os = "linux",
    target_pointer_width = "64",
    target_env = "gnu",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub(super) fn install(bytes: usize) -> Result<(), String> {
    // glibc LP64 x86_64/aarch64: rlim_t is unsigned long, RLIMIT_AS = 9.
    const RLIMIT_AS: std::ffi::c_int = 9;
    extern "C" {
        fn getrlimit(resource: std::ffi::c_int, out: *mut Limits) -> std::ffi::c_int;
        fn setrlimit(resource: std::ffi::c_int, input: *const Limits) -> std::ffi::c_int;
    }
    let os = |stage| format!("memory-limit: {stage}: {}", std::io::Error::last_os_error());
    let read = || {
        let mut limits = Limits { soft: 0, hard: 0 };
        // SAFETY: writable repr(C) two-rlim_t buffer; no retention by libc.
        if unsafe { getrlimit(RLIMIT_AS, &mut limits) } == 0 {
            Ok(limits)
        } else {
            Err(os("cannot read RLIMIT_AS"))
        }
    };
    let vm = std::fs::read_to_string("/proc/self/status")
        .map_err(|e| format!("memory-limit: cannot read native startup footprint: {e}"))?;
    let want = plan(bytes as u64, vm_size_bytes(&vm)?, read()?)?;
    // SAFETY: initialized repr(C) input lives through the call. Only affects this worker.
    if unsafe { setrlimit(RLIMIT_AS, &want) } != 0 {
        return Err(os("cannot install RLIMIT_AS"));
    }
    if read()? != want {
        return Err("memory-limit: RLIMIT_AS read-back mismatch".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_checked_unambiguous_kib() {
        assert_eq!(
            vm_size_bytes("Name: worker\nVmSize:\t8 kB\n").unwrap(),
            8192
        );
        for bad in [
            "",
            "VmRSS: 5 kB",
            "VmSize: 5 MB",
            "VmSize: 0 kB",
            "VmSize: -1 kB",
            "VmSize: 5 kB x",
            "VmSize: 1 kB\nVmSize: 2 kB",
            "VmSize: 18446744073709551615 kB",
        ] {
            assert!(vm_size_bytes(bad).is_err(), "{bad}");
        }
    }
    #[test]
    fn does_not_raise_inherited_limit_or_accept_below_footprint() {
        let mib = 1 << 20;
        let old = Limits {
            soft: 32 * mib,
            hard: 128 * mib,
        };
        assert_eq!(
            plan(16 * mib, 5 * mib, old).unwrap(),
            Limits {
                soft: 16 * mib,
                hard: 16 * mib
            }
        );
        assert!(plan(64 * mib, 5 * mib, old).is_err());
        assert!(plan(5 * mib, 5 * mib, old).is_err());
        assert!(plan(3 * mib, mib, old).is_err());
    }
}
