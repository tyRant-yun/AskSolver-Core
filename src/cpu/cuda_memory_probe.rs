//! Native CUDA memory probe and allocation-only smoke test. Neither path
//! starts a solver or guarantees residency for a later process.
use std::io::Write;

#[cfg(all(windows, target_pointer_width = "64"))]
mod windows {
    use std::{
        ffi::{c_char, c_void},
        ptr,
        time::{SystemTime, UNIX_EPOCH},
    };
    type Handle = *mut c_void;
    type Dev = i32;
    type ResultCode = i32;
    const SEARCH_SYSTEM32: u32 = 0x0000_0800;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryExW(path: *const u16, file: Handle, flags: u32) -> Handle;
        fn GetProcAddress(module: Handle, symbol: *const c_char) -> *const c_void;
        fn FreeLibrary(module: Handle) -> i32;
    }

    struct Driver(Handle);
    impl Drop for Driver {
        fn drop(&mut self) {
            unsafe {
                FreeLibrary(self.0);
            }
        }
    }
    #[repr(C)]
    struct Uuid {
        bytes: [u8; 16],
    }
    fn ok(step: &str, code: ResultCode) -> Result<(), String> {
        if code == 0 {
            Ok(())
        } else {
            Err(format!("CUDA {step} failed ({code})"))
        }
    }

    type MemInfo = unsafe extern "system" fn(*mut usize, *mut usize) -> ResultCode;
    fn snapshot(mem: MemInfo) -> Result<(usize, usize), String> {
        let (mut free, mut total) = (0, 0);
        unsafe {
            ok("memory information", mem(&mut free, &mut total))?;
        }
        if total == 0 || free > total {
            return Err("CUDA memory sample failed invariants".into());
        }
        Ok((free, total))
    }
    fn with_device<T>(
        index: i32,
        visit: impl FnOnce(&Driver, &str, i32, MemInfo) -> Result<T, String>,
    ) -> Result<T, String> {
        let dll: Vec<u16> = "nvcuda.dll".encode_utf16().chain(Some(0)).collect();
        // Load from System32 only; never resolve from the current working directory.
        let raw = unsafe { LoadLibraryExW(dll.as_ptr(), ptr::null_mut(), SEARCH_SYSTEM32) };
        if raw.is_null() {
            return Err("CUDA driver not installed in System32".into());
        }
        let lib = Driver(raw);
        macro_rules! symbol {
            ($lib:expr, $name:literal, $signature:ty) => {{
                let addr = unsafe { GetProcAddress($lib.0, concat!($name, "\0").as_ptr().cast()) };
                if addr.is_null() {
                    return Err(concat!("CUDA missing symbol: ", $name).into());
                }
                // NVIDIA Driver API on Win64; the function signatures below use
                // the Driver API types, including size_t for _v2 memory reporting.
                unsafe { std::mem::transmute::<*const c_void, $signature>(addr) }
            }};
        }
        let init = symbol!(lib, "cuInit", unsafe extern "system" fn(u32) -> ResultCode);
        let version = symbol!(
            lib,
            "cuDriverGetVersion",
            unsafe extern "system" fn(*mut i32) -> ResultCode
        );
        let device = symbol!(
            lib,
            "cuDeviceGet",
            unsafe extern "system" fn(*mut Dev, i32) -> ResultCode
        );
        let uuid = symbol!(
            lib,
            "cuDeviceGetUuid_v2",
            unsafe extern "system" fn(*mut Uuid, Dev) -> ResultCode
        );
        let retain = symbol!(
            lib,
            "cuDevicePrimaryCtxRetain",
            unsafe extern "system" fn(*mut Handle, Dev) -> ResultCode
        );
        let release = symbol!(
            lib,
            "cuDevicePrimaryCtxRelease_v2",
            unsafe extern "system" fn(Dev) -> ResultCode
        );
        let push = symbol!(
            lib,
            "cuCtxPushCurrent_v2",
            unsafe extern "system" fn(Handle) -> ResultCode
        );
        let pop = symbol!(
            lib,
            "cuCtxPopCurrent_v2",
            unsafe extern "system" fn(*mut Handle) -> ResultCode
        );
        let mem = symbol!(
            lib,
            "cuMemGetInfo_v2",
            unsafe extern "system" fn(*mut usize, *mut usize) -> ResultCode
        );

        let (mut driver_version, mut selected) = (0, 0);
        let mut id = Uuid { bytes: [0; 16] };
        let mut ctx = ptr::null_mut();
        // All functions are bound while the library is alive. Retained context
        // is released on every branch; only a successful push requires a pop.
        unsafe {
            ok("init", init(0))?;
            ok("driver version", version(&mut driver_version))?;
            ok("device selection", device(&mut selected, index))?;
            ok("device UUID", uuid(&mut id, selected))?;
            ok("context retain", retain(&mut ctx, selected))?;
        }
        let id_hex = id
            .bytes
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        let measured: Result<T, String> = (|| {
            unsafe {
                ok("context push", push(ctx))?;
            }
            let value = visit(&lib, &id_hex, driver_version, mem);
            let mut popped = ptr::null_mut();
            let popped_ok = unsafe { ok("context pop", pop(&mut popped)) };
            let value = value?;
            popped_ok?;
            if popped != ctx {
                return Err("CUDA context stack mismatch".into());
            }
            Ok(value)
        })();
        let released = unsafe { ok("context release", release(selected)) };
        let value = measured?;
        released?;
        Ok(value)
    }

    pub fn read(index: i32) -> Result<(String, i32, usize, usize, u128), String> {
        with_device(index, |_, id, driver, mem| {
            let (free, total) = snapshot(mem)?;
            let sampled = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_err(|_| "invalid system clock")?
                .as_millis();
            Ok((id.to_owned(), driver, free, total, sampled))
        })
    }

    pub struct ArenaResult {
        pub before: usize,
        pub held: usize,
        pub released: usize,
        pub total: usize,
    }

    pub fn smoke(
        index: i32,
        expected_uuid: &str,
        reserve: usize,
        cap: usize,
        sizes: &[usize],
    ) -> Result<ArenaResult, String> {
        let requested = sizes
            .iter()
            .try_fold(0usize, |sum, size| sum.checked_add(*size))
            .ok_or("CUDA arena byte count overflow")?;
        with_device(index, |lib, uuid, _, mem| {
            if uuid != expected_uuid {
                return Err("CUDA arena device UUID mismatch".into());
            }
            let (before, total) = snapshot(mem)?;
            let available = cap.min(before.saturating_sub(reserve));
            if requested > available {
                return Err(format!("CUDA arena budget refused before allocation: need {requested} bytes, available {available}"));
            }
            macro_rules! function {
                ($name:literal, $ty:ty) => {{
                    let addr =
                        unsafe { GetProcAddress(lib.0, concat!($name, "\0").as_ptr().cast()) };
                    if addr.is_null() {
                        return Err(concat!("CUDA missing symbol: ", $name).into());
                    }
                    // Match the versioned CUDA Driver API and keep the module
                    // open throughout the callback.
                    unsafe { std::mem::transmute::<*const c_void, $ty>(addr) }
                }};
            }
            let alloc = function!(
                "cuMemAlloc_v2",
                unsafe extern "system" fn(*mut u64, usize) -> ResultCode
            );
            let free = function!("cuMemFree_v2", unsafe extern "system" fn(u64) -> ResultCode);
            let set = function!(
                "cuMemsetD8_v2",
                unsafe extern "system" fn(u64, u8, usize) -> ResultCode
            );
            let download = function!(
                "cuMemcpyDtoH_v2",
                unsafe extern "system" fn(*mut c_void, u64, usize) -> ResultCode
            );
            let sync = function!(
                "cuCtxSynchronize",
                unsafe extern "system" fn() -> ResultCode
            );
            let mut buffers = Vec::with_capacity(sizes.len());
            let verified = (|| -> Result<usize, String> {
                for &size in sizes {
                    let mut handle = 0u64;
                    unsafe {
                        ok("device allocation", alloc(&mut handle, size))?;
                    }
                    buffers.push((handle, size));
                }
                for (i, &(ptr, size)) in buffers.iter().enumerate() {
                    unsafe {
                        ok("device fill", set(ptr, 0x51 + i as u8, size))?;
                    }
                }
                unsafe {
                    ok("device synchronization", sync())?;
                }
                for (i, &(ptr, size)) in buffers.iter().enumerate() {
                    let expected = 0x51 + i as u8;
                    for offset in [0, size - 1] {
                        let mut got = 0u8;
                        unsafe {
                            ok(
                                "sentinel download",
                                download((&mut got as *mut u8).cast(), ptr + offset as u64, 1),
                            )?;
                        }
                        if got != expected {
                            return Err("CUDA arena sentinel mismatch".into());
                        }
                    }
                }
                let (held, held_total) = snapshot(mem)?;
                if held < reserve || held_total != total {
                    return Err("CUDA arena consumed the live safety reserve".into());
                }
                Ok(held)
            })();
            // Free every successful allocation, even after a later allocation,
            // fill or copy failed. No managed/host allocation fallback.
            let mut cleanup = Ok(());
            for (ptr, _) in buffers.into_iter().rev() {
                let result = unsafe { ok("device free", free(ptr)) };
                if cleanup.is_ok() {
                    cleanup = result;
                }
            }
            let held = verified?;
            cleanup?;
            let (released, released_total) = snapshot(mem)?;
            if released_total != total {
                return Err("CUDA context total changed after release".into());
            }
            Ok(ArenaResult {
                before,
                held,
                released,
                total,
            })
        })
    }
}

pub fn run(index: &str, source_commit: &str, out: &mut impl Write) -> Result<(), String> {
    let ordinal: i32 = index
        .parse::<i32>()
        .ok()
        .filter(|n| *n >= 0)
        .ok_or("invalid CUDA device ordinal")?;
    #[cfg(all(windows, target_pointer_width = "64"))]
    {
        let (uuid, driver, free, total, sampled) = windows::read(ordinal)?;
        writeln!(
            out,
            r#"{{"protocol":"riverline-cuda-memory-probe/1","sourceCommit":"{source_commit}","ordinal":{ordinal},"deviceUuid":"{uuid}","driverApiVersion":{driver},"freeBytes":{free},"totalBytes":{total},"sampledAtUnixMs":{sampled},"gpuAdmission":"not-evaluated"}}"#,
        ).map_err(|e| e.to_string())
    }
    #[cfg(not(all(windows, target_pointer_width = "64")))]
    {
        let _ = (ordinal, source_commit, out);
        Err("live CUDA memory probe currently supports Windows x64 only".into())
    }
}

pub fn run_arena(args: &[String], source_commit: &str, out: &mut impl Write) -> Result<(), String> {
    let [index, uuid, reserve, cap, sizes @ ..] = args else {
        return Err(
            "CUDA arena needs ordinal, UUID, reserve bytes, max bytes and buffer sizes".into(),
        );
    };
    let ordinal = index
        .parse::<i32>()
        .ok()
        .filter(|n| *n >= 0)
        .ok_or("invalid CUDA device ordinal")?;
    let amount = |v: &str| {
        v.parse::<usize>()
            .ok()
            .filter(|n| *n > 0)
            .ok_or("invalid CUDA arena byte count")
    };
    let (reserve, cap) = (amount(reserve)?, amount(cap)?);
    if uuid.len() != 32
        || !uuid
            .bytes()
            .all(|x| x.is_ascii_digit() || (b'a'..=b'f').contains(&x))
        || sizes.is_empty()
        || sizes.len() > 8
    {
        return Err("CUDA arena needs a valid UUID and 1–8 buffers".into());
    }
    let sizes = sizes
        .iter()
        .map(|s| amount(s))
        .collect::<Result<Vec<_>, _>>()?;
    let requested = sizes
        .iter()
        .try_fold(0usize, |sum, size| sum.checked_add(*size))
        .ok_or("CUDA arena byte count overflow")?;
    #[cfg(all(windows, target_pointer_width = "64"))]
    {
        let r = windows::smoke(ordinal, uuid, reserve, cap, &sizes)?;
        let buffers = sizes.len();
        let (before, held, released, total) = (r.before, r.held, r.released, r.total);
        writeln!(out,
            r#"{{"protocol":"riverline-cuda-arena-smoke/1","sourceCommit":"{source_commit}","deviceUuid":"{uuid}","requestedBytes":{requested},"buffers":{buffers},"freeBeforeBytes":{before},"freeWhileHeldBytes":{held},"freeAfterBytes":{released},"totalBytes":{total},"reserveBytes":{reserve},"status":"allocate-fill-readback-release","gpuAdmission":"not-evaluated"}}"#
        ).map_err(|e| e.to_string())
    }
    #[cfg(not(all(windows, target_pointer_width = "64")))]
    {
        let _ = (ordinal, source_commit, out, reserve, cap, requested);
        Err("CUDA arena smoke test currently supports Windows x64 only".into())
    }
}
