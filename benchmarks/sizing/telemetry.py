"""Check an optional NVML and WDDM trace against the receipt, sample by sample."""

import gzip

from menus import check, digest


def confirm(result, path):
    check(digest(path) == result["traceSha256"], "trace checksum")
    m, g = result["memory"], result["gpu"]
    check(
        result["contextVerified"]
        and result["policyValidated"]
        and result["estimatedGpuBufferBytes"] + result["runtimeMarginBytes"]
        <= min(
            result["limitBytes"],
            result["device"]["nvmlFreeBytes"] - result["reserveBytes"],
            result["device"]["cudaFreeBytes"] - result["reserveBytes"],
        ),
        "budget mismatch",
    )
    prev, gap, samples, active = -1, 0, 0, 0
    low, peak, hot, remote, whole = 1 << 62, 0, 0, 0, 0
    closed = False
    with gzip.open(path, "rt", encoding="ascii") as f:
        check(
            f.readline().strip()
            == "elapsed_us,free,used,temperature,local,nonlocal,owned",
            "trace schema",
        )
        for line in f:
            t, free, used, temp, local, other, owned = map(int, line.split(","))
            check(
                t >= prev and free > result["reserveBytes"] and temp < 83,
                "device guard",
            )
            if samples == 0:
                start = used
                check(free == m["open_free"], "first sample")
            if owned:
                check(
                    not closed
                    and 0 < owned == g["owned"] <= local <= result["limitBytes"]
                    and other <= m["nonlocal_base"],
                    "WDDM residency",
                )
                low = min(low, local)
                if active:
                    gap = max(gap, t - prev)
                active += 1
            elif active:
                closed = True
            prev = t
            samples += 1
            peak, hot, remote, whole = (
                max(peak, local),
                max(hot, temp),
                max(remote, other),
                max(whole, used),
            )
    check(
        active > 0
        and active == m["resident_samples"]
        and samples == m["samples"]
        and peak == m["local_peak"]
        and low == m["local_floor"]
        and hot == m["peak_temp"]
        and remote == m["nonlocal_peak"]
        and whole == m["peak_used"]
        and whole - start == m["peak_increase"],
        "receipt disagrees with samples",
    )
    return dict(samples=samples, active=active, maxIntervalUS=gap)
