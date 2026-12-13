//! Native independent engine entry point for isolated client integration.
mod cuda_memory_probe;
mod flop_capacity_stdin;
#[path = "flop_export.rs"]
mod flop_export;
mod native_memory;
mod resident_state_plan;
mod river_cpu_review;
#[path = "turn_export.rs"]
mod turn_export;
mod turn_factored_trial;
use std::io::{self, BufWriter, Write};

fn source_commit() -> Result<&'static str, String> {
    let pin = option_env!("RIVERLINE_INDEPENDENT_SOURCE_COMMIT").unwrap_or("");
    if pin.len() == 40
        && pin
            .bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
    {
        Ok(pin)
    } else {
        Err("independent build is not identified".into())
    }
}
fn run(args: &[String], out: &mut impl Write, log: &mut impl Write) -> Result<(), String> {
    let commit = source_commit()?;
    let mut memory_guard = None;
    let mut memory_cap = 0usize;
    let args = match args {
        [flag, bytes, mode, tail @ ..]
            if flag == "--memory-limit"
                && matches!(
                    mode.as_str(),
                    "turn"
                        | "turn-alternating-review"
                        | "turn-factored-trial-stdin"
                        | "river-cpu-review"
                        | "river-wide-review-stdin"
                        | "flop"
                        | "flop-factored"
                        | "flop-medium-review"
                        | "flop-adaptive-review-stdin"
                        | "flop-adaptive-review"
                        | "flop-capacity-stdin"
                        | "flop-capacity-compact-stdin"
                        | "flop-uniform-review-stdin"
                        | "flop-wide-progress-stdin"
                ) =>
        {
            let limit = bytes
                .parse::<usize>()
                .map_err(|_| "memory-limit: invalid byte count")?;
            if limit > 4_294_967_296 {
                return Err("memory-limit: unsupported byte count".into());
            }
            memory_guard = Some(native_memory::Limit::install(limit)?);
            memory_cap = limit;
            writeln!(log, "memory-limit	{limit}").map_err(|e| e.to_string())?;
            log.flush().map_err(|e| e.to_string())?;
            &args[2..2 + 1 + tail.len()]
        }
        _ => args,
    };
    let _hold_guard = memory_guard;
    match args {
        [mode] if mode == "turn-factored-trial-stdin" && _hold_guard.is_some() => {
            turn_factored_trial::run(io::stdin().lock(), out, log, memory_cap)?;
        }
        [mode] if mode == "flop-capacity-stdin" && _hold_guard.is_some() => {
            flop_capacity_stdin::run(io::stdin().lock(), out)?;
        }
        [mode] if mode == "flop-capacity-compact-stdin" && _hold_guard.is_some() => {
            flop_capacity_stdin::compact(io::stdin().lock(), out)?;
        }
        [mode] if mode == "flop-uniform-review-stdin" && _hold_guard.is_some() => {
            flop_capacity_stdin::uniform(io::stdin().lock(), out)?;
        }
        [mode, rounds] if mode == "flop-wide-progress-stdin" && _hold_guard.is_some() => {
            let count = rounds
                .parse::<usize>()
                .map_err(|_| "invalid wide progress rounds")?;
            flop_capacity_stdin::wide_progress(io::stdin().lock(), out, log, memory_cap, count)?;
        }
        [mode, tail @ ..] if mode == "cuda-arena-check" => {
            cuda_memory_probe::run_arena(tail, commit, out)?
        }
        [mode, ordinal] if mode == "cuda-memory-probe" => {
            cuda_memory_probe::run(ordinal, commit, out)?
        }
        [mode] if mode == "--describe" => {
            let probe_capability = if cfg!(all(windows, target_pointer_width = "64")) {
                r#","cuda-memory-probe/1""#
            } else {
                ""
            };
            writeln!(out, r#"{{"protocol":"riverline-independent-cli/1","sourceCommit":"{commit}","capabilities":["bounded-turn-tsv/2","bounded-flop-tsv/1","factored-flop-review-tsv/1","alternating-turn-tsv/2","bounded-river-tsv/2","typed-raise-menus/1","resident-state-plan/1"{probe_capability}]}}"#)
                .map_err(|e| e.to_string())?;
        }
        [mode] if mode == "river-wide-review-stdin" && _hold_guard.is_some() => {
            river_cpu_review::run_framed(io::stdin().lock(), out, log)?;
        }
        [mode, tail @ ..] if mode == "river-cpu-review" && _hold_guard.is_some() => {
            river_cpu_review::run(tail, out, log)?;
        }
        [mode, tail @ ..] if mode == "resident-state-plan" => {
            resident_state_plan::run(tail, commit, out)?
        }
        [mode, tail @ ..] if mode == "turn" => turn_export::run(tail, out, log)?,
        [mode, tail @ ..] if mode == "turn-alternating-review" && _hold_guard.is_some() => {
            turn_export::run_schedule(tail, out, log, true)?;
        }
        [mode, tail @ ..] if mode == "flop" && tail.len() == 11 => {
            // Fixed production-facing boundary for now. No reference/shape switches.
            flop_export::run(tail, out, log)?;
        }
        [mode, tail @ ..] if mode == "flop-factored" && tail.len() == 11 => {
            let opts = std::iter::once("--factored-review".to_string())
                .chain(tail.iter().cloned())
                .collect::<Vec<_>>();
            flop_export::run(&opts, out, log)?;
        }
        [mode, tail @ ..] if mode == "flop-adaptive-review" && _hold_guard.is_some() => {
            flop_export::run_adaptive_args(tail, out, log, memory_cap)?;
        }
        [mode] if mode == "flop-adaptive-review-stdin" && _hold_guard.is_some() => {
            flop_export::run_adaptive_frame(io::stdin().lock(), out, log, memory_cap)?;
        }
        [mode, tail @ ..]
            if mode == "flop-medium-review" && tail.len() == 11 && _hold_guard.is_some() =>
        {
            flop_export::run_with_admission(tail, out, log, Some(true))?;
        }
        _ => {
            return Err(
                "unsupported mode (expected --describe, turn, flop, or flop-factored)".into(),
            )
        }
    }
    out.flush().map_err(|e| e.to_string())
}
fn main() {
    let mut log = io::stderr().lock();
    let mut out = BufWriter::new(io::stdout().lock());
    if let Err(e) = run(
        &std::env::args().skip(1).collect::<Vec<_>>(),
        &mut out,
        &mut log,
    ) {
        let _ = writeln!(log, "error\t{e}");
        std::process::exit(2);
    }
}
