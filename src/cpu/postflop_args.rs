use riverline_river_cpu::{
    cards::{combo, Combo},
    ir::{encode_raise_size, RaiseSize, Rules},
};

type Hand = (Combo, f64);

fn list(value: &str) -> Result<Vec<u32>, String> {
    if value == "-" {
        return Ok(vec![]);
    }
    let values: Vec<u32> = value
        .split(',')
        .map(|s| {
            s.parse()
                .map_err(|_| "invalid basis-point size".to_string())
        })
        .collect::<Result<_, _>>()?;
    if values.len() > 8 || values.iter().any(|&s| s == 0 || s > 100_000) {
        return Err("size outside bounded reference limit".into());
    }
    Ok(values)
}

fn raise_list(value: &str, cap: u32) -> Result<Vec<u32>, String> {
    if value == "-" {
        return Ok(vec![]);
    }
    let out = value
        .split(',')
        .map(|entry| {
            let (depth, size) = if let Some(rest) = entry.strip_prefix('@') {
                let (depth, size) = rest
                    .split_once(':')
                    .ok_or("invalid raise depth separator")?;
                let depth: u32 = depth.parse().map_err(|_| "invalid raise depth")?;
                if depth == 0 || depth > cap {
                    return Err("raise depth exceeds configured cap".into());
                }
                (depth, size)
            } else {
                (0, entry)
            };
            let size = if size == "jam" {
                RaiseSize::AllIn
            } else if let Some(multiplier) = size.strip_suffix('x') {
                RaiseSize::Multiple(
                    multiplier
                        .parse()
                        .map_err(|_| "invalid raise-to multiple")?,
                )
            } else {
                RaiseSize::Fraction(size.parse().map_err(|_| "invalid raise fraction")?)
            };
            encode_raise_size(size, depth)
        })
        .collect::<Result<Vec<_>, String>>()?;
    let unique = out.iter().collect::<std::collections::BTreeSet<_>>();
    if out.len() > 8 || unique.len() != out.len() {
        return Err("too many or duplicate raise sizes".into());
    }
    Ok(out)
}

pub fn range(value: &str) -> Result<Vec<Hand>, String> {
    value
        .split(',')
        .map(|entry| {
            let (hand, weight) = entry.split_once(':').ok_or("expected combo:weight")?;
            let weight: f64 = weight.parse().map_err(|_| "invalid combo weight")?;
            if !weight.is_finite() || weight <= 0. {
                return Err("supply only finite, positive combo weights".into());
            }
            Ok((combo(hand).map_err(|_| "invalid combo")?, weight))
        })
        .collect()
}

pub fn street(value: &str, pot: u32, stack: u32, minimum: u32) -> Result<Rules, String> {
    let menu: Vec<_> = value.split('/').collect();
    let [cap, b0, b1, r0, r1] = menu.as_slice() else {
        return Err("expected cap/oop-bets/ip-bets/oop-raises/ip-raises".into());
    };
    let raise_cap = cap.parse().map_err(|_| "invalid raise cap")?;
    if raise_cap > 4 {
        return Err("raise cap exceeds bounded reference limit".into());
    }
    Ok(Rules {
        pot,
        stacks: [stack; 2],
        minimum,
        raise_cap,
        bets: [list(b0)?, list(b1)?],
        raises: [raise_list(r0, raise_cap)?, raise_list(r1, raise_cap)?],
    })
}
