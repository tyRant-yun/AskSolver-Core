//! All monetary fields are integer centibb. Bet and Raise specify total commitments.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Action {
    Check,
    Bet(u32),
    Fold,
    Call,
    Raise(u32),
}
#[derive(Debug)]
pub enum Kind {
    Decision(usize),
    Folded(usize),
    Showdown,
}
#[derive(Debug)]
pub struct Node {
    pub kind: Kind,
    pub paid: [u32; 2],
    pub edges: Vec<(Action, usize)>,
}
// Values below 1<<17 are the original untagged fraction basis points.
const SIZE_AMOUNT: u32 = (1 << 17) - 1;
const SIZE_DEPTH_SHIFT: u32 = 17;
const SIZE_KIND_SHIFT: u32 = 20;

#[derive(Clone, Copy)]
pub enum RaiseSize {
    Fraction(u32),
    Multiple(u32),
    AllIn,
}

/// Encodes an optional one-based raise depth, plus typed sizing, in Rules::raises.
pub fn encode_raise_size(size: RaiseSize, depth: u32) -> Result<u32, String> {
    let (kind, amount) = match size {
        RaiseSize::Fraction(n @ 1..=100_000) => (0, n),
        RaiseSize::Multiple(n @ 10_001..=100_000) => (1, n),
        RaiseSize::AllIn => (2, 0),
        _ => return Err("raise size outside bounded reference limit".into()),
    };
    if depth > 4 {
        return Err("invalid raise depth".into());
    }
    Ok((kind << SIZE_KIND_SHIFT) | (depth << SIZE_DEPTH_SHIFT) | amount)
}

fn unpack_size(value: u32) -> (u32, u32, u32) {
    (
        value >> SIZE_KIND_SHIFT,
        (value >> SIZE_DEPTH_SHIFT) & 7,
        value & SIZE_AMOUNT,
    )
}

pub struct Rules {
    pub pot: u32,
    pub stacks: [u32; 2],
    pub minimum: u32,
    pub raise_cap: u32,
    /// Per-seat fractions in basis points of the pot after matching any outstanding bet.
    pub bets: [Vec<u32>; 2],
    pub raises: [Vec<u32>; 2],
}
/// Experimental, opt-in resident-tree legality. Ordinary raises and matched-SPR
/// all-ins are separate; the existing CPU/CLI Rules path is unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidentRaisePolicy {
    ordinary_bps: u32,
}

impl ResidentRaisePolicy {
    /// One ordinary raise of 60% of the pot after matching. The matched-SPR
    /// gate for an extra all-in is at most 3/2, including before the first raise.
    pub const SIXTY: Self = Self {
        ordinary_bps: 6_000,
    };

    pub fn new(ordinary_bps: u32) -> Result<Self, String> {
        if !(1..=100_000).contains(&ordinary_bps) {
            return Err("resident raise fraction outside supported range".into());
        }
        Ok(Self { ordinary_bps })
    }

    fn jam_allowed(self, cap: u32, high: u32, matched_pot: u128) -> bool {
        2 * u128::from(cap - high) <= 3 * matched_pot
    }
}

pub struct Tree {
    pub(crate) nodes: Vec<Node>,
    pub(crate) pot: u32,
}
impl Tree {
    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }
    pub fn build(r: &Rules) -> Result<Self, String> {
        Self::build_with_policy(r, None)
    }

    /// Uses each seat's opening sizes and minimum from Rules. The supplied
    /// policy replaces Rules::raises and Rules::raise_cap, which are not read.
    pub fn build_resident(r: &Rules, policy: ResidentRaisePolicy) -> Result<Self, String> {
        Self::build_with_policy(r, Some(policy))
    }

    fn build_with_policy(r: &Rules, policy: Option<ResidentRaisePolicy>) -> Result<Self, String> {
        if r.pot == 0 || r.minimum == 0 || r.stacks.contains(&0) {
            return Err("positive pot, stacks and minimum required".into());
        }
        for sizes in r
            .bets
            .iter()
            .chain(policy.is_none().then_some(&r.raises).into_iter().flatten())
        {
            if sizes.contains(&0)
                || sizes
                    .iter()
                    .collect::<std::collections::BTreeSet<_>>()
                    .len()
                    != sizes.len()
            {
                return Err("zero or duplicate size".into());
            }
        }
        let mut tree = Self {
            nodes: vec![],
            pot: r.pot,
        };
        tree.branch(r, policy, 0, [0, 0], false, r.minimum, 0)?;
        Ok(tree)
    }
    fn node(&mut self, kind: Kind, paid: [u32; 2]) -> usize {
        let id = self.nodes.len();
        self.nodes.push(Node {
            kind,
            paid,
            edges: vec![],
        });
        id
    }
    fn branch(
        &mut self,
        r: &Rules,
        policy: Option<ResidentRaisePolicy>,
        p: usize,
        paid: [u32; 2],
        checked: bool,
        last: u32,
        raises: u32,
    ) -> Result<usize, String> {
        if self.nodes.len() > 250_000 || raises > 128 {
            return Err("reference tree resource limit".into());
        }
        let id = self.node(Kind::Decision(p), paid);
        let q = 1 - p;
        let high = paid[q];
        let facing = high > paid[p];
        let mut edges = Vec::new();
        if facing {
            edges.push((Action::Fold, self.node(Kind::Folded(p), paid)));
            edges.push((Action::Call, self.node(Kind::Showdown, [high; 2])));
        } else {
            let next = if checked {
                self.node(Kind::Showdown, paid)
            } else {
                self.branch(r, policy, q, paid, true, last, raises)?
            };
            edges.push((Action::Check, next));
        }
        let cap = r.stacks[0].min(r.stacks[1]);
        if high < cap {
            let ordinary = policy.map_or(raises < r.raise_cap, |_| raises == 0);
            let sizes: &[u32] = match (facing, ordinary, policy.as_ref()) {
                (false, _, _) => &r.bets[p],
                (true, true, Some(profile)) => std::slice::from_ref(&profile.ordinary_bps),
                (true, true, None) => &r.raises[p],
                (true, false, _) => &[],
            };
            let pot = u128::from(r.pot) + 2 * u128::from(high);
            let mut targets = std::collections::BTreeSet::new();
            if policy.is_some_and(|profile| profile.jam_allowed(cap, high, pot)) {
                targets.insert(cap);
            }
            for &size in sizes {
                let (kind, depth, amount) = unpack_size(size);
                if depth != 0 && (!facing || depth != raises + 1) {
                    continue;
                }
                let to = match kind {
                    0 => high as u128 + (pot * amount as u128 + 5000) / 10000,
                    1 if facing => (high as u128 * amount as u128 + 5000) / 10000,
                    2 if facing => cap as u128,
                    _ => return Err("invalid encoded betting size".into()),
                };
                let target = to.min(cap as u128) as u32;
                if target > high && (target == cap || target - high >= last) {
                    targets.insert(target);
                }
            }
            for target in targets {
                let mut next = paid;
                next[p] = target;
                let child = self.branch(
                    r,
                    policy,
                    q,
                    next,
                    false,
                    target - high,
                    raises + u32::from(facing),
                )?;
                edges.push((
                    if facing {
                        Action::Raise(target)
                    } else {
                        Action::Bet(target)
                    },
                    child,
                ));
            }
        }
        self.nodes[id].edges = edges;
        Ok(id)
    }
}

pub mod three_street;
pub mod two_street;
