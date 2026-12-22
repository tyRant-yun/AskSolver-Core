#![forbid(unsafe_code)]
#[path = "../cards.rs"]
pub mod cards;
#[cfg(feature = "compact-cpu")]
pub mod compact;
#[path = "../ir/mod.rs"]
pub mod ir;
use cards::{mask, rank, Combo};
use ir::{Action, Kind, Tree};

#[derive(Clone)]
struct Hand {
    combo: Combo,
    weight: f64,
    rank: u32,
}
type Profile = Vec<Vec<Vec<f64>>>;
pub struct Solver {
    tree: Tree,
    board: [u8; 5],
    hands: [Vec<Hand>; 2],
    regret: Profile,
    sum: Profile,
    mass: f64,
    alternating_rounds: usize,
}
fn mix(row: &[f64]) -> Vec<f64> {
    let total: f64 = row.iter().map(|x| x.max(0.)).sum();
    row.iter()
        .map(|x| {
            if total > 0. {
                x.max(0.) / total
            } else {
                1. / row.len() as f64
            }
        })
        .collect()
}
fn profile(table: &Profile) -> Profile {
    table
        .iter()
        .map(|n| n.iter().map(|r| mix(r)).collect())
        .collect()
}
pub struct Query {
    pub actions: Vec<Action>,
    pub strategy: Vec<f64>,
    pub action_ev: Option<Vec<f64>>,
    pub combo_path_mass: f64,
    pub node_path_mass: f64,
}
impl Solver {
    pub fn new(tree: Tree, board: [u8; 5], ranges: [Vec<(Combo, f64)>; 2]) -> Result<Self, String> {
        let mut used = 0u64;
        for c in board {
            if c >= 52 || used & (1 << c) != 0 {
                return Err("invalid board".into());
            }
            used |= 1 << c;
        }
        let mut hands: [Vec<Hand>; 2] = Default::default();
        for (p, range) in ranges.into_iter().enumerate() {
            let mut seen = std::collections::BTreeSet::new();
            let scale = range.iter().map(|x| x.1).fold(0., f64::max);
            for (mut combo, w) in range {
                combo.sort();
                if combo[1] >= 52
                    || combo[0] == combo[1]
                    || mask(combo) & used != 0
                    || !seen.insert(combo)
                    || !w.is_finite()
                    || w < 0.
                {
                    return Err("invalid combo or weight".into());
                }
                hands[p].push(Hand {
                    combo,
                    weight: if scale > 0. { w / scale } else { 0. },
                    rank: rank(board, combo),
                });
            }
        }
        let mut mass = 0.;
        for a in &hands[0] {
            for b in &hands[1] {
                if mask(a.combo) & mask(b.combo) == 0 {
                    mass += a.weight * b.weight
                }
            }
        }
        if mass <= 0. {
            return Err("no compatible positive deal mass".into());
        }
        let regret: Profile = tree
            .nodes
            .iter()
            .map(|n| match n.kind {
                Kind::Decision(p) => vec![vec![0.; n.edges.len()]; hands[p].len()],
                _ => vec![],
            })
            .collect();
        Ok(Self {
            tree,
            board,
            hands,
            sum: regret.clone(),
            regret,
            mass,
            alternating_rounds: 0,
        })
    }
    fn opponents(&self, p: usize, h: usize) -> Vec<f64> {
        let blocked = mask(self.hands[p][h].combo);
        self.hands[1 - p]
            .iter()
            .map(|b| {
                if mask(b.combo) & blocked == 0 {
                    b.weight
                } else {
                    0.
                }
            })
            .collect()
    }
    // Values integrate opponent reach. The hero chooses once for the whole information set.
    fn walk(
        &self,
        id: usize,
        p: usize,
        h: usize,
        opp: &[f64],
        own: f64,
        pi: &Profile,
        br: bool,
        mut update: Option<(&mut Profile, &mut Profile, Option<f64>)>,
    ) -> f64 {
        let n = &self.tree.nodes[id];
        let half = self.tree.pot as f64 / 2.;
        match n.kind {
            Kind::Folded(loser) => {
                let stake = half + n.paid[loser] as f64;
                opp.iter().sum::<f64>() * if loser == p { -stake } else { stake }
            }
            Kind::Showdown => {
                let stake = half + n.paid[p] as f64;
                self.hands[1 - p]
                    .iter()
                    .zip(opp)
                    .map(|(b, w)| {
                        use std::cmp::Ordering::*;
                        w * stake
                            * match self.hands[p][h].rank.cmp(&b.rank) {
                                Less => -1.,
                                Equal => 0.,
                                Greater => 1.,
                            }
                    })
                    .sum()
            }
            Kind::Decision(actor) => {
                let mut values = Vec::new();
                for (a, &(_, child)) in n.edges.iter().enumerate() {
                    let next_update = update
                        .as_mut()
                        .map(|(d, s, plus)| (&mut **d, &mut **s, *plus));
                    let v = if actor == p {
                        self.walk(child, p, h, opp, own * pi[id][h][a], pi, br, next_update)
                    } else {
                        let reach: Vec<_> = opp
                            .iter()
                            .enumerate()
                            .map(|(i, w)| w * pi[id][i][a])
                            .collect();
                        self.walk(child, p, h, &reach, own, pi, br, next_update)
                    };
                    values.push(v)
                }
                if actor != p {
                    return values.iter().sum();
                }
                if br {
                    return values.into_iter().fold(f64::NEG_INFINITY, f64::max);
                }
                let ev = values
                    .iter()
                    .zip(&pi[id][h])
                    .map(|(v, s)| v * s)
                    .sum::<f64>();
                if let Some((d, s, plus)) = update {
                    for (a, v) in values.into_iter().enumerate() {
                        d[id][h][a] += v - ev;
                        if plus.is_some() {
                            d[id][h][a] = d[id][h][a].max(0.);
                        }
                        s[id][h][a] += plus.unwrap_or(1.) * own * pi[id][h][a];
                    }
                }
                ev
            }
        }
    }
    pub fn train(&mut self, iterations: usize) {
        for _ in 0..iterations {
            let pi = profile(&self.regret);
            let mut regret = std::mem::take(&mut self.regret);
            let mut sum = std::mem::take(&mut self.sum);
            for p in 0..2 {
                for h in 0..self.hands[p].len() {
                    self.walk(
                        0,
                        p,
                        h,
                        &self.opponents(p, h),
                        1.,
                        &pi,
                        false,
                        Some((&mut regret, &mut sum, None)),
                    );
                }
            }
            self.regret = regret;
            self.sum = sum;
        }
    }
    /// Experimental alternating CFR+ with linearly weighted, own-reach averages.
    /// Use on a fresh solver and continue with this schedule for the entire run.
    pub fn train_plus(&mut self, iterations: usize) {
        self.train_alternating(iterations, true);
    }
    /// Alternating, unclipped, uniformly averaged control run.
    pub fn train_alternating_vanilla(&mut self, iterations: usize) {
        self.train_alternating(iterations, false);
    }
    fn train_alternating(&mut self, iterations: usize, plus: bool) {
        for _ in 0..iterations {
            self.alternating_rounds += 1;
            let weight = plus.then_some(self.alternating_rounds as f64);
            for p in 0..2 {
                // Rematch after the first seat's clipped update. For the active
                // seat all private hands still observe one frozen profile.
                let pi = profile(&self.regret);
                let mut regret = std::mem::take(&mut self.regret);
                let mut sum = std::mem::take(&mut self.sum);
                for h in 0..self.hands[p].len() {
                    self.walk(
                        0,
                        p,
                        h,
                        &self.opponents(p, h),
                        1.,
                        &pi,
                        false,
                        Some((&mut regret, &mut sum, weight)),
                    );
                }
                self.regret = regret;
                self.sum = sum;
            }
        }
    }
    /// Exact factored forward/backward values for training, with independent
    /// direct pair reference retained for the quality and saved-policy audit.
    pub fn train_plus_factored(&mut self, rounds: usize) -> Result<(), String> {
        use crate::{
            frozen_river::{evaluate_with_plans, FrozenNode},
            terminal_mass::RiverTerminalPlan,
        };
        let cards = self
            .hands
            .each_ref()
            .map(|hs| hs.iter().map(|h| h.combo).collect::<Vec<_>>());
        let weights = self
            .hands
            .each_ref()
            .map(|hs| hs.iter().map(|h| h.weight).collect::<Vec<_>>());
        let plans = [
            RiverTerminalPlan::new(self.board, &cards[0], &cards[1])?,
            RiverTerminalPlan::new(self.board, &cards[1], &cards[0])?,
        ];
        struct Update<'a> {
            tree: &'a Tree,
            profile: &'a Profile,
            traces: &'a [FrozenNode],
            regret: &'a mut Profile,
            sum: &'a mut Profile,
            seat: usize,
            round: f64,
        }
        impl Update<'_> {
            fn visit(&mut self, id: usize, own: &[f64]) {
                let node = &self.tree.nodes()[id];
                if let Kind::Decision(p) = node.kind {
                    if p == self.seat {
                        let row = &self.profile[id];
                        let cfv = &self.traces[id].counterfactual[p];
                        let actions = &self.traces[id].actions;
                        for h in 0..row.len() {
                            for a in 0..row[h].len() {
                                let delta = actions[a][h] - cfv[h];
                                self.regret[id][h][a] = (self.regret[id][h][a] + delta).max(0.);
                                self.sum[id][h][a] += self.round * own[h] * row[h][a];
                            }
                        }
                        for (a, &(_, child)) in node.edges.iter().enumerate() {
                            let next = own
                                .iter()
                                .zip(row)
                                .map(|(w, s)| w * s[a])
                                .collect::<Vec<_>>();
                            self.visit(child, &next);
                        }
                    } else {
                        for &(_, child) in &node.edges {
                            self.visit(child, own);
                        }
                    }
                }
            }
        }
        for _ in 0..rounds {
            self.alternating_rounds += 1;
            for seat in 0..2 {
                let profile = profile(&self.regret);
                let traces = evaluate_with_plans(
                    &self.tree,
                    [&cards[0], &cards[1]],
                    [&weights[0], &weights[1]],
                    &profile,
                    &plans,
                )?;
                Update {
                    tree: &self.tree,
                    profile: &profile,
                    traces: &traces,
                    regret: &mut self.regret,
                    sum: &mut self.sum,
                    seat,
                    round: self.alternating_rounds as f64,
                }
                .visit(0, &vec![1.; cards[seat].len()]);
            }
        }
        Ok(())
    }
    pub fn values(&self, best_response: bool) -> [f64; 2] {
        let pi = profile(&self.sum);
        std::array::from_fn(|p| {
            self.hands[p]
                .iter()
                .enumerate()
                .map(|(h, x)| {
                    x.weight
                        * self.walk(0, p, h, &self.opponents(p, h), 1., &pi, best_response, None)
                })
                .sum::<f64>()
                / self.mass
        })
    }
    pub fn exploitability(&self) -> f64 {
        self.values(true).iter().sum::<f64>() / 2.
    }
    pub fn query(&self, path: &[Action], mut combo: Combo) -> Result<Query, String> {
        let pi = profile(&self.sum);
        let mut id = 0;
        let mut reach = self
            .hands
            .each_ref()
            .map(|v| v.iter().map(|x| x.weight).collect::<Vec<_>>());
        for action in path {
            let n = &self.tree.nodes[id];
            let Kind::Decision(p) = n.kind else {
                return Err("path beyond terminal".into());
            };
            let a = n
                .edges
                .iter()
                .position(|e| e.0 == *action)
                .ok_or("illegal action")?;
            for (i, w) in reach[p].iter_mut().enumerate() {
                *w *= pi[id][i][a]
            }
            id = n.edges[a].1;
        }
        let n = &self.tree.nodes[id];
        let Kind::Decision(p) = n.kind else {
            return Err("terminal query".into());
        };
        combo.sort();
        let h = self.hands[p]
            .iter()
            .position(|x| x.combo == combo)
            .ok_or("unknown acting combo")?;
        let mut node_mass = 0.;
        let mut combo_mass = 0.;
        let mut opp = vec![];
        for (i, x) in self.hands[p].iter().enumerate() {
            let weights: Vec<_> = self.hands[1 - p]
                .iter()
                .zip(&reach[1 - p])
                .map(|(b, w)| {
                    if mask(x.combo) & mask(b.combo) == 0 {
                        *w
                    } else {
                        0.
                    }
                })
                .collect();
            let mass = reach[p][i] * weights.iter().sum::<f64>();
            node_mass += mass;
            if i == h {
                combo_mass = mass;
                opp = weights
            }
        }
        let denom = opp.iter().sum::<f64>();
        Ok(Query {
            actions: n.edges.iter().map(|e| e.0).collect(),
            strategy: pi[id][h].clone(),
            action_ev: (combo_mass > 0.).then(|| {
                n.edges
                    .iter()
                    .map(|e| self.walk(e.1, p, h, &opp, 1., &pi, false, None) / denom)
                    .collect()
            }),
            combo_path_mass: combo_mass / self.mass,
            node_path_mass: node_mass / self.mass,
        })
    }
}

impl Solver {
    pub fn tree(&self) -> &Tree {
        &self.tree
    }
}

mod river_reference;
pub mod turn;

pub mod turn_policy;

pub mod flop;
pub mod flop_factored_train;
pub mod flop_policy;
pub mod flop_train;
pub mod frozen_flop;
pub mod frozen_river;
pub mod frozen_turn;
pub mod terminal_mass;
pub mod turn_train;
