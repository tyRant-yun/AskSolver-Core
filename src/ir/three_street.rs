//! Exact public flop topology and deal admission. No flop strategy is inferred here.
use super::{
    two_street::{action_entries, TurnTree},
    Kind, ResidentRaisePolicy, Rules, Tree,
};
use crate::cards::{Card, Combo};
use std::collections::BTreeMap;

struct Continuation {
    turn: Rules,
    nodes: usize,
}

pub struct FlopTree {
    pub flop: Tree,
    board: [Card; 3],
    mask: u64,
    river: Rules,
    policy: Option<ResidentRaisePolicy>,
    by_paid: BTreeMap<u32, Option<Continuation>>,
    pub expanded_nodes: usize,
}

/// Count of retained action/combination cells in two compact FP32 tables.
/// Excludes scratch, device context, static maps, padding and descriptors.
#[derive(Debug, PartialEq, Eq)]
pub struct ResidentStatePlan {
    pub public_nodes: usize,
    /// [flop, turn, river] × [OOP, IP].
    pub cells: [[u64; 2]; 3],
    pub fp32_table_bytes: u64,
}

#[derive(Debug)]
pub struct TurnEdge {
    pub card: Card,
    pub matched_flop: u32,
    pub all_in: bool,
}

fn mask_add(mask: &mut u64, card: Card) -> Result<(), &'static str> {
    if card >= 52 || (*mask & (1u64 << card)) != 0 {
        return Err("repeated or invalid card");
    }
    *mask |= 1u64 << card;
    Ok(())
}
fn clone_rules(r: &Rules) -> Rules {
    Rules {
        pot: r.pot,
        stacks: r.stacks,
        minimum: r.minimum,
        raise_cap: r.raise_cap,
        bets: r.bets.clone(),
        raises: r.raises.clone(),
    }
}
impl FlopTree {
    pub fn board(&self) -> [Card; 3] {
        self.board
    }
    pub fn build(
        board: [Card; 3],
        flop: &Rules,
        turn: &Rules,
        river: &Rules,
        max_nodes: usize,
    ) -> Result<Self, String> {
        Self::build_with_policy(board, flop, turn, river, max_nodes, None)
    }

    /// Builds complete three-street topology with opt-in resident legality.
    /// This does not allocate solver state or run a GPU preflight.
    pub fn build_resident(
        board: [Card; 3],
        flop: &Rules,
        turn: &Rules,
        river: &Rules,
        max_nodes: usize,
        policy: ResidentRaisePolicy,
    ) -> Result<Self, String> {
        Self::build_with_policy(board, flop, turn, river, max_nodes, Some(policy))
    }

    fn build_with_policy(
        board: [Card; 3],
        flop: &Rules,
        turn: &Rules,
        river: &Rules,
        max_nodes: usize,
        policy: Option<ResidentRaisePolicy>,
    ) -> Result<Self, String> {
        let mut mask = 0;
        for c in board {
            mask_add(&mut mask, c)?;
        }
        let flop_tree = match policy {
            Some(profile) => Tree::build_resident(flop, profile)?,
            None => Tree::build(flop)?,
        };
        let mut expanded_nodes = flop_tree.nodes().len();
        if expanded_nodes > max_nodes {
            return Err("three-street public node budget exceeded".into());
        }
        let first = (0..52)
            .find(|c| mask & (1u64 << c) == 0)
            .ok_or("missing turn card")?;
        let mut by_paid = BTreeMap::<u32, Option<Continuation>>::new();
        for n in flop_tree.nodes() {
            if !matches!(n.kind, Kind::Showdown) {
                continue;
            }
            let matched = n.paid[0];
            if !by_paid.contains_key(&matched) {
                let stacks = flop.stacks.map(|s| s - matched);
                let c = if stacks.contains(&0) {
                    None
                } else {
                    let pot = u32::try_from(u64::from(flop.pot) + 2 * u64::from(matched))
                        .map_err(|_| "turn pot overflow")?;
                    let rules = Rules {
                        pot,
                        stacks,
                        ..clone_rules(turn)
                    };
                    let turn_board = [board[0], board[1], board[2], first];
                    let topology = match policy {
                        Some(profile) => TurnTree::build_resident(
                            turn_board,
                            &rules,
                            river,
                            max_nodes / 49,
                            profile,
                        )?,
                        None => TurnTree::build(turn_board, &rules, river, max_nodes / 49)?,
                    };
                    Some(Continuation {
                        turn: rules,
                        nodes: topology.expanded_nodes,
                    })
                };
                by_paid.insert(matched, c);
            }
            // An all-in terminal still has a turn chance node and 48 public river leaves.
            let per_turn = by_paid[&matched].as_ref().map_or(49, |c| c.nodes);
            expanded_nodes = expanded_nodes
                .checked_add(per_turn.checked_mul(49).ok_or("expanded count overflow")?)
                .ok_or("expanded count overflow")?;
            if expanded_nodes > max_nodes {
                return Err("three-street public node budget exceeded".into());
            }
        }
        Ok(Self {
            flop: flop_tree,
            board,
            mask,
            river: clone_rules(river),
            policy,
            by_paid,
            expanded_nodes,
        })
    }
    /// Counts both FP32 training tables for the measured blocker-compacted layout.
    /// Each positive-weight physical hand must be unique and flop-compatible.
    /// The result is a state footprint, never proof of peak VRAM admission.
    pub fn resident_state_plan(&self, root_width: [u32; 2]) -> Result<ResidentStatePlan, String> {
        if self.policy.is_none() || root_width.iter().any(|w| !(1..=1176).contains(w)) {
            return Err("resident tree and valid flop range widths required".into());
        }
        let first = (0..52).find(|&c| self.mask & (1u64 << c) == 0).unwrap();
        let mut counts = [action_entries(&self.flop), [0; 2], [0; 2]];
        let mut counted = BTreeMap::new();
        for (id, n) in self.flop.nodes().iter().enumerate() {
            if !matches!(n.kind, Kind::Showdown) {
                continue;
            }
            let entry = match counted.entry(n.paid[0]) {
                std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::btree_map::Entry::Vacant(e) => e.insert(
                    self.turn_tree(id, first)?
                        .map_or([[0; 2]; 2], |t| t.compact_action_entries()),
                ),
            };
            for street in 0..2 {
                for seat in 0..2 {
                    counts[street + 1][seat] += entry[street][seat];
                }
            }
        }
        // A retained physical combo blocks exactly two turn cards, then exactly
        // two of the 48 river cards. Summing over all public deals gives 47 and
        // 47×46 rows per original combo, not 49 and 49×48.
        let multiplicity = [1, 47, 47 * 46];
        let mut cells = [[0; 2]; 3];
        let mut bytes = 0u64;
        for street in 0..3 {
            for seat in 0..2 {
                let n = counts[street][seat]
                    .checked_mul(u64::from(root_width[seat]))
                    .and_then(|x| x.checked_mul(multiplicity[street]))
                    .ok_or("resident state count overflow")?;
                cells[street][seat] = n;
                bytes = n
                    .checked_mul(8)
                    .and_then(|x| bytes.checked_add(x))
                    .ok_or("resident byte count overflow")?;
            }
        }
        Ok(ResidentStatePlan {
            public_nodes: self.expanded_nodes,
            cells,
            fp32_table_bytes: bytes,
        })
    }

    pub fn turn_edge(&self, node: usize, card: Card) -> Option<TurnEdge> {
        let n = self.flop.nodes().get(node)?;
        if card >= 52 || self.mask & (1u64 << card) != 0 || !matches!(n.kind, Kind::Showdown) {
            return None;
        }
        let matched_flop = n.paid[0];
        Some(TurnEdge {
            card,
            matched_flop,
            all_in: self.by_paid.get(&matched_flop)?.is_none(),
        })
    }
    /// Expands the real board and preserves the ordered public history at the caller.
    /// None denotes an all-in continuation: deal two public cards with no more betting.
    pub fn turn_tree(&self, node: usize, card: Card) -> Result<Option<TurnTree>, String> {
        let e = self.turn_edge(node, card).ok_or("invalid turn edge")?;
        match &self.by_paid[&e.matched_flop] {
            None => Ok(None),
            Some(c) => {
                let board = [self.board[0], self.board[1], self.board[2], e.card];
                let sub = match self.policy {
                    Some(profile) => {
                        TurnTree::build_resident(board, &c.turn, &self.river, c.nodes, profile)?
                    }
                    None => TurnTree::build(board, &c.turn, &self.river, c.nodes)?,
                };
                Ok(Some(sub))
            }
        }
    }
    pub fn turn_probability(&self, card: Card, a: Combo, b: Combo) -> Result<f64, &'static str> {
        if card >= 52 || self.mask & (1u64 << card) != 0 {
            return Err("invalid turn card");
        }
        let mut mask = self.mask;
        for card in a.into_iter().chain(b) {
            mask_add(&mut mask, card)?;
        }
        Ok(if mask & (1u64 << card) == 0 {
            1. / 45.
        } else {
            0.
        })
    }
}
