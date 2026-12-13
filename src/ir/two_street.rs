//! Two-street public tree with topology sharing, not strategy sharing.
use crate::cards::{mask, Card, Combo};
use crate::ir::{Kind, ResidentRaisePolicy, Rules, Tree};
use std::collections::BTreeMap;

pub struct TurnTree {
    pub turn: Tree,
    pub(crate) board: [Card; 4],
    board_mask: u64,
    // Reuse shapes where stacks and pot match. Policies still need distinct
    // keys for the full turn action path, river card and river history.
    river_by_paid: BTreeMap<u32, Option<Tree>>,
    pub expanded_nodes: usize,
}

/// Count actions per acting seat in a single public betting tree.
pub(crate) fn action_entries(tree: &Tree) -> [u64; 2] {
    let mut counts = [0; 2];
    for n in tree.nodes() {
        if let Kind::Decision(seat) = n.kind {
            counts[seat] += n.edges.len() as u64;
        }
    }
    counts
}

pub struct RiverEdge<'a> {
    pub card: Card,
    pub matched_turn: u32,
    /// None means both players are effectively all in and must show down.
    pub betting: Option<&'a Tree>,
}

impl TurnTree {
    /// River Rules supply menus, minimum and raise cap. Pot and stacks are
    /// derived for each turn continuation, instead of using its input values.
    pub fn build(
        board: [Card; 4],
        turn: &Rules,
        river: &Rules,
        limit: usize,
    ) -> Result<Self, String> {
        Self::build_with_policy(board, turn, river, limit, None)
    }

    /// Opt-in resident legality, with distinct opening menus for each street and seat.
    pub fn build_resident(
        board: [Card; 4],
        turn: &Rules,
        river: &Rules,
        limit: usize,
        policy: ResidentRaisePolicy,
    ) -> Result<Self, String> {
        Self::build_with_policy(board, turn, river, limit, Some(policy))
    }

    fn build_with_policy(
        board: [Card; 4],
        turn: &Rules,
        river: &Rules,
        limit: usize,
        policy: Option<ResidentRaisePolicy>,
    ) -> Result<Self, String> {
        let build = |r: &Rules| match policy {
            Some(profile) => Tree::build_resident(r, profile),
            None => Tree::build(r),
        };
        let mut board_mask = 0u64;
        for c in board {
            if c >= 52 || board_mask & (1u64 << c) != 0 {
                return Err("invalid turn board".into());
            }
            board_mask |= 1u64 << c;
        }
        let tree = build(turn)?;
        let mut expanded_nodes = tree.nodes().len();
        if expanded_nodes > limit {
            return Err("two-street public node budget exceeded".into());
        }

        let mut river_by_paid = BTreeMap::<u32, Option<Tree>>::new();
        for n in tree.nodes() {
            if !matches!(n.kind, Kind::Showdown) {
                continue;
            }
            let matched = n.paid[0];
            debug_assert_eq!(matched, n.paid[1]);
            if let std::collections::btree_map::Entry::Vacant(entry) = river_by_paid.entry(matched)
            {
                let [a, b] = turn.stacks.map(|s| s - matched);
                let pot = u32::try_from(u64::from(turn.pot) + 2 * u64::from(matched))
                    .map_err(|_| "river pot overflow")?;
                let continuation = if a.min(b) == 0 {
                    None
                } else {
                    Some(build(&Rules {
                        pot,
                        stacks: [a, b],
                        minimum: river.minimum,
                        raise_cap: river.raise_cap,
                        bets: river.bets.clone(),
                        raises: river.raises.clone(),
                    })?)
                };
                entry.insert(continuation);
            }
            let per_card = river_by_paid[&matched]
                .as_ref()
                .map_or(1, |t| t.nodes().len());
            expanded_nodes = expanded_nodes
                .checked_add(
                    48usize
                        .checked_mul(per_card)
                        .ok_or("expanded tree count overflow")?,
                )
                .ok_or("expanded tree count overflow")?;
            if expanded_nodes > limit {
                return Err("two-street public node budget exceeded".into());
            }
        }
        Ok(Self {
            turn: tree,
            board,
            board_mask,
            river_by_paid,
            expanded_nodes,
        })
    }

    /// River rows per representative river card across all turn paths.
    /// Templates share topology but each reaching history counts separately.
    pub(crate) fn compact_action_entries(&self) -> [[u64; 2]; 2] {
        let mut river = [0; 2];
        for n in self.turn.nodes() {
            if matches!(n.kind, Kind::Showdown) {
                if let Some(t) = self.river_by_paid[&n.paid[0]].as_ref() {
                    let entries = action_entries(t);
                    for p in 0..2 {
                        river[p] += entries[p];
                    }
                }
            }
        }
        [action_entries(&self.turn), river]
    }

    /// Publicly possible river, even if blocked by a particular private deal.
    pub fn river_edge(&self, turn_node: usize, card: Card) -> Option<RiverEdge<'_>> {
        let node = self.turn.nodes().get(turn_node)?;
        if !matches!(node.kind, Kind::Showdown)
            || card >= 52
            || self.board_mask & (1u64 << card) != 0
        {
            return None;
        }
        let matched_turn = node.paid[0];
        Some(RiverEdge {
            card,
            matched_turn,
            betting: self.river_by_paid.get(&matched_turn)?.as_ref(),
        })
    }

    /// Conditional on an ordered, compatible physical private deal.
    /// This is not the posterior chance probability for an entire range.
    pub fn probability(&self, edge_card: Card, a: Combo, b: Combo) -> Result<f64, &'static str> {
        if edge_card >= 52 || self.board_mask & (1u64 << edge_card) != 0 {
            return Err("invalid river card");
        }
        let mut used = self.board_mask;
        for c in a.into_iter().chain(b) {
            if c >= 52 || used & (1u64 << c) != 0 {
                return Err("invalid private deal");
            }
            used |= 1u64 << c;
        }
        Ok(if (mask(a) | mask(b)) & (1u64 << edge_card) != 0 {
            0.
        } else {
            1. / 44.
        })
    }
}
