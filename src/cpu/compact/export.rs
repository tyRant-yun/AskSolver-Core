//! Frozen physical average/1. Only the permutations for one turn are live.
//! The native evaluator visits canonical boards, but the public Study
//! evaluator consumes physical boards in deck order (rivers before turns).
use super::*;
use crate::ir::{Action, Kind, Node, Tree};
use std::io::{self, Write};

fn witness(w: &mut impl Write, tree: &Tree, n: &Node, river: bool) -> io::Result<()> {
    let amount = |p: usize| tree.pot + 2 * n.paid[p];
    match n.kind {
        Kind::Decision(p) => {
            write!(w, "d {p} {}", tree.pot)?;
            for &(a, _) in &n.edges {
                let code = match a {
                    Action::Fold => -2,
                    Action::Call => -1,
                    Action::Check => 0,
                    Action::Bet(x) | Action::Raise(x) => i64::from(x),
                };
                write!(w, " {code}")?;
            }
            writeln!(w)
        }
        Kind::Folded(p) => writeln!(w, "f {p} {}", amount(p)),
        Kind::Showdown => writeln!(w, "{} {}", if river { "s" } else { "c" }, amount(0)),
    }
}

/// Binding for the ordered public template. Betting is independent of cards.
pub fn topology(model: &FlopTree, mut w: impl Write) -> io::Result<()> {
    let mut cards = (0..52).filter(|c| !model.board().contains(c));
    let t = cards.next().unwrap();
    let r = cards.next().unwrap();
    for n in model.flop.nodes() {
        witness(&mut w, &model.flop, n, false)?;
    }
    for (i, n) in model.flop.nodes().iter().enumerate() {
        if !matches!(n.kind, Kind::Showdown) {
            continue;
        }
        if let Some(turn) = model.turn_tree(i, t).map_err(io::Error::other)? {
            for (j, m) in turn.turn.nodes().iter().enumerate() {
                witness(&mut w, &turn.turn, m, false)?;
                if matches!(m.kind, Kind::Showdown) {
                    let edge = turn.river_edge(j, r).unwrap();
                    for _ in 0..48 {
                        if let Some(tree) = edge.betting {
                            for leaf in tree.nodes() {
                                witness(&mut w, tree, leaf, true)?;
                            }
                        } else {
                            witness(&mut w, &turn.turn, m, true)?;
                        }
                    }
                }
            }
        } else {
            witness(&mut w, &model.flop, n, false)?;
            for _ in 0..48 {
                witness(&mut w, &model.flop, n, true)?;
            }
        }
    }
    w.flush()
}

type Map = [Vec<usize>; 2];
fn projection(board: &Board, ts: (u8, u8), rs: (u8, u8)) -> Map {
    // Inverse of audit::Index's forward permutation. Switch river first.
    std::array::from_fn(|p| {
        // Enumerating the live second cards in ascending bit order gives
        // the physical lexicographic order without sorting every river.
        let mut index = [[0u16; 52]; 52];
        let mut live = [0u64; 52];
        for (i, h) in board.hands[p].iter().enumerate() {
            let [a, b] = h
                .cards
                .map(|c| plan::switch(plan::switch(c, rs.0, rs.1), ts.0, ts.1) as usize);
            let (x, y) = (a.min(b), a.max(b));
            index[x][y] = i as u16;
            live[x] |= 1 << y;
        }
        let mut rows = Vec::with_capacity(board.hands[p].len());
        for (x, mut bits) in live.into_iter().enumerate() {
            while bits != 0 {
                rows.push(index[x][bits.trailing_zeros() as usize] as usize);
                bits &= bits - 1;
            }
        }
        assert_eq!(rows.len(), board.hands[p].len());
        rows
    })
}
fn deal(board: &Board, card: u8) -> (usize, &Board, (u8, u8)) {
    let (index, b) = board
        .deals
        .iter()
        .enumerate()
        .find(|(_, b)| b.represented.contains(&card))
        .unwrap();
    (index, b, (card % 4, b.card % 4))
}

#[derive(Clone, Copy)]
struct Row {
    seat: usize,
    k: usize,
    start: usize,
}
fn take(n: &Node, map: &Map, cursor: &mut usize) -> Option<Row> {
    let Kind::Decision(seat) = n.kind else {
        return None;
    };
    let k = n.edges.len();
    let start = *cursor;
    if k > 1 {
        *cursor += k * map[seat].len();
    }
    Some(Row { seat, k, start })
}
impl Row {
    fn emit<T: Cell, const NATIVE: bool>(
        self,
        w: &mut impl Write,
        bank: &[T],
        map: &Map,
    ) -> io::Result<()> {
        let hand = &map[self.seat];
        // Bound the stack independently of the range and write whole
        // stretches of one action in the requested little-endian format.
        let size = if NATIVE { std::mem::size_of::<T>() } else { 4 };
        let mut buffer = [0u8; 1024];
        for a in 0..self.k {
            let base = self.start + a * hand.len();
            for part in hand.chunks(buffer.len() / size) {
                let bytes = &mut buffer[..part.len() * size];
                for (&i, word) in part.iter().zip(bytes.chunks_exact_mut(size)) {
                    let x = if self.k == 1 { T::ONE } else { bank[base + i] };
                    if NATIVE {
                        x.write_code(word);
                    } else {
                        word.copy_from_slice(&x.read::<false>().to_le_bytes());
                    }
                }
                w.write_all(bytes)?;
            }
        }
        Ok(())
    }
}

fn flop_rows(tree: &Tree, i: usize, map: &Map, cursor: &mut usize, out: &mut Vec<Row>) {
    let n = &tree.nodes()[i];
    if let Some(row) = take(n, map, cursor) {
        for &(_, j) in &n.edges {
            flop_rows(tree, j, map, cursor, out);
        }
        out.push(row);
    }
}

impl Start<'_> {
    pub fn witness(self, mut w: impl Write) -> io::Result<()> {
        match self {
            Start::Flop(m) => return topology(m, w),
            Start::River(r, _) => {
                for n in r.nodes() {
                    witness(&mut w, r, n, true)?;
                }
            }
            Start::Turn(t) => {
                for n in t.turn.nodes() {
                    witness(&mut w, &t.turn, n, false)?;
                }
                let card = (0..52).find(|c| !t.board.contains(c)).unwrap();
                for (i, n) in t.turn.nodes().iter().enumerate() {
                    if let Some(e) = t.river_edge(i, card) {
                        if let Some(r) = e.betting {
                            for leaf in r.nodes() {
                                witness(&mut w, r, leaf, true)?;
                            }
                        } else {
                            witness(&mut w, &t.turn, n, true)?;
                        }
                    }
                }
            }
        }
        w.flush()
    }
}

// Direct roots use physical preorder. A child bank contains every river
// continuation for that card, without the hands it blocks.
fn emit_tree<T: Cell, const NATIVE: bool>(
    tree: &Tree,
    map: &Map,
    bank: &Bank<T>,
    w: &mut impl Write,
) -> io::Result<()> {
    let mut pos = 0;
    for n in tree.nodes() {
        if let Some(row) = take(n, map, &mut pos) {
            row.emit::<T, NATIVE>(w, &bank.average, map)?;
        }
    }
    assert_eq!(pos, bank.average.len());
    Ok(())
}
impl<T: Cell> Kernel<T> {
    fn write_start<const NATIVE: bool>(
        &self,
        model: Start,
        root: &Board,
        mut w: impl Write,
    ) -> io::Result<()> {
        let map = projection(root, (0, 0), (0, 0));
        match model {
            Start::Flop(m) => return self.freeze::<NATIVE>(m, root, w),
            Start::River(r, _) => emit_tree::<T, NATIVE>(r, &map, &self.flop, &mut w)?,
            Start::Turn(t) => {
                emit_tree::<T, NATIVE>(&t.turn, &map, &self.flop, &mut w)?;
                for card in (0..52).filter(|c| !t.board.contains(c)) {
                    let (d, r, swap) = deal(root, card);
                    let map = projection(r, swap, (0, 0));
                    let mut branch = 0;
                    for i in 0..t.turn.nodes().len() {
                        if let Some(e) = t.river_edge(i, card) {
                            let job = &self.jobs[branch * root.deals.len() + d];
                            if let Some(tree) = e.betting {
                                emit_tree::<T, NATIVE>(tree, &map, &job.bank, &mut w)?;
                            }
                            branch += 1;
                        }
                    }
                }
            }
        }
        w.flush()
    }
    fn freeze<const NATIVE: bool>(
        &self,
        model: &FlopTree,
        root: &Board,
        mut w: impl Write,
    ) -> io::Result<()> {
        let map = projection(root, (0, 0), (0, 0));
        let mut cursor = 0;
        let mut rows = vec![];
        flop_rows(&model.flop, 0, &map, &mut cursor, &mut rows);
        assert_eq!(cursor, self.flop.average.len());
        for row in rows {
            row.emit::<T, NATIVE>(&mut w, &self.flop.average, &map)?;
        }
        let cards = (0..52).filter(|c| !model.board().contains(c));
        for t in cards.clone() {
            let (d, turn, ts) = deal(root, t);
            let tmap = projection(turn, ts, (0, 0));
            let rivers = cards
                .clone()
                .filter(|&r| r != t)
                .map(|r| {
                    let (index, river, rs) = deal(turn, plan::switch(r, ts.0, ts.1));
                    (index, projection(river, ts, rs))
                })
                .collect::<Vec<_>>();
            let mut deferred = vec![];
            let branches = model
                .flop
                .nodes()
                .iter()
                .enumerate()
                .filter(|(_, n)| matches!(n.kind, Kind::Showdown));
            for (b, (i, _)) in branches.enumerate() {
                let bank = &self.jobs[b * root.deals.len() + d].bank.average;
                let mut pos = 0;
                if let Some(shape) = model.turn_tree(i, turn.card).map_err(io::Error::other)? {
                    for (j, n) in shape.turn.nodes().iter().enumerate() {
                        if let Some(row) = take(n, &tmap, &mut pos) {
                            deferred.push((bank, row));
                        }
                        if !matches!(n.kind, Kind::Showdown) {
                            continue;
                        }
                        let edge = shape.river_edge(j, turn.deals[0].card).unwrap();
                        let Some(tree) = edge.betting else { continue };
                        let mut counts = [0; 2];
                        for m in tree.nodes() {
                            if let Kind::Decision(p) = m.kind {
                                if m.edges.len() > 1 {
                                    counts[p] += m.edges.len();
                                }
                            }
                        }
                        let mut starts = Vec::with_capacity(turn.deals.len() + 1);
                        starts.push(pos);
                        for r in &turn.deals {
                            pos += counts[0] * r.hands[0].len() + counts[1] * r.hands[1].len();
                            starts.push(pos);
                        }
                        for (k, map) in &rivers {
                            let mut at = starts[*k];
                            for m in tree.nodes() {
                                if let Some(row) = take(m, map, &mut at) {
                                    row.emit::<T, NATIVE>(&mut w, bank, map)?;
                                }
                            }
                            assert_eq!(at, starts[*k + 1]);
                        }
                    }
                }
                assert_eq!(pos, bank.len());
            }
            for (bank, row) in deferred {
                row.emit::<T, NATIVE>(&mut w, bank, &tmap)?;
            }
        }
        w.flush()
    }
}
impl Solver<'_> {
    /// Stream raw average weights. Positive per-decision scales cancel on normalization.
    pub fn write_average_v1(&self, w: impl Write) -> io::Result<()> {
        self.write_average::<false>(w)
    }

    /// Same physical order and forced values as v1, in the native unsigned
    /// average-cell dtype. No additional quantization or scale multiplication.
    pub fn write_average_native_v1(&self, w: impl Write) -> io::Result<()> {
        self.write_average::<true>(w)
    }

    fn write_average<const NATIVE: bool>(&self, w: impl Write) -> io::Result<()> {
        if self.rounds == 0 {
            return Err(io::Error::other("empty policy"));
        }
        let board = &self.plan.board;
        match &self.storage {
            Storage::Byte(k) => k.write_start::<NATIVE>(self.model, board, w),
            Storage::Compact(k) => k.write_start::<NATIVE>(self.model, board, w),
            Storage::Float(k) => k.write_start::<NATIVE>(self.model, board, w),
        }
    }
}

#[test]
fn ordered_physical_rows_cross_buffer_boundaries() {
    let range = (0..47)
        .flat_map(|x| (x + 1..47).map(move |y| ([x, y], 1.)))
        .collect();
    let board = Board::root(&[47, 48, 49, 50, 51], &[range, vec![]], false);
    let map = projection(&board, (0, 2), (1, 2));
    let mut pairs = Vec::new();
    for (i, h) in board.hands[0].iter().enumerate() {
        let mut hand = h.cards.map(|c| plan::switch(plan::switch(c, 1, 2), 0, 2));
        hand.sort_unstable();
        pairs.push((hand, i));
    }
    pairs.sort_unstable();
    let expected: Vec<_> = pairs.into_iter().map(|(_, i)| i).collect();
    assert_eq!(map[0], expected);
    assert!(map[1].is_empty());
    let row = Row {
        seat: 0,
        k: 2,
        start: 3,
    };
    let bank: Vec<_> = (0..3 + expected.len() * 2)
        .map(|i| (i as u16).wrapping_mul(257))
        .collect();
    let mut packed = vec![];
    let mut floats = vec![];
    row.emit::<_, true>(&mut packed, &bank, &map).unwrap();
    row.emit::<_, false>(&mut floats, &bank, &map).unwrap();
    let mut codes = vec![];
    for action in 0..2 {
        for &i in &expected {
            codes.push(bank[3 + action * expected.len() + i]);
        }
    }
    assert_eq!(
        packed,
        codes
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        floats,
        codes
            .iter()
            .flat_map(|&x| (x as f32).to_le_bytes())
            .collect::<Vec<_>>()
    );
    let mut short = [0u8; 1025];
    let err = row
        .emit::<_, true>(&mut &mut short[..], &bank, &map)
        .unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::WriteZero);
    assert_eq!(short.as_slice(), &packed[..short.len()]);
}
