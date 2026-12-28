// Copyright 1995-2013, Regents of the University of Minnesota
// Copyright 2026, Tom Gustafsson
// SPDX-License-Identifier: Apache-2.0
//
// Translated from METIS 5 to Rust and changed, see mod.rs. Original files:
// libmetis/sfm.c, srefine.c

//! Refinement of vertex separators after Fiduccia and Mattheyses: move the
//! vertex that shrinks the separator most to one side, pull its neighbours on
//! the other side into the separator, go on for a while even if the separator
//! grows, and return to the best state.

use super::graph::{Boundary, Graph};
use super::queue::{Queue, Rng};

/// Largest allowed part, relative to an even distribution.
pub const IMBALANCE: f64 = 1.2;

/// Buffers that are used again and again.
#[derive(Default)]
pub struct Work {
    pub queues: [Queue; 2],
    pub perm: Vec<u32>,
    pub moved: Vec<i32>,
    pub moves: Vec<u32>,
    pulled: Vec<u32>,
    /// ends of the ranges of `pulled` that belong to each move
    ends: Vec<u32>,
}

pub struct Separator {
    /// 0 or 1, or 2 for the separator
    pub part: Vec<u8>,
    /// weights of the parts
    pub size: [i32; 3],
    bnd: Boundary,
    /// for vertices of the separator, the weights of their neighbours in parts
    /// 0 and 1
    deg: Vec<[i32; 2]>,
}

/// What a move did to another vertex of the separator.
enum Change {
    /// it has less neighbours on the side that the moved vertex is not on
    Less,
    /// it has more neighbours on the side of the moved vertex
    More,
    /// it was pulled into the separator
    New,
}

impl Separator {
    pub fn new(g: &Graph, part: Vec<u8>) -> Separator {
        let mut s = Separator { part, size: [0; 3], bnd: Boundary::default(), deg: vec![[0; 2]; g.n] };
        s.bnd.reset(g.n);
        for v in 0..g.n {
            s.size[s.part[v] as usize] += g.vwgt[v];
            if s.part[v] == 2 {
                s.bnd.insert(v);
                s.deg[v] = s.degrees(g, v);
            }
        }
        s
    }

    #[inline]
    fn degrees(&self, g: &Graph, v: usize) -> [i32; 2] {
        let mut d = [0; 3];
        for &u in g.nbrs(v) {
            d[self.part[u as usize] as usize] += g.vwgt[u as usize];
        }
        [d[0], d[1]]
    }

    /// By how much the separator shrinks if v moves to part `to`.
    #[inline]
    fn gain(&self, g: &Graph, v: usize, to: usize) -> i32 {
        g.vwgt[v] - self.deg[v][1 - to]
    }

    /// Difference of the parts after moving v to part `to`.
    fn difference_after(&self, g: &Graph, v: usize, to: usize) -> i32 {
        (self.size[to] + g.vwgt[v] - (self.size[1 - to] - self.deg[v][1 - to])).abs()
    }

    /// Move v from the separator to part `to`.
    #[inline]
    fn push(&mut self, g: &Graph, v: usize, to: usize, pulled: &mut Vec<u32>, mut changed: impl FnMut(&Self, usize, Change)) {
        let other = 1 - to;
        self.bnd.remove(v);
        self.part[v] = to as u8;
        self.size[2] -= g.vwgt[v];
        self.size[to] += g.vwgt[v];
        for &k in g.nbrs(v) {
            let k = k as usize;
            if self.part[k] == 2 {
                self.deg[k][to] += g.vwgt[v];
                changed(self, k, Change::More);
            } else if self.part[k] as usize == other {
                pulled.push(k as u32);
                self.bnd.insert(k);
                self.part[k] = 2;
                self.size[other] -= g.vwgt[k];
                self.size[2] += g.vwgt[k];
                let mut deg = [0; 2];
                for &x in g.nbrs(k) {
                    let x = x as usize;
                    match self.part[x] {
                        2 => {
                            self.deg[x][other] -= g.vwgt[k];
                            changed(self, x, Change::Less);
                        }
                        p => deg[p as usize] += g.vwgt[x],
                    }
                }
                self.deg[k] = deg;
                changed(self, k, Change::New);
            }
        }
    }

    /// Take back a move, the last one of those that were not taken back.
    fn undo(&mut self, g: &Graph, v: usize, pulled: &[u32]) {
        let to = self.part[v] as usize;
        let other = 1 - to;
        self.part[v] = 2;
        self.bnd.insert(v);
        self.size[2] += g.vwgt[v];
        self.size[to] -= g.vwgt[v];
        self.deg[v] = self.degrees(g, v);
        for &k in g.nbrs(v) {
            if self.part[k as usize] == 2 {
                self.deg[k as usize][to] -= g.vwgt[v];
            }
        }
        for &k in pulled {
            let k = k as usize;
            self.part[k] = other as u8;
            self.bnd.remove(k);
            self.size[other] += g.vwgt[k];
            self.size[2] -= g.vwgt[k];
            for &x in g.nbrs(k) {
                if self.part[x as usize] == 2 {
                    self.deg[x as usize][other] += g.vwgt[k];
                }
            }
        }
    }
}

/// The best state in a sequence of moves.
struct Best {
    size: i32,
    difference: i32,
    /// number of moves that led to it
    moves: usize,
}

impl Best {
    fn new(s: &Separator) -> Best {
        Best { size: s.size[2], difference: (s.size[0] - s.size[1]).abs(), moves: 0 }
    }

    /// Whether to go on with a move that leads to this state. `count` moves
    /// were made before.
    fn accept(&mut self, size: i32, difference: i32, count: usize, limit: usize, far: usize) -> bool {
        if size < self.size || (size == self.size && difference < self.difference) {
            *self = Best { size, difference, moves: count + 1 };
            return true;
        }
        let since = count + 1 - self.moves;
        !(since > far || (since > limit && size as f64 > 1.1 * self.size as f64))
    }
}

/// Take back the moves after the best state.
fn roll_back(g: &Graph, s: &mut Separator, best: &Best, w: &Work) {
    for m in (best.moves..w.moves.len()).rev() {
        let start = if m == 0 { 0 } else { w.ends[m - 1] as usize };
        s.undo(g, w.moves[m] as usize, &w.pulled[start..w.ends[m] as usize]);
    }
    debug_assert_eq!(s.size[2], best.size);
}

fn clear_moves(w: &mut Work) {
    w.moves.clear();
    w.pulled.clear();
    w.ends.clear();
}

/// Refinement with moves to one side at a time (`FM_2WayNodeRefine1Sided`).
pub fn one_sided(g: &Graph, s: &mut Separator, passes: usize, rng: &mut Rng, w: &mut Work) {
    let max = (0.5 * IMBALANCE * g.total as f64) as i32;
    let mut to = usize::from(s.size[0] < s.size[1]);
    for pass in 0..2 * passes {
        to = 1 - to;
        let nbnd = s.bnd.list.len();
        w.queues[0].reset(g.n);
        rng.mixed(nbnd, nbnd, &mut w.perm);
        for &k in &w.perm {
            let v = s.bnd.list[k as usize] as usize;
            w.queues[0].insert(v, s.gain(g, v, to));
        }
        clear_moves(w);
        let initial = s.size[2];
        let mut best = Best::new(s);
        let limit = (3 * nbnd).min(300);
        while let Some(v) = w.queues[0].pop() {
            if s.size[to] + g.vwgt[v] > max {
                break;
            }
            let size = s.size[2] - s.gain(g, v, to);
            if !best.accept(size, s.difference_after(g, v, to), w.moves.len(), limit, 3 * limit) {
                break;
            }
            let queue = &mut w.queues[0];
            s.push(g, v, to, &mut w.pulled, |s, k, change| match change {
                Change::Less => queue.update(k, s.gain(g, k, to)),
                Change::New => queue.insert(k, s.gain(g, k, to)),
                Change::More => {}
            });
            w.moves.push(v as u32);
            w.ends.push(w.pulled.len() as u32);
        }
        roll_back(g, s, &best, w);
        if pass % 2 == 1 && (best.moves == 0 || best.size >= initial) {
            break;
        }
    }
}

/// Refinement with moves to both sides (`FM_2WayNodeRefine2Sided`).
pub fn two_sided(g: &Graph, s: &mut Separator, passes: usize, rng: &mut Rng, w: &mut Work) {
    /// In both queues; other vertices are in the queue of their side ...
    const BOTH: i32 = -1;
    /// ... if they were pulled in, or in none if they were moved
    const DONE: i32 = 2;
    let max = (0.5 * IMBALANCE * g.total as f64) as i32;
    for pass in 0..passes {
        let nbnd = s.bnd.list.len();
        w.moved.clear();
        w.moved.resize(g.n, BOTH);
        w.queues.iter_mut().for_each(|q| q.reset(g.n));
        rng.mixed(nbnd, nbnd, &mut w.perm);
        for &k in &w.perm {
            let v = s.bnd.list[k as usize] as usize;
            w.queues[0].insert(v, s.gain(g, v, 0));
            w.queues[1].insert(v, s.gain(g, v, 1));
        }
        clear_moves(w);
        let initial = s.size[2];
        let mut best = Best::new(s);
        let limit = (2 * nbnd).min(300);
        loop {
            let fits = |s: &Separator, v: usize, to: usize| s.size[to] + g.vwgt[v] <= max;
            let to = match (w.queues[0].first(), w.queues[1].first()) {
                (Some(a), Some(b)) => {
                    let to = match s.gain(g, a, 0).cmp(&s.gain(g, b, 1)) {
                        std::cmp::Ordering::Greater => 0,
                        std::cmp::Ordering::Less => 1,
                        std::cmp::Ordering::Equal => pass % 2,
                    };
                    if fits(s, [a, b][to], to) { to } else { 1 - to }
                }
                (Some(a), None) if fits(s, a, 0) => 0,
                (None, Some(b)) if fits(s, b, 1) => 1,
                _ => break,
            };
            let other = 1 - to;
            let v = w.queues[to].pop().expect("it has a first one");
            if w.moved[v] == BOTH {
                w.queues[other].remove(v);
            }
            let size = s.size[2] - s.gain(g, v, to);
            if !best.accept(size, s.difference_after(g, v, to), w.moves.len(), limit, 2 * limit) {
                break;
            }
            w.moved[v] = DONE;
            let (queues, moved) = (&mut w.queues, &mut w.moved);
            s.push(g, v, to, &mut w.pulled, |s, k, change| match change {
                Change::More if moved[k] == BOTH || moved[k] == other as i32 => queues[other].update(k, s.gain(g, k, other)),
                Change::Less if moved[k] == BOTH || moved[k] == to as i32 => queues[to].update(k, s.gain(g, k, to)),
                // only to this side, and only if it was not moved before
                Change::New if moved[k] == BOTH => {
                    queues[to].insert(k, s.gain(g, k, to));
                    moved[k] = to as i32;
                }
                Change::New => moved[k] = DONE,
                _ => {}
            });
            w.moves.push(v as u32);
            w.ends.push(w.pulled.len() as u32);
        }
        roll_back(g, s, &best, w);
        if best.moves == 0 || best.size >= initial {
            break;
        }
    }
}

/// Move vertices to the smaller part if the parts are too different
/// (`FM_2WayNodeBalance`).
pub fn balance(g: &Graph, s: &mut Separator, rng: &mut Rng, w: &mut Work) {
    let max = |s: &Separator| (0.5 * IMBALANCE * (s.size[0] + s.size[1]) as f64) as i32;
    if s.size[0].max(s.size[1]) < max(s) || (s.size[0] - s.size[1]).abs() < 3 * (g.total / g.n as i32) {
        return;
    }
    let to = usize::from(s.size[0] >= s.size[1]);
    let other = 1 - to;
    let nbnd = s.bnd.list.len();
    let queue = &mut w.queues[0];
    queue.reset(g.n);
    w.moved.clear();
    w.moved.resize(g.n, 0);
    rng.mixed(nbnd, nbnd, &mut w.perm);
    for &k in &w.perm {
        let v = s.bnd.list[k as usize] as usize;
        queue.insert(v, s.gain(g, v, to));
    }
    w.pulled.clear();
    while let Some(v) = queue.pop() {
        w.moved[v] = 1;
        if s.size[to] > s.size[other] || (s.gain(g, v, to) < 0 && s.size[other] < max(s)) {
            break;
        }
        if s.size[to] + g.vwgt[v] > max(s) {
            continue;
        }
        let moved = &w.moved;
        s.push(g, v, to, &mut w.pulled, |s, k, change| match change {
            Change::Less if moved[k] == 0 => queue.update(k, s.gain(g, k, to)),
            Change::New => queue.insert(k, s.gain(g, k, to)),
            _ => {}
        });
    }
}
