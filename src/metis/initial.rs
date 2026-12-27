// Copyright 1995-2013, Regents of the University of Minnesota
// Copyright 2026, Tom Gustafsson
// SPDX-License-Identifier: Apache-2.0
//
// Translated from METIS 5 to Rust and changed, see mod.rs. Original files:
// libmetis/initpart.c, separator.c, fm.c, balance.c, refine.c

//! Separators of the coarsest graphs: grow one part from a random vertex,
//! improve the edge cut, and take the vertices at the cut as a first separator.

use super::graph::{Boundary, Graph};
use super::queue::Rng;
use super::refine::{one_sided, two_sided, Separator, Work, IMBALANCE};
use super::PASSES;

/// A division into two parts.
struct Cut {
    part: Vec<u8>,
    size: [i32; 2],
    /// weight of the edges between the parts
    cut: i32,
    /// vertices with edges to the other part, and those without edges
    bnd: Boundary,
    /// weights of the edges to the own part and to the other part
    deg: Vec<[i32; 2]>,
}

impl Cut {
    fn compute(&mut self, g: &Graph) {
        self.size = [0; 2];
        self.cut = 0;
        self.bnd.reset(g.n);
        for v in 0..g.n {
            self.size[self.part[v] as usize] += g.vwgt[v];
            let mut d = [0; 2];
            for (u, w) in g.edges(v) {
                d[usize::from(self.part[u] != self.part[v])] += w;
            }
            self.deg[v] = d;
            if d[1] > 0 || g.degree(v) == 0 {
                self.bnd.insert(v);
                self.cut += d[1];
            }
        }
        self.cut /= 2;
    }

    /// By how much the cut shrinks if v moves to the other part.
    #[inline]
    fn gain(&self, v: usize) -> i32 {
        self.deg[v][1] - self.deg[v][0]
    }

    fn difference(&self, g: &Graph) -> i32 {
        (g.total / 2 - self.size[0]).abs()
    }

    /// Move v to the other part. `changed` gets every neighbour, and whether it
    /// was and is on the boundary.
    #[inline]
    fn flip(&mut self, g: &Graph, v: usize, mut changed: impl FnMut(&Self, usize, bool, bool)) {
        let from = self.part[v] as usize;
        self.cut -= self.gain(v);
        self.size[from] -= g.vwgt[v];
        self.size[1 - from] += g.vwgt[v];
        self.part[v] = 1 - from as u8;
        self.deg[v].swap(0, 1);
        self.set_boundary(g, v);
        for (k, w) in g.edges(v) {
            let w = if self.part[k] == self.part[v] { w } else { -w };
            self.deg[k][0] += w;
            self.deg[k][1] -= w;
            let was = self.bnd.contains(k);
            let is = self.set_boundary(g, k);
            changed(self, k, was, is);
        }
    }

    #[inline]
    fn set_boundary(&mut self, g: &Graph, v: usize) -> bool {
        let is = self.deg[v][1] > 0 || g.degree(v) == 0;
        match (self.bnd.contains(v), is) {
            (true, false) => self.bnd.remove(v),
            (false, true) => self.bnd.insert(v),
            _ => {}
        }
        is
    }
}

/// The best separator from `trials` bisections (`InitSeparator`).
pub fn separator(g: &Graph, trials: usize, rng: &mut Rng, w: &mut Work) -> Separator {
    let n = g.n;
    let mut c = Cut { part: vec![1; n], size: [0; 2], cut: 0, bnd: Boundary::default(), deg: vec![[0; 2]; n] };
    let mut best: Option<(i32, Vec<u8>)> = None;
    for _ in 0..trials {
        if g.adj.is_empty() {
            random(g, &mut c.part, rng, w);
        } else {
            grow(g, &mut c.part, rng);
        }
        c.compute(g);
        balance(g, &mut c, rng, w);
        refine(g, &mut c, PASSES, rng, w);
        if best.as_ref().is_none_or(|b| c.cut < b.0) {
            best = Some((c.cut, c.part.clone()));
            if c.cut == 0 {
                break;
            }
        }
    }
    c.part = best.expect("at least one trial").1;
    c.compute(g);
    for &v in &c.bnd.list {
        if g.degree(v as usize) > 0 {
            c.part[v as usize] = 2;
        }
    }
    let mut s = Separator::new(g, c.part);
    two_sided(g, &mut s, 1, rng, w);
    one_sided(g, &mut s, 4, rng, w);
    s
}

/// Part 0: random vertices.
fn random(g: &Graph, part: &mut [u8], rng: &mut Rng, w: &mut Work) {
    part.fill(1);
    rng.mixed(g.n, g.n, &mut w.perm);
    let mut size = 0;
    for &v in &w.perm {
        if 2 * (size + g.vwgt[v as usize]) <= g.total {
            size += g.vwgt[v as usize];
            part[v as usize] = 0;
        }
    }
}

/// Part 0: a breadth-first search from a random vertex (`GrowBisection`).
fn grow(g: &Graph, part: &mut [u8], rng: &mut Rng) {
    let n = g.n;
    let max = (IMBALANCE * 0.5 * g.total as f64) as i32;
    let min = (0.5 * g.total as f64 / IMBALANCE) as i32;
    part.fill(1);
    let mut size = [0, g.total];
    let mut touched = vec![false; n];
    let mut queue = Vec::with_capacity(n);
    let mut first = 0;
    let mut drain = false;
    loop {
        if first == queue.len() {
            if queue.len() == n || drain {
                break;
            }
            // start, or go on in another component
            let skip = rng.below(n - queue.len());
            let v = (0..n).filter(|&v| !touched[v]).nth(skip).expect("there are untouched vertices");
            touched[v] = true;
            queue.push(v);
        }
        let v = queue[first];
        first += 1;
        if size[0] > 0 && size[1] - g.vwgt[v] < min {
            drain = true;
            continue;
        }
        part[v] = 0;
        size[0] += g.vwgt[v];
        size[1] -= g.vwgt[v];
        if size[1] <= max {
            break;
        }
        drain = false;
        for &u in g.nbrs(v) {
            if !std::mem::replace(&mut touched[u as usize], true) {
                queue.push(u as usize);
            }
        }
    }
    if size[1] == 0 {
        part[rng.below(n)] = 1;
    }
}

/// Move vertices to the smaller part if the parts are too different
/// (`Balance2Way`).
fn balance(g: &Graph, c: &mut Cut, rng: &mut Rng, w: &mut Work) {
    let allowed = c.difference(g);
    if 2.0 * c.size[0].max(c.size[1]) as f64 <= IMBALANCE * g.total as f64 || allowed < 3 * (g.total / g.n as i32) {
        return;
    }
    let from = usize::from(c.size[0] < g.total / 2);
    let target = if from == 1 { g.total / 2 } else { g.total - g.total / 2 };
    // from the boundary, if there is one
    let all = c.bnd.list.is_empty();
    let count = if all { g.n } else { c.bnd.list.len() };
    let queue = &mut w.queues[0];
    queue.reset(g.n);
    w.moved.clear();
    w.moved.resize(g.n, 0);
    rng.mixed(count, count / 5, &mut w.perm);
    for &k in &w.perm {
        let v = if all { k as usize } else { c.bnd.list[k as usize] as usize };
        if c.part[v] as usize == from && g.vwgt[v] <= allowed {
            queue.insert(v, c.gain(v));
        }
    }
    while let Some(v) = queue.pop() {
        if c.size[1 - from] + g.vwgt[v] > target {
            break;
        }
        w.moved[v] = 1;
        let moved = &w.moved;
        c.flip(g, v, |c, k, was, is| {
            if moved[k] == 0 && c.part[k] as usize == from && g.vwgt[k] <= allowed {
                match (was || all, is || all) {
                    (true, true) => queue.update(k, c.gain(k)),
                    (true, false) => queue.remove(k),
                    (false, true) => queue.insert(k, c.gain(k)),
                    _ => {}
                }
            }
        });
    }
}

/// Improve the cut by moving vertices of the boundary (`FM_2WayCutRefine`).
fn refine(g: &Graph, c: &mut Cut, passes: usize, rng: &mut Rng, w: &mut Work) {
    let target = [g.total / 2, g.total - g.total / 2];
    let limit = (g.n / 100).clamp(15, 100);
    let slack = (g.total / 20).min(2 * (g.total / g.n as i32));
    let allowed = c.difference(g) + slack;
    for _ in 0..passes {
        w.moved.clear();
        w.moved.resize(g.n, 0);
        w.moves.clear();
        w.queues.iter_mut().for_each(|q| q.reset(g.n));
        let nbnd = c.bnd.list.len();
        rng.mixed(nbnd, nbnd, &mut w.perm);
        for &k in &w.perm {
            let v = c.bnd.list[k as usize] as usize;
            w.queues[c.part[v] as usize].insert(v, c.gain(v));
        }
        let initial = c.cut;
        let (mut best, mut difference, mut best_moves) = (c.cut, c.difference(g), 0);
        loop {
            let from = usize::from(target[0] - c.size[0] >= target[1] - c.size[1]);
            let Some(v) = w.queues[from].pop() else { break };
            w.moved[v] = 1;
            let (queues, moved) = (&mut w.queues, &w.moved);
            c.flip(g, v, |c, k, was, is| {
                if moved[k] == 0 {
                    let queue = &mut queues[c.part[k] as usize];
                    match (was, is) {
                        (true, true) => queue.update(k, c.gain(k)),
                        (true, false) => queue.remove(k),
                        (false, true) => queue.insert(k, c.gain(k)),
                        _ => {}
                    }
                }
            });
            w.moves.push(v as u32);
            let d = c.difference(g);
            if (c.cut < best && d <= allowed) || (c.cut == best && d < difference) {
                (best, difference, best_moves) = (c.cut, d, w.moves.len());
            } else if w.moves.len() - best_moves > limit {
                break;
            }
        }
        for &v in w.moves[best_moves..].iter().rev() {
            c.flip(g, v as usize, |_, _, _, _| {});
        }
        debug_assert_eq!(c.cut, best);
        if best_moves <= 1 || best == initial {
            break;
        }
    }
}
