// Copyright 1995-2013, Regents of the University of Minnesota
// Copyright 2026, Tom Gustafsson
// SPDX-License-Identifier: Apache-2.0
//
// Translated from METIS 5 to Rust and changed, see below. Original files:
// libmetis/ometis.c, srefine.c

//! Fill-reducing ordering by multilevel nested dissection: the part of METIS
//! behind `METIS_NodeND`, translated from C.
//!
//! This directory is a derived work of METIS by George Karypis, and unlike the
//! rest of the package it is licensed under the Apache License 2.0, see
//! `LICENSES/METIS-LICENSE.txt` and `LICENSES/Apache-2.0.txt`.
//!
//! What is different from the original:
//! * only what is needed for one balance constraint and the default options,
//!   with one refinement pass per level instead of ten;
//! * nothing of GKlib is used. Priority queue, random numbers and sorting are
//!   new or from Rust's standard library, so the orderings are not the same;
//! * small subgraphs are ordered by AMD (`amd.rs`) instead of `mmd.c`;
//! * the two halves of a dissected graph, and the trial separators of a large
//!   one, are computed in parallel. Every task has its own random numbers, so
//!   the result does not depend on the number of threads;
//! * graphs that cannot be dissected any further go to AMD.
//!
//! The method: G. Karypis and V. Kumar, A fast and high quality multilevel
//! scheme for partitioning irregular graphs, SIAM J. Sci. Comput. 20 (1998).

mod coarsen;
mod graph;
mod initial;
mod queue;
mod refine;

use coarsen::{coarsen, Level};
use graph::Graph;
use queue::Rng;
use refine::{Separator, Work};

/// Refinement passes per level.
const PASSES: usize = 1;
/// Subgraphs up to this size are ordered by AMD.
const LEAF: usize = 120;
/// Trial bisections of the coarsest graph.
const TRIALS: usize = 7;
/// Graphs from this size on get several separators on an intermediate level, of
/// which the best is kept.
const LARGE: usize = 5000;
const RUNS: usize = 5;
/// Two tasks in parallel only for graphs of at least this size.
const PARALLEL: usize = 2000;

/// Run both, in parallel if there are threads for it.
fn both<A: Send, B: Send>(large: bool, a: impl FnOnce() -> A + Send, b: impl FnOnce() -> B + Send) -> (A, B) {
    #[cfg(all(feature = "parallel", not(target_os = "emscripten")))]
    if large && crate::pool::threads() > 1 {
        return rayon::join(a, b);
    }
    let _ = large;
    (a(), b())
}

/// Nested dissection ordering (new -> old) of the graph with weights `vwgt` of
/// its vertices. The adjacency lists are sorted and have no loops. `None`: too
/// large for the 32-bit integers used here.
pub fn order(xadj: &[usize], adj: &[usize], vwgt: impl Iterator<Item = usize>) -> Option<Vec<usize>> {
    const MAX: usize = i32::MAX as usize / 2;
    let n = xadj.len() - 1;
    let vwgt: Vec<usize> = vwgt.collect();
    if adj.len() > MAX || vwgt.iter().sum::<usize>() > MAX {
        return None;
    }
    let g = Graph::new(
        xadj.iter().map(|&p| p as u32).collect(),
        adj.iter().map(|&v| v as u32).collect(),
        vec![],
        vwgt.iter().map(|&w| w as i32).collect(),
    );
    let mut out = vec![0u32; n];
    dissect(g, (0..n as u32).collect(), &mut out, Rng::new(42));
    Some(out.into_iter().map(|v| v as usize).collect())
}

/// Order the vertices of g, whose names are `label`, into `out`.
fn dissect(g: Graph, label: Vec<u32>, out: &mut [u32], mut rng: Rng) {
    if g.n <= LEAF || g.adj.is_empty() {
        return leaf(&g, &label, out);
    }
    let sep = bisect(&g, &mut rng);
    let [left, right] = g.split(&sep.part, &label);
    if left.0.n.max(right.0.n) as f64 > 0.95 * g.n as f64 {
        return leaf(&g, &label, out);
    }
    let (rest, last) = out.split_at_mut(left.0.n + right.0.n);
    let in_sep = label.iter().zip(&sep.part).filter(|(_, &p)| p == 2);
    last.iter_mut().zip(in_sep).for_each(|(o, (&v, _))| *o = v);
    let (first, second) = rest.split_at_mut(left.0.n);
    let (r1, r2) = (rng.split(), rng.split());
    let large = g.n >= PARALLEL;
    drop((g, label, sep));
    both(large, || dissect(left.0, left.1, first, r1), || dissect(right.0, right.1, second, r2));
}

fn leaf(g: &Graph, label: &[u32], out: &mut [u32]) {
    let xadj: Vec<usize> = g.xadj.iter().map(|&p| p as usize).collect();
    let adj: Vec<usize> = g.adj.iter().map(|&v| v as usize).collect();
    for (o, v) in out.iter_mut().zip(crate::amd::amd_order(g.n, &xadj, &adj)) {
        *o = label[v];
    }
}

/// A vertex separator of g (`MlevelNodeBisectionL2`).
fn bisect(g: &Graph, rng: &mut Rng) -> Separator {
    if g.n < LARGE {
        return bisect_once(g, TRIALS, rng, &mut Work::default());
    }
    let levels = coarsen(g, (g.n / 30).max(100), 4, rng);
    let coarse = &levels.last().expect("at least one level").graph;
    let rngs: [Rng; RUNS] = std::array::from_fn(|_| rng.split());
    let sep = best_of(coarse, &rngs);
    project(g, &levels, sep, rng, &mut Work::default())
}

/// The smallest separator of several runs, the first one of these.
fn best_of(g: &Graph, rngs: &[Rng]) -> Separator {
    if let [rng] = rngs {
        return bisect_once(g, TRIALS * 7 / 10, &mut rng.clone(), &mut Work::default());
    }
    let (r1, r2) = rngs.split_at(rngs.len() / 2);
    let (a, b) = both(g.n * RUNS >= PARALLEL, || best_of(g, r1), || best_of(g, r2));
    if b.size[2] < a.size[2] { b } else { a }
}

/// Coarsen, find a separator of the coarsest graph, and refine it on the way
/// back (`MlevelNodeBisectionL1`).
fn bisect_once(g: &Graph, trials: usize, rng: &mut Rng, w: &mut Work) -> Separator {
    let target = (g.n / 8).clamp(40, 100);
    let levels = coarsen(g, target, usize::MAX, rng);
    let coarse = &levels.last().expect("at least one level").graph;
    let trials = if coarse.n <= target { (trials / 2).max(1) } else { trials };
    let sep = initial::separator(coarse, trials, rng, w);
    project(g, &levels, sep, rng, w)
}

/// Take a separator of the coarsest level to g, with refinement on every level.
fn project(g: &Graph, levels: &[Level], mut sep: Separator, rng: &mut Rng, w: &mut Work) -> Separator {
    for k in (0..levels.len()).rev() {
        let fine = if k == 0 { g } else { &levels[k - 1].graph };
        let part = levels[k].map.iter().map(|&c| sep.part[c as usize]).collect();
        sep = Separator::new(fine, part);
        refine::balance(fine, &mut sep, rng, w);
        refine::one_sided(fine, &mut sep, PASSES, rng, w);
    }
    sep
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(k: usize) -> (Vec<usize>, Vec<usize>) {
        let (mut xadj, mut adj) = (vec![0], vec![]);
        for v in 0..k * k * k {
            let c = [v % k, v / k % k, v / k / k];
            for (d, step) in [1, k, k * k].into_iter().enumerate() {
                if c[d] > 0 {
                    adj.push(v - step);
                }
                if c[d] + 1 < k {
                    adj.push(v + step);
                }
            }
            adj[xadj[v]..].sort_unstable();
            xadj.push(adj.len());
        }
        (xadj, adj)
    }

    fn is_permutation(p: &[usize]) -> bool {
        let mut seen = vec![false; p.len()];
        p.iter().all(|&v| !std::mem::replace(&mut seen[v], true))
    }

    #[test]
    fn separators_separate() {
        for k in [6, 12, 20] {
            let (xadj, adj) = grid(k);
            let (x, a) = (xadj.iter().map(|&v| v as u32).collect(), adj.iter().map(|&v| v as u32).collect());
            let g = Graph::new(x, a, vec![], (0..k * k * k).map(|v| 1 + (v % 3) as i32).collect());
            let sep = bisect(&g, &mut Rng::new(1));
            let mut size = [0; 3];
            for v in 0..g.n {
                size[sep.part[v] as usize] += g.vwgt[v];
                assert!(g.nbrs(v).iter().all(|&u| sep.part[v] + sep.part[u as usize] != 1));
            }
            assert_eq!(size, sep.size);
            // close to a plane through the middle, and balanced
            assert!(size[2] < (3 * k * k) as i32, "{k}: {size:?}");
            assert!(size[0].max(size[1]) as f64 <= 0.61 * g.total as f64, "{k}: {size:?}");
        }
    }

    #[test]
    fn random_graphs() {
        // sparse and denser ones, with hubs, isolated vertices and several
        // components; debug assertions check the bookkeeping of the refinement
        let mut rng = Rng::new(7);
        for case in 0..60 {
            let n = 100 + rng.below(if case % 10 == 0 { 8000 } else { 1500 });
            let mut lists = vec![vec![]; n];
            for _ in 0..n * (1 + case % 6) / 2 {
                let u = if case % 4 == 0 { rng.below(1 + n / 50) } else { rng.below(n) };
                let v = if case % 3 == 0 { (u + 1 + rng.below(5)) % n } else { rng.below(n) };
                if u != v {
                    lists[u].push(v);
                    lists[v].push(u);
                }
            }
            let mut xadj = vec![0];
            for l in &mut lists {
                l.sort_unstable();
                l.dedup();
                xadj.push(xadj[xadj.len() - 1] + l.len());
            }
            let weights: Vec<usize> = (0..n).map(|_| 1 + rng.below(1 + case % 7 * 3)).collect();
            let p = order(&xadj, &lists.concat(), weights.into_iter()).unwrap();
            assert!(p.len() == n && is_permutation(&p), "case {case}");
        }
    }

    #[test]
    fn unusual_graphs() {
        let check = |xadj: Vec<usize>, adj: Vec<usize>| {
            let n = xadj.len() - 1;
            let p = order(&xadj, &adj, (0..n).map(|v| 1 + v % 2)).unwrap();
            assert!(p.len() == n && is_permutation(&p));
        };
        check(vec![0], vec![]);
        check(vec![0; 501], vec![]); // no edges
        let n = 400; // complete
        check((0..=n).map(|v| v * (n - 1)).collect(), (0..n).flat_map(|v| (0..n).filter(move |&u| u != v)).collect());
        // a star, and a path next to isolated vertices
        check([0].into_iter().chain((0..n).map(|v| n - 1 + v)).collect(), (1..n).chain((1..n).map(|_| 0)).collect());
        let path: Vec<Vec<usize>> = (0..9000usize)
            .map(|v| if v % 3 == 0 { vec![] } else if v % 3 == 1 { vec![v + 1] } else { vec![v - 1] })
            .collect();
        let mut xadj = vec![0];
        path.iter().for_each(|p| xadj.push(xadj[xadj.len() - 1] + p.len()));
        check(xadj, path.concat());
        let (xadj, adj) = grid(20);
        check(xadj, adj);
    }
}
