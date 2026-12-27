// Copyright 1995-2013, Regents of the University of Minnesota
// Copyright 2026, Tom Gustafsson
// SPDX-License-Identifier: Apache-2.0
//
// Translated from METIS 5 to Rust and changed, see mod.rs. Original files:
// libmetis/coarsen.c, bucketsort.c

use super::graph::Graph;
use super::queue::Rng;

const NONE: u32 = u32::MAX;
/// Matching over two edges if more than this fraction is unmatched.
const UNMATCHED: f64 = 0.1;
/// Stop if a level has more than this fraction of the vertices of the last one.
const STALLED: f64 = 0.85;

pub struct Level {
    pub graph: Graph,
    /// vertices of the finer graph -> vertices of `graph`
    pub map: Vec<u32>,
}

/// Coarser and coarser graphs, at least one and at most `max_levels`, until one
/// has no more than `target` vertices.
pub fn coarsen(g: &Graph, target: usize, max_levels: usize, rng: &mut Rng) -> Vec<Level> {
    let max_weight = (1.5 * g.total as f64 / target as f64) as i32;
    let mut levels: Vec<Level> = vec![];
    loop {
        let fine = levels.last().map_or(g, |l| &l.graph);
        let (map, first) = matching(fine, max_weight, rng);
        let graph = contract(fine, &map, &first);
        let stop = graph.n <= target || graph.n as f64 >= STALLED * fine.n as f64 || graph.adj.len() <= graph.n / 2;
        levels.push(Level { graph, map });
        if stop || levels.len() >= max_levels {
            return levels;
        }
    }
}

/// Match vertices along heavy edges, those of low degree first. Returns the map
/// to the coarse vertices, and for each of these its two vertices (which may be
/// the same).
fn matching(g: &Graph, max_weight: i32, rng: &mut Rng) -> (Vec<u32>, Vec<[u32; 2]>) {
    let n = g.n;
    let mut mate = vec![NONE; n];
    // a random order, sorted by the square root of the degree
    let mut mixed = vec![];
    rng.mixed(n, n / 8, &mut mixed);
    let top = 4 * (g.adj.len() / n);
    let key: Vec<u8> = (0..n).map(|v| (((1 + g.degree(v)) as f64).sqrt() as usize).min(top).min(255) as u8).collect();
    let mut start = [0usize; 257];
    key.iter().for_each(|&k| start[k as usize + 1] += 1);
    for k in 0..256 {
        start[k + 1] += start[k];
    }
    let mut perm = vec![0u32; n];
    for &v in &mixed {
        let s = &mut start[key[v as usize] as usize];
        perm[*s] = v;
        *s += 1;
    }

    let mut unmatched = 0;
    let mut next = 0; // candidates for vertices without edges
    for (k, &v) in perm.iter().enumerate() {
        let i = v as usize;
        if mate[i] != NONE {
            continue;
        }
        let mut with = v;
        if g.vwgt[i] < max_weight {
            if g.degree(i) == 0 {
                next = next.max(k) + 1;
                while next < n {
                    if mate[perm[next] as usize] == NONE {
                        with = perm[next];
                        break;
                    }
                    next += 1;
                }
            } else {
                let room = max_weight - g.vwgt[i];
                if g.wgt.is_empty() {
                    if let Some(&u) = g.nbrs(i).iter().find(|&&u| mate[u as usize] == NONE && g.vwgt[u as usize] <= room) {
                        with = u;
                    }
                } else {
                    let mut heaviest = -1;
                    for (u, w) in g.edges(i) {
                        if w > heaviest && mate[u] == NONE && g.vwgt[u] <= room {
                            heaviest = w;
                            with = u as u32;
                        }
                    }
                }
                if with == v && 2 * g.vwgt[i] < max_weight {
                    unmatched += 1;
                    continue;
                }
            }
        }
        mate[i] = with;
        mate[with as usize] = v;
    }

    let limit = UNMATCHED * n as f64;
    if unmatched as f64 > limit {
        match_common(g, &perm, &mut mate, &mut unmatched, 2);
        match_equal(g, &perm, &mut mate, &mut unmatched);
        if unmatched as f64 > 1.5 * limit {
            match_common(g, &perm, &mut mate, &mut unmatched, 3);
        }
        if unmatched as f64 > 2.0 * limit {
            match_common(g, &perm, &mut mate, &mut unmatched, n);
        }
    }

    let mut map = vec![0u32; n];
    let mut pairs = Vec::with_capacity(n / 2 + 1);
    for v in 0..n as u32 {
        let u = if mate[v as usize] == NONE { v } else { mate[v as usize] };
        if v <= u {
            map[v as usize] = pairs.len() as u32;
            map[u as usize] = pairs.len() as u32;
            pairs.push([v, u]);
        }
    }
    (map, pairs)
}

/// Match vertices of degree < `max_degree` that have a neighbour in common.
fn match_common(g: &Graph, perm: &[u32], mate: &mut [u32], unmatched: &mut usize, max_degree: usize) {
    let mut start = vec![0u32; g.n + 2];
    let wanted = |mate: &[u32], v: usize| mate[v] == NONE && g.degree(v) < max_degree;
    for v in (0..g.n).filter(|&v| wanted(mate, v)) {
        g.nbrs(v).iter().for_each(|&u| start[u as usize + 2] += 1);
    }
    for u in 0..g.n {
        start[u + 2] += start[u + 1];
    }
    let mut lists = vec![0u32; start[g.n + 1] as usize];
    for &v in perm.iter().filter(|&&v| wanted(mate, v as usize)) {
        for &u in g.nbrs(v as usize) {
            let s = &mut start[u as usize + 1];
            lists[*s as usize] = v;
            *s += 1;
        }
    }
    for &u in perm {
        let list = &lists[start[u as usize] as usize..start[u as usize + 1] as usize];
        // the first free one with the last free one, and so on
        let (mut a, mut b) = (0, list.len());
        while a + 1 < b {
            if mate[list[a] as usize] != NONE {
                a += 1;
            } else if mate[list[b - 1] as usize] != NONE {
                b -= 1;
            } else {
                mate[list[a] as usize] = list[b - 1];
                mate[list[b - 1] as usize] = list[a];
                *unmatched -= 2;
                a += 1;
                b -= 1;
            }
        }
    }
}

/// Match vertices of degree 2 to 63 that have all neighbours in common.
fn match_equal(g: &Graph, perm: &[u32], mate: &mut [u32], unmatched: &mut usize) {
    let mut keys: Vec<(usize, u64, u32)> = perm
        .iter()
        .filter(|&&v| mate[v as usize] == NONE && (2..64).contains(&g.degree(v as usize)))
        .map(|&v| (g.degree(v as usize), g.nbrs(v as usize).iter().map(|&u| u as u64).sum(), v))
        .collect();
    keys.sort_unstable();
    let mut mark = vec![NONE; g.n];
    for (k, &(degree, sum, v)) in keys.iter().enumerate() {
        if mate[v as usize] != NONE {
            continue;
        }
        g.nbrs(v as usize).iter().for_each(|&u| mark[u as usize] = v);
        for &(d, s, u) in &keys[k + 1..] {
            if (d, s) != (degree, sum) {
                break;
            }
            if mate[u as usize] == NONE && g.nbrs(u as usize).iter().all(|&x| mark[x as usize] == v) {
                mate[v as usize] = u;
                mate[u as usize] = v;
                *unmatched -= 2;
                break;
            }
        }
    }
}

/// The graph of the matched pairs; weights of parallel edges are added.
fn contract(g: &Graph, map: &[u32], pairs: &[[u32; 2]]) -> Graph {
    let mut xadj = Vec::with_capacity(pairs.len() + 1);
    let mut vwgt = Vec::with_capacity(pairs.len());
    let (mut adj, mut wgt) = (Vec::with_capacity(g.adj.len()), Vec::with_capacity(g.adj.len()));
    xadj.push(0);
    // 1 + position of the last edge to every coarse vertex
    let mut at = vec![0u32; pairs.len()];
    for (c, &[v, u]) in pairs.iter().enumerate() {
        let start = adj.len();
        let mut add = |v: u32| {
            for (x, w) in g.edges(v as usize) {
                let k = map[x];
                let p = at[k as usize] as usize;
                if p > start {
                    wgt[p - 1] += w;
                } else if k as usize != c {
                    adj.push(k);
                    wgt.push(w);
                    at[k as usize] = adj.len() as u32;
                }
            }
            g.vwgt[v as usize]
        };
        let weight = add(v) + if u != v { add(u) } else { 0 };
        vwgt.push(weight);
        xadj.push(adj.len() as u32);
    }
    adj.shrink_to_fit();
    wgt.shrink_to_fit();
    Graph::new(xadj, adj, wgt, vwgt)
}
