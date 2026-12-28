// Copyright 1995-2013, Regents of the University of Minnesota
// Copyright 2026, Tom Gustafsson
// SPDX-License-Identifier: Apache-2.0
//
// Translated from METIS 5 to Rust and changed, see mod.rs. Original files:
// libmetis/graph.c, ometis.c

use std::ops::Range;

pub struct Graph {
    pub n: usize,
    pub xadj: Vec<u32>,
    pub adj: Vec<u32>,
    /// weights of the edges, empty if all are one
    pub wgt: Vec<i32>,
    pub vwgt: Vec<i32>,
    /// sum of `vwgt`
    pub total: i32,
}

impl Graph {
    pub fn new(xadj: Vec<u32>, adj: Vec<u32>, wgt: Vec<i32>, vwgt: Vec<i32>) -> Graph {
        Graph { n: vwgt.len(), total: vwgt.iter().sum(), xadj, adj, wgt, vwgt }
    }

    #[inline]
    pub fn range(&self, v: usize) -> Range<usize> {
        self.xadj[v] as usize..self.xadj[v + 1] as usize
    }

    #[inline]
    pub fn degree(&self, v: usize) -> usize {
        (self.xadj[v + 1] - self.xadj[v]) as usize
    }

    #[inline]
    pub fn nbrs(&self, v: usize) -> &[u32] {
        &self.adj[self.range(v)]
    }

    /// The neighbours of v and the weights of the edges.
    #[inline]
    pub fn edges(&self, v: usize) -> impl Iterator<Item = (usize, i32)> + '_ {
        let r = self.range(v);
        let wgt = if self.wgt.is_empty() { &[][..] } else { &self.wgt[r.clone()] };
        self.adj[r].iter().enumerate().map(move |(k, &u)| (u as usize, wgt.get(k).copied().unwrap_or(1)))
    }

    /// The subgraphs of parts 0 and 1 and the names of their vertices
    /// (`SplitGraphOrder`). The edges of the graph have weight one.
    pub fn split(&self, part: &[u8], label: &[u32]) -> [(Graph, Vec<u32>); 2] {
        let (mut count, mut edges) = ([0u32; 3], [0usize; 3]);
        let mut rename = vec![0u32; self.n];
        for v in 0..self.n {
            let p = part[v] as usize;
            rename[v] = count[p];
            count[p] += 1;
            edges[p] += self.degree(v);
        }
        [0, 1].map(|p| {
            let m = count[p] as usize;
            let (mut xadj, mut adj) = (Vec::with_capacity(m + 1), Vec::with_capacity(edges[p]));
            let (mut vwgt, mut name) = (Vec::with_capacity(m), Vec::with_capacity(m));
            xadj.push(0);
            for v in (0..self.n).filter(|&v| part[v] as usize == p) {
                // the neighbours are in the same part or in the separator
                adj.extend(self.nbrs(v).iter().filter(|&&u| part[u as usize] != 2).map(|&u| rename[u as usize]));
                xadj.push(adj.len() as u32);
                vwgt.push(self.vwgt[v]);
                name.push(label[v]);
            }
            (Graph::new(xadj, adj, vec![], vwgt), name)
        })
    }
}

const NONE: u32 = u32::MAX;

/// A set of vertices with quick insertion, removal and iteration.
#[derive(Default)]
pub struct Boundary {
    pub list: Vec<u32>,
    pos: Vec<u32>,
}

impl Boundary {
    pub fn reset(&mut self, n: usize) {
        self.list.clear();
        self.pos.clear();
        self.pos.resize(n, NONE);
    }
    #[inline]
    pub fn contains(&self, v: usize) -> bool {
        self.pos[v] != NONE
    }
    #[inline]
    pub fn insert(&mut self, v: usize) {
        self.pos[v] = self.list.len() as u32;
        self.list.push(v as u32);
    }
    #[inline]
    pub fn remove(&mut self, v: usize) {
        let p = self.pos[v] as usize;
        self.list.swap_remove(p);
        if let Some(&u) = self.list.get(p) {
            self.pos[u as usize] = p as u32;
        }
        self.pos[v] = NONE;
    }
}
