// Copyright 2026, Tom Gustafsson
// SPDX-License-Identifier: Apache-2.0
//
// Not from METIS: replacements for what it takes from GKlib.

/// Random numbers: SplitMix64 (Steele, Lea and Flood, 2014).
#[derive(Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed)
    }
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// An independent generator.
    pub fn split(&mut self) -> Rng {
        Rng(self.next())
    }
    /// A number below n > 0.
    pub fn below(&mut self, n: usize) -> usize {
        (((self.next() >> 32) * n as u64) >> 32) as usize
    }
    /// 0..n, mixed by exchanging `swaps` random pairs of short runs, which is
    /// quicker than a full shuffle and random enough for breaking ties.
    pub fn mixed(&mut self, n: usize, swaps: usize, p: &mut Vec<u32>) {
        const RUN: usize = 4;
        p.clear();
        p.extend(0..n as u32);
        if n < 3 * RUN {
            for i in (1..n).rev() {
                p.swap(i, self.below(i + 1));
            }
            return;
        }
        for _ in 0..swaps {
            let (a, b) = (self.below(n - RUN + 1), self.below(n - RUN + 1));
            for k in 0..RUN {
                p.swap(a + k, b + (k + RUN / 2) % RUN);
            }
        }
    }
}

const NONE: u32 = u32::MAX;

/// Priority queue of vertices, largest key first, with changes of keys: a
/// binary heap that knows where every vertex is.
#[derive(Default)]
pub struct Queue {
    heap: Vec<(i32, u32)>,
    pos: Vec<u32>,
}

impl Queue {
    /// Remove everything and make room for the vertices 0..n.
    pub fn reset(&mut self, n: usize) {
        for &(_, v) in &self.heap {
            self.pos[v as usize] = NONE;
        }
        self.heap.clear();
        if self.pos.len() < n {
            self.pos.resize(n, NONE);
        }
    }

    pub fn first(&self) -> Option<usize> {
        self.heap.first().map(|&(_, v)| v as usize)
    }

    pub fn pop(&mut self) -> Option<usize> {
        let v = self.first()?;
        self.remove(v);
        Some(v)
    }

    pub fn insert(&mut self, v: usize, key: i32) {
        self.heap.push((key, v as u32));
        self.up(self.heap.len() - 1);
    }

    pub fn update(&mut self, v: usize, key: i32) {
        let p = self.pos[v] as usize;
        let old = std::mem::replace(&mut self.heap[p].0, key);
        if key > old {
            self.up(p);
        } else {
            self.down(p);
        }
    }

    pub fn remove(&mut self, v: usize) {
        let p = self.pos[v] as usize;
        self.pos[v] = NONE;
        let last = self.heap.pop().expect("v is in the queue");
        if p < self.heap.len() {
            let old = std::mem::replace(&mut self.heap[p], last);
            if last.0 > old.0 {
                self.up(p);
            } else {
                self.down(p);
            }
        }
    }

    fn up(&mut self, mut p: usize) {
        let x = self.heap[p];
        while p > 0 {
            let q = (p - 1) / 2;
            if self.heap[q].0 >= x.0 {
                break;
            }
            self.heap[p] = self.heap[q];
            self.pos[self.heap[p].1 as usize] = p as u32;
            p = q;
        }
        self.heap[p] = x;
        self.pos[x.1 as usize] = p as u32;
    }

    fn down(&mut self, mut p: usize) {
        let x = self.heap[p];
        loop {
            let mut q = 2 * p + 1;
            if q >= self.heap.len() {
                break;
            }
            if q + 1 < self.heap.len() && self.heap[q + 1].0 > self.heap[q].0 {
                q += 1;
            }
            if self.heap[q].0 <= x.0 {
                break;
            }
            self.heap[p] = self.heap[q];
            self.pos[self.heap[p].1 as usize] = p as u32;
            p = q;
        }
        self.heap[p] = x;
        self.pos[x.1 as usize] = p as u32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queue_returns_the_largest() {
        let (n, mut rng, mut q) = (50, Rng::new(3), Queue::default());
        q.reset(n);
        let mut keys = vec![None; n];
        for step in 0..20_000 {
            let v = rng.below(n);
            let key = rng.below(30) as i32 - 15;
            match (keys[v], step % 3) {
                (None, _) => q.insert(v, key),
                (Some(_), 0) => q.remove(v),
                (Some(_), 1) => q.update(v, key),
                _ => {
                    let top = q.pop().unwrap();
                    assert_eq!(keys[top], keys.iter().copied().max().unwrap());
                    keys[top] = None;
                    continue;
                }
            }
            keys[v] = if keys[v].is_some() && step % 3 == 0 { None } else { Some(key) };
            assert_eq!(q.first().map(|v| keys[v]), keys.iter().copied().max().filter(|k| k.is_some()));
        }
        q.reset(n);
        assert!(q.pop().is_none());
    }

    #[test]
    fn mixed_is_a_permutation() {
        let (mut rng, mut p) = (Rng::new(1), vec![]);
        for n in [0, 1, 2, 5, 11, 12, 13, 100] {
            rng.mixed(n, n, &mut p);
            p.sort_unstable();
            assert!(p.iter().enumerate().all(|(i, &v)| i == v as usize) && p.len() == n);
        }
    }
}
