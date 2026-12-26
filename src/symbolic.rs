//! Symbolic analysis shared by the multifrontal Cholesky and LU factorisations:
//! fill-reducing ordering (nested dissection and AMD, whichever predicts fewer
//! flops), elimination tree, column counts, relaxed supernodes and the row
//! structure of every supernode (its frontal matrix index set).

use std::borrow::Cow;

pub const NONE: usize = usize::MAX;

/// Symmetric adjacency structure (no self loops) of A + A^T.
#[derive(Clone)]
pub struct Graph {
    pub n: usize,
    pub xadj: Vec<usize>,
    pub adj: Vec<usize>,
}

impl Graph {
    pub fn from_csc(n: usize, colptr: &[usize], rowidx: &[usize]) -> Graph {
        // transpose pattern by counting sort (rows come out sorted)
        let nnz = colptr[n];
        let mut tptr = vec![0usize; n + 1];
        for &i in &rowidx[..nnz] {
            tptr[i + 1] += 1;
        }
        for i in 0..n {
            tptr[i + 1] += tptr[i];
        }
        let mut fill = tptr[..n].to_vec();
        let mut tidx = vec![0usize; nnz];
        for j in 0..n {
            for &i in &rowidx[colptr[j]..colptr[j + 1]] {
                tidx[fill[i]] = j;
                fill[i] += 1;
            }
        }
        // union of column j of A and of A^T (both sorted), without the diagonal
        let mut xadj = Vec::with_capacity(n + 1);
        xadj.push(0);
        let mut adj = Vec::with_capacity(2 * nnz);
        for j in 0..n {
            let (x, y) = (&rowidx[colptr[j]..colptr[j + 1]], &tidx[tptr[j]..tptr[j + 1]]);
            let (mut p, mut q) = (0, 0);
            let mut last = NONE;
            while p < x.len() || q < y.len() {
                let v = if q >= y.len() || (p < x.len() && x[p] <= y[q]) {
                    p += 1;
                    x[p - 1]
                } else {
                    q += 1;
                    y[q - 1]
                };
                if v != j && v != last {
                    adj.push(v);
                    last = v;
                }
            }
            xadj.push(adj.len());
        }
        Graph { n, xadj, adj }
    }
    #[inline]
    pub fn nbrs(&self, v: usize) -> &[usize] {
        &self.adj[self.xadj[v]..self.xadj[v + 1]]
    }
}

/// Elimination tree of the graph in the order `order` (position -> vertex);
/// parents are positions.
pub(crate) fn etree(g: &Graph, order: &[usize], pos: &[usize]) -> Vec<usize> {
    let n = g.n;
    let mut parent = vec![NONE; n];
    let mut anc = vec![NONE; n];
    for k in 0..n {
        for &u in g.nbrs(order[k]) {
            let mut i = pos[u];
            if i >= k {
                continue;
            }
            loop {
                let next = anc[i];
                if next == k {
                    break;
                }
                anc[i] = k;
                if next == NONE {
                    parent[i] = k;
                    break;
                }
                i = next;
            }
        }
    }
    parent
}

/// Number of entries in every column of L, diagonal included, in nearly linear
/// time.
///
/// Row i of L is the union of the paths in the elimination tree from the
/// entries of row i of A up to i. Number the unknowns in postorder and take the
/// entries a < b < ... < i of the row. Add one at each of them, and subtract one
/// where the paths from two consecutive ones meet, and one at the parent of i.
/// Then the sum over the subtree of any j is one if j is on a path, and zero
/// otherwise: the subtree holds consecutive entries of the row, and one meeting
/// point less than entries. So the sums over all rows are the column counts.
/// (Counting with such signs is due to Gilbert, Ng and Peyton, 1994.)
pub fn col_counts(g: &Graph, order: &[usize], pos: &[usize], parent: &[usize]) -> Vec<usize> {
    let n = g.n;
    let post = postorder(parent);
    let mut number = vec![0; n]; // in postorder
    for (k, &j) in post.iter().enumerate() {
        number[j] = k;
    }
    // From here on, all indices are postorder numbers. `up` starts as the parent
    // and is moved to higher ancestors when nothing below them is asked for.
    let mut up: Vec<usize> = post.iter().map(|&j| if parent[j] == NONE { NONE } else { number[parent[j]] }).collect();
    let above = up.clone();
    let mut sum = vec![0isize; n];
    let mut last = vec![NONE; n]; // the previous entry of every row
    for k in 0..n {
        // The paths from a < k and from k meet at the lowest ancestor of a that
        // is not below k. As k only grows, pointers may skip everything below.
        let mut meet = |mut a: usize| {
            while a < k {
                let b = up[a];
                if b < k {
                    up[a] = up[b];
                }
                a = b;
            }
            a
        };
        sum[k] += 1; // the diagonal entry, the last one of row k
        if last[k] != NONE {
            sum[meet(last[k])] -= 1;
        }
        if above[k] != NONE {
            sum[above[k]] -= 1;
        }
        for &u in g.nbrs(order[post[k]]) {
            let i = number[pos[u]];
            if i > k {
                sum[k] += 1;
                if last[i] != NONE {
                    sum[meet(last[i])] -= 1;
                }
                last[i] = k;
            }
        }
    }
    let mut counts = vec![0; n];
    for k in 0..n {
        counts[post[k]] = sum[k] as usize;
        if above[k] != NONE {
            sum[above[k]] += sum[k];
        }
    }
    counts
}

fn flops_of(counts: &[usize]) -> f64 {
    counts.iter().map(|&c| (c as f64) * (c as f64)).sum()
}

pub fn postorder(parent: &[usize]) -> Vec<usize> {
    let n = parent.len();
    let mut head = vec![NONE; n];
    let mut next = vec![NONE; n];
    for j in (0..n).rev() {
        if parent[j] != NONE {
            next[j] = head[parent[j]];
            head[parent[j]] = j;
        }
    }
    let mut post = Vec::with_capacity(n);
    let mut stack = vec![];
    for r in 0..n {
        if parent[r] != NONE {
            continue;
        }
        stack.push(r);
        while let Some(&top) = stack.last() {
            let c = head[top];
            if c == NONE {
                stack.pop();
                post.push(top);
            } else {
                head[top] = next[c];
                stack.push(c);
            }
        }
    }
    post
}

// ------------------------------------------------------------- orderings --

/// AMD ordering of the graph (a port of SuiteSparse AMD, `amd.rs`).
fn amd_order(g: &Graph) -> Vec<usize> {
    super::amd::amd_order(g.n, &g.xadj, &g.adj)
}

/// Merge indistinguishable vertices (identical closed neighbourhoods), e.g.
/// the components of a vector field at one node. Returns the quotient graph
/// and the member lists of its vertices.
pub fn compress(g: &Graph) -> (Cow<'_, Graph>, Vec<Vec<usize>>) {
    let n = g.n;
    // cheap sample: if no sampled vertex has an indistinguishable neighbour,
    // assume there is nothing to merge (scalar problems)
    let closed_eq = |a: usize, b: usize| {
        let (x, y) = (g.nbrs(a), g.nbrs(b));
        x.len() == y.len()
            && x.iter().filter(|&&u| u != b).eq(y.iter().filter(|&&u| u != a))
    };
    let step = (n / 256).max(1);
    let any = (0..n).step_by(step).any(|v| g.nbrs(v).iter().any(|&u| closed_eq(v, u)));
    if !any {
        return (Cow::Borrowed(g), (0..n).map(|v| vec![v]).collect());
    }
    let mut key: Vec<(u64, usize)> = (0..n)
        .map(|v| {
            let mut h: u64 = (g.nbrs(v).len() as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut s: u64 = v as u64;
            for &u in g.nbrs(v) {
                s = s.wrapping_add(u as u64);
                h ^= (u as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93).rotate_left(17);
            }
            // closed neighbourhood: include v itself
            h ^= (v as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93).rotate_left(17);
            (h ^ s.wrapping_mul(31), v)
        })
        .collect();
    key.sort_unstable();
    let same = |a: usize, b: usize| {
        let (x, y) = (g.nbrs(a), g.nbrs(b));
        if x.len() != y.len() {
            return false;
        }
        // closed neighbourhoods: N(a) ∪ {a} == N(b) ∪ {b}
        let mut i = 0;
        let mut j = 0;
        let (mut xa, mut yb) = (false, false);
        loop {
            let xv = if i < x.len() { x[i] } else { NONE };
            let yv = if j < y.len() { y[j] } else { NONE };
            if xv == NONE && yv == NONE {
                return true;
            }
            // skip a in y and b in x (they are each other's neighbours)
            if yv == a && !yb {
                yb = true;
                j += 1;
                continue;
            }
            if xv == b && !xa {
                xa = true;
                i += 1;
                continue;
            }
            if xv != yv {
                return false;
            }
            i += 1;
            j += 1;
        }
    };
    let mut rep = vec![NONE; n];
    let mut members: Vec<Vec<usize>> = vec![];
    let mut cid = vec![NONE; n];
    let mut i = 0;
    while i < n {
        let mut j = i;
        while j < n && key[j].0 == key[i].0 {
            j += 1;
        }
        for a in i..j {
            let va = key[a].1;
            if rep[va] != NONE {
                continue;
            }
            rep[va] = va;
            cid[va] = members.len();
            let mut mem = vec![va];
            for bidx in a + 1..j {
                let vb = key[bidx].1;
                if rep[vb] == NONE && g.nbrs(va).binary_search(&vb).is_ok() && same(va, vb) {
                    rep[vb] = va;
                    cid[vb] = members.len();
                    mem.push(vb);
                }
            }
            members.push(mem);
        }
        i = j;
    }
    if members.len() == n {
        // nothing merged: keep the graph as it is
        return (Cow::Borrowed(g), (0..n).map(|v| vec![v]).collect());
    }
    // renumber groups by their smallest member, keeping the original locality
    for mem in members.iter_mut() {
        mem.sort_unstable();
    }
    let mut perm: Vec<usize> = (0..members.len()).collect();
    perm.sort_unstable_by_key(|&c| members[c][0]);
    let mut newid = vec![0usize; members.len()];
    for (k, &c) in perm.iter().enumerate() {
        newid[c] = k;
    }
    let members: Vec<Vec<usize>> = perm.iter().map(|&c| std::mem::take(&mut members[c])).collect();
    for c in cid.iter_mut() {
        *c = newid[*c];
    }
    let m = members.len();
    let mut xadj = vec![0usize];
    let mut adj = vec![];
    let mut mark = vec![NONE; m];
    for c in 0..m {
        mark[c] = c;
        let v = members[c][0];
        for &u in g.nbrs(v) {
            let cu = cid[u];
            if mark[cu] != c {
                mark[cu] = c;
                adj.push(cu);
            }
        }
        let s = xadj[c];
        adj[s..].sort_unstable();
        xadj.push(adj.len());
    }
    (Cow::Owned(Graph { n: m, xadj, adj }), members)
}

/// METIS multilevel nested dissection (METIS_NodeND) on the compressed graph,
/// with merged-vertex counts as vertex weights; `perm[new] = old`.
#[cfg(feature = "metis")]
fn metis_compressed(n0: usize, g: &Graph, members: &[Vec<usize>]) -> Option<Vec<usize>> {
    use metis_sys as m;
    let n = g.n;
    if n == 0 {
        return Some(vec![]);
    }
    if g.adj.is_empty() {
        return Some((0..n0).collect());
    }
    if g.adj.len() > m::idx_t::MAX as usize {
        return None; // too large for METIS's integers
    }
    let mut nv = n as m::idx_t;
    let mut xadj: Vec<m::idx_t> = g.xadj.iter().map(|&v| v as m::idx_t).collect();
    let mut adj: Vec<m::idx_t> = g.adj.iter().map(|&v| v as m::idx_t).collect();
    let mut vwgt: Vec<m::idx_t> = members.iter().map(|mm| mm.len() as m::idx_t).collect();
    let weighted = vwgt.iter().any(|&w| w != 1);
    let mut opts = [0 as m::idx_t; m::METIS_NOPTIONS as usize];
    let mut perm = vec![0 as m::idx_t; n];
    let mut iperm = vec![0 as m::idx_t; n];
    let status = unsafe {
        m::METIS_SetDefaultOptions(opts.as_mut_ptr());
        opts[m::moptions_et_METIS_OPTION_SEED as usize] = 42;
        // one refinement pass instead of ten: up to 30 % faster, and the
        // orderings are about as good
        opts[m::moptions_et_METIS_OPTION_NITER as usize] = 1;
        m::METIS_NodeND(
            &mut nv,
            xadj.as_mut_ptr(),
            adj.as_mut_ptr(),
            if weighted { vwgt.as_mut_ptr() } else { std::ptr::null_mut() },
            opts.as_mut_ptr(),
            perm.as_mut_ptr(),
            iperm.as_mut_ptr(),
        )
    };
    if status != m::rstatus_et_METIS_OK {
        return None;
    }
    let mut out = Vec::with_capacity(n0);
    for c in perm {
        out.extend_from_slice(&members[c as usize]);
    }
    Some(out)
}

#[cfg(not(feature = "metis"))]
fn metis_compressed(_n0: usize, _g: &Graph, _m: &[Vec<usize>]) -> Option<Vec<usize>> {
    None
}

/// Matrices up to this order are always ordered by AMD.
const SMALL: usize = 3000;

/// Nested dissection and METIS pay off when the factorization time they save
/// exceeds their own run time, which grows with the number of edges of the
/// compressed graph. They are run if the best ordering so far needs more than
/// ND_K or METIS_K operations per edge. The limits were chosen on 56 matrices,
/// mostly finite elements, where 2D problems need up to 7e3 operations per edge
/// with AMD and 3D problems from 2.5e4 (n > 20 000). Anything from 7.5e3 to
/// 1.3e4 for ND_K and from 1.8e4 for METIS_K works about equally well there.
#[cfg(not(target_family = "wasm"))]
const ND_K: f64 = 1e4;
#[cfg(not(target_family = "wasm"))]
const METIS_K: f64 = 3.75e4;
/// In WebAssembly the factorization is about three times slower in relation.
#[cfg(target_family = "wasm")]
const ND_K: f64 = 3.3e3;
#[cfg(target_family = "wasm")]
const METIS_K: f64 = 1.25e4;

/// Nested dissection with BFS level-structure separators on the compressed
/// graph (vertex weights = merged dofs); small leaves kept in BFS order.
fn nd_compressed(n0: usize, g: &Graph, members: &[Vec<usize>]) -> Vec<usize> {
    let prof = std::env::var("FAST_SPSOLVE_PROFILE").is_ok();
    let t = std::time::Instant::now();
    let g0n = n0;
    let wt: Vec<usize> = members.iter().map(|m| m.len()).collect();
    let corder = nd_weighted(g, &wt);
    if prof {
        eprintln!("    nd_weighted: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    }
    let mut out = Vec::with_capacity(g0n);
    for c in corder {
        out.extend_from_slice(&members[c]);
    }
    out
}

fn nd_weighted(g: &Graph, wt: &[usize]) -> Vec<usize> {
    /// subsets this small are not dissected further
    const LEAF: usize = 16;
    /// subsets smaller than this start their sweep at a given seed
    const SEEDED_BELOW: usize = 1024;
    let n = g.n;
    let mut out = vec![NONE; n];
    let mut label = vec![NONE; n];
    let mut level = vec![NONE; n];
    let mut next_id = 0usize;
    let mut stack: Vec<(Vec<usize>, usize, usize)> = vec![((0..n).collect(), 0, NONE)];
    let mut queue: Vec<usize> = Vec::with_capacity(n);
    let mut insep = vec![false; n];
    while let Some((verts, lo, seed)) = stack.pop() {
        if verts.len() <= LEAF {
            for (k, &v) in verts.iter().enumerate() {
                out[lo + k] = v;
            }
            continue;
        }
        let id = next_id;
        next_id += 1;
        for &v in &verts {
            label[v] = id;
        }
        let bfs = |start: usize, level: &mut [usize], queue: &mut Vec<usize>| -> usize {
            for &v in &verts {
                level[v] = NONE;
            }
            queue.clear();
            queue.push(start);
            level[start] = 0;
            let mut h = 0;
            while h < queue.len() {
                let v = queue[h];
                h += 1;
                let lv = level[v] + 1;
                for &u in g.nbrs(v) {
                    if label[u] == id && level[u] == NONE {
                        level[u] = lv;
                        queue.push(u);
                    }
                }
            }
            level[*queue.last().unwrap()] + 1
        };
        // seeded subsets need one sweep; otherwise two sweeps from an
        // arbitrary vertex to a far vertex of least degree
        let first = if seed != NONE && label[seed] == id && verts.len() < SEEDED_BELOW { seed } else { verts[0] };
        let mut nlev = bfs(first, &mut level, &mut queue);
        if queue.len() < verts.len() {
            // order the connected components one after another, all found in
            // this one pass (a matrix may have a great many of them)
            let mut at = lo;
            let mut comp = std::mem::take(&mut queue);
            let mut rest = verts.iter();
            loop {
                if comp.len() <= LEAF {
                    out[at..at + comp.len()].copy_from_slice(&comp);
                    at += comp.len();
                    comp.clear();
                } else {
                    let nc = comp.len();
                    stack.push((std::mem::take(&mut comp), at, NONE));
                    at += nc;
                }
                let Some(&v) = rest.find(|&&v| level[v] == NONE) else { break };
                level[v] = 0;
                comp.push(v);
                let mut h = 0;
                while h < comp.len() {
                    for &u in g.nbrs(comp[h]) {
                        if label[u] == id && level[u] == NONE {
                            level[u] = 0;
                            comp.push(u);
                        }
                    }
                    h += 1;
                }
            }
            for &v in &verts {
                label[v] = NONE;
            }
            continue;
        }
        if first != seed {
            let last = level[*queue.last().unwrap()];
            let start = queue
                .iter()
                .rev()
                .take_while(|&&v| level[v] == last)
                .min_by_key(|&&v| g.nbrs(v).len())
                .copied()
                .unwrap();
            nlev = bfs(start, &mut level, &mut queue);
        }
        let mut size = vec![0usize; nlev];
        let mut total = 0usize;
        for &v in &verts {
            size[level[v]] += wt[v];
            total += wt[v];
        }
        let tf = total as f64;
        let mut best = (f64::INFINITY, NONE);
        let mut before = 0usize;
        for l in 0..nlev {
            let after = total - before - size[l];
            if l > 0 && l + 1 < nlev {
                let (a, b) = (before as f64, after as f64);
                if a >= 0.2 * tf && b >= 0.2 * tf {
                    let score = size[l] as f64 * (1.0 + (a - b).abs() / tf);
                    if score < best.0 {
                        best = (score, l);
                    }
                }
            }
            before += size[l];
        }
        if best.1 == NONE {
            let mut acc = 0;
            for l in 0..nlev {
                acc += size[l];
                if acc * 2 >= total {
                    best.1 = l.clamp(1, nlev.saturating_sub(2).max(1));
                    break;
                }
            }
        }
        let sl = best.1;
        let (mut pa, mut pb, mut sep) = (vec![], vec![], vec![]);
        for &v in &verts {
            let l = level[v];
            if l < sl {
                pa.push(v);
            } else if l > sl {
                pb.push(v);
            } else if g.nbrs(v).iter().any(|&u| label[u] == id && level[u] == sl + 1) {
                sep.push(v);
            } else {
                pa.push(v);
            }
        }
        // seeds for the children: neighbours of an end of the separator,
        // found by two sweeps over the (small) separator itself
        let (mut seed_a, mut seed_b) = (NONE, NONE);
        if !sep.is_empty() {
            for &v in &sep {
                insep[v] = true;
            }
            let sweep = |s0: usize, queue: &mut Vec<usize>, level: &mut [usize]| -> usize {
                for &v in &sep {
                    level[v] = NONE;
                }
                queue.clear();
                queue.push(s0);
                level[s0] = 0;
                let mut h = 0;
                while h < queue.len() {
                    let v = queue[h];
                    h += 1;
                    for &u in g.nbrs(v) {
                        if insep[u] && level[u] == NONE {
                            level[u] = level[v] + 1;
                            queue.push(u);
                        }
                    }
                }
                *queue.last().unwrap()
            };
            // the BFS levels are no longer needed; reuse `level` for the sweeps
            let e1 = sweep(sep[0], &mut queue, &mut level);
            let e = sweep(e1, &mut queue, &mut level);
            for &v in &sep {
                insep[v] = false;
            }
            // classify neighbours of e by side (label still set, level gone):
            // mark sides explicitly
            for &v in &pa {
                level[v] = 1;
            }
            for &v in &pb {
                level[v] = 2;
            }
            for &u in g.nbrs(e) {
                if label[u] == id {
                    if level[u] == 1 && seed_a == NONE {
                        seed_a = u;
                    } else if level[u] == 2 && seed_b == NONE {
                        seed_b = u;
                    }
                }
            }
        }
        for &v in &verts {
            label[v] = NONE;
        }
        let (na, nb) = (pa.len(), pb.len());
        for (k, &v) in sep.iter().enumerate() {
            out[lo + na + nb + k] = v;
        }
        if na == 0 || nb == 0 {
            // degenerate split: order the rest as a leaf
            let rest: Vec<usize> = pa.into_iter().chain(pb).collect();
            for (k, &v) in rest.iter().enumerate() {
                out[lo + k] = v;
            }
            continue;
        }
        stack.push((pa, lo, seed_a));
        stack.push((pb, lo + na, seed_b));
    }
    out
}


// -------------------------------------------------------------- analysis --

/// Fill-reducing ordering of the unknowns.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Ordering {
    /// chosen by predicted work among the methods below
    #[default]
    Auto,
    /// approximate minimum degree
    Amd,
    /// nested dissection with breadth-first-search separators
    NestedDissection,
    /// METIS nested dissection (`NestedDissection` without the `metis` feature)
    Metis,
    /// the given order, up to an equivalent postorder
    Natural,
}

pub struct Symbolic {
    pub n: usize,
    /// position -> variable
    pub order: Vec<usize>,
    /// variable -> position
    pub pos: Vec<usize>,
    /// supernode s owns positions sn_start[s]..sn_start[s+1]
    pub sn_start: Vec<usize>,
    pub sn_parent: Vec<usize>,
    /// positions of the rows below each supernode (sorted)
    pub sn_rows: Vec<Vec<usize>>,
    pub ordering: &'static str,
}

impl Symbolic {
    pub fn nsuper(&self) -> usize {
        self.sn_parent.len()
    }

    /// Analysis of the pattern of A + A^T, given the compressed pattern of A
    /// (columns or rows; sorted indices).
    pub fn analyze(n: usize, colptr: &[usize], rowidx: &[usize], ordering: Ordering) -> Symbolic {
        let prof = std::env::var("FAST_SPSOLVE_PROFILE").is_ok();
        let t0 = std::time::Instant::now();
        let tick = |what: &str| if prof { eprintln!("  {what}: {:.1} ms", t0.elapsed().as_secs_f64() * 1e3) };
        let g = Graph::from_csc(n, colptr, rowidx);
        tick("graph");
        let inv = |order: &[usize]| {
            let mut pos = vec![0; order.len()];
            for (k, &v) in order.iter().enumerate() {
                pos[v] = k;
            }
            pos
        };
        // Ordering by predicted work, `ordering` overrides this: AMD first,
        // which is quick and the best choice for most 2D problems. Only if its
        // factors are expensive, as in 3D, nested dissection is worth a try,
        // and only if the better of the two still is, METIS.
        type Cand = (&'static str, Vec<usize>, Option<(Vec<usize>, Vec<usize>)>);
        let mut cands: Vec<Cand> = vec![];
        // adds a candidate and returns its predicted work
        let add = |cands: &mut Vec<Cand>, name: &'static str, o: Vec<usize>| {
            tick("  order done");
            let pos = inv(&o);
            let parent = etree(&g, &o, &pos);
            tick("  etree");
            let cc = col_counts(&g, &o, &pos, &parent);
            let flops = flops_of(&cc);
            cands.push((name, o, Some((parent, cc))));
            tick(name);
            flops
        };
        match ordering {
            Ordering::Natural => cands.push(("natural", (0..n).collect(), None)),
            Ordering::Amd => {
                add(&mut cands, "amd", amd_order(&g));
            }
            Ordering::NestedDissection | Ordering::Metis => {
                let (gc, members) = compress(&g);
                let metis = if ordering == Ordering::Metis { metis_compressed(n, &gc, &members) } else { None };
                match metis {
                    Some(o) => add(&mut cands, "metis", o),
                    None => add(&mut cands, "nd", nd_compressed(n, &gc, &members)),
                };
            }
            Ordering::Auto => {
                let amd = add(&mut cands, "amd", amd_order(&g));
                if n > SMALL {
                    let (gc, members) = compress(&g);
                    tick("compress");
                    let edges = gc.adj.len() as f64;
                    if amd > ND_K * edges {
                        let nd = add(&mut cands, "nd", nd_compressed(n, &gc, &members));
                        if amd.min(nd) > METIS_K * edges {
                            if let Some(o) = metis_compressed(n, &gc, &members) {
                                add(&mut cands, "metis", o);
                            }
                        }
                    }
                }
            }
        }
        if cands.is_empty() {
            cands.push(("natural", (0..n).collect(), None));
        }
        // etree and column counts of each candidate; keep the cheapest
        let (name, order0, parent0, cc0) = cands
            .into_iter()
            .map(|(nm, o, pre)| {
                let (parent, cc) = pre.unwrap_or_else(|| {
                    let pos = inv(&o);
                    let parent = etree(&g, &o, &pos);
                    let cc = col_counts(&g, &o, &pos, &parent);
                    (parent, cc)
                });
                let sc = flops_of(&cc);
                if prof {
                    eprintln!("  {nm}: {:.3e} flops", sc);
                }
                (sc, nm, o, parent, cc)
            })
            .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap())
            .map(|(_, nm, o, p, c)| (nm, o, p, c))
            .unwrap();
        tick("etree+counts");
        // postorder: relabel order, parent and counts
        let post = postorder(&parent0);
        let mut newpos = vec![0usize; n];
        for (k, &j) in post.iter().enumerate() {
            newpos[j] = k;
        }
        let order1: Vec<usize> = post.iter().map(|&k| order0[k]).collect();
        let parent1: Vec<usize> = post
            .iter()
            .map(|&j| if parent0[j] == NONE { NONE } else { newpos[parent0[j]] })
            .collect();
        let cc: Vec<usize> = post.iter().map(|&j| cc0[j]).collect();
        tick("postorder");
        // fundamental supernodes
        let mut nchild = vec![0usize; n];
        for j in 0..n {
            if parent1[j] != NONE {
                nchild[parent1[j]] += 1;
            }
        }
        let mut fstart = vec![0usize];
        for j in 1..n {
            let merge = parent1[j - 1] == j && cc[j - 1] == cc[j] + 1 && nchild[j] == 1;
            if !merge {
                fstart.push(j);
            }
        }
        if n > 0 {
            fstart.push(n);
        }
        let nf = fstart.len() - 1;
        let mut fsuper = vec![0usize; n];
        for s in 0..nf {
            for j in fstart[s]..fstart[s + 1] {
                fsuper[j] = s;
            }
        }
        let fparent: Vec<usize> = (0..nf)
            .map(|s| {
                let p = parent1[fstart[s + 1] - 1];
                if p == NONE {
                    NONE
                } else {
                    fsuper[p]
                }
            })
            .collect();

        // relaxed amalgamation (CHOLMOD's default thresholds)
        let entries = |ns: f64, m: f64| ns * (ns + 1.0) / 2.0 + ns * m;
        let mut gns: Vec<f64> = (0..nf).map(|s| (fstart[s + 1] - fstart[s]) as f64).collect();
        let gm: Vec<f64> = (0..nf).map(|s| (cc[fstart[s]] - (fstart[s + 1] - fstart[s])) as f64).collect();
        let mut gz = vec![0.0f64; nf];
        let mut group = (0..nf).collect::<Vec<usize>>();
        let mut members: Vec<Vec<usize>> = (0..nf).map(|s| vec![s]).collect();
        let mut children: Vec<Vec<usize>> = vec![vec![]; nf];
        for s in 0..nf {
            if fparent[s] != NONE {
                children[fparent[s]].push(s);
            }
        }
        for p in 0..nf {
            for &c in &children[p].clone() {
                let ns = gns[p] + gns[c];
                let tot = entries(ns, gm[p]);
                let z = gz[p] + gz[c] + tot - entries(gns[p], gm[p]) - entries(gns[c], gm[c]);
                let r = z / tot;
                let ok = ns <= 4.0 || (ns <= 16.0 && r < 0.8) || (ns <= 48.0 && r < 0.1) || r < 0.05;
                if ok {
                    gns[p] = ns;
                    gz[p] = z;
                    let mv = std::mem::take(&mut members[c]);
                    for &x in &mv {
                        group[x] = p;
                    }
                    members[p].extend(mv);
                }
            }
        }
        // group tree and emission order (children groups first)
        let roots: Vec<usize> = (0..nf).filter(|&s| group[s] == s).collect();
        let mut gchildren: Vec<Vec<usize>> = vec![vec![]; nf];
        let mut groots = vec![];
        for &r in &roots {
            let p = fparent[r];
            if p == NONE {
                groots.push(r);
            } else {
                gchildren[group[p]].push(r);
            }
        }
        let mut order2 = Vec::with_capacity(n);
        let mut sn_start = vec![0usize];
        let mut emitted = vec![NONE; nf]; // group root -> supernode index
        let mut stack: Vec<(usize, usize)> = vec![];
        for &r in &groots {
            stack.push((r, 0));
            while let Some(&mut (gid, ref mut ci)) = stack.last_mut() {
                if *ci < gchildren[gid].len() {
                    let c = gchildren[gid][*ci];
                    *ci += 1;
                    stack.push((c, 0));
                } else {
                    stack.pop();
                    let mut mem = members[gid].clone();
                    mem.sort_unstable();
                    for s in mem {
                        for j in fstart[s]..fstart[s + 1] {
                            order2.push(order1[j]);
                        }
                    }
                    emitted[gid] = sn_start.len() - 1;
                    sn_start.push(order2.len());
                }
            }
        }
        tick("amalgamation");
        let pos2 = inv(&order2);
        let ns = sn_start.len() - 1;
        let mut sn_parent = vec![NONE; ns];
        for &r in &roots {
            let p = fparent[r];
            if p != NONE {
                sn_parent[emitted[r]] = emitted[group[p]];
            }
        }
        // row structures, bottom-up
        let mut sn_rows: Vec<Vec<usize>> = vec![vec![]; ns];
        let mut schildren: Vec<Vec<usize>> = vec![vec![]; ns];
        for s in 0..ns {
            if sn_parent[s] != NONE {
                schildren[sn_parent[s]].push(s);
            }
        }
        let mut mark = vec![NONE; n];
        for s in 0..ns {
            let (f, l) = (sn_start[s], sn_start[s + 1]);
            let mut rows = vec![];
            for j in f..l {
                for &u in g.nbrs(order2[j]) {
                    let i = pos2[u];
                    if i >= l && mark[i] != s {
                        mark[i] = s;
                        rows.push(i);
                    }
                }
            }
            for &c in &schildren[s] {
                for &i in &sn_rows[c] {
                    if i >= l && mark[i] != s {
                        mark[i] = s;
                        rows.push(i);
                    }
                }
            }
            rows.sort_unstable();
            sn_rows[s] = rows;
        }
        tick("structures");
        Symbolic { n, order: order2, pos: pos2, sn_start, sn_parent, sn_rows, ordering: name }
    }
}

#[cfg(test)]
mod count_tests {
    use super::*;

    /// Entries per column by symbolic elimination, row by row.
    fn direct(g: &Graph, order: &[usize], pos: &[usize], parent: &[usize]) -> Vec<usize> {
        let mut count = vec![1; g.n];
        for i in 0..g.n {
            let mut mark = vec![false; g.n];
            mark[i] = true;
            for &u in g.nbrs(order[i]) {
                let mut j = pos[u];
                while j < i && !mark[j] {
                    count[j] += 1;
                    mark[j] = true;
                    j = parent[j];
                }
            }
        }
        count
    }

    #[test]
    fn column_counts_are_exact() {
        let mut seed = 1u64;
        let mut random = move |m: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % m
        };
        for case in 0..200 {
            // from almost empty (many trees) to nearly dense
            let n = 1 + random(60);
            let mut cols = vec![vec![]; n];
            for _ in 0..random(4 * n + 1) {
                cols[random(n)].push(random(n));
            }
            let (mut ptr, mut idx) = (vec![0], vec![]);
            for c in &mut cols {
                c.sort_unstable();
                c.dedup();
                idx.extend_from_slice(c);
                ptr.push(idx.len());
            }
            let g = Graph::from_csc(n, &ptr, &idx);
            let mut order: Vec<usize> = (0..n).collect();
            for i in (1..n).rev() {
                order.swap(i, random(i + 1));
            }
            let mut pos = vec![0; n];
            order.iter().enumerate().for_each(|(k, &v)| pos[v] = k);
            let parent = etree(&g, &order, &pos);
            let expected = direct(&g, &order, &pos, &parent);
            assert_eq!(col_counts(&g, &order, &pos, &parent), expected, "case {case}");
        }
    }
}
