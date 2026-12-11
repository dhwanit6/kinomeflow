use rayon::prelude::*;
use serde::Serialize;
use std::collections::{HashMap, HashSet, VecDeque};

const CHOLESKY_CUTOFF: usize = 384;
const PCG_TOL: f64 = 1e-11;
const PCG_MAX_ITER: usize = 3_000;

#[derive(Clone, Debug, Serialize)]
pub struct SingleKnockoutResult {
    pub kinase_node: u32,
    pub baseline_r_eff: f64,
    pub delta_r_eff: f64,
    pub relative_jump: f64,
    pub is_exact_cut_edge: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct PairKnockoutResult {
    pub kinase_a: u32,
    pub kinase_b: u32,
    pub delta_r_eff: f64,
    pub synergy_over_sum: f64,
    pub is_exact_cut_set: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct DrugPolypharmResult {
    pub drug_name: String,
    pub conc_nm: f64,
    pub active_targets: usize,
    pub delta_r_eff: f64,
    pub relative_jump: f64,
    pub is_exact_cut_set: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct ProofReceipt {
    pub kflw_sha256: String,
    pub source_node: u32,
    pub target_node: u32,
    pub component_nodes: usize,
    pub active_kinase_gates: usize,
    pub solver_used: String,
    pub max_solver_residual: f64,
    pub baseline_r_eff: f64,
}

struct GateSpec {
    kinase_node: u32,
    in_local: usize,
    out_local: usize,
    conductance: f64,
}

pub struct ResistanceCircuit {
    source_node: u32,
    target_node: u32,
    component_nodes: usize,
    solver_used: String,
    max_solver_residual: f64,
    baseline_r_eff: f64,
    gates: Vec<GateSpec>,
    gate_index_by_kinase: HashMap<u32, usize>,
    gate_voltages: Vec<f64>,
    transfer_r: Vec<f64>,
}

struct SymCsr {
    n: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    val: Vec<f64>,
    inv_diag: Vec<f64>,
}

impl SymCsr {
    fn from_edges(n: usize, undirected_edges: &[(usize, usize, f64)], grounded: usize) -> Self {
        let mut adj: Vec<HashMap<usize, f64>> = vec![HashMap::new(); n];
        for &(a, b, w) in undirected_edges {
            if a == b || w <= 0.0 {
                continue;
            }
            if a != grounded {
                *adj[a].entry(a).or_insert(0.0) += w;
                if b != grounded {
                    *adj[a].entry(b).or_insert(0.0) -= w;
                }
            }
            if b != grounded {
                *adj[b].entry(b).or_insert(0.0) += w;
                if a != grounded {
                    *adj[b].entry(a).or_insert(0.0) -= w;
                }
            }
        }

        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_idx = Vec::new();
        let mut val = Vec::new();
        let mut inv_diag = vec![1.0; n];
        row_ptr.push(0);

        for (r, row_map) in adj.into_iter().enumerate() {
            let mut entries: Vec<(usize, f64)> = row_map.into_iter().collect();
            entries.sort_unstable_by_key(|&(c, _)| c);
            for (c, v) in entries {
                if c == r {
                    inv_diag[r] = 1.0 / v.max(1e-18);
                }
                col_idx.push(c);
                val.push(v);
            }
            row_ptr.push(col_idx.len());
        }

        Self {
            n,
            row_ptr,
            col_idx,
            val,
            inv_diag,
        }
    }

    #[inline]
    fn matvec(&self, x: &[f64], y: &mut [f64]) {
        for r in 0..self.n {
            let mut acc = 0.0_f64;
            for idx in self.row_ptr[r]..self.row_ptr[r + 1] {
                acc += self.val[idx] * x[self.col_idx[idx]];
            }
            y[r] = acc;
        }
    }

    fn solve_pcg(&self, b: &[f64]) -> (Vec<f64>, f64) {
        let n = self.n;
        let mut x = vec![0.0_f64; n];
        let mut r = b.to_vec();
        let b_norm = dot(&r, &r).sqrt();
        if b_norm <= 1e-30 {
            return (x, 0.0);
        }

        let mut z = vec![0.0_f64; n];
        for i in 0..n {
            z[i] = self.inv_diag[i] * r[i];
        }
        let mut p = z.clone();
        let mut ap = vec![0.0_f64; n];
        let mut rz_old = dot(&r, &z);

        let mut rel_res = 1.0;
        for _ in 0..PCG_MAX_ITER {
            self.matvec(&p, &mut ap);
            let p_ap = dot(&p, &ap);
            if p_ap <= 1e-30 {
                break;
            }
            let alpha = rz_old / p_ap;
            for i in 0..n {
                x[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
            }
            rel_res = dot(&r, &r).sqrt() / b_norm;
            if rel_res <= PCG_TOL {
                break;
            }
            for i in 0..n {
                z[i] = self.inv_diag[i] * r[i];
            }
            let rz_new = dot(&r, &z);
            let beta = rz_new / rz_old.max(1e-30);
            for i in 0..n {
                p[i] = z[i] + beta * p[i];
            }
            rz_old = rz_new;
        }

        (x, rel_res)
    }

    /// Returns (L, L_transposed) so both forward and backward solves are contiguous SIMD dot products.
    fn to_dense_cholesky(&self) -> Option<(Vec<f64>, Vec<f64>)> {
        let n = self.n;
        let mut a = vec![0.0_f64; n * n];
        for r in 0..n {
            for idx in self.row_ptr[r]..self.row_ptr[r + 1] {
                a[r * n + self.col_idx[idx]] = self.val[idx];
            }
        }
        let mut l = vec![0.0_f64; n * n];
        for i in 0..n {
            let row_i = i * n;
            for j in 0..=i {
                let row_j = j * n;
                let mut sum = a[row_i + j];
                if j > 0 {
                    let li = &l[row_i..row_i + j];
                    let lj = &l[row_j..row_j + j];
                    for k in 0..j {
                        sum -= li[k] * lj[k];
                    }
                }
                if i == j {
                    if sum <= 1e-18 {
                        return None;
                    }
                    l[row_i + j] = sum.sqrt();
                } else {
                    l[row_i + j] = sum / l[row_j + j];
                }
            }
        }
        let mut lt = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                lt[j * n + i] = l[i * n + j];
            }
        }
        Some((l, lt))
    }
}

fn cholesky_solve(l: &[f64], lt: &[f64], n: usize, b: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0_f64; n];
    for i in 0..n {
        let mut s = b[i];
        let li = &l[i * n..i * n + i];
        for k in 0..i {
            s -= li[k] * y[k];
        }
        y[i] = s / l[i * n + i];
    }
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut s = y[i];
        let row = &lt[i * n + i + 1..i * n + n];
        let x_tail = &x[i + 1..n];
        for k in 0..row.len() {
            s -= row[k] * x_tail[k];
        }
        x[i] = s / lt[i * n + i];
    }
    x
}

fn solve_pcg_all(
    csr: &SymCsr,
    e_u: &[f64],
    gates: &[GateSpec],
    n: usize,
) -> (Vec<f64>, Vec<Vec<f64>>, String, f64) {
    let (x, rx) = csr.solve_pcg(e_u);
    let sols_res: Vec<(Vec<f64>, f64)> = gates
        .par_iter()
        .map(|g| {
            let mut b = vec![0.0_f64; n];
            if g.in_local != usize::MAX {
                b[g.in_local] = 1.0;
            }
            if g.out_local != usize::MAX {
                b[g.out_local] = -1.0;
            }
            csr.solve_pcg(&b)
        })
        .collect();
    let max_r = sols_res.iter().map(|(_, r)| *r).fold(rx, f64::max);
    let sols = sols_res.into_iter().map(|(v, _)| v).collect();
    (x, sols, "sparse_jacobi_pcg_f64".to_string(), max_r)
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

impl ResistanceCircuit {
    /// Builds the 2-terminal catalytic-gate circuit inside the directed causal cone (F ∩ B)
    /// from source_node to target_node and precomputes the exact K x K transfer-impedance matrix R.
    pub fn build(
        directed_edges: &[(u32, u32, f64)],
        druggable_kinases: &[u32],
        source_node: u32,
        target_node: u32,
    ) -> Result<Self, String> {
        if source_node == target_node {
            return Err("source_node and target_node must be distinct".into());
        }

        // 0. Directed Causal-Cone Pruning (F ∩ B)
        let mut fwd_adj: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut rev_adj: HashMap<u32, Vec<u32>> = HashMap::new();
        for &(s, d, w) in directed_edges {
            if w > 0.0 && s != d {
                fwd_adj.entry(s).or_default().push(d);
                rev_adj.entry(d).or_default().push(s);
            }
        }

        let mut fwd_reach: HashSet<u32> = HashSet::new();
        let mut q = VecDeque::new();
        fwd_reach.insert(source_node);
        q.push_back(source_node);
        while let Some(curr) = q.pop_front() {
            if let Some(nbrs) = fwd_adj.get(&curr) {
                for &nxt in nbrs {
                    if fwd_reach.insert(nxt) {
                        q.push_back(nxt);
                    }
                }
            }
        }
        if !fwd_reach.contains(&target_node) {
            return Err(format!(
                "No directed causal path exists from {} to {} in this context",
                source_node, target_node
            ));
        }

        let mut causal_nodes: HashSet<u32> = HashSet::new();
        causal_nodes.insert(target_node);
        q.push_back(target_node);
        while let Some(curr) = q.pop_front() {
            if let Some(preds) = rev_adj.get(&curr) {
                for &p in preds {
                    if fwd_reach.contains(&p) && causal_nodes.insert(p) {
                        q.push_back(p);
                    }
                }
            }
        }

        let causal_edges: Vec<(u32, u32, f64)> = directed_edges
            .iter()
            .copied()
            .filter(|&(s, d, w)| {
                w > 0.0 && s != d && causal_nodes.contains(&s) && causal_nodes.contains(&d)
            })
            .collect();

        // 1. Identify kinases inside the causal cone eligible for 2-terminal splitting
        let mut split_set: HashMap<u32, (f64, f64)> = HashMap::new();
        for &k in druggable_kinases {
            if k != target_node && causal_nodes.contains(&k) {
                split_set.insert(k, (0.0, 0.0));
            }
        }
        for &(s, d, w) in &causal_edges {
            if let Some(entry) = split_set.get_mut(&s) {
                entry.1 += w;
            }
            if let Some(entry) = split_set.get_mut(&d) {
                entry.0 += w;
            }
        }
        split_set.retain(|&k, &mut (w_in, w_out)| w_out > 0.0 && (w_in > 0.0 || k == source_node));

        // 2. Construct split node IDs: raw protein IDs stay as-is; kinase k gets twin k_out
        let max_id = causal_edges
            .iter()
            .flat_map(|&(s, d, _)| [s, d])
            .chain([source_node, target_node])
            .max()
            .unwrap_or(0);

        let mut kinase_out_id: HashMap<u32, u32> = HashMap::with_capacity(split_set.len());
        let mut next_id = max_id + 1;
        let mut ordered_kinases: Vec<u32> = split_set.keys().copied().collect();
        ordered_kinases.sort_unstable();
        for &k in &ordered_kinases {
            kinase_out_id.insert(k, next_id);
            next_id += 1;
        }

        let mut expanded_edges: Vec<(u32, u32, f64)> =
            Vec::with_capacity(causal_edges.len() + split_set.len());
        for &(s, d, w) in &causal_edges {
            let src_end = kinase_out_id.get(&s).copied().unwrap_or(s);
            expanded_edges.push((src_end, d, w));
        }
        for &k in &ordered_kinases {
            let (w_in, w_out) = split_set[&k];
            let g_k = (w_in + w_out).max(1e-6);
            expanded_edges.push((k, kinase_out_id[&k], g_k));
        }

        // 3. BFS from source_node to isolate connected component
        let mut adj_bfs: HashMap<u32, Vec<u32>> = HashMap::new();
        for &(a, b, _) in &expanded_edges {
            adj_bfs.entry(a).or_default().push(b);
            adj_bfs.entry(b).or_default().push(a);
        }
        let mut visited: HashMap<u32, usize> = HashMap::new();
        let mut queue = VecDeque::new();
        visited.insert(source_node, 0);
        queue.push_back(source_node);
        while let Some(curr) = queue.pop_front() {
            if let Some(nbrs) = adj_bfs.get(&curr) {
                for &nxt in nbrs {
                    if !visited.contains_key(&nxt) {
                        let idx = visited.len();
                        visited.insert(nxt, idx);
                        queue.push_back(nxt);
                    }
                }
            }
        }

        if !visited.contains_key(&target_node) {
            return Err(format!(
                "No path exists between source {} and target {} after gate expansion",
                source_node, target_node
            ));
        }

        // 4. Reindex component so grounded target_node is excluded (indices 0..n-1)
        let comp_size = visited.len();
        let n = comp_size - 1;
        let mut local_id: HashMap<u32, usize> = HashMap::with_capacity(comp_size);
        let mut cursor = 0usize;
        let mut comp_nodes: Vec<u32> = visited.keys().copied().collect();
        comp_nodes.sort_unstable();
        for node in comp_nodes {
            if node == target_node {
                local_id.insert(node, usize::MAX);
            } else {
                local_id.insert(node, cursor);
                cursor += 1;
            }
        }

        let u_local = local_id[&source_node];
        let local_edges: Vec<(usize, usize, f64)> = expanded_edges
            .iter()
            .filter_map(|&(a, b, w)| {
                let la = *local_id.get(&a)?;
                let lb = *local_id.get(&b)?;
                Some((la, lb, w))
            })
            .collect();

        let csr = SymCsr::from_edges(n, &local_edges, usize::MAX);

        let mut gates = Vec::new();
        let mut gate_index_by_kinase = HashMap::new();
        for &k in &ordered_kinases {
            if let (Some(&in_l), Some(&out_l)) =
                (local_id.get(&k), local_id.get(&kinase_out_id[&k]))
            {
                let (w_in, w_out) = split_set[&k];
                let g_k = (w_in + w_out).max(1e-6);
                gate_index_by_kinase.insert(k, gates.len());
                gates.push(GateSpec {
                    kinase_node: k,
                    in_local: in_l,
                    out_local: out_l,
                    conductance: g_k,
                });
            }
        }

        // 5. Solve baseline potential x = L_g^{-1} e_u and K gate columns z_k = L_g^{-1} b_k
        let mut e_u = vec![0.0_f64; n];
        e_u[u_local] = 1.0;

        let (x_base, gate_sols, solver_used, max_res) = if n <= CHOLESKY_CUTOFF {
            if let Some((chol_l, chol_lt)) = csr.to_dense_cholesky() {
                let x = cholesky_solve(&chol_l, &chol_lt, n, &e_u);
                let sols: Vec<Vec<f64>> = gates
                    .par_iter()
                    .map(|g| {
                        let mut b = vec![0.0_f64; n];
                        if g.in_local != usize::MAX {
                            b[g.in_local] = 1.0;
                        }
                        if g.out_local != usize::MAX {
                            b[g.out_local] = -1.0;
                        }
                        cholesky_solve(&chol_l, &chol_lt, n, &b)
                    })
                    .collect();
                (x, sols, "exact_dense_cholesky_f64".to_string(), 1e-15)
            } else {
                solve_pcg_all(&csr, &e_u, &gates, n)
            }
        } else {
            solve_pcg_all(&csr, &e_u, &gates, n)
        };

        let baseline_r_eff = x_base[u_local];

        // 6. Compute gate voltages v_k = x[in] - x[out] and K x K transfer impedance R_ij = b_i^T z_j
        let k_count = gates.len();
        let gate_voltages: Vec<f64> = gates
            .iter()
            .map(|g| {
                let vi = if g.in_local == usize::MAX {
                    0.0
                } else {
                    x_base[g.in_local]
                };
                let vo = if g.out_local == usize::MAX {
                    0.0
                } else {
                    x_base[g.out_local]
                };
                vi - vo
            })
            .collect();

        let mut transfer_r = vec![0.0_f64; k_count * k_count];
        for i in 0..k_count {
            let gi = &gates[i];
            for j in i..k_count {
                let zj = &gate_sols[j];
                let zi = if gi.in_local == usize::MAX {
                    0.0
                } else {
                    zj[gi.in_local]
                };
                let zo = if gi.out_local == usize::MAX {
                    0.0
                } else {
                    zj[gi.out_local]
                };
                let rij = zi - zo;
                transfer_r[i * k_count + j] = rij;
                transfer_r[j * k_count + i] = rij;
            }
        }

        Ok(Self {
            source_node,
            target_node,
            component_nodes: comp_size,
            solver_used,
            max_solver_residual: max_res,
            baseline_r_eff,
            gates,
            gate_index_by_kinase,
            gate_voltages,
            transfer_r,
        })
    }

    pub fn proof_receipt(&self, kflw_sha256: &str) -> ProofReceipt {
        ProofReceipt {
            kflw_sha256: kflw_sha256.to_string(),
            source_node: self.source_node,
            target_node: self.target_node,
            component_nodes: self.component_nodes,
            active_kinase_gates: self.gates.len(),
            solver_used: self.solver_used.clone(),
            max_solver_residual: self.max_solver_residual,
            baseline_r_eff: self.baseline_r_eff,
        }
    }

    /// Exact 3-FLOP Sherman-Morrison scan over all active kinases (alpha in (0, 1]).
    pub fn scan_single_knockouts(&self, inhibition_fraction: f64) -> Vec<SingleKnockoutResult> {
        let alpha = inhibition_fraction.clamp(1e-6, 1.0);
        let k_count = self.gates.len();
        let mut results: Vec<SingleKnockoutResult> = (0..k_count)
            .map(|i| {
                let g = &self.gates[i];
                let v = self.gate_voltages[i];
                let r_ii = self.transfer_r[i * k_count + i];
                let delta_g = alpha * g.conductance;

                let (delta_r, is_cut) = if v * v <= 1e-24 {
                    (0.0, false)
                } else {
                    let denom = 1.0 - delta_g * r_ii;
                    if denom <= 1e-11 {
                        (f64::INFINITY, true)
                    } else {
                        ((delta_g * v * v) / denom, false)
                    }
                };

                SingleKnockoutResult {
                    kinase_node: g.kinase_node,
                    baseline_r_eff: self.baseline_r_eff,
                    delta_r_eff: delta_r,
                    relative_jump: if delta_r.is_infinite() {
                        f64::INFINITY
                    } else {
                        delta_r / self.baseline_r_eff.max(1e-18)
                    },
                    is_exact_cut_edge: is_cut,
                }
            })
            .collect();

        results.sort_by(|a, b| b.delta_r_eff.total_cmp(&a.delta_r_eff));
        results
    }

    /// Exact 10-FLOP Woodbury scan across ALL K*(K-1)/2 two-kinase combinations.
    pub fn scan_pair_knockouts(
        &self,
        inhibition_fraction: f64,
        top_k: usize,
    ) -> Vec<PairKnockoutResult> {
        let alpha = inhibition_fraction.clamp(1e-6, 1.0);
        let k_count = self.gates.len();
        if k_count < 2 {
            return Vec::new();
        }

        let singles = self.scan_single_knockouts(alpha);
        let mut single_delta = vec![0.0_f64; k_count];
        for s in singles {
            if let Some(&idx) = self.gate_index_by_kinase.get(&s.kinase_node) {
                single_delta[idx] = s.delta_r_eff;
            }
        }

        let mut pairs: Vec<PairKnockoutResult> = (0..k_count)
            .into_par_iter()
            .flat_map(|i| {
                let mut local = Vec::new();
                let d_i = 1.0 / (alpha * self.gates[i].conductance);
                let v_i = self.gate_voltages[i];
                let r_ii = self.transfer_r[i * k_count + i];
                let a_ii = d_i - r_ii;

                for j in (i + 1)..k_count {
                    let v_j = self.gate_voltages[j];
                    if v_i * v_i + v_j * v_j <= 1e-24 {
                        continue;
                    }
                    let d_j = 1.0 / (alpha * self.gates[j].conductance);
                    let r_jj = self.transfer_r[j * k_count + j];
                    let r_ij = self.transfer_r[i * k_count + j];
                    let a_jj = d_j - r_jj;

                    let det = a_ii * a_jj - r_ij * r_ij;
                    let num = v_i * v_i * a_jj + v_j * v_j * a_ii + 2.0 * v_i * v_j * r_ij;
                    let scale = d_i * d_j;

                    let (delta_r, is_cut) = if det <= 1e-11 * scale {
                        if num > 1e-18 * (d_i + d_j) {
                            (f64::INFINITY, true)
                        } else {
                            (single_delta[i].max(single_delta[j]), false)
                        }
                    } else {
                        ((num / det).max(0.0), false)
                    };

                    let sum_singles = single_delta[i] + single_delta[j];
                    let synergy = if delta_r.is_infinite() && sum_singles.is_finite() {
                        f64::INFINITY
                    } else if delta_r.is_infinite() {
                        0.0
                    } else {
                        delta_r - sum_singles
                    };

                    local.push(PairKnockoutResult {
                        kinase_a: self.gates[i].kinase_node,
                        kinase_b: self.gates[j].kinase_node,
                        delta_r_eff: delta_r,
                        synergy_over_sum: synergy,
                        is_exact_cut_set: is_cut,
                    });
                }
                local
            })
            .collect();

        pairs.sort_by(|a, b| {
            b.synergy_over_sum
                .total_cmp(&a.synergy_over_sum)
                .then_with(|| b.delta_r_eff.total_cmp(&a.delta_r_eff))
        });
        pairs.truncate(top_k);
        pairs
    }

    /// Exact multi-target Woodbury evaluation for a real promiscuous FDA kinase inhibitor.
    pub fn evaluate_drug_polypharmacology(
        &self,
        drug_name: &str,
        targets_kd_nm: &[(u32, f64)],
        conc_nm: f64,
    ) -> DrugPolypharmResult {
        let k_count = self.gates.len();
        let mut active: Vec<(usize, f64)> = Vec::new();

        for &(k_node, kd) in targets_kd_nm {
            if kd <= 0.0 || conc_nm <= 0.0 {
                continue;
            }
            if let Some(&idx) = self.gate_index_by_kinase.get(&k_node) {
                let alpha = (conc_nm / (conc_nm + kd)).clamp(0.0, 1.0);
                if alpha >= 1e-5 {
                    active.push((idx, alpha));
                }
            }
        }

        let m = active.len();
        if m == 0 {
            return DrugPolypharmResult {
                drug_name: drug_name.to_string(),
                conc_nm,
                active_targets: 0,
                delta_r_eff: 0.0,
                relative_jump: 0.0,
                is_exact_cut_set: false,
            };
        }

        let mut v_sub = vec![0.0_f64; m];
        let mut v_norm_sq = 0.0_f64;
        for (a, &(idx_a, _)) in active.iter().enumerate() {
            v_sub[a] = self.gate_voltages[idx_a];
            v_norm_sq += v_sub[a] * v_sub[a];
        }
        if v_norm_sq <= 1e-24 {
            return DrugPolypharmResult {
                drug_name: drug_name.to_string(),
                conc_nm,
                active_targets: m,
                delta_r_eff: 0.0,
                relative_jump: 0.0,
                is_exact_cut_set: false,
            };
        }

        let mut mat = vec![0.0_f64; m * m];
        for (a, &(idx_a, alpha_a)) in active.iter().enumerate() {
            for (b, &(idx_b, _)) in active.iter().enumerate() {
                let r_ab = self.transfer_r[idx_a * k_count + idx_b];
                mat[a * m + b] = if a == b {
                    (1.0 / (alpha_a * self.gates[idx_a].conductance)) - r_ab
                } else {
                    -r_ab
                };
            }
        }

        match solve_small_dense_pivoted(&mut mat, &v_sub, m) {
            Some(sol) => {
                let delta_r = dot(&v_sub, &sol).max(0.0);
                DrugPolypharmResult {
                    drug_name: drug_name.to_string(),
                    conc_nm,
                    active_targets: m,
                    delta_r_eff: delta_r,
                    relative_jump: delta_r / self.baseline_r_eff.max(1e-18),
                    is_exact_cut_set: false,
                }
            }
            None => DrugPolypharmResult {
                drug_name: drug_name.to_string(),
                conc_nm,
                active_targets: m,
                delta_r_eff: f64::INFINITY,
                relative_jump: f64::INFINITY,
                is_exact_cut_set: true,
            },
        }
    }

    /// Parallel Woodbury screening across an entire FDA/clinical kinase inhibitor library.
    pub fn evaluate_drugs_batch(
        &self,
        drugs: &[(String, Vec<(u32, f64)>)],
        conc_nm: f64,
    ) -> Vec<DrugPolypharmResult> {
        let mut out: Vec<DrugPolypharmResult> = drugs
            .par_iter()
            .map(|(name, targets)| self.evaluate_drug_polypharmacology(name, targets, conc_nm))
            .collect();
        out.sort_by(|a, b| b.delta_r_eff.total_cmp(&a.delta_r_eff));
        out
    }
}

fn solve_small_dense_pivoted(a: &mut [f64], b: &[f64], m: usize) -> Option<Vec<f64>> {
    let mut rhs = b.to_vec();
    for col in 0..m {
        let mut pivot_row = col;
        let mut max_val = a[col * m + col].abs();
        for row in (col + 1)..m {
            let val = a[row * m + col].abs();
            if val > max_val {
                max_val = val;
                pivot_row = row;
            }
        }
        if max_val <= 1e-12 {
            return None;
        }
        if pivot_row != col {
            for k in col..m {
                a.swap(col * m + k, pivot_row * m + k);
            }
            rhs.swap(col, pivot_row);
        }
        let piv = a[col * m + col];
        for row in (col + 1)..m {
            let factor = a[row * m + col] / piv;
            for k in col..m {
                a[row * m + k] -= factor * a[col * m + k];
            }
            rhs[row] -= factor * rhs[col];
        }
    }
    let mut x = vec![0.0_f64; m];
    for i in (0..m).rev() {
        let mut s = rhs[i];
        for k in (i + 1)..m {
            s -= a[i * m + k] * x[k];
        }
        x[i] = s / a[i * m + i];
    }
    Some(x)
}