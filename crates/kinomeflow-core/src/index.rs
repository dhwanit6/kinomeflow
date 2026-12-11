use crate::format::{
    FileHeader, KflwError, NodeMeta, PackedEdge, FLAG_IS_KINASE, KFLW_MAGIC, KFLW_VERSION,
};
use memmap2::Mmap;
use rayon::prelude::*;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

pub struct KinomeIndex {
    mmap: Mmap,
    header: FileHeader,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct KinaseActivityScore {
    pub kinase_node: u32,
    pub external_id: u32,
    pub matched_sites: u32,
    pub effective_weight: f64,
    pub weighted_mean_lfc: f64,
    pub z_score: f64,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct SiteHit {
    pub kinase_node: u32,
    pub substrate_node: u32,
    pub site_pos: u16,
    pub site_aa: char,
    pub trust_tier: u8,
    pub prob: f32,
    pub sign_score: i8,
}

impl KinomeIndex {
    pub fn open<P: AsRef<Path>>(path: P, verify_checksum: bool) -> Result<Self, KflwError> {
        let file = File::open(path)?;
        // SAFETY: File is read-only; caller ensures external processes do not mutate in-place.
        let mmap = unsafe { Mmap::map(&file)? };
        let hdr_len = std::mem::size_of::<FileHeader>();
        if mmap.len() < hdr_len {
            return Err(KflwError::CorruptLayout("File smaller than header".into()));
        }

        let header: FileHeader = *bytemuck::try_from_bytes(&mmap[..hdr_len])
            .map_err(|e| KflwError::CorruptLayout(e.to_string()))?;

        if header.magic != KFLW_MAGIC {
            return Err(KflwError::BadMagic);
        }
        if header.version != KFLW_VERSION {
            return Err(KflwError::UnsupportedVersion(header.version));
        }

        let nodes_bytes = (header.num_nodes as usize) * std::mem::size_of::<NodeMeta>();
        let row_ptr_bytes = (header.num_nodes as usize + 1) * std::mem::size_of::<u64>();
        let edges_bytes = (header.num_edges as usize) * std::mem::size_of::<PackedEdge>();
        let expected_len = header.edges_offset as usize + edges_bytes;

        if mmap.len() < expected_len
            || header.row_ptr_offset as usize != header.nodes_offset as usize + nodes_bytes
            || header.edges_offset as usize != header.row_ptr_offset as usize + row_ptr_bytes
        {
            return Err(KflwError::CorruptLayout("Section offsets mismatch".into()));
        }

        if verify_checksum {
            let mut hasher = Sha256::new();
            hasher.update(&mmap[header.nodes_offset as usize..expected_len]);
            let actual: [u8; 32] = hasher.finalize().into();
            if actual != header.payload_sha256 {
                return Err(KflwError::ChecksumMismatch);
            }
        }

        Ok(Self { mmap, header })
    }

    #[inline]
    pub fn sha256_hex(&self) -> String {
        self.header
            .payload_sha256
            .iter()
            .map(|b| format!("{:02x}", b))
            .collect()
    }

    #[inline]
    pub fn nodes(&self) -> &[NodeMeta] {
        let start = self.header.nodes_offset as usize;
        let end = self.header.row_ptr_offset as usize;
        bytemuck::cast_slice(&self.mmap[start..end])
    }

    #[inline]
    pub fn row_ptr(&self) -> &[u64] {
        let start = self.header.row_ptr_offset as usize;
        let end = self.header.edges_offset as usize;
        bytemuck::cast_slice(&self.mmap[start..end])
    }

    #[inline]
    pub fn edges(&self) -> &[PackedEdge] {
        let start = self.header.edges_offset as usize;
        let len = (self.header.num_edges as usize) * std::mem::size_of::<PackedEdge>();
        bytemuck::cast_slice(&self.mmap[start..start + len])
    }

    #[inline]
    pub fn edges_of(&self, src: u32) -> &[PackedEdge] {
        let rp = self.row_ptr();
        let s = rp[src as usize] as usize;
        let e = rp[src as usize + 1] as usize;
        &self.edges()[s..e]
    }

    #[inline]
    pub fn is_colocalized(
        &self,
        a: u32,
        b: u32,
        tissue_mask: u64,
        require_shared_compartment: bool,
    ) -> bool {
        let nodes = self.nodes();
        let na = &nodes[a as usize];
        let nb = &nodes[b as usize];
        let tissue_ok = tissue_mask == 0
            || ((na.tissue_mask & tissue_mask) != 0 && (nb.tissue_mask & tissue_mask) != 0);
        let loc_ok = !require_shared_compartment || ((na.loc_mask & nb.loc_mask) != 0);
        tissue_ok && loc_ok
    }

    pub fn query_substrate_regulators(
        &self,
        target_substrate: u32,
        tissue_mask: u64,
        require_shared_compartment: bool,
        min_trust_tier: u8,
        min_prob: f32,
    ) -> Vec<SiteHit> {
        let nodes = self.nodes();
        let mut hits: Vec<SiteHit> = (0..self.header.num_nodes)
            .into_par_iter()
            .filter(|&k| (nodes[k as usize].flags & FLAG_IS_KINASE) != 0)
            .filter(|&k| {
                self.is_colocalized(k, target_substrate, tissue_mask, require_shared_compartment)
            })
            .flat_map_iter(|k| {
                self.edges_of(k).iter().filter_map(move |e| {
                    if e.dst_node == target_substrate
                        && e.trust_tier >= min_trust_tier
                        && e.prob >= min_prob
                    {
                        Some(SiteHit {
                            kinase_node: k,
                            substrate_node: e.dst_node,
                            site_pos: e.site_pos,
                            site_aa: e.site_aa as char,
                            trust_tier: e.trust_tier,
                            prob: e.prob,
                            sign_score: e.sign_score,
                        })
                    } else {
                        None
                    }
                })
            })
            .collect();

        hits.sort_by(|a, b| {
            b.trust_tier
                .cmp(&a.trust_tier)
                .then_with(|| b.prob.total_cmp(&a.prob))
        });
        hits
    }

    pub fn extract_context_edges(
        &self,
        tissue_mask: u64,
        require_shared_compartment: bool,
        min_trust_tier: u8,
        min_prob: f32,
    ) -> (Vec<(u32, u32, f64)>, Vec<u32>) {
        let nodes = self.nodes();
        let active_kinases: Vec<u32> = (0..self.header.num_nodes)
            .filter(|&i| {
                let n = &nodes[i as usize];
                (n.flags & FLAG_IS_KINASE) != 0
                    && (tissue_mask == 0 || (n.tissue_mask & tissue_mask) != 0)
            })
            .collect();

        let edges: Vec<(u32, u32, f64)> = (0..self.header.num_nodes)
            .into_par_iter()
            .filter(|&src| tissue_mask == 0 || (nodes[src as usize].tissue_mask & tissue_mask) != 0)
            .flat_map(|src| {
                let mut agg: HashMap<u32, f64> = HashMap::new();
                for e in self.edges_of(src) {
                    if e.dst_node == src || e.trust_tier < min_trust_tier || e.prob < min_prob {
                        continue;
                    }
                    if !self.is_colocalized(src, e.dst_node, tissue_mask, require_shared_compartment)
                    {
                        continue;
                    }
                    let p = (e.prob as f64).clamp(1e-6, 0.999_999);
                    let entry = agg.entry(e.dst_node).or_insert(1.0);
                    *entry *= 1.0 - p;
                }
                agg.into_iter()
                    .map(|(dst, complement)| (src, dst, 1.0 - complement))
                    .collect::<Vec<_>>()
            })
            .collect();

        (edges, active_kinases)
    }

    /// Bulk probability-weighted Kinase Activity Enrichment (AFK-KSEA).
    /// Edge weight: w = prob^(prob_power) * site_conf * loc_factor
    /// - If require_shared_compartment == false: loc_factor = 1.0
    /// - If require_shared_compartment == true:
    ///     shared compartment -> 1.0
    ///     non-shared -> dropped if non_coloc_weight <= 0.0, else soft prior `non_coloc_weight`
    #[allow(clippy::too_many_arguments)]
    pub fn bulk_kinase_activity(
        &self,
        measured_sites: &[(u32, u16, f64)],
        tissue_mask: u64,
        require_shared_compartment: bool,
        min_trust_tier: u8,
        min_prob: f32,
        min_matched_sites: u32,
        prob_power: f64,
        non_coloc_weight: f64,
    ) -> Vec<KinaseActivityScore> {
        if measured_sites.is_empty() {
            return Vec::new();
        }

        let mut site_lfc: HashMap<u64, f64> = HashMap::with_capacity(measured_sites.len());
        let mut sum = 0.0_f64;
        let mut sum_sq = 0.0_f64;
        for &(node, pos, lfc) in measured_sites {
            if lfc.is_finite() {
                let key = ((node as u64) << 16) | (pos as u64);
                site_lfc.insert(key, lfc);
                sum += lfc;
                sum_sq += lfc * lfc;
            }
        }
        let n_all = site_lfc.len() as f64;
        if n_all < 2.0 {
            return Vec::new();
        }
        let global_mean = sum / n_all;
        let global_var = ((sum_sq / n_all) - global_mean * global_mean).max(1e-12);
        let global_sd = global_var.sqrt();

        let gamma = prob_power.max(0.1);
        let linear_prob = (gamma - 1.0).abs() <= 1e-9;
        let soft_loc = non_coloc_weight.clamp(0.0, 1.0);

        let nodes = self.nodes();
        let mut scores: Vec<KinaseActivityScore> = (0..self.header.num_nodes)
            .into_par_iter()
            .filter(|&k| (nodes[k as usize].flags & FLAG_IS_KINASE) != 0)
            .filter(|&k| tissue_mask == 0 || (nodes[k as usize].tissue_mask & tissue_mask) != 0)
            .filter_map(|k| {
                let nk = &nodes[k as usize];
                let mut w_sum = 0.0_f64;
                let mut w_sq_sum = 0.0_f64;
                let mut w_lfc_sum = 0.0_f64;
                let mut count = 0_u32;

                for e in self.edges_of(k) {
                    if e.trust_tier < min_trust_tier || e.prob < min_prob {
                        continue;
                    }
                    let nd = &nodes[e.dst_node as usize];
                    if tissue_mask != 0 && (nd.tissue_mask & tissue_mask) == 0 {
                        continue;
                    }

                    let loc_factor = if !require_shared_compartment || (nk.loc_mask & nd.loc_mask) != 0 {
                        1.0
                    } else if soft_loc <= 0.0 {
                        continue;
                    } else {
                        soft_loc
                    };

                    let key = ((e.dst_node as u64) << 16) | (e.site_pos as u64);
                    if let Some(&lfc) = site_lfc.get(&key) {
                        let conf_w = if e.site_conf_x100 > 0 {
                            (e.site_conf_x100 as f64) * 0.01
                        } else {
                            0.25 * (e.trust_tier as f64)
                        };
                        let p = e.prob as f64;
                        let p_w = if linear_prob { p } else { p.powf(gamma) };
                        let w = p_w * conf_w * loc_factor;
                        w_sum += w;
                        w_sq_sum += w * w;
                        w_lfc_sum += w * lfc;
                        count += 1;
                    }
                }

                if count < min_matched_sites || w_sum <= 1e-12 {
                    return None;
                }

                let w_mean = w_lfc_sum / w_sum;
                let n_eff = (w_sum * w_sum) / w_sq_sum.max(1e-18);
                let z_score = (w_mean - global_mean) * n_eff.sqrt() / global_sd;

                Some(KinaseActivityScore {
                    kinase_node: k,
                    external_id: nk.external_id,
                    matched_sites: count,
                    effective_weight: n_eff,
                    weighted_mean_lfc: w_mean,
                    z_score,
                })
            })
            .collect();

        scores.sort_by(|a, b| b.z_score.abs().total_cmp(&a.z_score.abs()));
        scores
    }
}