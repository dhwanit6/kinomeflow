pub mod deconvolve;
pub mod format;
pub mod index;
pub mod resistance;

#[cfg(feature = "python")]
mod py_bindings {
    use crate::deconvolve::{solve_group_lasso, solve_group_lasso_cv};
    use crate::format::{write_kflw, NodeMeta, PackedEdge};
    use crate::index::KinomeIndex;
    use crate::resistance::ResistanceCircuit;
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;

    #[pyclass(name = "SiteHit", get_all)]
    #[derive(Clone)]
    pub struct PySiteHit {
        pub kinase_node: u32,
        pub substrate_node: u32,
        pub site_pos: u16,
        pub site_aa: String,
        pub trust_tier: u8,
        pub prob: f32,
        pub sign_score: i8,
    }

    #[pyclass(name = "KinaseActivity", get_all)]
    #[derive(Clone)]
    pub struct PyKinaseActivity {
        pub kinase_node: u32,
        pub external_id: u32,
        pub matched_sites: u32,
        pub effective_weight: f64,
        pub weighted_mean_lfc: f64,
        pub z_score: f64,
    }

    #[pyclass(name = "SingleKnockout", get_all)]
    #[derive(Clone)]
    pub struct PySingleKnockout {
        pub kinase_node: u32,
        pub baseline_r_eff: f64,
        pub delta_r_eff: f64,
        pub relative_jump: f64,
        pub is_exact_cut_edge: bool,
    }

    #[pyclass(name = "PairKnockout", get_all)]
    #[derive(Clone)]
    pub struct PyPairKnockout {
        pub kinase_a: u32,
        pub kinase_b: u32,
        pub delta_r_eff: f64,
        pub synergy_over_sum: f64,
        pub is_exact_cut_set: bool,
    }

    #[pyclass(name = "DrugPolypharm", get_all)]
    #[derive(Clone)]
    pub struct PyDrugPolypharm {
        pub drug_name: String,
        pub conc_nm: f64,
        pub active_targets: usize,
        pub delta_r_eff: f64,
        pub relative_jump: f64,
        pub is_exact_cut_set: bool,
    }

    #[pyclass(name = "DeconvolvedKinase", get_all)]
    #[derive(Clone)]
    pub struct PyDeconvolvedKinase {
        pub kinase_index: usize,
        pub l2_norm: f64,
        pub weights: Vec<f64>,
    }

    #[pyclass(name = "GroupLassoCvOutput", get_all)]
    #[derive(Clone)]
    pub struct PyGroupLassoCvOutput {
        pub best_lambda: f64,
        pub lambda_max: f64,
        pub best_cv_mse: f64,
        pub train_mse: f64,
        pub converged_iters: usize,
        pub intercept: Vec<f64>,
        pub active_kinases: Vec<PyDeconvolvedKinase>,
    }

    #[pyclass(name = "KinomeIndex")]
    pub struct PyKinomeIndex {
        inner: KinomeIndex,
    }

    #[pymethods]
    impl PyKinomeIndex {
        #[new]
        #[pyo3(signature = (path, verify_checksum = true))]
        fn new(path: &str, verify_checksum: bool) -> PyResult<Self> {
            let inner = KinomeIndex::open(path, verify_checksum)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            Ok(Self { inner })
        }

        fn sha256(&self) -> String {
            self.inner.sha256_hex()
        }

        #[pyo3(signature = (target_substrate, tissue_mask = 0, require_shared_compartment = true, min_trust_tier = 1, min_prob = 0.2))]
        fn query_substrate_regulators(
            &self,
            target_substrate: u32,
            tissue_mask: u64,
            require_shared_compartment: bool,
            min_trust_tier: u8,
            min_prob: f32,
        ) -> Vec<PySiteHit> {
            self.inner
                .query_substrate_regulators(
                    target_substrate,
                    tissue_mask,
                    require_shared_compartment,
                    min_trust_tier,
                    min_prob,
                )
                .into_iter()
                .map(|h| PySiteHit {
                    kinase_node: h.kinase_node,
                    substrate_node: h.substrate_node,
                    site_pos: h.site_pos,
                    site_aa: h.site_aa.to_string(),
                    trust_tier: h.trust_tier,
                    prob: h.prob,
                    sign_score: h.sign_score,
                })
                .collect()
        }

        #[allow(clippy::too_many_arguments)]
        #[pyo3(signature = (measured_sites, tissue_mask = 0, require_shared_compartment = true, min_trust_tier = 1, min_prob = 0.2, min_matched_sites = 3, prob_power = 1.0, non_coloc_weight = 0.0))]
        fn bulk_kinase_activity(
            &self,
            measured_sites: Vec<(u32, u16, f64)>,
            tissue_mask: u64,
            require_shared_compartment: bool,
            min_trust_tier: u8,
            min_prob: f32,
            min_matched_sites: u32,
            prob_power: f64,
            non_coloc_weight: f64,
        ) -> Vec<PyKinaseActivity> {
            self.inner
                .bulk_kinase_activity(
                    &measured_sites,
                    tissue_mask,
                    require_shared_compartment,
                    min_trust_tier,
                    min_prob,
                    min_matched_sites,
                    prob_power,
                    non_coloc_weight,
                )
                .into_iter()
                .map(|s| PyKinaseActivity {
                    kinase_node: s.kinase_node,
                    external_id: s.external_id,
                    matched_sites: s.matched_sites,
                    effective_weight: s.effective_weight,
                    weighted_mean_lfc: s.weighted_mean_lfc,
                    z_score: s.z_score,
                })
                .collect()
        }

        #[pyo3(signature = (source_node, target_node, tissue_mask = 0, require_shared_compartment = true, min_trust_tier = 1, min_prob = 0.2))]
        fn build_resistance_circuit(
            &self,
            source_node: u32,
            target_node: u32,
            tissue_mask: u64,
            require_shared_compartment: bool,
            min_trust_tier: u8,
            min_prob: f32,
        ) -> PyResult<PyResistanceCircuit> {
            let (edges, kinases) = self.inner.extract_context_edges(
                tissue_mask,
                require_shared_compartment,
                min_trust_tier,
                min_prob,
            );
            let circuit = ResistanceCircuit::build(&edges, &kinases, source_node, target_node)
                .map_err(PyValueError::new_err)?;
            Ok(PyResistanceCircuit {
                inner: circuit,
                kflw_sha256: self.inner.sha256_hex(),
            })
        }
    }

    #[pyclass(name = "ResistanceCircuit")]
    pub struct PyResistanceCircuit {
        inner: ResistanceCircuit,
        kflw_sha256: String,
    }

    #[pymethods]
    impl PyResistanceCircuit {
        fn proof_receipt_json(&self) -> PyResult<String> {
            serde_json::to_string_pretty(&self.inner.proof_receipt(&self.kflw_sha256))
                .map_err(|e| PyValueError::new_err(e.to_string()))
        }

        #[pyo3(signature = (inhibition_fraction = 1.0))]
        fn scan_single_knockouts(&self, inhibition_fraction: f64) -> Vec<PySingleKnockout> {
            self.inner
                .scan_single_knockouts(inhibition_fraction)
                .into_iter()
                .map(|r| PySingleKnockout {
                    kinase_node: r.kinase_node,
                    baseline_r_eff: r.baseline_r_eff,
                    delta_r_eff: r.delta_r_eff,
                    relative_jump: r.relative_jump,
                    is_exact_cut_edge: r.is_exact_cut_edge,
                })
                .collect()
        }

        #[pyo3(signature = (inhibition_fraction = 1.0, top_k = 50))]
        fn scan_pair_knockouts(
            &self,
            inhibition_fraction: f64,
            top_k: usize,
        ) -> Vec<PyPairKnockout> {
            self.inner
                .scan_pair_knockouts(inhibition_fraction, top_k)
                .into_iter()
                .map(|r| PyPairKnockout {
                    kinase_a: r.kinase_a,
                    kinase_b: r.kinase_b,
                    delta_r_eff: r.delta_r_eff,
                    synergy_over_sum: r.synergy_over_sum,
                    is_exact_cut_set: r.is_exact_cut_set,
                })
                .collect()
        }

        fn evaluate_drug(
            &self,
            drug_name: &str,
            targets_kd_nm: Vec<(u32, f64)>,
            conc_nm: f64,
        ) -> PyDrugPolypharm {
            let r = self
                .inner
                .evaluate_drug_polypharmacology(drug_name, &targets_kd_nm, conc_nm);
            PyDrugPolypharm {
                drug_name: r.drug_name,
                conc_nm: r.conc_nm,
                active_targets: r.active_targets,
                delta_r_eff: r.delta_r_eff,
                relative_jump: r.relative_jump,
                is_exact_cut_set: r.is_exact_cut_set,
            }
        }

        fn evaluate_drugs_batch(
            &self,
            drugs: Vec<(String, Vec<(u32, f64)>)>,
            conc_nm: f64,
        ) -> Vec<PyDrugPolypharm> {
            self.inner
                .evaluate_drugs_batch(&drugs, conc_nm)
                .into_iter()
                .map(|r| PyDrugPolypharm {
                    drug_name: r.drug_name,
                    conc_nm: r.conc_nm,
                    active_targets: r.active_targets,
                    delta_r_eff: r.delta_r_eff,
                    relative_jump: r.relative_jump,
                    is_exact_cut_set: r.is_exact_cut_set,
                })
                .collect()
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[pyfunction]
    #[pyo3(signature = (x_flat, y_flat, n_drugs, n_kinases, n_outcomes, n_folds = 5, n_lambdas = 25, min_lambda_ratio = 0.01, fit_intercept = true, max_iter = 500, tol = 1e-7))]
    fn deconvolve_group_lasso_cv(
        x_flat: Vec<f64>,
        y_flat: Vec<f64>,
        n_drugs: usize,
        n_kinases: usize,
        n_outcomes: usize,
        n_folds: usize,
        n_lambdas: usize,
        min_lambda_ratio: f64,
        fit_intercept: bool,
        max_iter: usize,
        tol: f64,
    ) -> PyResult<PyGroupLassoCvOutput> {
        let cv = solve_group_lasso_cv(
            &x_flat,
            &y_flat,
            n_drugs,
            n_kinases,
            n_outcomes,
            n_folds,
            n_lambdas,
            min_lambda_ratio,
            fit_intercept,
            max_iter,
            tol,
        )
        .map_err(PyValueError::new_err)?;

        Ok(PyGroupLassoCvOutput {
            best_lambda: cv.best_lambda,
            lambda_max: cv.lambda_max,
            best_cv_mse: cv.best_cv_mse,
            train_mse: cv.full_fit.train_mse,
            converged_iters: cv.full_fit.converged_iters,
            intercept: cv.full_fit.intercept,
            active_kinases: cv
                .full_fit
                .active_kinases
                .into_iter()
                .map(|k| PyDeconvolvedKinase {
                    kinase_index: k.kinase_index,
                    l2_norm: k.l2_norm,
                    weights: k.weights,
                })
                .collect(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[pyfunction]
    #[pyo3(signature = (x_flat, y_flat, n_drugs, n_kinases, n_outcomes, lambda, fit_intercept = true, max_iter = 500, tol = 1e-7))]
    fn deconvolve_group_lasso(
        x_flat: Vec<f64>,
        y_flat: Vec<f64>,
        n_drugs: usize,
        n_kinases: usize,
        n_outcomes: usize,
        lambda: f64,
        fit_intercept: bool,
        max_iter: usize,
        tol: f64,
    ) -> PyResult<Vec<PyDeconvolvedKinase>> {
        let res = solve_group_lasso(
            &x_flat,
            &y_flat,
            n_drugs,
            n_kinases,
            n_outcomes,
            lambda,
            fit_intercept,
            max_iter,
            tol,
        )
        .map_err(PyValueError::new_err)?;
        Ok(res
            .active_kinases
            .into_iter()
            .map(|k| PyDeconvolvedKinase {
                kinase_index: k.kinase_index,
                l2_norm: k.l2_norm,
                weights: k.weights,
            })
            .collect())
    }

    #[pyfunction]
    fn compile_kflw_file(
        path: &str,
        nodes: Vec<(u64, u16, u16, u32)>,
        row_ptr: Vec<u64>,
        edges: Vec<(u32, f32, u16, u8, u8, i8, u8, u16)>,
    ) -> PyResult<String> {
        let node_structs: Vec<NodeMeta> = nodes
            .into_iter()
            .map(|(tissue_mask, loc_mask, flags, external_id)| NodeMeta {
                tissue_mask,
                loc_mask,
                flags,
                external_id,
            })
            .collect();
        let edge_structs: Vec<PackedEdge> = edges
            .into_iter()
            .map(
                |(
                    dst_node,
                    prob,
                    site_pos,
                    site_aa,
                    trust_tier,
                    sign_score,
                    source_flags,
                    site_conf_x100,
                )| PackedEdge {
                    dst_node,
                    prob,
                    site_pos,
                    site_aa,
                    trust_tier,
                    sign_score,
                    source_flags,
                    site_conf_x100,
                },
            )
            .collect();

        let digest = write_kflw(path, &node_structs, &row_ptr, &edge_structs)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(digest.iter().map(|b| format!("{:02x}", b)).collect())
    }

    #[pymodule]
    fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_class::<PyKinomeIndex>()?;
        m.add_class::<PyResistanceCircuit>()?;
        m.add_class::<PySiteHit>()?;
        m.add_class::<PyKinaseActivity>()?;
        m.add_class::<PySingleKnockout>()?;
        m.add_class::<PyPairKnockout>()?;
        m.add_class::<PyDrugPolypharm>()?;
        m.add_class::<PyDeconvolvedKinase>()?;
        m.add_class::<PyGroupLassoCvOutput>()?;
        m.add_function(wrap_pyfunction!(compile_kflw_file, m)?)?;
        m.add_function(wrap_pyfunction!(deconvolve_group_lasso, m)?)?;
        m.add_function(wrap_pyfunction!(deconvolve_group_lasso_cv, m)?)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::format::{
        write_kflw, NodeMeta, PackedEdge, FLAG_IS_KINASE, TRUST_HIGH, TRUST_VERY_HIGH,
        TRUST_VERY_LOW_ABSTAIN,
    };
    use crate::index::KinomeIndex;
    use crate::resistance::ResistanceCircuit;

    #[test]
    fn exact_kirchhoff_parallel_bypass_and_cutset() {
        let edges = vec![(0, 1, 1.0), (1, 3, 1.0), (0, 2, 1.0), (2, 3, 1.0)];
        let circuit = ResistanceCircuit::build(&edges, &[1, 2], 0, 3).unwrap();
        let receipt = circuit.proof_receipt("test");
        assert!((receipt.baseline_r_eff - 1.25).abs() < 1e-12);

        let singles = circuit.scan_single_knockouts(1.0);
        assert_eq!(singles.len(), 2);
        assert!((singles[0].delta_r_eff - 1.25).abs() < 1e-12);
        assert!(!singles[0].is_exact_cut_edge);

        let pairs = circuit.scan_pair_knockouts(1.0, 10);
        assert_eq!(pairs.len(), 1);
        assert!(pairs[0].is_exact_cut_set);
        assert!(pairs[0].delta_r_eff.is_infinite());

        let drug =
            circuit.evaluate_drug_polypharmacology("DualInhib", &[(1, 10.0), (2, 10.0)], 10.0);
        assert!((drug.delta_r_eff - 0.25).abs() < 1e-12);
    }

    #[test]
    fn wheatstone_zero_current_bridge_never_produces_nan() {
        let edges = vec![
            (0, 1, 1.0),
            (1, 3, 1.0),
            (0, 2, 1.0),
            (2, 3, 1.0),
            (1, 4, 1.0),
            (4, 2, 1.0),
        ];
        let circuit = ResistanceCircuit::build(&edges, &[4], 0, 3).unwrap();
        let singles = circuit.scan_single_knockouts(1.0);
        let bridge = singles.iter().find(|s| s.kinase_node == 4).unwrap();
        assert!(bridge.delta_r_eff.abs() < 1e-12);
        assert!(!bridge.is_exact_cut_edge);
    }

    #[test]
    fn shared_dead_end_substrate_cannot_create_false_bypass() {
        let edges = vec![
            (0, 1, 1.0),
            (1, 5, 1.0),
            (0, 2, 1.0),
            (2, 99, 1.0),
            (1, 99, 1.0),
        ];
        let circuit = ResistanceCircuit::build(&edges, &[1, 2], 0, 5).unwrap();
        let singles = circuit.scan_single_knockouts(1.0);
        assert_eq!(singles.len(), 1);
        assert_eq!(singles[0].kinase_node, 1);
        assert!(singles[0].is_exact_cut_edge);
        assert!(singles[0].delta_r_eff.is_infinite());
    }

    #[test]
    fn end_to_end_kflw_retinal_colocalization_and_bypass() {
        const TISSUE_RETINA: u64 = 1 << 0;
        const TISSUE_LIVER: u64 = 1 << 1;
        const LOC_CYTOSOL: u16 = 1 << 0;
        const LOC_ER_MEMBRANE: u16 = 1 << 1;
        const LOC_NUCLEUS: u16 = 1 << 2;

        let nodes = vec![
            NodeMeta { tissue_mask: TISSUE_RETINA, loc_mask: LOC_CYTOSOL | LOC_ER_MEMBRANE, flags: 0, external_id: 100 },
            NodeMeta { tissue_mask: TISSUE_RETINA, loc_mask: LOC_CYTOSOL | LOC_ER_MEMBRANE, flags: FLAG_IS_KINASE, external_id: 101 },
            NodeMeta { tissue_mask: TISSUE_RETINA, loc_mask: LOC_CYTOSOL | LOC_ER_MEMBRANE, flags: FLAG_IS_KINASE, external_id: 102 },
            NodeMeta { tissue_mask: TISSUE_LIVER,  loc_mask: LOC_CYTOSOL, flags: FLAG_IS_KINASE, external_id: 103 },
            NodeMeta { tissue_mask: TISSUE_RETINA, loc_mask: LOC_NUCLEUS, flags: FLAG_IS_KINASE, external_id: 104 },
            NodeMeta { tissue_mask: TISSUE_RETINA, loc_mask: LOC_CYTOSOL | LOC_ER_MEMBRANE, flags: 0, external_id: 105 },
            NodeMeta { tissue_mask: TISSUE_RETINA, loc_mask: LOC_ER_MEMBRANE, flags: 0, external_id: 106 },
        ];

        let mk_edge = |dst, prob, pos, tier| PackedEdge {
            dst_node: dst,
            prob,
            site_pos: pos,
            site_aa: b'T',
            trust_tier: tier,
            sign_score: 0,
            source_flags: 1,
            site_conf_x100: 250,
        };

        let edges = vec![
            mk_edge(1, 0.9, 183, TRUST_VERY_HIGH),
            mk_edge(2, 0.85, 210, TRUST_HIGH),
            mk_edge(3, 0.99, 50, TRUST_VERY_HIGH),
            mk_edge(4, 0.99, 60, TRUST_VERY_HIGH),
            mk_edge(5, 0.9, 102, TRUST_VERY_HIGH),
            mk_edge(6, 0.88, 49, TRUST_HIGH),
            mk_edge(5, 0.8, 105, TRUST_HIGH),
            mk_edge(6, 0.95, 49, TRUST_VERY_LOW_ABSTAIN),
            mk_edge(5, 0.99, 110, TRUST_VERY_HIGH),
            mk_edge(5, 0.99, 112, TRUST_VERY_HIGH),
        ];
        let row_ptr = vec![0, 4, 6, 8, 9, 10, 10, 10];

        let tmp = std::env::temp_dir().join("kinomeflow_retinal_test.kflw");
        write_kflw(&tmp, &nodes, &row_ptr, &edges).unwrap();

        let idx = KinomeIndex::open(&tmp, true).unwrap();
        let rdh12_hits = idx.query_substrate_regulators(6, TISSUE_RETINA, true, 1, 0.5);
        assert_eq!(rdh12_hits.len(), 1);
        assert_eq!(rdh12_hits[0].kinase_node, 1);

        let (ctx_edges, ctx_kinases) = idx.extract_context_edges(TISSUE_RETINA, true, 1, 0.2);
        let circuit = ResistanceCircuit::build(&ctx_edges, &ctx_kinases, 0, 5).unwrap();
        let pairs = circuit.scan_pair_knockouts(1.0, 5);
        assert_eq!(pairs.len(), 1);
        assert!(pairs[0].is_exact_cut_set);
        assert_eq!((pairs[0].kinase_a, pairs[0].kinase_b), (1, 2));

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn soft_coloc_and_power_kernel_rescues_lysosomal_mtor_topology() {
        const LOC_CYTOSOL: u16 = 1 << 0;
        const LOC_LYSOSOME: u16 = 1 << 1;

        let nodes = vec![
            NodeMeta { tissue_mask: 1, loc_mask: LOC_LYSOSOME, flags: FLAG_IS_KINASE, external_id: 0 },
            NodeMeta { tissue_mask: 1, loc_mask: LOC_CYTOSOL, flags: 0, external_id: 1 },
            NodeMeta { tissue_mask: 1, loc_mask: LOC_CYTOSOL, flags: 0, external_id: 2 },
            NodeMeta { tissue_mask: 1, loc_mask: LOC_CYTOSOL, flags: 0, external_id: 3 },
            NodeMeta { tissue_mask: 1, loc_mask: LOC_CYTOSOL, flags: 0, external_id: 4 },
        ];
        let mk_edge = |dst, prob, pos| PackedEdge {
            dst_node: dst,
            prob,
            site_pos: pos,
            site_aa: b'S',
            trust_tier: TRUST_HIGH,
            sign_score: 0,
            source_flags: 1,
            site_conf_x100: 250,
        };
        let edges = vec![
            mk_edge(1, 0.60, 10),
            mk_edge(2, 0.55, 20),
            mk_edge(3, 0.50, 30),
            mk_edge(4, 0.10, 40),
        ];
        let row_ptr = vec![0, 4, 4, 4, 4, 4];

        let tmp = std::env::temp_dir().join("kinomeflow_soft_mtor_test.kflw");
        write_kflw(&tmp, &nodes, &row_ptr, &edges).unwrap();
        let idx = KinomeIndex::open(&tmp, true).unwrap();

        let measured = vec![
            (1, 10, -2.5),
            (2, 20, -2.2),
            (3, 30, -2.0),
            (4, 40, 2.5),
        ];

        let hard = idx.bulk_kinase_activity(&measured, 1, true, 1, 0.1, 3, 3.0, 0.0);
        assert!(hard.is_empty());

        let soft = idx.bulk_kinase_activity(&measured, 1, true, 1, 0.1, 3, 3.0, 0.25);
        assert_eq!(soft.len(), 1);
        assert!(soft[0].weighted_mean_lfc < -2.1, "got {}", soft[0].weighted_mean_lfc);

        let _ = std::fs::remove_file(&tmp);
    }
}