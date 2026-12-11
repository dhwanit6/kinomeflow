# KinomeFlow

[![CI](https://github.com/dhwanit6/kinomeflow/actions/workflows/ci.yml/badge.svg)](https://github.com/dhwanit6/kinomeflow/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Rust + Python](https://img.shields.io/badge/Core-Rust_1.85_%2B_PyO3-orange.svg)](crates/kinomeflow-core)
[![Provenance: CRediT-AI v1.0](https://img.shields.io/badge/Provenance-CRediT--AI_v1.0-teal.svg)](AI_CREDIT.md)

**A zero-copy Rust/Python (`PyO3`) engine for context-pruned AlphaFold Kinome inference, Woodbury signaling bypass analysis, and Group-LASSO drug deconvolution ? released as a transparent, failure-disclosing scientific artifact.**

---

> **Project Status (Frozen v0.1.0):** Development is concluded in this state. Rather than hiding negative results or cherry-picking favorable metrics, this repository preserves the complete Rust/Python engine, SHA-256 verification receipts (`benchmarks/*.json`), and an unvarnished audit of both what worked and what failed on real human wet-lab phosphoproteomics.

---

## Executive Summary: Verified Wins vs. Disclosed Failures

Evaluated on **8,263 human proteins, 372 Ser/Thr kinases, and 9,719,197 live EMBL-EBI AlphaFold Kinome (AFK) edges** fused with **Human Protein Atlas (HPA)** cell-line expression (`u64`) and subcellular localization (`u16`) bitmasks:

| Area | What Worked (Verified) | What Failed / Disclosed Limitations |
| :--- | :--- | :--- |
| **Systems Engine** | Compiles 9.72M edges into a **148.49 MB** memory-mapped, SHA-256-verified `.kflw` binary. **15.1 ms** for 15k-site parallel KSEA; **13.6 ms** for all 69,006 two-kinase Woodbury pairs; **1.7 ms** for 500 multi-target drugs (`6/6` Rust unit tests green). | No packaged CLI downloader; data ingestion scripts live under `scripts/` for full reproducibility. |
| **Kinase Activity Inference** | Fixes naive AFK's precision drop on Hernandez-Armenta (`AUPRC 0.0788 -> 0.1459`, $p=0.003$; median rank `34.0 -> 17.0`, $p=0.004$). Works with **0 curated sites** (`OrphanOnly AUROC 0.7452` vs. legacy curated `0.6819`, $p=0.035$). On unseen **Hijazi 2020**, frozen `KinomeFlow-Smooth` beats **The Kinase Library (Johnson 2023 PSSMs)** by **3x AUPRC** (`0.0230` vs. `0.0078`, $p=0.048$) and **3.3x Top-10** (`24.1%` vs. `7.4%`, $p=0.004$). | On unseen Hijazi 2020, a modern 0.68 MB curated library (`benchmarKIN` 2025) still beats standalone `KinomeFlow` (`AUROC 0.7083` vs. `0.6419`; `AUPRC 0.0956` vs. `0.0230`). Naive 1:1 Stouffer fusion *diluted* curated performance ($p=0.022$). Monomeric AFK also misses scaffolding-dependent kinases such as **mTORC1/MTOR** (median rank `198-263/372`). |
| **Drug Deconvolution (`deconvolve.rs`)** | Warm-started Block Coordinate Descent $L_{2,1}$ Group-LASSO recovers planted causal kinases cleanly on synthetic benchmarks (`29.0 ms`, `CV MSE = 0.00707`). | **Failed real-data generalization ($p \gg n$):** On real Klaeger 2017 Kinobeads $\times$ Hijazi 2020 data (`40` experiments across `20` unique clinical drugs $\times$ `166` bound kinases), out-of-sample `CV R^2 = -0.0090`. |
| **Bypass Circuits (`resistance.rs`)** | Purely from 3D AFK structure + HPA + Kirchhoff math (zero pathway curation), `ResistanceCircuit` surfaced textbook escape pairs (`RPS6KA1/3 + RPS6KB2` on `PDPK1 -> RPS6`; `ARAF/RAF1 + BRAF` on `BRAF -> RB1`) and ranked `dabrafenib` and `encorafenib` at the top of 222 Klaeger drugs. | **Failed directional wet-lab correlation:** `.kflw` edges currently carry `sign_score = 0` (AFK lacks activating vs. inhibitory sign). Quantitative Woodbury $\Delta R_{\text{eff}}$ vs. measured Hijazi phosphosite fold-changes produced the wrong biological sign on `MCF7 PDPK1 -> RPS6` ($\rho = +0.578$) and noise on `HL60 PDPK1 -> FOXO3` ($\rho = -0.032$). Signed regulatory priors are strictly required. |

---

## Benchmarks & Receipts

All metrics below are anchored to JSON execution receipts committed under `benchmarks/`.

### 1. Bare-Metal Systems Throughput (`benchmarks/bench_human_kinome.py`)
*Synthetic human-scale graph: 12,000 proteins, 372 kinases, 494,810 edges.*

| Operation | Workload | Runtime |
| :--- | :--- | :---: |
| `.kflw` binary compilation | 494,810 packed edges (7.82 MB) | `69.4 ms` |
| Cold `mmap` open + SHA-256 verify | Full payload integrity check | `27.3 ms` |
| Parallel `AFK-KSEA` | 15,000 measured sites $\times$ 372 kinases | `15.1 ms` |
| Causal-cone circuit build | 746 nodes, 372 gates (`sparse_jacobi_pcg_f64`, res `1e-11`) | `177.7 ms` |
| Single-kinase knockouts | All 372 exact rank-1 updates | `0.22 ms` |
| Pairwise bypass scan | Exhaustive all **69,006** 2-kinase combinations | `13.6 ms` |
| Batch drug polypharmacology | 500 promiscuous 15-target FDA drugs (parallel Woodbury) | `1.70 ms` |
| Group-LASSO 5-fold CV | `150 drugs x 100 kinases x 3 outcomes` | `29.0 ms` |

### 2. Benchmark 1 ? Hernandez-Armenta (Zenodo `5645208`, 150 Ser/Thr Pairs)
*Receipt: [`benchmarks/session1_audit_receipt.json`](benchmarks/session1_audit_receipt.json)*

| Method | Coverage | AUROC | AUPRC | Macro-AUROC | Med Rank | Top-5 | Top-10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Curated PSP / OmniPath (2017) | 78/150 | 0.6819 | 0.1250 | 0.7195 | 183.8 | 30.7% | 36.0% |
| AFK Raw (`p >= 0.10`, `T0`) | 150/150 | 0.7665 | 0.0788 | 0.7993 | 34.0 | 25.3% | 32.7% |
| `KinomeFlow-Precision` (`p >= 0.40`, `T1+`, Cell+Coloc) | 115/150 | 0.7582 | 0.1459 | 0.7890 | 17.0 | **36.0%** | **43.3%** |
| `KinomeFlow-OrphanOnly` (0 curated sites) | 110/150 | 0.7452 | 0.1314 | 0.8035 | 17.0 | 30.7% | 42.7% |
| Stouffer Hybrid 1:1 (Curated + `KinomeFlow`) | 122/150 | **0.7781** | **0.1573** | **0.8294** | **16.0** | 35.3% | **43.3%** |

### 3. Benchmark 2 ? Unseen Hijazi et al. 2020 (Zenodo `14824013`, 54 Ser/Thr Pairs, Frozen Defaults)
*Receipt: [`benchmarks/session2_validation_receipt.json`](benchmarks/session2_validation_receipt.json)*

| Method | Coverage | AUROC | AUPRC | Macro-AUROC | Med Rank | Top-5 | Top-10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Curated 2025 (`benchmarKIN`)** | 45/54 | **0.7083** | **0.0956** | **0.7001** | **30.0** | 20.4% | **31.5%** |
| NetworKIN 3.1 (`score >= 2.0`) | 38/54 | 0.5689 | 0.0091 | 0.5973 | 179.0 | 5.6% | 18.5% |
| The Kinase Library PSSM (Johnson 2023, Top 5%) | 54/54 | 0.5392 | 0.0078 | 0.5176 | 167.0 | 7.4% | 7.4% |
| AFK Raw (`p >= 0.10`, `T0`) | 54/54 | 0.6167 | 0.0126 | 0.6500 | 104.5 | 13.0% | 16.7% |
| `KinomeFlow-Precision` (Frozen) | 44/54 | 0.6266 | 0.0176 | 0.6213 | 40.5 | 22.2% | 22.2% |
| `KinomeFlow-Smooth` (Frozen `p^3`, `soft_loc=0.25`) | 49/54 | 0.6419 | 0.0230 | 0.6639 | 64.5 | 18.5% | 24.1% |
| `KinomeFlow-OrphanOnly` (Frozen Smooth) | 49/54 | 0.6264 | 0.0101 | 0.6373 | 68.5 | 11.1% | 14.8% |
| Stouffer Hybrid 1:1 (Curated + `KF-Prec`) | 49/54 | 0.6399 | 0.0874 | 0.6498 | 46.5 | **27.8%** | **31.5%** |

---

## Architecture

```text
crates/kinomeflow-core/src/
??? format.rs      # Cache-line-aligned (#[repr(C)], bytemuck::Pod) .kflw CSR binary + SHA-256 header
??? index.rs       # Zero-copy mmap loader, bitwise u64/u16 context filter, rayon-parallel AFK-KSEA
??? resistance.rs  # Directed causal-cone pruning (F ? B), 2-terminal catalytic gates, hybrid Cholesky/PCG,
?                  # exact Woodbury 1- & 2-kinase knockouts, continuous-Kd batch drug evaluation + Proof Receipts
??? deconvolve.rs  # Warm-started Block Coordinate Descent L2,1 Group-LASSO + leak-free parallel K-fold CV
??? lib.rs         # PyO3 bindings (kinomeflow._core) & 6 mathematical/mmap unit tests
```

---

## Quickstart & Reproduction

Requires **Rust >= 1.85** and **Python >= 3.10**.

```bash
# 1. Verify Rust unit tests (6/6)
cargo test --release

# 2. Build and install Python extension in release mode
python -m pip install --upgrade pip maturin polars
python -m pip install --no-build-isolation .

# 3. Run human-scale bare-metal throughput benchmark
python benchmarks/bench_human_kinome.py
```

To reproduce the full real-data wet-lab audits locally (streams public HPA, Zenodo `5645208`, Zenodo `14824013`, Johnson 2023 PSSMs, Klaeger 2017 Kinobeads, Swiss-Prot, and EMBL-EBI AlphaFold Kinome into ignored `data/` folders):

```bash
python -m pip install ".[bench]"
python scripts/fetch_real_benchmark_data.py
python scripts/build_real_human_kinome.py
python scripts/run_benchmark1_hernandez.py
python scripts/session1_deep_audit.py
python scripts/session2a_fetch_hijazi_and_baselines.py
python scripts/session2b_prepare_assets.py
python scripts/session2c_full_validation.py
```

---

## License & Data Governance

* **Source Code (`crates/`, `python/`, `scripts/`, `benchmarks/`):** Licensed under the **Apache License 2.0** (`LICENSE`).
* **External Biological Data (Not Redistributed):** This repository does **not** bundle any EMBL-EBI AlphaFold Kinome files or compiled `.kflw` binaries. AlphaFold Kinome data fetched locally by reproduction scripts is provided by EMBL-EBI and Google DeepMind under **CC BY-NC 4.0 (Non-Commercial)**; commercial use of AlphaFold Kinome data is not permitted under that licence. Human Protein Atlas data is CC BY-SA 3.0; benchmark cohorts originate from Zenodo `5645208` and `14824013`.

---

## Human-AI Collaborative Credit (`CRediT-AI`)

This artifact was co-engineered as a transparent **Human-AI research collaboration** between **Dhwanit Patel** (Human Principal Investigator & Accountable Author) and **Gemini (Neon)** (AI Research Collaborator). See [`AI_CREDIT.md`](AI_CREDIT.md) and [`PROVENANCE.json`](PROVENANCE.json) for role-level attribution and SHA-256 verification receipts.
