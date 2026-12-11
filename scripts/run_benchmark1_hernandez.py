import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score
import kinomeflow as kf

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
BENCH_DIR = ROOT / "benchmarks"


def load_curated_regulons() -> dict[str, set[str]]:
    """Loads curated kinase -> {(ENSP, pos)} target sets from zenodo_kinase_regulons.txt."""
    reg: dict[str, set[str]] = {}
    with open(RAW_DIR / "zenodo_kinase_regulons.txt", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            k = (row.get("Regulator") or "").strip().upper()
            tgt = (row.get("Target") or "").strip()
            parts = tgt.split("_")
            if len(parts) >= 2 and k:
                reg.setdefault(k, set()).add(f"{parts[0]}_{parts[1]}")
    return reg


def score_curated_ksea(
    regulons: dict[str, set[str]],
    site_lfc: dict[str, float],
    min_matched: int = 3,
) -> dict[str, float]:
    """Identical unweighted Z-score KSEA on curated regulons for apples-to-apples comparison."""
    vals = np.fromiter(site_lfc.values(), dtype=np.float64)
    if vals.size < 2:
        return {}
    g_mean = float(vals.mean())
    g_sd = max(float(vals.std()), 1e-12)
    out: dict[str, float] = {}
    for k, targets in regulons.items():
        matched = [site_lfc[t] for t in targets if t in site_lfc]
        n = len(matched)
        if n >= min_matched:
            out[k] = (float(np.mean(matched)) - g_mean) * math.sqrt(n) / g_sd
    return out


def compute_metrics(
    truth_rows: list[tuple[str, str, int]],  # (condition, kinase_symbol, sign +1/-1)
    scores_by_cond: dict[str, dict[str, float]],
    eval_kinases: set[str],
    seed: int = 42,
) -> dict:
    """
    Computes exact decoupleR-style metrics:
      - Full imbalanced AUROC & AUPRC
      - 1,000-iteration balanced downsampled median AUROC & AUPRC
      - Per-condition true kinase median rank, Top-5 and Top-10 hit rates
    """
    pos_scores = []
    neg_scores = []
    ranks = []
    covered_pos = 0

    truth_lookup = {(c, k): sgn for c, k, sgn in truth_rows}
    conds = sorted({c for c, _, _ in truth_rows})

    for cond in conds:
        c_scores = scores_by_cond.get(cond, {})
        cond_truths = [(k, sgn) for c, k, sgn in truth_rows if c == cond]
        if not cond_truths:
            continue

        # Align condition sign with the perturbed kinase direction(s)
        for true_k, sgn in cond_truths:
            if true_k in c_scores:
                covered_pos += 1
            true_val = sgn * c_scores.get(true_k, 0.0)
            pos_scores.append(true_val)

            # Rank true kinase among all evaluated kinases in this condition
            all_vals = [sgn * c_scores.get(k, 0.0) for k in eval_kinases]
            better = sum(1 for v in all_vals if v > true_val)
            equal = sum(1 for v in all_vals if v == true_val)
            ranks.append(better + 0.5 * (equal + 1))

        # Background negatives: kinases in eval_kinases NOT perturbed in this condition
        # Use sign of first truth in this condition (matches decoupleR column-flipping)
        ref_sgn = cond_truths[0][1]
        for k in eval_kinases:
            if (cond, k) not in truth_lookup:
                neg_scores.append(ref_sgn * c_scores.get(k, 0.0))

    y_true = np.array([1] * len(pos_scores) + [0] * len(neg_scores), dtype=np.int32)
    y_score = np.array(pos_scores + neg_scores, dtype=np.float64)

    full_auroc = float(roc_auc_score(y_true, y_score))
    full_auprc = float(average_precision_score(y_true, y_score))

    # decoupleR 1,000x balanced downsampling (equal pos and neg)
    rng = np.random.default_rng(seed)
    pos_arr = np.asarray(pos_scores, dtype=np.float64)
    neg_arr = np.asarray(neg_scores, dtype=np.float64)
    n_pos = pos_arr.size
    bal_aurocs = np.empty(1000, dtype=np.float64)
    bal_auprcs = np.empty(1000, dtype=np.float64)
    y_bal = np.array([1] * n_pos + [0] * n_pos, dtype=np.int32)
    for i in range(1000):
        idx = rng.choice(neg_arr.size, size=n_pos, replace=False)
        s_bal = np.concatenate([pos_arr, neg_arr[idx]])
        bal_aurocs[i] = roc_auc_score(y_bal, s_bal)
        bal_auprcs[i] = average_precision_score(y_bal, s_bal)

    rank_arr = np.asarray(ranks, dtype=np.float64)
    return {
        "n_pairs": len(pos_scores),
        "covered_pairs": covered_pos,
        "full_auroc": round(full_auroc, 4),
        "full_auprc": round(full_auprc, 4),
        "bal_median_auroc": round(float(np.median(bal_aurocs)), 4),
        "bal_median_auprc": round(float(np.median(bal_auprcs)), 4),
        "median_rank": round(float(np.median(rank_arr)), 1),
        "top5_rate": round(float(np.mean(rank_arr <= 5.0)), 4),
        "top10_rate": round(float(np.mean(rank_arr <= 10.0)), 4),
    }


def main() -> None:
    meta = json.loads((PROC_DIR / "human_benchmark_dict.json").read_text(encoding="utf-8"))
    unp_to_node: dict[str, int] = meta["uniprot_to_node"]
    node_to_kname: dict[int, str] = {
        unp_to_node[acc]: name.upper()
        for acc, name in meta["kinase_acc_to_name"].items()
        if acc in unp_to_node
    }
    afk_serthr_kinases = set(node_to_kname.values())

    idx = kf.KinomeIndex(str(PROC_DIR / "human_benchmark.kflw"), verify_checksum=True)
    regulons = load_curated_regulons()

    sites_df = pl.read_parquet(PROC_DIR / "zen_sites.parquet")
    fc_df = pl.read_parquet(PROC_DIR / "zen_fc.parquet")
    pairs_df = pl.read_parquet(PROC_DIR / "zen_pairs.parquet")

    # Pre-extract aligned site metadata arrays
    ensp_arr = sites_df["ensp"].to_list()
    pos_raw_arr = sites_df["positions"].to_list()
    res_arr = sites_df["residues"].to_list()
    unp_arr = sites_df["uniprot"].to_list()

    pos_int_arr = []
    node_id_arr = []
    ensp_key_arr = []
    for ensp, p_str, res, unp in zip(ensp_arr, pos_raw_arr, res_arr, unp_arr):
        try:
            p_int = int(float(p_str))
        except Exception:
            p_int = 0
        pos_int_arr.append(p_int)
        ensp_key_arr.append(f"{ensp}_{p_int}")
        # Only feed S/T sites mapped to an indexed UniProt node into KinomeFlow
        if res in ("S", "T") and 0 < p_int <= 65535 and unp in unp_to_node:
            node_id_arr.append(unp_to_node[unp])
        else:
            node_id_arr.append(-1)

    # Parse ground-truth Kinase-Condition pairs
    fc_cols = set(fc_df.columns)
    all_truth: list[tuple[str, str, int]] = []
    serthr_truth: list[tuple[str, str, int]] = []
    skipped_tk: list[str] = []

    for row in pairs_df.iter_rows(named=True):
        cond = row["Condition"].strip()
        kin = row["Kinase"].strip().upper()
        reg = row["Regulation"].strip().lower()
        if cond not in fc_cols or reg not in ("up", "down"):
            continue
        sgn = 1 if reg == "up" else -1
        all_truth.append((cond, kin, sgn))
        if kin in afk_serthr_kinases:
            serthr_truth.append((cond, kin, sgn))
        else:
            skipped_tk.append(kin)

    print("=== Hernandez-Armenta (Zenodo 5645208) Ground-Truth Audit ===")
    print(f"  Total valid pairs       : {len(all_truth)} across {len({c for c, _, _ in all_truth})} conditions")
    print(f"  In-domain Ser/Thr pairs : {len(serthr_truth)} ({len({k for _, k, _ in serthr_truth})} unique Ser/Thr kinases)")
    print(f"  Excluded non-AFK/TK     : {len(skipped_tk)} ({sorted(set(skipped_tk))[:12]}...)")

    # Build per-condition site vectors once
    conds_needed = sorted({c for c, _, _ in all_truth})
    cond_curated_sites: dict[str, dict[str, float]] = {}
    cond_rust_sites: dict[str, list[tuple[int, int, float]]] = {}

    for cond in conds_needed:
        col_vals = fc_df[cond].to_list()
        cur_map: dict[str, float] = {}
        rust_vec: list[tuple[int, int, float]] = []
        for i, v in enumerate(col_vals):
            if v is None or not math.isfinite(v):
                continue
            cur_map[ensp_key_arr[i]] = float(v)
            nid = node_id_arr[i]
            if nid >= 0:
                rust_vec.append((nid, pos_int_arr[i], float(v)))
        cond_curated_sites[cond] = cur_map
        cond_rust_sites[cond] = rust_vec

    # Run all 6 benchmark arms
    arms: dict[str, dict[str, dict[str, float]]] = {
        "1_Curated_PSP_OmniPath": {},
        "2_AFK_Raw_AllTiers": {},
        "3_AFK_Abstention_T1+": {},
        "4_AFK_MedHigh_T2+": {},
        "5_KinomeFlow_Coloc_T1+": {},
        "6_Hybrid_Curated+KF": {},
    }

    t0 = time.perf_counter()
    for cond in conds_needed:
        arms["1_Curated_PSP_OmniPath"][cond] = score_curated_ksea(regulons, cond_curated_sites[cond], min_matched=3)
    t_cur = (time.perf_counter() - t0) * 1000

    def run_rust_arm(name: str, req_coloc: bool, min_tier: int, min_prob: float) -> float:
        ts = time.perf_counter()
        for cond in conds_needed:
            res = idx.bulk_kinase_activity(
                cond_rust_sites[cond],
                tissue_mask=0,
                require_shared_compartment=req_coloc,
                min_trust_tier=min_tier,
                min_prob=min_prob,
                min_matched_sites=3,
            )
            arms[name][cond] = {node_to_kname[r.kinase_node]: r.z_score for r in res if r.kinase_node in node_to_kname}
        return (time.perf_counter() - ts) * 1000

    t_raw = run_rust_arm("2_AFK_Raw_AllTiers", req_coloc=False, min_tier=0, min_prob=0.10)
    t_abs = run_rust_arm("3_AFK_Abstention_T1+", req_coloc=False, min_tier=1, min_prob=0.10)
    t_hi = run_rust_arm("4_AFK_MedHigh_T2+", req_coloc=False, min_tier=2, min_prob=0.10)
    t_kf = run_rust_arm("5_KinomeFlow_Coloc_T1+", req_coloc=True, min_tier=1, min_prob=0.10)

    # Arm 6: Variance-normalized Hybrid (Curated + KinomeFlow)
    for cond in conds_needed:
        c_cur = arms["1_Curated_PSP_OmniPath"][cond]
        c_kf = arms["5_KinomeFlow_Coloc_T1+"][cond]
        merged: dict[str, float] = {}
        for k in set(c_cur.keys()) | set(c_kf.keys()):
            if k in c_cur and k in c_kf:
                merged[k] = 0.5 * c_cur[k] + 0.5 * c_kf[k]
            elif k in c_cur:
                merged[k] = c_cur[k]
            else:
                merged[k] = c_kf[k]
        arms["6_Hybrid_Curated+KF"][cond] = merged

    # Evaluate on the exact in-domain Ser/Thr kinase universe
    eval_serthr = afk_serthr_kinases
    print("\n=== BENCHMARK 1 RESULTS (In-Domain Ser/Thr Kinases, N_kinases =", len(eval_serthr), ") ===")
    header = f"{'Method':<26s} | {'Cov':>7s} | {'AUROC':>6s} | {'BalROC':>6s} | {'BalPRC':>6s} | {'MedRk':>5s} | {'Top5':>6s} | {'Top10':>6s}"
    print(header)
    print("-" * len(header))

    summary_out = {
        "kflw_sha256": meta["kflw_sha256"],
        "runtimes_ms": {
            "curated_python": round(t_cur, 1),
            "afk_raw_rust": round(t_raw, 1),
            "afk_abstention_rust": round(t_abs, 1),
            "afk_medhigh_rust": round(t_hi, 1),
            "kinomeflow_coloc_rust": round(t_kf, 1),
        },
        "serthr_results": {},
        "sparse_vs_well_studied": {},
        "full_kinome_hybrid": {},
    }

    for name, sc in arms.items():
        m = compute_metrics(serthr_truth, sc, eval_serthr)
        summary_out["serthr_results"][name] = m
        cov_s = f"{m['covered_pairs']}/{m['n_pairs']}"
        print(
            f"{name:<26s} | {cov_s:>7s} | {m['full_auroc']:6.4f} | {m['bal_median_auroc']:6.4f} | "
            f"{m['bal_median_auprc']:6.4f} | {m['median_rank']:5.1f} | {m['top5_rate']*100:5.1f}% | {m['top10_rate']*100:5.1f}%"
        )

    # Split: Well-studied (>= 30 curated targets) vs. Sparse (< 30 curated targets)
    sparse_truth = [t for t in serthr_truth if len(regulons.get(t[1], ())) < 30]
    dense_truth = [t for t in serthr_truth if len(regulons.get(t[1], ())) >= 30]
    print(f"\n=== Sparse (<30 curated targets, n={len(sparse_truth)}) vs. Well-Studied (>=30, n={len(dense_truth)}) ===")
    for label, subset in (("Sparse_Kinases", sparse_truth), ("WellStudied_Kinases", dense_truth)):
        if len(subset) < 5:
            continue
        summary_out["sparse_vs_well_studied"][label] = {}
        print(f"\n  [{label} (n={len(subset)})]")
        for name in ("1_Curated_PSP_OmniPath", "2_AFK_Raw_AllTiers", "5_KinomeFlow_Coloc_T1+", "6_Hybrid_Curated+KF"):
            m = compute_metrics(subset, arms[name], eval_serthr)
            summary_out["sparse_vs_well_studied"][label][name] = m
            print(
                f"    {name:<26s} | BalROC={m['bal_median_auroc']:.4f} | BalPRC={m['bal_median_auprc']:.4f} | "
                f"MedRk={m['median_rank']:4.1f} | Top10={m['top10_rate']*100:5.1f}%"
            )

    # Full kinome (including Tyrosine kinases): Curated vs Hybrid
    eval_all = afk_serthr_kinases | set(regulons.keys())
    print(f"\n=== Full Human Kinome Including Tyrosine Kinases (n={len(all_truth)} pairs) ===")
    for name in ("1_Curated_PSP_OmniPath", "6_Hybrid_Curated+KF"):
        m = compute_metrics(all_truth, arms[name], eval_all)
        summary_out["full_kinome_hybrid"][name] = m
        print(
            f"  {name:<26s} | BalROC={m['bal_median_auroc']:.4f} | BalPRC={m['bal_median_auprc']:.4f} | "
            f"MedRk={m['median_rank']:4.1f} | Top10={m['top10_rate']*100:5.1f}%"
        )

    print(
        f"\n[TIMING] All {len(conds_needed)} real wet-lab experiments scored in Rust KinomeFlow: {t_kf:.1f} ms "
        f"(vs. {t_cur:.1f} ms Python curated)"
    )

    out_json = BENCH_DIR / "benchmark1_results.json"
    out_json.write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
    print(f"[RECEIPT] Saved reproducible results -> {out_json}")


if __name__ == "__main__":
    main()