import csv
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score
import kinomeflow as kf

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
CACHE_DIR = ROOT / "data" / "cache"
BENCH_DIR = ROOT / "benchmarks"

# Frozen, principled defaults (NO further tuning on Hernandez-Armenta)
FROZEN_MIN_PROB = 0.40
FROZEN_MIN_TIER = 1
FROZEN_MIN_SITES = 3
BOOTSTRAP_ITERS = 2000


def load_curated_regulons() -> tuple[dict[str, set[str]], set[str]]:
    reg: dict[str, set[str]] = {}
    all_targets: set[str] = set()
    with open(RAW_DIR / "zenodo_kinase_regulons.txt", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            k = (row.get("Regulator") or "").strip().upper()
            tgt = (row.get("Target") or "").strip()
            parts = tgt.split("_")
            if len(parts) >= 2 and k:
                key = f"{parts[0]}_{parts[1]}"
                reg.setdefault(k, set()).add(key)
                all_targets.add(key)
    return reg, all_targets


def score_curated_ksea(
    regulons: dict[str, set[str]],
    site_lfc: dict[str, float],
    min_matched: int = FROZEN_MIN_SITES,
) -> dict[str, float]:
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


def standardize_scores(scores: dict[str, float]) -> dict[str, float]:
    if len(scores) < 2:
        return dict(scores)
    vals = np.fromiter(scores.values(), dtype=np.float64)
    mu = float(vals.mean())
    sd = max(float(vals.std()), 1e-12)
    return {k: (v - mu) / sd for k, v in scores.items()}


def stouffer_equal_hybrid(c_cur: dict[str, float], c_kf: dict[str, float]) -> dict[str, float]:
    z_cur = standardize_scores(c_cur)
    z_kf = standardize_scores(c_kf)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    out: dict[str, float] = {}
    for k in set(z_cur.keys()) | set(z_kf.keys()):
        if k in z_cur and k in z_kf:
            out[k] = (z_cur[k] + z_kf[k]) * inv_sqrt2
        elif k in z_cur:
            out[k] = z_cur[k]
        else:
            out[k] = z_kf[k]
    return out


def match_cell_line_mask(sample_text: str, context_bits: dict[str, int]) -> int:
    s = sample_text.lower().replace("-", "").replace(" ", "")
    for key, bit in context_bits.items():
        if not key.startswith("cell:"):
            continue
        cname = key.split(":", 1)[1].lower().replace("-", "").replace(" ", "")
        if cname and cname in s:
            return 1 << bit
    return 0


def build_condition_eval_cache(
    truth_rows: list[tuple[str, str, int]],
    scores_by_cond: dict[str, dict[str, float]],
    eval_kinases: list[str],
) -> tuple[list[str], dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, int]], dict[str, list[float]]]:
    """Precomputes per-condition (pos_scores, neg_scores, ranks, covered_count) and per-kinase ranks."""
    truth_lookup = {(c, k): sgn for c, k, sgn in truth_rows}
    conds = sorted({c for c, _, _ in truth_rows})
    per_cond = {}
    per_kinase_ranks: dict[str, list[float]] = {}

    for cond in conds:
        c_scores = scores_by_cond.get(cond, {})
        cond_truths = [(k, sgn) for c, k, sgn in truth_rows if c == cond]
        pos_s, neg_s, rks = [], [], []
        cov = 0
        for true_k, sgn in cond_truths:
            if true_k in c_scores:
                cov += 1
            tv = sgn * c_scores.get(true_k, 0.0)
            pos_s.append(tv)
            all_vals = [sgn * c_scores.get(k, 0.0) for k in eval_kinases]
            better = sum(1 for v in all_vals if v > tv)
            equal = sum(1 for v in all_vals if v == tv)
            rk = better + 0.5 * (equal + 1)
            rks.append(rk)
            per_kinase_ranks.setdefault(true_k, []).append(rk)

        ref_sgn = cond_truths[0][1]
        for k in eval_kinases:
            if (cond, k) not in truth_lookup:
                neg_s.append(ref_sgn * c_scores.get(k, 0.0))

        per_cond[cond] = (
            np.asarray(pos_s, dtype=np.float64),
            np.asarray(neg_s, dtype=np.float64),
            np.asarray(rks, dtype=np.float64),
            cov,
        )
    return conds, per_cond, per_kinase_ranks


def summarize_cache(
    conds: list[str],
    per_cond: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, int]],
    per_kinase_ranks: dict[str, list[float]],
    n_eval_kinases: int,
) -> dict:
    pos = np.concatenate([per_cond[c][0] for c in conds])
    neg = np.concatenate([per_cond[c][1] for c in conds])
    rks = np.concatenate([per_cond[c][2] for c in conds])
    cov = sum(per_cond[c][3] for c in conds)

    y_true = np.concatenate([np.ones(pos.size, dtype=np.int32), np.zeros(neg.size, dtype=np.int32)])
    y_score = np.concatenate([pos, neg])

    # Macro-averaged per-kinase Rank-AUROC: each unique kinase gets equal weight 1/K
    per_k_auroc = [
        float(np.mean([1.0 - (r - 1.0) / max(n_eval_kinases - 1, 1) for r in rk_list]))
        for rk_list in per_kinase_ranks.values()
    ]
    return {
        "n_pairs": int(pos.size),
        "covered": int(cov),
        "auroc": round(float(roc_auc_score(y_true, y_score)), 4),
        "auprc": round(float(average_precision_score(y_true, y_score)), 4),
        "macro_kinase_auroc": round(float(np.mean(per_k_auroc)), 4),
        "med_rk": round(float(np.median(rks)), 1),
        "top5": round(float(np.mean(rks <= 5.0)) * 100.0, 2),
        "top10": round(float(np.mean(rks <= 10.0)) * 100.0, 2),
    }


def paired_condition_bootstrap(
    conds: list[str],
    cache_a: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, int]],
    cache_b: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, int]],
    n_boot: int = BOOTSTRAP_ITERS,
    seed: int = 2026,
) -> dict:
    """Paired condition-level bootstrap (A minus B) with 95% CI and two-sided p-value."""
    rng = np.random.default_rng(seed)
    n_c = len(conds)
    d_auroc = np.empty(n_boot, dtype=np.float64)
    d_auprc = np.empty(n_boot, dtype=np.float64)
    d_top10 = np.empty(n_boot, dtype=np.float64)
    d_medrk = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        draw = [conds[i] for i in rng.integers(0, n_c, size=n_c)]
        pos_a = np.concatenate([cache_a[c][0] for c in draw])
        neg_a = np.concatenate([cache_a[c][1] for c in draw])
        rks_a = np.concatenate([cache_a[c][2] for c in draw])

        pos_b = np.concatenate([cache_b[c][0] for c in draw])
        neg_b = np.concatenate([cache_b[c][1] for c in draw])
        rks_b = np.concatenate([cache_b[c][2] for c in draw])

        y = np.concatenate([np.ones(pos_a.size, dtype=np.int32), np.zeros(neg_a.size, dtype=np.int32)])
        d_auroc[b] = roc_auc_score(y, np.concatenate([pos_a, neg_a])) - roc_auc_score(y, np.concatenate([pos_b, neg_b]))
        d_auprc[b] = average_precision_score(y, np.concatenate([pos_a, neg_a])) - average_precision_score(
            y, np.concatenate([pos_b, neg_b])
        )
        d_top10[b] = (np.mean(rks_a <= 10.0) - np.mean(rks_b <= 10.0)) * 100.0
        d_medrk[b] = np.median(rks_a) - np.median(rks_b)

    def pack(arr: np.ndarray) -> dict:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        p_le = (1.0 + float(np.sum(arr <= 0.0))) / (n_boot + 1.0)
        p_ge = (1.0 + float(np.sum(arr >= 0.0))) / (n_boot + 1.0)
        return {
            "mean_diff": round(float(np.mean(arr)), 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "p_two_sided": round(min(1.0, 2.0 * min(p_le, p_ge)), 5),
        }

    return {
        "delta_auroc": pack(d_auroc),
        "delta_auprc": pack(d_auprc),
        "delta_top10_pct": pack(d_top10),
        "delta_med_rank": pack(d_medrk),
    }


def audit_raf_mek_spillover(
    regulons: dict[str, set[str]],
    ensp_to_unp_pos: dict[str, tuple[str, int]],
    kf_scores_by_cond: dict[str, dict[str, float]],
    conds: list[str],
) -> dict:
    """Checks whether AFK's RAF/MEK performance is independent substrates or ERK1/2 cascade spillover."""
    watch = {"BRAF", "RAF1", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3"}
    afk_sites: dict[str, set[tuple[str, int]]] = {k: set() for k in watch}

    cache_file = CACHE_DIR / "afk_annotations_benchmark.jsonl"
    trust_ok = {"low", "medium", "high", "very high"}
    seen_accs: set[str] = set()
    with open(cache_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            acc = rec.get("acc")
            if not acc or acc in seen_accs:
                continue
            seen_accs.add(acc)
            for s in rec.get("results") or []:
                cls = (s.get("confidence_classification") or "").strip().lower()
                if cls not in trust_ok:
                    continue
                pos = int(s.get("unp_residue_number") or 0)
                for k in s.get("kinases") or []:
                    kn = (k.get("kinase_name") or "").strip().upper()
                    if kn in watch and float(k.get("score") or 0.0) >= FROZEN_MIN_PROB:
                        afk_sites[kn].add((acc, pos))

    erk_afk = afk_sites["MAPK1"] | afk_sites["MAPK3"]
    erk_cur = {
        ensp_to_unp_pos[t]
        for k in ("MAPK1", "MAPK3")
        for t in regulons.get(k, ())
        if t in ensp_to_unp_pos
    }

    report = {}
    for k in ("BRAF", "RAF1", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3"):
        s_k = afk_sites[k]
        ov_erk_afk = len(s_k & erk_afk)
        ov_erk_cur = len(s_k & erk_cur)
        jacc_erk = ov_erk_afk / max(len(s_k | erk_afk), 1)

        # Pearson correlation of Z-scores with MAPK1 across conditions where both scored
        xs, ys = [], []
        for c in conds:
            sc = kf_scores_by_cond.get(c, {})
            if k in sc and "MAPK1" in sc:
                xs.append(sc[k])
                ys.append(sc["MAPK1"])
        corr_erk = float(np.corrcoef(xs, ys)[0, 1]) if len(xs) >= 5 else float("nan")
        report[k] = {
            "afk_sites_p40_T1": len(s_k),
            "overlap_with_ERK_AFK": ov_erk_afk,
            "pct_in_ERK_AFK": round(100.0 * ov_erk_afk / max(len(s_k), 1), 2),
            "overlap_with_ERK_Curated": ov_erk_cur,
            "jaccard_with_ERK_AFK": round(jacc_erk, 4),
            "zscore_corr_with_MAPK1": round(corr_erk, 4),
        }
    return report


def main() -> None:
    t_start = time.perf_counter()
    meta = json.loads((PROC_DIR / "human_benchmark_dict.json").read_text(encoding="utf-8"))
    unp_to_node: dict[str, int] = meta["uniprot_to_node"]
    context_bits: dict[str, int] = meta["context_bits"]
    node_to_kname: dict[int, str] = {
        unp_to_node[acc]: name.upper()
        for acc, name in meta["kinase_acc_to_name"].items()
        if acc in unp_to_node
    }
    eval_serthr = sorted(set(node_to_kname.values()))
    afk_serthr_set = set(eval_serthr)

    idx = kf.KinomeIndex(str(PROC_DIR / "human_benchmark.kflw"), verify_checksum=True)
    regulons, all_curated_ensp_keys = load_curated_regulons()

    sites_df = pl.read_parquet(PROC_DIR / "zen_sites.parquet")
    fc_df = pl.read_parquet(PROC_DIR / "zen_fc.parquet")
    pairs_df = pl.read_parquet(PROC_DIR / "zen_pairs.parquet")
    conds_df = pl.read_parquet(PROC_DIR / "zen_conditions.parquet")

    # Map condition -> HPA cell-line bitmask
    cond_to_mask: dict[str, int] = {}
    for row in conds_df.iter_rows(named=True):
        c = (row.get("Condition") or "").strip()
        cond_to_mask[c] = match_cell_line_mask((row.get("Biological_Sample") or "").strip(), context_bits)

    # Parse ground truth
    fc_cols = set(fc_df.columns)
    all_truth, serthr_truth = [], []
    for row in pairs_df.iter_rows(named=True):
        cond = row["Condition"].strip()
        kin = row["Kinase"].strip().upper()
        reg = row["Regulation"].strip().lower()
        if cond not in fc_cols or reg not in ("up", "down"):
            continue
        sgn = 1 if reg == "up" else -1
        all_truth.append((cond, kin, sgn))
        if kin in afk_serthr_set:
            serthr_truth.append((cond, kin, sgn))

    # Build aligned arrays + STRICT orphan-site filter (strips 100% of curated phosphosites by ENSP_pos OR UniProt_pos)
    ensp_arr = sites_df["ensp"].to_list()
    pos_raw_arr = sites_df["positions"].to_list()
    res_arr = sites_df["residues"].to_list()
    unp_arr = sites_df["uniprot"].to_list()

    pos_int_arr, node_id_arr, ensp_key_arr = [], [], []
    ensp_to_unp_pos: dict[str, tuple[str, int]] = {}
    curated_unp_pos: set[tuple[str, int]] = set()

    for ensp, p_str, res, unp in zip(ensp_arr, pos_raw_arr, res_arr, unp_arr):
        try:
            p_int = int(float(p_str))
        except Exception:
            p_int = 0
        ekey = f"{ensp}_{p_int}"
        pos_int_arr.append(p_int)
        ensp_key_arr.append(ekey)
        if unp and p_int > 0:
            ensp_to_unp_pos[ekey] = (unp, p_int)
            if ekey in all_curated_ensp_keys:
                curated_unp_pos.add((unp, p_int))
        node_id_arr.append(
            unp_to_node[unp] if (res in ("S", "T") and 0 < p_int <= 65535 and unp in unp_to_node) else -1
        )

    is_curated_row = [
        (ekey in all_curated_ensp_keys) or ((unp, p_int) in curated_unp_pos)
        for ekey, unp, p_int in zip(ensp_key_arr, unp_arr, pos_int_arr)
    ]
    n_cur_rows = sum(is_curated_row)
    print(f"=== [ORPHAN FILTER AUDIT] Stripped {n_cur_rows:,}/{len(is_curated_row):,} curated rows ({100.0*n_cur_rows/len(is_curated_row):.1f}%). Pure orphan sites = {len(is_curated_row)-n_cur_rows:,} ===")

    # Precompute condition site vectors (Full vs. Pure-Orphan)
    conds_needed = sorted({c for c, _, _ in all_truth})
    cond_cur_sites, cond_rust_all, cond_rust_orphan = {}, {}, {}
    for cond in conds_needed:
        cur_m, r_all, r_orph = {}, [], []
        for i, v in enumerate(fc_df[cond].to_list()):
            if v is None or not math.isfinite(v):
                continue
            fv = float(v)
            cur_m[ensp_key_arr[i]] = fv
            nid = node_id_arr[i]
            if nid >= 0:
                tup = (nid, pos_int_arr[i], fv)
                r_all.append(tup)
                if not is_curated_row[i]:
                    r_orph.append(tup)
        cond_cur_sites[cond] = cur_m
        cond_rust_all[cond] = r_all
        cond_rust_orphan[cond] = r_orph

    def run_rust(site_dict, min_prob, min_tier, coloc, use_cell):
        out = {}
        for c in conds_needed:
            tmask = cond_to_mask.get(c, 0) if use_cell else 0
            res = idx.bulk_kinase_activity(
                site_dict[c],
                tissue_mask=tmask,
                require_shared_compartment=coloc,
                min_trust_tier=min_tier,
                min_prob=min_prob,
                min_matched_sites=FROZEN_MIN_SITES,
            )
            out[c] = {node_to_kname[r.kinase_node]: r.z_score for r in res if r.kinase_node in node_to_kname}
        return out

    # Score all frozen arms
    arm_scores = {
        "Curated_PSP": {c: score_curated_ksea(regulons, cond_cur_sites[c]) for c in conds_needed},
        "AFK_Raw_p10_T0": run_rust(cond_rust_all, 0.10, 0, False, False),
        "AFK_NoCtx_p40_T1": run_rust(cond_rust_all, FROZEN_MIN_PROB, FROZEN_MIN_TIER, False, False),
        "KF_CellOnly_p40_T1": run_rust(cond_rust_all, FROZEN_MIN_PROB, FROZEN_MIN_TIER, False, True),
        "KF_ColocOnly_p40_T1": run_rust(cond_rust_all, FROZEN_MIN_PROB, FROZEN_MIN_TIER, True, False),
        "KinomeFlow_Frozen": run_rust(cond_rust_all, FROZEN_MIN_PROB, FROZEN_MIN_TIER, True, True),
        "KinomeFlow_OrphanOnly": run_rust(cond_rust_orphan, FROZEN_MIN_PROB, FROZEN_MIN_TIER, True, True),
    }
    arm_scores["Stouffer_Hybrid_1:1"] = {
        c: stouffer_equal_hybrid(arm_scores["Curated_PSP"][c], arm_scores["KinomeFlow_Frozen"][c])
        for c in conds_needed
    }

    # [PROOF 1] Main Frozen Results + Zero-Leakage Orphan-Only + Macro Per-Kinase AUROC
    print("\n=== [PROOF 1] Frozen Benchmark + Zero-Leakage Orphan-Only (150 Ser/Thr Pairs, 20 Kinases) ===")
    hdr = f"{'Method':<24s} | {'Cov':>7s} | {'AUROC':>6s} | {'AUPRC':>6s} | {'MacROC':>6s} | {'MedRk':>5s} | {'Top5':>6s} | {'Top10':>6s}"
    print(hdr)
    print("-" * len(hdr))
    caches_150 = {}
    pk_ranks_150 = {}
    summary_150 = {}
    for name in (
        "Curated_PSP",
        "AFK_Raw_p10_T0",
        "AFK_NoCtx_p40_T1",
        "KinomeFlow_Frozen",
        "KinomeFlow_OrphanOnly",
        "Stouffer_Hybrid_1:1",
    ):
        conds_150, pc, pkr = build_condition_eval_cache(serthr_truth, arm_scores[name], eval_serthr)
        caches_150[name] = (conds_150, pc)
        pk_ranks_150[name] = pkr
        m = summarize_cache(conds_150, pc, pkr, len(eval_serthr))
        summary_150[name] = m
        print(
            f"{name:<24s} | {m['covered']:3d}/{m['n_pairs']:3d} | {m['auroc']:6.4f} | {m['auprc']:6.4f} | "
            f"{m['macro_kinase_auroc']:6.4f} | {m['med_rk']:5.1f} | {m['top5']:5.1f}% | {m['top10']:5.1f}%"
        )

    # [PROOF 2] Paired Condition-Level Bootstrap Significance (2,000 resamples)
    print(f"\n=== [PROOF 2] Paired Condition-Level Bootstrap Significance (B={BOOTSTRAP_ITERS}) ===")
    boot_comparisons = [
        ("KinomeFlow_Frozen_vs_AFK_Raw", "KinomeFlow_Frozen", "AFK_Raw_p10_T0"),
        ("Stouffer_Hybrid_vs_Curated_PSP", "Stouffer_Hybrid_1:1", "Curated_PSP"),
        ("Stouffer_Hybrid_vs_AFK_Raw", "Stouffer_Hybrid_1:1", "AFK_Raw_p10_T0"),
        ("KinomeFlow_OrphanOnly_vs_Curated", "KinomeFlow_OrphanOnly", "Curated_PSP"),
    ]
    boot_results = {}
    for label, a, b in boot_comparisons:
        conds_c, ca = caches_150[a]
        _, cb = caches_150[b]
        br = paired_condition_bootstrap(conds_c, ca, cb)
        boot_results[label] = br
        print(f"  {label}:")
        for metric_k, vals in br.items():
            print(f"    {metric_k:<16s}: diff={vals['mean_diff']:+7.4f}  95% CI=[{vals['ci95'][0]:+7.4f}, {vals['ci95'][1]:+7.4f}]  p={vals['p_two_sided']:.5f}")

    # [PROOF 3] Clean Cell-Line Bitmask Isolation (Strictly Matched-59 Conditions Only)
    matched_truth = [t for t in serthr_truth if cond_to_mask.get(t[0], 0) != 0]
    print(f"\n=== [PROOF 3] Matched HPA Cell-Line Conditions Only ({len(matched_truth)} pairs across {len({c for c,_,_ in matched_truth})} matched conditions) ===")
    print(hdr)
    print("-" * len(hdr))
    matched_summary = {}
    for name in ("AFK_NoCtx_p40_T1", "KF_CellOnly_p40_T1", "KF_ColocOnly_p40_T1", "KinomeFlow_Frozen"):
        c_m, pc_m, pkr_m = build_condition_eval_cache(matched_truth, arm_scores[name], eval_serthr)
        m = summarize_cache(c_m, pc_m, pkr_m, len(eval_serthr))
        matched_summary[name] = m
        print(
            f"{name:<24s} | {m['covered']:3d}/{m['n_pairs']:3d} | {m['auroc']:6.4f} | {m['auprc']:6.4f} | "
            f"{m['macro_kinase_auroc']:6.4f} | {m['med_rk']:5.1f} | {m['top5']:5.1f}% | {m['top10']:5.1f}%"
        )

    # [PROOF 4] RAF/MEK Spillover Autopsy + No-RAF/MEK Sub-Benchmark
    raf_mek = {"BRAF", "RAF1", "MAP2K1", "MAP2K2"}
    no_raf_truth = [t for t in serthr_truth if t[1] not in raf_mek]
    print(f"\n=== [PROOF 4A] Excluding RAF/MEK (100 pairs across 16 kinases with curated targets) ===")
    print(hdr)
    print("-" * len(hdr))
    no_raf_summary = {}
    for name in ("Curated_PSP", "AFK_Raw_p10_T0", "KinomeFlow_Frozen", "KinomeFlow_OrphanOnly", "Stouffer_Hybrid_1:1"):
        c_nr, pc_nr, pkr_nr = build_condition_eval_cache(no_raf_truth, arm_scores[name], eval_serthr)
        m = summarize_cache(c_nr, pc_nr, pkr_nr, len(eval_serthr))
        no_raf_summary[name] = m
        print(
            f"{name:<24s} | {m['covered']:3d}/{m['n_pairs']:3d} | {m['auroc']:6.4f} | {m['auprc']:6.4f} | "
            f"{m['macro_kinase_auroc']:6.4f} | {m['med_rk']:5.1f} | {m['top5']:5.1f}% | {m['top10']:5.1f}%"
        )

    print("\n=== [PROOF 4B] RAF/MEK vs. ERK1/2 Spillover Autopsy (AFK p>=0.40, T1+) ===")
    spill = audit_raf_mek_spillover(regulons, ensp_to_unp_pos, arm_scores["KinomeFlow_Frozen"], conds_needed)
    for k, s in spill.items():
        print(
            f"  {k:<7s} | AFK_sites={s['afk_sites_p40_T1']:4d} | Overlap_ERK_AFK={s['overlap_with_ERK_AFK']:4d} "
            f"({s['pct_in_ERK_AFK']:5.1f}%, J={s['jaccard_with_ERK_AFK']:.3f}) | Overlap_ERK_Cur={s['overlap_with_ERK_Curated']:3d} | "
            f"Z_corr_MAPK1={s['zscore_corr_with_MAPK1']:+.3f}"
        )

    # [PROOF 5] Per-Kinase Median Rank Breakdown (All 20 Kinases)
    print("\n=== [PROOF 5] Per-Kinase Median Rank (Lower is Better, Out of 372 Kinases) ===")
    print(f"  {'Kinase':<9s} | {'N':>2s} | {'CurPSP':>6s} | {'AFKRaw':>6s} | {'KF_Frz':>6s} | {'Orphan':>6s} | {'Hybrid':>6s}")
    print("  " + "-" * 58)
    k_counts = Counter(k for _, k, _ in serthr_truth)
    per_kinase_table = {}
    for k, cnt in sorted(k_counts.items(), key=lambda x: (-x[1], x[0])):
        row_meds = {
            m: round(float(np.median(pk_ranks_150[m][k])), 1)
            for m in ("Curated_PSP", "AFK_Raw_p10_T0", "KinomeFlow_Frozen", "KinomeFlow_OrphanOnly", "Stouffer_Hybrid_1:1")
        }
        per_kinase_table[k] = {"n": cnt, **row_meds}
        print(
            f"  {k:<9s} | {cnt:2d} | {row_meds['Curated_PSP']:6.1f} | {row_meds['AFK_Raw_p10_T0']:6.1f} | "
            f"{row_meds['KinomeFlow_Frozen']:6.1f} | {row_meds['KinomeFlow_OrphanOnly']:6.1f} | {row_meds['Stouffer_Hybrid_1:1']:6.1f}"
        )

    receipt = {
        "kflw_sha256": meta["kflw_sha256"],
        "frozen_params": {
            "min_prob": FROZEN_MIN_PROB,
            "min_trust_tier": FROZEN_MIN_TIER,
            "min_matched_sites": FROZEN_MIN_SITES,
            "stouffer_weights": [1.0, 1.0],
        },
        "orphan_filter": {"curated_rows_stripped": n_cur_rows, "total_rows": len(is_curated_row)},
        "main_150_serthr": summary_150,
        "paired_bootstrap": boot_results,
        "matched_59_cell_lines": matched_summary,
        "excluding_raf_mek_100": no_raf_summary,
        "raf_mek_spillover_autopsy": spill,
        "per_kinase_median_ranks": per_kinase_table,
    }
    out_path = BENCH_DIR / "session1_audit_receipt.json"
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\n[DONE] Session 1 audit completed in {time.perf_counter() - t_start:.2f}s -> {out_path}")


if __name__ == "__main__":
    main()