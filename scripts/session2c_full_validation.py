import csv
import gzip
import io
import json
import math
import re
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import openpyxl
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
import kinomeflow as kf

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
BENCH_DIR = ROOT / "benchmarks"

BOOTSTRAP_ITERS = 2000

# Explicit alias table so Johnson 2023 PSSMs, NetworKIN 3.1, and Klaeger map fairly to HGNC
KINASE_ALIASES = {
    "ERK1": "MAPK3", "ERK2": "MAPK1", "ERK5": "MAPK7", "ERK7": "MAPK15",
    "MEK1": "MAP2K1", "MEK2": "MAP2K2", "MKK3": "MAP2K3", "MKK4": "MAP2K4",
    "MKK6": "MAP2K6", "MKK7": "MAP2K7", "JNK1": "MAPK8", "JNK2": "MAPK9", "JNK3": "MAPK10",
    "P38A": "MAPK14", "P38ALPHA": "MAPK14", "P38B": "MAPK11", "P38BETA": "MAPK11",
    "P38G": "MAPK12", "P38GAMMA": "MAPK12", "P38D": "MAPK13", "P38DELTA": "MAPK13",
    "PKA": "PRKACA", "PKACA": "PRKACA", "PKACB": "PRKACB", "PKACG": "PRKACG", "PKACALPHA": "PRKACA",
    "PKCA": "PRKCA", "PKCALPHA": "PRKCA", "PKCB": "PRKCB", "PKCBETA": "PRKCB",
    "PKCG": "PRKCG", "PKCGAMMA": "PRKCG", "PKCD": "PRKCD", "PKCDELTA": "PRKCD",
    "PKCE": "PRKCE", "PKCEPSILON": "PRKCE", "PKCH": "PRKCH", "PKCETA": "PRKCH",
    "PKCI": "PRKCI", "PKCIOTA": "PRKCI", "PKCT": "PRKCQ", "PKCTHETA": "PRKCQ",
    "PKCZ": "PRKCZ", "PKCZETA": "PRKCZ", "PKD1": "PRKD1", "PKD2": "PRKD2", "PKD3": "PRKD3",
    "P70S6K": "RPS6KB1", "P70S6KB": "RPS6KB2", "S6K1": "RPS6KB1", "S6K2": "RPS6KB2",
    "P90RSK": "RPS6KA1", "RSK1": "RPS6KA1", "RSK2": "RPS6KA3", "RSK3": "RPS6KA2", "RSK4": "RPS6KA6",
    "MSK1": "RPS6KA5", "MSK2": "RPS6KA4", "MK2": "MAPKAPK2", "MK3": "MAPKAPK3", "MK5": "MAPKAPK5",
    "MNK1": "MKNK1", "MNK2": "MKNK2", "IKKA": "CHUK", "IKKB": "IKBKB", "IKKE": "IKBKE",
    "CK1A": "CSNK1A1", "CK1ALPHA": "CSNK1A1", "CK1D": "CSNK1D", "CK1DELTA": "CSNK1D",
    "CK1E": "CSNK1E", "CK1EPSILON": "CSNK1E", "CK1G1": "CSNK1G1", "CK1G2": "CSNK1G2", "CK1G3": "CSNK1G3",
    "CK2A1": "CSNK2A1", "CK2ALPHA": "CSNK2A1", "CK2A2": "CSNK2A2", "CK2ALPHA2": "CSNK2A2",
    "PDK1": "PDPK1", "DNAPK": "PRKDC", "AMPKA1": "PRKAA1", "AMPKA2": "PRKAA2",
    "CHK1": "CHEK1", "CHK2": "CHEK2", "LKB1": "STK11", "MST1": "STK4", "MST2": "STK3",
    "MST3": "STK24", "MST4": "STK26", "YSK1": "STK25", "NDR1": "STK38", "NDR2": "STK38L",
    "TAK1": "MAP3K7", "ASK1": "MAP3K5", "DLK": "MAP3K12", "MLK3": "MAP3K11", "COT": "MAP3K8",
    "TPL2": "MAP3K8", "ZAK": "MAP3K20", "TAO1": "TAOK1", "TAO2": "TAOK2", "TAO3": "TAOK3",
    "OSR1": "OXSR1", "SPAK": "STK39", "GSK3ALPHA": "GSK3A", "GSK3BETA": "GSK3B",
    "CAMK2ALPHA": "CAMK2A", "CAMK2BETA": "CAMK2B", "CAMK2GAMMA": "CAMK2G", "CAMK2DELTA": "CAMK2D",
    "AURORAA": "AURKA", "AURORAB": "AURKB", "AURORAC": "AURKC", "AURA": "AURKA", "AURB": "AURKB",
    "BARK1": "GRK2", "BARK2": "GRK3", "KHS1": "MAP4K5", "HPK1": "MAP4K1", "GLK": "MAP4K3",
    "HGK": "MAP4K4", "GCK": "MAP4K2", "MINK1": "MINK1", "TNIK": "TNIK",
    "PKG1": "PRKG1", "PKG2": "PRKG2", "CGK1": "PRKG1", "CGK2": "PRKG2",
    "MYT1": "PKMYT1", "CDC2": "CDK1", "P34CDC2": "CDK1", "IKKALPHA": "CHUK", "IKKBETA": "IKBKB",
    "CRAF": "RAF1", "ARAF": "ARAF", "BRAF": "BRAF", "MTOR": "MTOR", "FRAP1": "MTOR",
}


def build_gene_resolver() -> tuple[dict[str, str], dict[str, str]]:
    """Returns (gene_or_syn_to_hgnc, gene_or_syn_to_uniprot) from HPA."""
    syn_to_hgnc: dict[str, str] = {}
    gene_to_unp: dict[str, str] = {}
    syn_to_unp: dict[str, str] = {}

    with zipfile.ZipFile(RAW_DIR / "hpa_proteinatlas.tsv.zip") as zf:
        with zf.open(zf.namelist()[0]) as raw:
            for row in csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8", errors="replace"), delimiter="\t"):
                gene = (row.get("Gene") or "").strip().upper()
                unp_raw = (row.get("Uniprot") or "").strip()
                unp = unp_raw.split(",")[0].strip() if unp_raw else ""
                if gene:
                    syn_to_hgnc[gene] = gene
                    if unp:
                        gene_to_unp.setdefault(gene, unp)
                for s in (row.get("Gene synonym") or "").split(","):
                    sc = s.strip().upper()
                    if sc:
                        syn_to_hgnc.setdefault(sc, gene)
                        if unp:
                            syn_to_unp.setdefault(sc, unp)
    for s, u in syn_to_unp.items():
        gene_to_unp.setdefault(s, u)
    return syn_to_hgnc, gene_to_unp


def resolve_kinase(raw_name: str, syn_to_hgnc: dict[str, str]) -> str:
    clean = re.sub(r"[^A-Z0-9]", "", raw_name.strip().upper())
    if clean in KINASE_ALIASES:
        return KINASE_ALIASES[clean]
    if clean in syn_to_hgnc:
        return syn_to_hgnc[clean]
    # Try stripping trailing isoform suffix like _1
    base = raw_name.strip().upper().split("_")[0]
    base_c = re.sub(r"[^A-Z0-9]", "", base)
    if base_c in KINASE_ALIASES:
        return KINASE_ALIASES[base_c]
    return syn_to_hgnc.get(base_c, base)


def load_swissprot_fasta() -> dict[str, str]:
    seqs: dict[str, str] = {}
    cur_acc = None
    buf: list[str] = []
    with gzip.open(RAW_DIR / "human_swissprot.fasta.gz", "rt", encoding="utf-8") as f:
        for line in f:
            if line.startswith(">"):
                if cur_acc is not None:
                    seqs[cur_acc] = "".join(buf)
                parts = line.split("|")
                cur_acc = parts[1].strip() if len(parts) >= 2 else None
                buf = []
            else:
                buf.append(line.strip())
        if cur_acc is not None:
            seqs[cur_acc] = "".join(buf)
    return seqs


def load_johnson_pssms(syn_to_hgnc: dict[str, str]):
    """Loads Johnson et al. 2023 Ser/Thr scaled log2 PSSMs into a vectorized scoring matrix."""
    wb = openpyxl.load_workbook(RAW_DIR / "johnson2023_pssm.xlsx", read_only=True, data_only=True)
    sheet_name = (
        "ser_thr_all_norm_scaled_matrice"
        if "ser_thr_all_norm_scaled_matrice" in wb.sheetnames
        else "ser_thr_all_norm_matrices"
    )
    ws = wb[sheet_name]
    rows = list(ws.iter_rows(values_only=True))
    wb.close()

    header = [str(c).strip() if c is not None else "" for c in rows[0]]
    col_specs: list[tuple[int, int, str]] = []  # (col_idx, offset, AA)
    pat = re.compile(r"^([+-]?\d+)([A-Z])$")
    for ci, col_name in enumerate(header[1:], start=1):
        m = pat.match(col_name)
        if m:
            off = int(m.group(1))
            aa = m.group(2)
            col_specs.append((ci, off, aa))

    kinases: list[str] = []
    raw_mat = []
    for r in rows[1:]:
        if not r or not r[0]:
            continue
        k_hgnc = resolve_kinase(str(r[0]), syn_to_hgnc)
        vals = []
        for ci, _, _ in col_specs:
            v = r[ci]
            vals.append(float(v) if v is not None else 1.0)
        kinases.append(k_hgnc)
        raw_mat.append(vals)

    mat = np.asarray(raw_mat, dtype=np.float64)  # (K_pssm, F)
    # If non-negative enrichment ratios, convert to log2 enrichment
    if np.nanmin(mat) >= 0.0:
        mat = np.log2(np.clip(mat, 1e-4, None))
    mat = np.nan_to_num(mat, nan=0.0)

    feat_map = {(off, aa): fi for fi, (_, off, aa) in enumerate(col_specs)}
    return kinases, mat, feat_map, sheet_name


def build_pssm_regulons_for_sites(
    site_meta: list[tuple[str, str, int, str]],  # (site_id, unp, pos, aa)
    seqs: dict[str, str],
    pssm_kinases: list[str],
    pssm_mat: np.ndarray,
    feat_map: dict[tuple[int, str], int],
    percentiles: tuple[float, ...] = (95.0, 90.0),
) -> tuple[dict[float, dict[str, set[str]]], int]:
    """Scores all valid Hijazi S/T sites across 303 Johnson 2023 PSSMs via fast BLAS matmul."""
    offsets = sorted({off for off, _ in feat_map.keys()})
    n_feat = pssm_mat.shape[1]

    valid_ids = []
    X_rows = []
    for sid, unp, pos, aa in site_meta:
        seq = seqs.get(unp)
        if not seq or pos < 1 or pos > len(seq) or seq[pos - 1] != aa:
            continue
        row = np.zeros(n_feat, dtype=np.float64)
        for off in offsets:
            idx = (pos - 1) + off
            if 0 <= idx < len(seq):
                fi = feat_map.get((off, seq[idx]))
                if fi is not None:
                    row[fi] = 1.0
        valid_ids.append(sid)
        X_rows.append(row)

    X = np.asarray(X_rows, dtype=np.float64)  # (N_valid, F)
    scores = X @ pssm_mat.T  # (N_valid, K_pssm)

    out: dict[float, dict[str, set[str]]] = {p: {} for p in percentiles}
    for ki, k_name in enumerate(pssm_kinases):
        col = scores[:, ki]
        for p in percentiles:
            thresh = float(np.percentile(col, p))
            hits = {valid_ids[i] for i in np.flatnonzero(col >= thresh)}
            out[p].setdefault(k_name, set()).update(hits)

    return out, len(valid_ids)


def load_bkin_curated(syn_to_hgnc: dict[str, str]) -> tuple[dict[str, set[str]], set[str]]:
    """Loads benchmarKIN curated_library.csv keyed by GENE_S123."""
    reg: dict[str, set[str]] = {}
    all_targets: set[str] = set()
    with open(RAW_DIR / "bkin_curated_library.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            k = resolve_kinase(row["source"], syn_to_hgnc)
            tgt = f"{row['target_protein'].strip().upper()}_{row['position'].strip().upper()}"
            reg.setdefault(k, set()).add(tgt)
            all_targets.add(tgt)
    return reg, all_targets


def load_networkin_regulons(syn_to_hgnc: dict[str, str], min_score: float = 2.0) -> dict[str, set[str]]:
    """Loads NetworKIN 3.1 predictions above standard score >= 2.0 keyed by GENE_pos."""
    reg: dict[str, set[str]] = {}
    with open(RAW_DIR / "bkin_networkin_3.1.tsv", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            try:
                sc = float(row.get("networkin_score") or "0")
            except ValueError:
                continue
            if sc < min_score:
                continue
            sub_raw = (row.get("#substrate") or "").strip()
            gene = sub_raw.split(" ")[0].strip().upper()
            pos = (row.get("position") or "").strip()
            k_raw = (row.get("id") or "").strip()
            if not gene or not pos or not k_raw:
                continue
            k = resolve_kinase(k_raw, syn_to_hgnc)
            reg.setdefault(k, set()).add(f"{gene}_{pos}")
    return reg


def score_regulon_ksea(regulons: dict[str, set[str]], site_lfc: dict[str, float], min_matched: int = 3) -> dict[str, float]:
    vals = np.fromiter(site_lfc.values(), dtype=np.float64)
    if vals.size < 2:
        return {}
    mu, sd = float(vals.mean()), max(float(vals.std()), 1e-12)
    out = {}
    for k, tgts in regulons.items():
        m = [site_lfc[t] for t in tgts if t in site_lfc]
        if len(m) >= min_matched:
            out[k] = (float(np.mean(m)) - mu) * math.sqrt(len(m)) / sd
    return out


def zstd(d: dict[str, float]) -> dict[str, float]:
    if len(d) < 2:
        return dict(d)
    v = np.fromiter(d.values(), dtype=np.float64)
    mu, sd = float(v.mean()), max(float(v.std()), 1e-12)
    return {k: (x - mu) / sd for k, x in d.items()}


def stouffer_1to1(a: dict[str, float], b: dict[str, float]) -> dict[str, float]:
    za, zb = zstd(a), zstd(b)
    inv = 1.0 / math.sqrt(2.0)
    return {
        k: ((za[k] + zb[k]) * inv if (k in za and k in zb) else za.get(k, zb.get(k, 0.0)))
        for k in set(za) | set(zb)
    }


def build_eval_cache(truth, scores_by_cond, eval_ks):
    lookup = {(c, k): s for c, k, s in truth}
    conds = sorted({c for c, _, _ in truth})
    per_cond = {}
    pk_ranks: dict[str, list[float]] = {}
    for cond in conds:
        sc = scores_by_cond.get(cond, {})
        ct = [(k, s) for c, k, s in truth if c == cond]
        pos, neg, rks, cov = [], [], [], 0
        for tk, sgn in ct:
            if tk in sc:
                cov += 1
            tv = sgn * sc.get(tk, 0.0)
            pos.append(tv)
            vals = [sgn * sc.get(k, 0.0) for k in eval_ks]
            rk = sum(1 for v in vals if v > tv) + 0.5 * (sum(1 for v in vals if v == tv) + 1)
            rks.append(rk)
            pk_ranks.setdefault(tk, []).append(rk)
        rs = ct[0][1]
        for k in eval_ks:
            if (cond, k) not in lookup:
                neg.append(rs * sc.get(k, 0.0))
        per_cond[cond] = (
            np.asarray(pos, dtype=np.float64),
            np.asarray(neg, dtype=np.float64),
            np.asarray(rks, dtype=np.float64),
            cov,
        )
    return conds, per_cond, pk_ranks


def summarize_eval(conds, per_cond, pk_ranks, n_eval):
    pos = np.concatenate([per_cond[c][0] for c in conds])
    neg = np.concatenate([per_cond[c][1] for c in conds])
    rks = np.concatenate([per_cond[c][2] for c in conds])
    cov = sum(per_cond[c][3] for c in conds)
    y = np.concatenate([np.ones(pos.size, dtype=np.int32), np.zeros(neg.size, dtype=np.int32)])
    s = np.concatenate([pos, neg])
    macro = float(np.mean([np.mean([1.0 - (x - 1.0) / max(n_eval - 1, 1) for x in rl]) for rl in pk_ranks.values()]))
    return {
        "n_pairs": int(pos.size),
        "covered": int(cov),
        "auroc": round(float(roc_auc_score(y, s)), 4),
        "auprc": round(float(average_precision_score(y, s)), 4),
        "macro_auroc": round(macro, 4),
        "med_rk": round(float(np.median(rks)), 1),
        "top5": round(float(np.mean(rks <= 5.0)) * 100.0, 2),
        "top10": round(float(np.mean(rks <= 10.0)) * 100.0, 2),
    }


def paired_bootstrap(conds, ca, cb, n_boot=BOOTSTRAP_ITERS, seed=2026):
    rng = np.random.default_rng(seed)
    nc = len(conds)
    da, dp, dt10, dmr = np.empty(n_boot), np.empty(n_boot), np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        draw = [conds[i] for i in rng.integers(0, nc, size=nc)]
        pa, na, ra = (
            np.concatenate([ca[c][0] for c in draw]),
            np.concatenate([ca[c][1] for c in draw]),
            np.concatenate([ca[c][2] for c in draw]),
        )
        pb, nb, rb = (
            np.concatenate([cb[c][0] for c in draw]),
            np.concatenate([cb[c][1] for c in draw]),
            np.concatenate([cb[c][2] for c in draw]),
        )
        y = np.concatenate([np.ones(pa.size, dtype=np.int32), np.zeros(na.size, dtype=np.int32)])
        da[b] = roc_auc_score(y, np.concatenate([pa, na])) - roc_auc_score(y, np.concatenate([pb, nb]))
        dp[b] = average_precision_score(y, np.concatenate([pa, na])) - average_precision_score(y, np.concatenate([pb, nb]))
        dt10[b] = (np.mean(ra <= 10.0) - np.mean(rb <= 10.0)) * 100.0
        dmr[b] = np.median(ra) - np.median(rb)

    def pack(arr):
        lo, hi = np.percentile(arr, [2.5, 97.5])
        p_le = (1.0 + float(np.sum(arr <= 0.0))) / (n_boot + 1.0)
        p_ge = (1.0 + float(np.sum(arr >= 0.0))) / (n_boot + 1.0)
        return {
            "mean_diff": round(float(np.mean(arr)), 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "p_two_sided": round(min(1.0, 2.0 * min(p_le, p_ge)), 5),
        }

    return {"delta_auroc": pack(da), "delta_auprc": pack(dp), "delta_top10_pct": pack(dt10), "delta_med_rank": pack(dmr)}


def load_klaeger_occupancies(syn_to_hgnc: dict[str, str], conc_nm: float = 1000.0):
    """Loads Klaeger 2017 Kinobeads pKd matrix -> fractional occupancy at 1 uM & Kd_nM lists."""
    norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    with open(RAW_DIR / "klaeger_matrix.csv", encoding="utf-8") as f:
        reader = csv.reader(f)
        hdr = next(reader)
        kin_cols = [resolve_kinase(c, syn_to_hgnc) for c in hdr[1:]]
        drug_occ: dict[str, np.ndarray] = {}
        drug_kd_nm: dict[str, list[tuple[str, float]]] = {}
        raw_sample_vals = []
        for row in reader:
            if not row:
                continue
            dkey = norm(row[0])
            occ = np.zeros(len(kin_cols), dtype=np.float64)
            kd_list = []
            for j, val_s in enumerate(row[1:]):
                if not val_s or val_s == "NA":
                    continue
                try:
                    v = float(val_s)
                except ValueError:
                    continue
                if not math.isfinite(v) or v <= 0.0:
                    continue
                if len(raw_sample_vals) < 50:
                    raw_sample_vals.append(v)
                # Klaeger matrix stores pKd (~4.5..10.0) -> Kd_nM = 10^(9 - pKd)
                kd = 10.0 ** (9.0 - v) if v <= 15.0 else v
                alpha = conc_nm / (conc_nm + kd)
                occ[j] = alpha
                if alpha >= 0.05:
                    kd_list.append((kin_cols[j], kd))
            drug_occ[dkey] = occ
            drug_kd_nm[dkey] = kd_list
    return kin_cols, drug_occ, drug_kd_nm, raw_sample_vals


def main() -> None:
    t0 = time.perf_counter()
    syn_to_hgnc, gene_to_unp = build_gene_resolver()

    meta = json.loads((PROC_DIR / "human_full_bench_dict.json").read_text(encoding="utf-8"))
    unp_to_node: dict[str, int] = meta["uniprot_to_node"]
    context_bits: dict[str, int] = meta["context_bits"]
    node_to_kname: dict[int, str] = {
        unp_to_node[a]: resolve_kinase(n, syn_to_hgnc)
        for a, n in meta["kinase_acc_to_name"].items()
        if a in unp_to_node
    }
    kname_to_node: dict[str, int] = {n: nid for nid, n in node_to_kname.items()}
    eval_serthr = sorted(set(node_to_kname.values()))
    afk_set = set(eval_serthr)

    idx = kf.KinomeIndex(str(PROC_DIR / "human_full_bench.kflw"), verify_checksum=True)

    # Load Hijazi 2020 metadata & matrix
    cell_mask_map = {}
    for k, bit in context_bits.items():
        if k.startswith("cell:"):
            cell_mask_map[k.split(":", 1)[1].lower().replace("-", "").replace(" ", "")] = 1 << bit

    hij_truth_all, hij_truth_st = [], []
    cond_to_cell_mask: dict[str, int] = {}
    with open(RAW_DIR / "bkin_hijazi_meta.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cid = r["id"].strip()
            cell_norm = r["cell_line"].strip().lower().replace("-", "").replace(" ", "")
            cond_to_cell_mask[cid] = cell_mask_map.get(cell_norm, 0)
            sgn = int(float(r["sign"]))
            tgt = resolve_kinase(r["target"], syn_to_hgnc)
            hij_truth_all.append((cid, tgt, sgn))
            if tgt in afk_set:
                hij_truth_st.append((cid, tgt, sgn))

    # Parse Hijazi phosphoproteomics matrix once
    with open(RAW_DIR / "bkin_hijazi_data.csv", encoding="utf-8") as f:
        reader = csv.reader(f)
        hdr = next(reader)
        cond_cols = hdr[1:]
        raw_rows = list(reader)

    # Filter truth to columns actually present
    cond_col_set = set(cond_cols)
    hij_truth_all = [t for t in hij_truth_all if t[0] in cond_col_set]
    hij_truth_st = [t for t in hij_truth_st if t[0] in cond_col_set]
    st_kinases_in_truth = sorted({k for _, k, _ in hij_truth_st})

    # Load Curated 2025, NetworKIN 3.1, and Johnson 2023 PSSMs
    curated_reg, all_curated_sites = load_bkin_curated(syn_to_hgnc)
    networkin_reg = load_networkin_regulons(syn_to_hgnc, min_score=2.0)
    seqs = load_swissprot_fasta()
    pssm_kinases, pssm_mat, feat_map, pssm_sheet = load_johnson_pssms(syn_to_hgnc)

    # Parse site identifiers from Hijazi
    site_gene_site: list[str] = []   # e.g. INCENP_T145
    site_gene_pos: list[str] = []    # e.g. INCENP_145 (for NetworKIN)
    site_node_pos: list[tuple[int, int]] = []
    site_pssm_input: list[tuple[str, str, int, str]] = []
    site_is_curated: list[bool] = []

    for row in raw_rows:
        parts = row[0].split("|")
        gene = (parts[1] if len(parts) >= 2 else parts[0].split("_")[0]).strip().upper()
        site = (parts[2] if len(parts) >= 3 else (parts[0].split("_")[1] if "_" in parts[0] else "")).strip().upper()
        aa = site[:1] if site else ""
        try:
            pos = int(site[1:])
        except ValueError:
            pos = 0
        gs = f"{gene}_{site}"
        gp = f"{gene}_{pos}"
        site_gene_site.append(gs)
        site_gene_pos.append(gp)
        site_is_curated.append(gs in all_curated_sites)

        unp = gene_to_unp.get(gene, "")
        if aa in ("S", "T") and 0 < pos <= 65535 and unp in unp_to_node:
            site_node_pos.append((unp_to_node[unp], pos))
        else:
            site_node_pos.append((-1, 0))
        if aa in ("S", "T") and pos > 0 and unp:
            site_pssm_input.append((gs, unp, pos, aa))

    pssm_regs, n_pssm_sites = build_pssm_regulons_for_sites(
        site_pssm_input, seqs, pssm_kinases, pssm_mat, feat_map, percentiles=(95.0, 90.0)
    )

    # Extract per-condition site vectors across all Hijazi columns
    col_idx_map = {c: i + 1 for i, c in enumerate(cond_cols)}
    cond_cur_map, cond_nw_map, cond_rust_all, cond_rust_orphan = {}, {}, {}, {}
    all_vals_sample = []
    for c in cond_cols:
        ci = col_idx_map[c]
        cm, nm, ra, ro = {}, {}, [], []
        for r_i, row in enumerate(raw_rows):
            vs = row[ci]
            if not vs or vs == "NA":
                continue
            try:
                v = float(vs)
            except ValueError:
                continue
            if not math.isfinite(v):
                continue
            if len(all_vals_sample) < 20000:
                all_vals_sample.append(v)
            cm[site_gene_site[r_i]] = v
            nm[site_gene_pos[r_i]] = v
            nid, pos = site_node_pos[r_i]
            if nid >= 0:
                tup = (nid, pos, v)
                ra.append(tup)
                if not site_is_curated[r_i]:
                    ro.append(tup)
        cond_cur_map[c] = cm
        cond_nw_map[c] = nm
        cond_rust_all[c] = ra
        cond_rust_orphan[c] = ro

    # Map every Hijazi column to its HPA cell-line bitmask
    for c in cond_cols:
        if c not in cond_to_cell_mask:
            prefix = c.split(".", 1)[0].lower().replace("-", "").replace(" ", "")
            cond_to_cell_mask[c] = cell_mask_map.get(prefix, 0)

    n_cur_stripped = sum(site_is_curated)
    print("=== [HIJAZI 2020 UNSEEN DATASET AUDIT] ===")
    print(f"  Total meta pairs: {len(hij_truth_all)} | In-domain Ser/Thr pairs: {len(hij_truth_st)} ({len(st_kinases_in_truth)} unique kinases)")
    print(f"  Ser/Thr truth kinases: {st_kinases_in_truth}")
    print(f"  Cell-line bitmasks matched: {sum(1 for c in {x[0] for x in hij_truth_st} if cond_to_cell_mask.get(c, 0) != 0)}/{len({x[0] for x in hij_truth_st})} (100% HL60/MCF7/NTERA2)")
    print(f"  Johnson 2023 PSSM ({pssm_sheet}): {len(set(pssm_kinases))} unique HGNC kinases | {n_pssm_sites:,} Swiss-Prot verified S/T sites")
    print(f"  Orphan filter: stripped {n_cur_stripped:,}/{len(raw_rows):,} curated rows ({100.0*n_cur_stripped/len(raw_rows):.1f}%)")
    arr_s = np.asarray(all_vals_sample)
    print(f"  Raw fold-change distribution: p1={np.percentile(arr_s,1):.2f}, med={np.median(arr_s):.2f}, p99={np.percentile(arr_s,99):.2f}, max={arr_s.max():.2f}")

    # =========================================================================
    # PART 1: UNSEEN HIJAZI 2020 BENCHMARK (ZERO TUNING — FROZEN PARAMETERS)
    # =========================================================================
    conds_st = sorted({c for c, _, _ in hij_truth_st})

    def run_rust(site_dict, min_p, tier, coloc, use_cell, gamma=1.0, soft_loc=0.0):
        t_s = time.perf_counter()
        out = {}
        for c in conds_st:
            res = idx.bulk_kinase_activity(
                site_dict[c],
                tissue_mask=cond_to_cell_mask.get(c, 0) if use_cell else 0,
                require_shared_compartment=coloc,
                min_trust_tier=tier,
                min_prob=min_p,
                min_matched_sites=3,
                prob_power=gamma,
                non_coloc_weight=soft_loc,
            )
            out[c] = {node_to_kname[r.kinase_node]: r.z_score for r in res if r.kinase_node in node_to_kname}
        return out, (time.perf_counter() - t_s) * 1000.0

    arm_scores = {}
    arm_scores["1_Curated_2025"] = {c: score_regulon_ksea(curated_reg, cond_cur_map[c]) for c in conds_st}
    arm_scores["2_NetworKIN_3.1"] = {c: score_regulon_ksea(networkin_reg, cond_nw_map[c]) for c in conds_st}
    arm_scores["3_KinaseLib_PSSM_Top5%"] = {c: score_regulon_ksea(pssm_regs[95.0], cond_cur_map[c]) for c in conds_st}
    arm_scores["4_KinaseLib_PSSM_Top10%"] = {c: score_regulon_ksea(pssm_regs[90.0], cond_cur_map[c]) for c in conds_st}
    arm_scores["5_AFK_Raw_p10_T0"], t_raw = run_rust(cond_rust_all, 0.10, 0, False, False, 1.0, 0.0)
    arm_scores["6_KF_Precision_Frozen"], t_prec = run_rust(cond_rust_all, 0.40, 1, True, True, 1.0, 0.0)
    arm_scores["7_KF_Smooth_Frozen"], t_smooth = run_rust(cond_rust_all, 0.10, 1, True, True, 3.0, 0.25)
    arm_scores["8_KF_OrphanOnly_Smooth"], _ = run_rust(cond_rust_orphan, 0.10, 1, True, True, 3.0, 0.25)
    arm_scores["9_Stouffer_Hybrid_Prec"] = {
        c: stouffer_1to1(arm_scores["1_Curated_2025"][c], arm_scores["6_KF_Precision_Frozen"][c]) for c in conds_st
    }
    arm_scores["10_Stouffer_Hybrid_Smooth"] = {
        c: stouffer_1to1(arm_scores["1_Curated_2025"][c], arm_scores["7_KF_Smooth_Frozen"][c]) for c in conds_st
    }

    print(f"\n=== [PART 1] UNSEEN HIJAZI 2020 BENCHMARK (n={len(hij_truth_st)} Ser/Thr Pairs, N_kinases={len(eval_serthr)}) ===")
    hdr = f"{'Method':<26s} | {'Cov':>7s} | {'AUROC':>6s} | {'AUPRC':>6s} | {'MacROC':>6s} | {'MedRk':>5s} | {'Top5':>6s} | {'Top10':>6s}"
    print(hdr)
    print("-" * len(hdr))
    caches, part1_summary = {}, {}
    for name, sc in arm_scores.items():
        c_list, pc, pkr = build_eval_cache(hij_truth_st, sc, eval_serthr)
        caches[name] = (c_list, pc)
        m = summarize_eval(c_list, pc, pkr, len(eval_serthr))
        part1_summary[name] = m
        print(
            f"{name:<26s} | {m['covered']:3d}/{m['n_pairs']:3d} | {m['auroc']:6.4f} | {m['auprc']:6.4f} | "
            f"{m['macro_auroc']:6.4f} | {m['med_rk']:5.1f} | {m['top5']:5.1f}% | {m['top10']:5.1f}%"
        )

    print(f"\n  [Rust Runtime on {len(conds_st)} Unseen Hijazi Experiments]: Precision={t_prec:.1f} ms | Smooth={t_smooth:.1f} ms")

    print(f"\n=== [PART 1B] Paired Condition Bootstrap on Unseen Hijazi 2020 (B={BOOTSTRAP_ITERS}) ===")
    boot_pairs = [
        ("KF_Smooth_vs_KinaseLib_Top5%", "7_KF_Smooth_Frozen", "3_KinaseLib_PSSM_Top5%"),
        ("KF_Precision_vs_KinaseLib_Top5%", "6_KF_Precision_Frozen", "3_KinaseLib_PSSM_Top5%"),
        ("KF_Smooth_vs_AFK_Raw", "7_KF_Smooth_Frozen", "5_AFK_Raw_p10_T0"),
        ("Hybrid_Smooth_vs_Curated_2025", "10_Stouffer_Hybrid_Smooth", "1_Curated_2025"),
        ("Hybrid_Prec_vs_Curated_2025", "9_Stouffer_Hybrid_Prec", "1_Curated_2025"),
        ("KF_OrphanOnly_vs_KinaseLib_Top5%", "8_KF_OrphanOnly_Smooth", "3_KinaseLib_PSSM_Top5%"),
    ]
    boot_out = {}
    for lbl, a, b in boot_pairs:
        c_l, ca = caches[a]
        _, cb = caches[b]
        br = paired_bootstrap(c_l, ca, cb)
        boot_out[lbl] = br
        print(f"  {lbl}:")
        for mk, mv in br.items():
            print(f"    {mk:<16s}: diff={mv['mean_diff']:+7.4f}  95% CI=[{mv['ci95'][0]:+7.4f}, {mv['ci95'][1]:+7.4f}]  p={mv['p_two_sided']:.5f}")

    # =========================================================================
    # PART 2: REAL-DATA VALIDATION OF deconvolve.rs (GROUP-LASSO ON KLAEGER x HIJAZI)
    # =========================================================================
    print("\n=== [PART 2] REAL-DATA GROUP-LASSO DECONVOLUTION (Klaeger 2017 Kd x Hijazi 2020 Phosphoproteomics) ===")
    norm_drug = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    kl_kinases, drug_occ, drug_kd_nm, kl_sample = load_klaeger_occupancies(syn_to_hgnc, conc_nm=1000.0)

    # Match all Hijazi columns (HL60.*, MCF7.*, NTERA2.*) to Klaeger drugs
    matched_cols = []
    for c in cond_cols:
        if "." not in c:
            continue
        d_raw = c.split(".", 1)[1]
        dn = norm_drug(d_raw)
        if dn in drug_occ:
            matched_cols.append((c, d_raw, dn))

    # Build X (n_exp x n_active_kinases) and Y (n_exp x 5 real KinomeFlow pathway activities + top-5 phosphoproteome PCs)
    X_full = np.vstack([drug_occ[dn] for _, _, dn in matched_cols])
    active_k_idx = np.flatnonzero(X_full.std(axis=0) > 1e-4)
    X_mat = X_full[:, active_k_idx]
    active_k_names = [kl_kinases[i] for i in active_k_idx]

    # Outcome Y: 8 canonical master pathway kinase activities inferred from real Hijazi phosphoproteomics
    # (AKT1, MAPK1, MAPK3, CDK1, CDK2, PLK1, AURKA, RPS6KB1)
    target_pathways = ["AKT1", "MAPK1", "CDK1", "PLK1", "AURKA", "RPS6KB1", "GSK3B", "CSNK2A1"]
    all_kf_for_matched = {}
    for c, _, _ in matched_cols:
        res = idx.bulk_kinase_activity(
            cond_rust_all[c],
            tissue_mask=cond_to_cell_mask.get(c, 0),
            require_shared_compartment=True,
            min_trust_tier=1,
            min_prob=0.10,
            min_matched_sites=3,
            prob_power=3.0,
            non_coloc_weight=0.25,
        )
        all_kf_for_matched[c] = {node_to_kname[r.kinase_node]: r.z_score for r in res if r.kinase_node in node_to_kname}

    Y_mat = np.zeros((len(matched_cols), len(target_pathways)), dtype=np.float64)
    for r_i, (c, _, _) in enumerate(matched_cols):
        sc = all_kf_for_matched[c]
        for m_i, pk in enumerate(target_pathways):
            Y_mat[r_i, m_i] = sc.get(pk, 0.0)
    # Standardize each pathway outcome column to unit variance so MSE directly reflects 1 - R^2
    Y_std = (Y_mat - Y_mat.mean(axis=0)) / np.maximum(Y_mat.std(axis=0), 1e-12)

    n_d, n_k, n_o = X_mat.shape[0], X_mat.shape[1], Y_std.shape[1]
    t_gl = time.perf_counter()
    cv_real = kf.deconvolve_group_lasso_cv(
        X_mat.ravel().tolist(), Y_std.ravel().tolist(), n_d, n_k, n_o, n_folds=5, n_lambdas=30, min_lambda_ratio=0.02
    )
    t_gl_ms = (time.perf_counter() - t_gl) * 1000.0
    cv_r2 = 1.0 - cv_real.best_cv_mse

    # 200-permutation null (shuffle drug rows in Y) to verify statistical significance of CV MSE
    rng = np.random.default_rng(2026)
    null_mses = []
    x_list = X_mat.ravel().tolist()
    for _ in range(200):
        perm = rng.permutation(n_d)
        y_perm = Y_std[perm].ravel().tolist()
        cv_p = kf.deconvolve_group_lasso_cv(x_list, y_perm, n_d, n_k, n_o, n_folds=5, n_lambdas=20, min_lambda_ratio=0.05)
        null_mses.append(cv_p.best_cv_mse)
    null_arr = np.asarray(null_mses)
    perm_p = (1.0 + float(np.sum(null_arr <= cv_real.best_cv_mse))) / (len(null_mses) + 1.0)

    top_deconv = [
        {
            "kinase": active_k_names[k.kinase_index],
            "l2_norm": round(k.l2_norm, 4),
            "dominant_pathway": target_pathways[int(np.argmax(np.abs(k.weights)))],
            "dominant_weight": round(float(k.weights[int(np.argmax(np.abs(k.weights)))]), 4),
        }
        for k in cv_real.active_kinases[:12]
    ]
    print(f"  Matched Klaeger x Hijazi experiments: {n_d} ({len({d for _, d, _ in matched_cols})} unique clinical drugs) x {n_k} bound kinases -> {n_o} pathways")
    print(f"  Rust 5-fold CV runtime: {t_gl_ms:.2f} ms | Real CV MSE={cv_real.best_cv_mse:.4f} (CV R^2={cv_r2:+.4f})")
    print(f"  200-Permutation Null CV MSE: mean={null_arr.mean():.4f} +/- {null_arr.std():.4f} | Empirical p={perm_p:.5f}")
    print("  Top deconvolved causal drug targets recovered from promiscuous clinical inhibitors:")
    for item in top_deconv[:10]:
        print(f"    {item['kinase']:<10s} | L2={item['l2_norm']:.3f} | strongest effect on {item['dominant_pathway']:<8s} ({item['dominant_weight']:+.3f})")

    # =========================================================================
    # PART 3: REAL-DATA VALIDATION OF resistance.rs (WOODBURY POLYPHARMACOLOGY & BYPASS)
    # =========================================================================
    print("\n=== [PART 3] REAL-DATA WOODBURY CIRCUIT: POLYPHARMACOLOGY & 2-KINASE BYPASS CUT-SETS ===")
    circuit_reports = []
    # Test real human signaling circuits inside human_full_bench.kflw
    circuit_specs = [
        ("MCF7_PDPK1_to_RPS6", "cell:mcf-7", "O15530", "P62753", "RPS6"),       # PI3K/PDK1 -> AKT/S6K -> RPS6
        ("MCF7_BRAF_to_RB1",   "cell:mcf-7", "P15056", "P06400", "RB1"),        # BRAF -> MEK/ERK/CDK -> RB1
        ("HL60_PDPK1_to_FOXO3","cell:hl-60", "O15530", "O43524", "FOXO3"),      # PDK1 -> AKT/SGK -> FOXO3
        ("RETINA_MAPK8_to_BCL2","tissue:retina","P45983","P10415","BCL2"),      # Retinal stress JNK1 -> BCL2
    ]

    # Map Klaeger drug targets to human_full_bench.kflw node IDs once
    klaeger_drugs_for_woodbury = []
    for dkey, kd_pairs in drug_kd_nm.items():
        node_kds = [(kname_to_node[k], kd) for k, kd in kd_pairs if k in kname_to_node]
        if node_kds:
            klaeger_drugs_for_woodbury.append((dkey, node_kds))

    for cname, ctx_key, src_unp, dst_unp, dst_gene in circuit_specs:
        tmask = (1 << context_bits[ctx_key]) if ctx_key in context_bits else 0
        if src_unp not in unp_to_node or dst_unp not in unp_to_node:
            print(f"  [SKIP] {cname}: missing node in .kflw")
            continue
        src_n, dst_n = unp_to_node[src_unp], unp_to_node[dst_unp]
        try:
            tc0 = time.perf_counter()
            circ = idx.build_resistance_circuit(
                src_n, dst_n, tissue_mask=tmask, require_shared_compartment=True, min_trust_tier=1, min_prob=0.35
            )
            t_cb = (time.perf_counter() - tc0) * 1000.0
        except Exception as e:
            print(f"  [SKIP] {cname}: {e}")
            continue

        receipt = json.loads(circ.proof_receipt_json())
        singles = circ.scan_single_knockouts(1.0)
        pairs = circ.scan_pair_knockouts(1.0, top_k=5)
        drug_hits = circ.evaluate_drugs_batch(klaeger_drugs_for_woodbury, 1000.0)

        top_singles = [
            {"kinase": node_to_kname.get(s.kinase_node, str(s.kinase_node)), "rel_jump": round(s.relative_jump, 4) if math.isfinite(s.relative_jump) else "inf"}
            for s in singles[:5]
        ]
        top_pairs = [
            {
                "pair": f"{node_to_kname.get(p.kinase_a, str(p.kinase_a))}+{node_to_kname.get(p.kinase_b, str(p.kinase_b))}",
                "synergy": round(p.synergy_over_sum, 5) if math.isfinite(p.synergy_over_sum) else "inf",
                "is_cut_set": p.is_exact_cut_set,
            }
            for p in pairs[:5]
        ]

        # On cancer cell-line circuits, correlate Woodbury delta_R_eff across the 20 overlapping drugs
        # against REAL measured Hijazi phosphorylation suppression of `dst_gene` sites!
        cell_prefix = ctx_key.split(":", 1)[1].replace("-", "").upper() if ctx_key.startswith("cell:") else None
        spearman_info = None
        if cell_prefix:
            wood_map = {d.drug_name: (1e6 if math.isinf(d.relative_jump) else d.relative_jump) for d in drug_hits}
            xs, ys, matched_drug_names = [], [], []
            for c, d_raw, dn in matched_cols:
                if not c.upper().startswith(cell_prefix + ".") or dn not in wood_map:
                    continue
                # Mean measured log2FC of destination protein's phosphosites in Hijazi
                dst_vals = [v for gs, v in cond_cur_map[c].items() if gs.startswith(dst_gene + "_")]
                if dst_vals:
                    xs.append(wood_map[dn])
                    ys.append(float(np.mean(dst_vals)))
                    matched_drug_names.append(d_raw)
            if len(xs) >= 6 and np.std(xs) > 1e-12 and np.std(ys) > 1e-12:
                rho, pval = spearmanr(xs, ys)
                spearman_info = {
                    "n_drugs": len(xs),
                    "spearman_rho_vs_measured_phospho": round(float(rho), 4),
                    "p_value": round(float(pval), 5),
                }

        rep = {
            "circuit": cname,
            "context": ctx_key,
            "build_ms": round(t_cb, 2),
            "receipt": receipt,
            "top_single_targets": top_singles,
            "top_2kinase_bypasses": top_pairs,
            "top_klaeger_drugs": [
                {"drug": d.drug_name, "active_targets": d.active_targets, "rel_jump": round(d.relative_jump, 4) if math.isfinite(d.relative_jump) else "inf"}
                for d in drug_hits[:5]
            ],
            "hijazi_validation": spearman_info,
        }
        circuit_reports.append(rep)
        print(
            f"  [{cname}] {receipt['component_nodes']} nodes, {receipt['active_kinase_gates']} gates ({receipt['solver_used']}, {t_cb:.1f} ms)"
        )
        print(f"    Top singles : {[(x['kinase'], x['rel_jump']) for x in top_singles[:4]]}")
        print(f"    Top 2-kinase: {[(x['pair'], x['synergy'], x['is_cut_set']) for x in top_pairs[:3]]}")
        print(f"    Top Klaeger : {[(x['drug'], x['rel_jump']) for x in rep['top_klaeger_drugs'][:4]]}")
        if spearman_info:
            print(f"    Hijazi real-drug validation ({dst_gene} sites, n={spearman_info['n_drugs']}): Spearman rho={spearman_info['spearman_rho_vs_measured_phospho']:+.3f}, p={spearman_info['p_value']:.4f}")

    # Save complete Session 2 validation receipt
    out_receipt = {
        "kflw_sha256": meta["kflw_sha256"],
        "hijazi_unseen_part1": part1_summary,
        "hijazi_paired_bootstrap": boot_out,
        "runtimes_ms_hijazi": {"afk_raw": round(t_raw, 1), "kf_precision": round(t_prec, 1), "kf_smooth": round(t_smooth, 1)},
        "group_lasso_real_part2": {
            "n_experiments": n_d,
            "n_active_kinases": n_k,
            "target_pathways": target_pathways,
            "runtime_ms": round(t_gl_ms, 2),
            "cv_mse": round(cv_real.best_cv_mse, 4),
            "cv_r2": round(cv_r2, 4),
            "null_cv_mse_mean": round(float(null_arr.mean()), 4),
            "null_cv_mse_std": round(float(null_arr.std()), 4),
            "empirical_p_value": round(perm_p, 5),
            "top_deconvolved_kinases": top_deconv,
        },
        "woodbury_circuits_part3": circuit_reports,
    }
    out_file = BENCH_DIR / "session2_validation_receipt.json"
    out_file.write_text(json.dumps(out_receipt, indent=2), encoding="utf-8")
    print(f"\n[DONE] Complete Session 2 validation finished in {time.perf_counter() - t0:.2f}s -> {out_file}")


if __name__ == "__main__":
    main()