import json
from pathlib import Path
import polars as pl
from kinomeflow._core import compile_kflw_file

# Update keys if EMBL-EBI bulk export uses slightly different header casing
AFK_COLUMNS = {
    "kinase_uniprot": "kinase_accession",
    "substrate_uniprot": "substrate_accession",
    "site_pos": "unp_residue_number",
    "site_aa": "unp_residue_name",
    "prob": "score",
    "trust_tier": "confidence_classification",
    "site_conf": "site_prediction_confidence",
}

TRUST_MAP = {
    "very low": 0,
    "low": 1,
    "medium": 2,
    "high": 3,
    "very high": 4,
}

COMPARTMENT_BITS = {
    "Nucleoplasm": 0, "Nuclear bodies": 0, "Nucleoli": 0,
    "Cytosol": 1, "Cytoplasmic bodies": 1,
    "Endoplasmic reticulum": 2,
    "Golgi apparatus": 3,
    "Mitochondria": 4,
    "Plasma membrane": 5,
    "Vesicles": 6,
    "Primary cilium": 7, "Centrosome": 7, "Microtubules": 7,
    "Lysosomes": 8,
    "Peroxisomes": 9,
}


def compile_human_kinome(
    afk_path: Path,
    hpa_tissue_tsv: Path,
    hpa_subcell_tsv: Path,
    out_kflw: Path,
    out_dict_json: Path,
    min_prob_store: float = 0.01,
    min_ntpm: float = 1.0,
) -> str:
    # 1. Stream-filter AlphaFold Kinome edges
    scanner = (
        pl.scan_parquet(afk_path)
        if afk_path.suffix == ".parquet"
        else pl.scan_csv(afk_path, separator="\t")
    )

    edges_df = (
        scanner.select([
            pl.col(AFK_COLUMNS["kinase_uniprot"]).alias("kin"),
            pl.col(AFK_COLUMNS["substrate_uniprot"]).alias("sub"),
            pl.col(AFK_COLUMNS["site_pos"]).cast(pl.UInt16).alias("pos"),
            pl.col(AFK_COLUMNS["site_aa"]).str.slice(0, 1).alias("aa"),
            pl.col(AFK_COLUMNS["prob"]).cast(pl.Float32).alias("prob"),
            pl.col(AFK_COLUMNS["trust_tier"])
            .str.strip_chars()
            .str.to_lowercase()
            .replace_strict(TRUST_MAP, default=0)
            .cast(pl.UInt8)
            .alias("tier"),
            (pl.col(AFK_COLUMNS["site_conf"]).cast(pl.Float32) * 100.0)
            .round(0)
            .clip(0, 65535)
            .cast(pl.UInt16)
            .alias("conf_x100"),
        ])
        .filter(pl.col("prob") >= min_prob_store)
        .collect(streaming=True)
    )

    # 2. Build deterministic UniProt -> dense u32 dictionary
    all_prots = sorted(
        set(edges_df["kin"].to_list()) | set(edges_df["sub"].to_list())
    )
    kinase_set = set(edges_df["kin"].unique().to_list())
    prot_to_id = {u: i for i, u in enumerate(all_prots)}

    # 3. Encode top 64 human tissues from HPA into u64 bitmasks
    hpa_t = pl.read_csv(hpa_tissue_tsv, separator="\t")
    tissues = sorted(hpa_t["Tissue"].unique().to_list())[:64]
    tissue_bit = {t: (1 << i) for i, t in enumerate(tissues)}
    tissue_masks = {u: 0 for u in all_prots}

    for row in hpa_t.filter(pl.col("nTPM") >= min_ntpm).iter_rows(named=True):
        u = row.get("UniProt") or row.get("Gene")
        if u in tissue_masks and row["Tissue"] in tissue_bit:
            tissue_masks[u] |= tissue_bit[row["Tissue"]]

    # 4. Encode subcellular compartments from HPA into u16 bitmasks
    hpa_l = pl.read_csv(hpa_subcell_tsv, separator="\t")
    loc_masks = {u: 0 for u in all_prots}
    for row in hpa_l.iter_rows(named=True):
        u = row.get("UniProt") or row.get("Gene")
        if u in loc_masks and row.get("Main location"):
            for loc in str(row["Main location"]).split(";"):
                if loc.strip() in COMPARTMENT_BITS:
                    loc_masks[u] |= 1 << COMPARTMENT_BITS[loc.strip()]

    nodes_payload = [
        (
            tissue_masks[u],
            loc_masks[u] or 0xFFFF,  # fallback all-compartments if unannotated
            1 if u in kinase_set else 0,
            i,
        )
        for i, u in enumerate(all_prots)
    ]

    # 5. Sort edges into strict CSR order by source kinase ID
    edges_df = (
        edges_df.with_columns([
            pl.col("kin").replace_strict(prot_to_id).cast(pl.UInt32).alias("src_id"),
            pl.col("sub").replace_strict(prot_to_id).cast(pl.UInt32).alias("dst_id"),
        ])
        .sort(["src_id", "dst_id", "pos"])
    )

    n_nodes = len(all_prots)
    counts = [0] * n_nodes
    packed_edges = []
    for src_id, dst_id, prob, pos, aa, tier, conf_x100 in edges_df.select(
        ["src_id", "dst_id", "prob", "pos", "aa", "tier", "conf_x100"]
    ).iter_rows():
        counts[src_id] += 1
        packed_edges.append((dst_id, float(prob), int(pos), ord(aa), int(tier), 0, 1, int(conf_x100)))

    row_ptr = [0]
    acc = 0
    for c in counts:
        acc += c
        row_ptr.append(acc)

    sha256_hex = compile_kflw_file(str(out_kflw), nodes_payload, row_ptr, packed_edges)

    out_dict_json.write_text(
        json.dumps(
            {
                "kflw_sha256": sha256_hex,
                "tissue_bits": {t: i for i, t in enumerate(tissues)},
                "compartment_bits": COMPARTMENT_BITS,
                "uniprot_to_node": prot_to_id,
            },
            indent=2,
        )
    )
    return sha256_hex