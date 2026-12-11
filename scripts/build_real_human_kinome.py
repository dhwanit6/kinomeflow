import asyncio
import csv
import io
import json
import time
import urllib.request
import zipfile
from pathlib import Path

import httpx
import openpyxl
import polars as pl
import kinomeflow as kf

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
CACHE_DIR = ROOT / "data" / "cache"
PROC_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

UA = {"User-Agent": "KinomeFlow-Benchmark/0.1", "Accept": "application/json"}
AFK_BASE = "https://alphafold.ebi.ac.uk/api"

TRUST_MAP = {
    "very low": 0,
    "low": 1,
    "medium": 2,
    "high": 3,
    "very high": 4,
}

COMPARTMENT_BITS = {
    "Nucleoplasm": 0, "Nucleoli": 0, "Nucleoli fibrillar center": 0,
    "Nucleoli rim": 0, "Nuclear bodies": 0, "Nuclear speckles": 0,
    "Nuclear membrane": 0, "Kinetochore": 0, "Mitotic chromosome": 0,
    "Cytosol": 1, "Cytoplasmic bodies": 1, "Rods & Rings": 1,
    "Aggresome": 1, "Midbody": 1, "Midbody ring": 1, "Cleavage furrow": 1,
    "Endoplasmic reticulum": 2,
    "Golgi apparatus": 3,
    "Mitochondria": 4,
    "Plasma membrane": 5, "Cell Junctions": 5, "Focal adhesion sites": 5,
    "Vesicles": 6, "Endosomes": 6, "Lysosomes": 6, "Peroxisomes": 6,
    "Lipid droplets": 6,
    "Centrosome": 7, "Centriolar satellite": 7, "Primary cilium": 7,
    "Basal body": 7, "Microtubules": 7, "Mitotic spindle": 7,
    "Cytokinetic bridge": 7, "Microtubule ends": 7,
    "Actin filaments": 7, "Intermediate filaments": 7,
}


def ensure_celline_hpa() -> Path:
    dest = RAW_DIR / "hpa_rna_celline.tsv.zip"
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    url = "https://www.proteinatlas.org/download/tsv/rna_celline.tsv.zip"
    print(f"[FETCH ] {dest.name} <- {url}")
    req = urllib.request.Request(url, headers={"User-Agent": UA["User-Agent"]})
    tmp = dest.with_suffix(".zip.part")
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 18):
            f.write(chunk)
    tmp.replace(dest)
    print(f"[SAVED ] {dest.name} ({dest.stat().st_size / (1024**2):.2f} MB)")
    return dest


def load_hpa_mappings() -> tuple[dict[str, str], dict[str, str], dict[str, list[str]], dict[str, int]]:
    ensg_to_unp: dict[str, str] = {}
    gene_to_unp: dict[str, str] = {}
    unp_to_ensg: dict[str, list[str]] = {}

    with zipfile.ZipFile(RAW_DIR / "hpa_proteinatlas.tsv.zip") as zf:
        with zf.open(zf.namelist()[0]) as raw:
            reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8", errors="replace"), delimiter="\t")
            for row in reader:
                ensg = (row.get("Ensembl") or "").strip()
                gene = (row.get("Gene") or "").strip()
                unp_raw = (row.get("Uniprot") or "").strip()
                if not unp_raw:
                    continue
                unps = [u.strip() for u in unp_raw.split(",") if u.strip()]
                if not unps:
                    continue
                primary = unps[0]
                if ensg:
                    ensg_to_unp[ensg] = primary
                    for u in unps:
                        unp_to_ensg.setdefault(u, []).append(ensg)
                if gene and gene not in gene_to_unp:
                    gene_to_unp[gene] = primary

    ensg_to_loc: dict[str, int] = {}
    with zipfile.ZipFile(RAW_DIR / "hpa_subcellular_location.tsv.zip") as zf:
        with zf.open(zf.namelist()[0]) as raw:
            reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8", errors="replace"), delimiter="\t")
            for row in reader:
                ensg = (row.get("Gene") or "").strip()
                rel = (row.get("Reliability") or "").strip()
                if not ensg or rel == "Uncertain":
                    continue
                mask = 0
                for col in ("Main location", "Additional location"):
                    val = (row.get(col) or "").strip()
                    if not val:
                        continue
                    for loc in val.split(";"):
                        loc_c = loc.strip()
                        if loc_c in COMPARTMENT_BITS:
                            mask |= 1 << COMPARTMENT_BITS[loc_c]
                if mask > 0:
                    ensg_to_loc[ensg] = ensg_to_loc.get(ensg, 0) | mask

    return ensg_to_unp, gene_to_unp, unp_to_ensg, ensg_to_loc


def load_hpa_tissue_masks(celline_zip: Path) -> tuple[dict[str, int], dict[str, int]]:
    selected_tissues = [
        "retina", "cerebral cortex", "cerebellum", "liver", "heart muscle",
        "kidney", "lung", "breast", "colon", "prostate", "ovary", "pancreas",
        "skin", "bone marrow", "lymph node", "spleen", "thymus", "thyroid gland",
        "adrenal gland", "skeletal muscle", "smooth muscle", "stomach",
        "small intestine", "testis", "placenta", "urinary bladder", "esophagus",
        "salivary gland", "pituitary gland", "gallbladder", "endometrium", "adipose tissue",
    ]
    tissue_bit = {t: i for i, t in enumerate(selected_tissues)}

    priority_lines = {
        "hela", "mcf-7", "mda-mb-231", "jurkat", "hl-60", "k-562", "hek293",
        "a-431", "a549", "u-2 os", "u-251 mg", "u-87 mg", "hepg2", "ht-29",
        "hct 116", "pc-3", "sh-sy5y", "sk-br-3", "t-47d", "thp-1", "raji",
        "molt-4", "caco-2", "hacat", "bj", "hpaec", "huv-ec-c",
        "ntera-2", "sk-mel-30", "siha", "rpmi-8226", "ln-cap",
    }
    seen_lines: dict[str, int] = {}
    next_bit = 32
    ensg_mask: dict[str, int] = {}

    with zipfile.ZipFile(RAW_DIR / "hpa_rna_tissue_consensus.tsv.zip") as zf:
        with zf.open(zf.namelist()[0]) as raw:
            reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8", errors="replace"), delimiter="\t")
            for row in reader:
                t = (row.get("Tissue") or "").strip().lower()
                if t not in tissue_bit:
                    continue
                try:
                    ntpm = float(row.get("nTPM") or "0")
                except ValueError:
                    continue
                if ntpm >= 1.0:
                    ensg = row["Gene"].strip()
                    ensg_mask[ensg] = ensg_mask.get(ensg, 0) | (1 << tissue_bit[t])

    with zipfile.ZipFile(celline_zip) as zf:
        with zf.open(zf.namelist()[0]) as raw:
            reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8", errors="replace"), delimiter="\t")
            for row in reader:
                cell = (row.get("Cell line") or "").strip().lower()
                if cell not in seen_lines:
                    if cell in priority_lines and next_bit < 64:
                        seen_lines[cell] = next_bit
                        next_bit += 1
                    else:
                        continue
                try:
                    ntpm = float(row.get("nTPM") or "0")
                except ValueError:
                    continue
                if ntpm >= 1.0:
                    ensg = row["Gene"].strip()
                    ensg_mask[ensg] = ensg_mask.get(ensg, 0) | (1 << seen_lines[cell])

    bit_dict = {f"tissue:{k}": v for k, v in tissue_bit.items()}
    bit_dict.update({f"cell:{k}": v for k, v in seen_lines.items()})
    return ensg_mask, bit_dict


def get_active_benchmark_uniprots(ensg_to_unp: dict[str, str], gene_to_unp: dict[str, str]) -> set[str]:
    """Loads cached Parquet tables and returns ONLY proteins with active S/T fold-changes in benchmark conditions."""
    sites_pq = PROC_DIR / "zen_sites.parquet"
    fc_pq = PROC_DIR / "zen_fc.parquet"
    pairs_pq = PROC_DIR / "zen_pairs.parquet"
    conds_pq = PROC_DIR / "zen_conditions.parquet"

    if not (sites_pq.exists() and fc_pq.exists() and pairs_pq.exists() and conds_pq.exists()):
        print("[PARSE ] Converting Zenodo 5645208 Excel files to fast Parquet...")
        wb_b = openpyxl.load_workbook(RAW_DIR / "zenodo_benchmark_data.xlsx", read_only=True, data_only=True)
        for sheet, out_pq in (("KinaseConditionPairs", pairs_pq), ("Conditions", conds_pq)):
            rows = list(wb_b[sheet].iter_rows(values_only=True))
            hdr = [str(c) for c in rows[0]]
            data = {h: [str(r[i]) if r[i] is not None else "" for r in rows[1:]] for i, h in enumerate(hdr)}
            pl.DataFrame(data).write_parquet(out_pq)
        wb_b.close()

        wb_a = openpyxl.load_workbook(RAW_DIR / "zenodo_annotations.xlsx", read_only=True, data_only=True)
        s_rows = list(wb_a["Phosphosites"].iter_rows(values_only=True))
        s_hdr = [str(c) for c in s_rows[0]]
        sites_df = pl.DataFrame(
            {h: [str(r[i]) if r[i] is not None else "" for r in s_rows[1:]] for i, h in enumerate(s_hdr)}
        )
        unp_list = [
            ensg_to_unp.get(ensg) or gene_to_unp.get(gname) or ""
            for ensg, gname in zip(sites_df["ensg"].to_list(), sites_df["gene_name"].to_list())
        ]
        sites_df = sites_df.with_columns(pl.Series("uniprot", unp_list))
        sites_df.write_parquet(sites_pq)

        f_rows = list(wb_a["Foldchanges"].iter_rows(values_only=True))
        f_hdr = [str(c) for c in f_rows[0]]
        f_cols: dict[str, list[float | None]] = {h: [] for h in f_hdr}
        for r in f_rows[1:]:
            for i, h in enumerate(f_hdr):
                v = r[i]
                if v is None or v == "NA" or v == "":
                    f_cols[h].append(None)
                else:
                    try:
                        f_cols[h].append(float(v))
                    except ValueError:
                        f_cols[h].append(None)
        pl.DataFrame(f_cols).write_parquet(fc_pq)
        wb_a.close()

    sites_df = pl.read_parquet(sites_pq)
    fc_df = pl.read_parquet(fc_pq)
    pairs_df = pl.read_parquet(pairs_pq)

    valid_conds = sorted({c.strip() for c in pairs_df["Condition"].to_list()} & set(fc_df.columns))
    has_fc = fc_df.select(pl.any_horizontal([pl.col(c).is_not_null() for c in valid_conds]).alias("ok"))["ok"]

    active_df = sites_df.with_columns(has_fc).filter(
        pl.col("ok") & pl.col("residues").is_in(["S", "T"]) & (pl.col("uniprot") != "")
    )
    unps = set(active_df["uniprot"].to_list())
    unps.update({"Q96NR8", "O15078"})  # RDH12 & CEP290
    print(
        f"[FILTER] Active S/T benchmark rows: {active_df.height:,}/{sites_df.height:,} "
        f"-> {len(unps):,} unique UniProt proteins across {len(valid_conds)} conditions."
    )
    return unps


async def fetch_afk_async(target_uniprots: set[str], concurrency: int = 16) -> Path:
    cache_file = CACHE_DIR / "afk_annotations_benchmark.jsonl"
    done: set[str] = set()
    if cache_file.exists():
        with open(cache_file, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if "acc" in rec:
                        done.add(rec["acc"])
                except json.JSONDecodeError:
                    continue

    todo = sorted(target_uniprots - done)
    print(f"[AFK   ] Cache has {len(done):,} proteins; {len(todo):,} remaining to fetch (HTTP/2 async, {concurrency} workers).")
    if not todo:
        return cache_file

    queue: asyncio.Queue[str] = asyncio.Queue()
    for acc in todo:
        queue.put_nowait(acc)

    stats = {"ok": 0, "not_found": 0, "retries": 0, "failed": 0, "written": 0}
    failed_accs: list[str] = []
    t0 = time.perf_counter()

    limits = httpx.Limits(max_connections=concurrency + 4, max_keepalive_connections=concurrency + 4)
    timeout = httpx.Timeout(connect=10.0, read=15.0, write=10.0, pool=15.0)

    with open(cache_file, "a", encoding="utf-8") as out:
        async with httpx.AsyncClient(
            base_url=AFK_BASE,
            headers=UA,
            http2=True,
            limits=limits,
            timeout=timeout,
        ) as client:

            async def worker() -> None:
                while True:
                    try:
                        acc = queue.get_nowait()
                    except asyncio.QueueEmpty:
                        return

                    saved = False
                    for attempt in range(4):
                        try:
                            resp = await client.get(f"/kinase-annotations/{acc}")
                            if resp.status_code == 200:
                                payload = resp.json().get("results", [])
                                out.write(
                                    json.dumps({"acc": acc, "status": 200, "results": payload}, separators=(",", ":"))
                                    + "\n"
                                )
                                stats["ok"] += 1
                                stats["written"] += 1
                                saved = True
                                break
                            elif resp.status_code == 404:
                                out.write(
                                    json.dumps({"acc": acc, "status": 404, "results": []}, separators=(",", ":"))
                                    + "\n"
                                )
                                stats["not_found"] += 1
                                stats["written"] += 1
                                saved = True
                                break
                            elif resp.status_code in (429, 500, 502, 503, 504):
                                stats["retries"] += 1
                                await asyncio.sleep(min(8.0, 0.8 * (2**attempt)))
                            else:
                                stats["retries"] += 1
                                await asyncio.sleep(0.5)
                        except (httpx.TimeoutException, httpx.TransportError):
                            stats["retries"] += 1
                            await asyncio.sleep(min(6.0, 0.6 * (2**attempt)))

                    if not saved:
                        # Do NOT poison cache with fake empty list on transient network failure
                        stats["failed"] += 1
                        failed_accs.append(acc)

                    processed = stats["written"] + stats["failed"]
                    if processed % 50 == 0 or processed == len(todo):
                        out.flush()
                        elapsed = time.perf_counter() - t0
                        rate = processed / max(elapsed, 1e-3)
                        eta = (len(todo) - processed) / max(rate, 1e-3)
                        print(
                            f"  [AFK {processed:5d}/{len(todo):5d}] {rate:5.1f} prot/s | "
                            f"200:{stats['ok']} 404:{stats['not_found']} retry:{stats['retries']} fail:{stats['failed']} | "
                            f"ETA {eta:5.1f}s",
                            flush=True,
                        )
                    queue.task_done()

            workers = [asyncio.create_task(worker()) for _ in range(concurrency)]
            await asyncio.gather(*workers)
            out.flush()

    if failed_accs:
        print(
            f"[WARN  ] {len(failed_accs)} proteins had transient errors and were NOT cached. "
            "Re-run script once to retry only those."
        )
    return cache_file


def compile_real_kflw(
    cache_file: Path,
    unp_to_ensg: dict[str, list[str]],
    ensg_to_loc: dict[str, int],
    ensg_to_tissue: dict[str, int],
    bit_dict: dict[str, int],
    min_prob_store: float = 0.02,
) -> None:
    print("[BUILD ] Compiling real human AlphaFold Kinome + HPA context into zero-copy .kflw...")
    edges_by_src: dict[str, list[tuple[str, float, int, int, int, int]]] = {}
    kinase_acc_to_name: dict[str, str] = {}
    all_prots: set[str] = set()
    seen_accs: set[str] = set()
    total_sites = 0

    with open(cache_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            sub_acc = rec.get("acc")
            if not sub_acc or sub_acc in seen_accs:
                continue
            seen_accs.add(sub_acc)
            results = rec.get("results") or []
            if not results:
                continue
            all_prots.add(sub_acc)
            for s in results:
                total_sites += 1
                pos = int(s.get("unp_residue_number") or 0)
                aa = (s.get("unp_residue_name") or "S")[:1].upper()
                if pos <= 0 or pos > 65535 or aa not in ("S", "T", "Y"):
                    continue
                cls = (s.get("confidence_classification") or "very low").strip().lower()
                tier = TRUST_MAP.get(cls, 0)
                conf_x100 = int(round(float(s.get("site_prediction_confidence") or 0.0) * 100.0))
                conf_x100 = max(0, min(65535, conf_x100))

                for k in s.get("kinases") or []:
                    score = float(k.get("score") or 0.0)
                    if score < min_prob_store:
                        continue
                    k_acc = (k.get("kinase_accession") or "").strip()
                    k_name = (k.get("kinase_name") or "").strip()
                    if not k_acc:
                        continue
                    all_prots.add(k_acc)
                    if k_name:
                        kinase_acc_to_name[k_acc] = k_name
                    edges_by_src.setdefault(k_acc, []).append(
                        (sub_acc, score, pos, ord(aa), tier, conf_x100)
                    )

    sorted_prots = sorted(all_prots)
    prot_to_id = {u: i for i, u in enumerate(sorted_prots)}
    kinase_set = set(edges_by_src.keys())

    nodes_payload = []
    annotated_loc_count = 0
    for i, u in enumerate(sorted_prots):
        ensgs = unp_to_ensg.get(u, [])
        t_mask = 0
        l_mask = 0
        for e in ensgs:
            t_mask |= ensg_to_tissue.get(e, 0)
            l_mask |= ensg_to_loc.get(e, 0)
        if l_mask > 0:
            annotated_loc_count += 1
        else:
            l_mask = 0xFFFF
        flags = 1 if u in kinase_set else 0
        nodes_payload.append((t_mask, l_mask, flags, i))

    row_ptr = [0]
    packed_edges = []
    for u in sorted_prots:
        raw_e = edges_by_src.get(u)
        if raw_e:
            raw_e.sort(key=lambda x: (prot_to_id[x[0]], x[2]))
            for sub_acc, score, pos, aa_ord, tier, conf_x100 in raw_e:
                packed_edges.append(
                    (prot_to_id[sub_acc], score, pos, aa_ord, tier, 0, 1, conf_x100)
                )
        row_ptr.append(len(packed_edges))

    out_kflw = PROC_DIR / "human_benchmark.kflw"
    out_dict = PROC_DIR / "human_benchmark_dict.json"
    sha = kf.compile_kflw_file(str(out_kflw), nodes_payload, row_ptr, packed_edges)

    out_dict.write_text(
        json.dumps(
            {
                "kflw_sha256": sha,
                "num_nodes": len(sorted_prots),
                "num_kinases": len(kinase_set),
                "num_edges": len(packed_edges),
                "total_afk_sites": total_sites,
                "hpa_loc_annotated_nodes": annotated_loc_count,
                "context_bits": bit_dict,
                "compartment_bits": COMPARTMENT_BITS,
                "uniprot_to_node": prot_to_id,
                "kinase_acc_to_name": kinase_acc_to_name,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    mb = out_kflw.stat().st_size / (1024 * 1024)
    print(f"[DONE  ] Built {out_kflw.name} ({mb:.2f} MB, sha={sha[:12]}...)")
    print(
        f"         {len(sorted_prots):,} proteins ({len(kinase_set)} Ser/Thr kinases, "
        f"{annotated_loc_count:,} HPA ICC localized) | {len(packed_edges):,} edges across {total_sites:,} sites."
    )


def main() -> None:
    celline_zip = ensure_celline_hpa()
    ensg_to_unp, gene_to_unp, unp_to_ensg, ensg_to_loc = load_hpa_mappings()
    ensg_to_tissue, bit_dict = load_hpa_tissue_masks(celline_zip)
    target_unps = get_active_benchmark_uniprots(ensg_to_unp, gene_to_unp)
    cache_file = asyncio.run(fetch_afk_async(target_unps, concurrency=16))
    compile_real_kflw(cache_file, unp_to_ensg, ensg_to_loc, ensg_to_tissue, bit_dict)


if __name__ == "__main__":
    main()