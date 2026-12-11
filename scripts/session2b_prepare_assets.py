import asyncio
import csv
import gzip
import io
import json
import re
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
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

UA = {"User-Agent": "KinomeFlow-Benchmark/0.1", "Accept": "application/json"}
AFK_BASE = "https://alphafold.ebi.ac.uk/api"

EXTRA_DOWNLOADS = {
    "johnson2023_pssm.xlsx": "https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-022-05575-3/MediaObjects/41586_2022_5575_MOESM4_ESM.xlsx",
    "klaeger_matrix.csv": "https://raw.githubusercontent.com/polinavino/kinase-selectivity-definitions/master/klaeger_matrix.csv",
    "anastassiadis_matrix.csv": "https://raw.githubusercontent.com/polinavino/kinase-selectivity-definitions/master/anastassiadis_matrix.csv",
    "human_swissprot.fasta.gz": "https://rest.uniprot.org/uniprotkb/stream?compressed=true&format=fasta&query=%28reviewed%3Atrue%29+AND+%28organism_id%3A9606%29",
}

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


def download_cached(filename: str, url: str) -> Path:
    dest = RAW_DIR / filename
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [CACHED] {filename:<28s} ({dest.stat().st_size / (1024**2):6.2f} MB)")
        return dest
    print(f"  [FETCH ] {filename:<28s} <- {url[:75]}...")
    req = urllib.request.Request(url, headers={"User-Agent": UA["User-Agent"]})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 18):
            f.write(chunk)
    tmp.replace(dest)
    print(f"  [SAVED ] {filename:<28s} ({dest.stat().st_size / (1024**2):6.2f} MB)")
    return dest


def load_hpa_full() -> tuple[dict[str, str], dict[str, str], dict[str, list[str]], dict[str, int], dict[str, int], dict[str, int]]:
    gene_to_unp: dict[str, str] = {}
    syn_to_unp: dict[str, str] = {}
    unp_to_ensg: dict[str, list[str]] = {}
    unp_to_gene: dict[str, str] = {}

    with zipfile.ZipFile(RAW_DIR / "hpa_proteinatlas.tsv.zip") as zf:
        with zf.open(zf.namelist()[0]) as raw:
            for row in csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8", errors="replace"), delimiter="\t"):
                ensg = (row.get("Ensembl") or "").strip()
                gene = (row.get("Gene") or "").strip().upper()
                unp_raw = (row.get("Uniprot") or "").strip()
                if not unp_raw:
                    continue
                unps = [u.strip() for u in unp_raw.split(",") if u.strip()]
                if not unps:
                    continue
                primary = unps[0]
                if gene:
                    gene_to_unp.setdefault(gene, primary)
                    unp_to_gene.setdefault(primary, gene)
                if ensg:
                    for u in unps:
                        unp_to_ensg.setdefault(u, []).append(ensg)
                syns = (row.get("Gene synonym") or "").strip()
                if syns:
                    for s in syns.split(","):
                        sc = s.strip().upper()
                        if sc:
                            syn_to_unp.setdefault(sc, primary)

    # Merge synonyms only where primary HGNC symbol is absent
    for s, u in syn_to_unp.items():
        gene_to_unp.setdefault(s, u)

    ensg_to_loc: dict[str, int] = {}
    with zipfile.ZipFile(RAW_DIR / "hpa_subcellular_location.tsv.zip") as zf:
        with zf.open(zf.namelist()[0]) as raw:
            for row in csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8", errors="replace"), delimiter="\t"):
                ensg = (row.get("Gene") or "").strip()
                if not ensg or (row.get("Reliability") or "").strip() == "Uncertain":
                    continue
                mask = 0
                for col in ("Main location", "Additional location"):
                    for loc in (row.get(col) or "").split(";"):
                        lc = loc.strip()
                        if lc in COMPARTMENT_BITS:
                            mask |= 1 << COMPARTMENT_BITS[lc]
                if mask > 0:
                    ensg_to_loc[ensg] = ensg_to_loc.get(ensg, 0) | mask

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
    ensg_tissue: dict[str, int] = {}

    with zipfile.ZipFile(RAW_DIR / "hpa_rna_tissue_consensus.tsv.zip") as zf:
        with zf.open(zf.namelist()[0]) as raw:
            for row in csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8", errors="replace"), delimiter="\t"):
                t = (row.get("Tissue") or "").strip().lower()
                if t not in tissue_bit:
                    continue
                try:
                    if float(row.get("nTPM") or "0") >= 1.0:
                        e = row["Gene"].strip()
                        ensg_tissue[e] = ensg_tissue.get(e, 0) | (1 << tissue_bit[t])
                except ValueError:
                    pass

    with zipfile.ZipFile(RAW_DIR / "hpa_rna_celline.tsv.zip") as zf:
        with zf.open(zf.namelist()[0]) as raw:
            for row in csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8", errors="replace"), delimiter="\t"):
                cell = (row.get("Cell line") or "").strip().lower()
                if cell not in seen_lines:
                    if cell in priority_lines and next_bit < 64:
                        seen_lines[cell] = next_bit
                        next_bit += 1
                    else:
                        continue
                try:
                    if float(row.get("nTPM") or "0") >= 1.0:
                        e = row["Gene"].strip()
                        ensg_tissue[e] = ensg_tissue.get(e, 0) | (1 << seen_lines[cell])
                except ValueError:
                    pass

    bit_dict = {f"tissue:{k}": v for k, v in tissue_bit.items()}
    bit_dict.update({f"cell:{k}": v for k, v in seen_lines.items()})
    return gene_to_unp, unp_to_gene, unp_to_ensg, ensg_to_loc, ensg_tissue, bit_dict


def extract_hijazi_uniprots(gene_to_unp: dict[str, str]) -> set[str]:
    unps: set[str] = set()
    total_st = 0
    mapped_st = 0
    with open(RAW_DIR / "bkin_hijazi_data.csv", encoding="utf-8") as f:
        reader = csv.reader(f)
        _ = next(reader)
        for row in reader:
            if not row:
                continue
            parts = row[0].split("|")
            gene = (parts[1] if len(parts) >= 2 else parts[0].split("_")[0]).strip().upper()
            site = (parts[2] if len(parts) >= 3 else (parts[0].split("_")[1] if "_" in parts[0] else "")).strip().upper()
            if not site or site[0] not in ("S", "T"):
                continue
            total_st += 1
            u = gene_to_unp.get(gene)
            if u:
                unps.add(u)
                mapped_st += 1
    print(f"[HIJAZI] Mapped {mapped_st:,}/{total_st:,} ({100.0*mapped_st/max(total_st,1):.1f}%) S/T rows -> {len(unps):,} unique UniProt proteins.")
    return unps


async def fetch_delta_afk(target_uniprots: set[str], concurrency: int = 16) -> Path:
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
    print(f"[AFK   ] Cache has {len(done):,} proteins; fetching ONLY {len(todo):,} Hijazi delta proteins (HTTP/2 async)...")
    if not todo:
        return cache_file

    queue: asyncio.Queue[str] = asyncio.Queue()
    for acc in todo:
        queue.put_nowait(acc)

    stats = {"ok": 0, "not_found": 0, "retries": 0, "failed": 0, "written": 0}
    t0 = time.perf_counter()
    limits = httpx.Limits(max_connections=concurrency + 4, max_keepalive_connections=concurrency + 4)
    timeout = httpx.Timeout(connect=10.0, read=15.0, write=10.0, pool=15.0)

    with open(cache_file, "a", encoding="utf-8") as out:
        async with httpx.AsyncClient(base_url=AFK_BASE, headers=UA, http2=True, limits=limits, timeout=timeout) as client:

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
                                out.write(json.dumps({"acc": acc, "status": 200, "results": payload}, separators=(",", ":")) + "\n")
                                stats["ok"] += 1
                                stats["written"] += 1
                                saved = True
                                break
                            elif resp.status_code == 404:
                                out.write(json.dumps({"acc": acc, "status": 404, "results": []}, separators=(",", ":")) + "\n")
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
                        stats["failed"] += 1
                    proc = stats["written"] + stats["failed"]
                    if proc % 50 == 0 or proc == len(todo):
                        out.flush()
                        rate = proc / max(time.perf_counter() - t0, 1e-3)
                        eta = (len(todo) - proc) / max(rate, 1e-3)
                        print(
                            f"  [AFK {proc:5d}/{len(todo):5d}] {rate:5.1f} prot/s | "
                            f"200:{stats['ok']} 404:{stats['not_found']} retry:{stats['retries']} fail:{stats['failed']} | ETA {eta:4.1f}s",
                            flush=True,
                        )
                    queue.task_done()

            await asyncio.gather(*[asyncio.create_task(worker()) for _ in range(concurrency)])
            out.flush()
    return cache_file


def compile_unified_kflw(
    cache_file: Path,
    unp_to_gene: dict[str, str],
    unp_to_ensg: dict[str, list[str]],
    ensg_to_loc: dict[str, int],
    ensg_to_tissue: dict[str, int],
    bit_dict: dict[str, int],
    min_prob_store: float = 0.02,
) -> None:
    print("[BUILD ] Compiling unified human_full_bench.kflw (Hernandez + Hijazi + RDH12/CEP290)...")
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
                conf_x100 = max(0, min(65535, int(round(float(s.get("site_prediction_confidence") or 0.0) * 100.0))))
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
                    edges_by_src.setdefault(k_acc, []).append((sub_acc, score, pos, ord(aa), tier, conf_x100))

    sorted_prots = sorted(all_prots)
    prot_to_id = {u: i for i, u in enumerate(sorted_prots)}
    kinase_set = set(edges_by_src.keys())

    nodes_payload = []
    annotated_loc = 0
    for i, u in enumerate(sorted_prots):
        t_mask = 0
        l_mask = 0
        for e in unp_to_ensg.get(u, []):
            t_mask |= ensg_to_tissue.get(e, 0)
            l_mask |= ensg_to_loc.get(e, 0)
        if l_mask > 0:
            annotated_loc += 1
        else:
            l_mask = 0xFFFF
        nodes_payload.append((t_mask, l_mask, 1 if u in kinase_set else 0, i))

    row_ptr = [0]
    packed_edges = []
    for u in sorted_prots:
        raw_e = edges_by_src.get(u)
        if raw_e:
            raw_e.sort(key=lambda x: (prot_to_id[x[0]], x[2]))
            for sub_acc, score, pos, aa_ord, tier, conf_x100 in raw_e:
                packed_edges.append((prot_to_id[sub_acc], score, pos, aa_ord, tier, 0, 1, conf_x100))
        row_ptr.append(len(packed_edges))

    out_kflw = PROC_DIR / "human_full_bench.kflw"
    out_dict = PROC_DIR / "human_full_bench_dict.json"
    sha = kf.compile_kflw_file(str(out_kflw), nodes_payload, row_ptr, packed_edges)
    out_dict.write_text(
        json.dumps(
            {
                "kflw_sha256": sha,
                "num_nodes": len(sorted_prots),
                "num_kinases": len(kinase_set),
                "num_edges": len(packed_edges),
                "total_afk_sites": total_sites,
                "hpa_loc_annotated_nodes": annotated_loc,
                "context_bits": bit_dict,
                "compartment_bits": COMPARTMENT_BITS,
                "uniprot_to_node": prot_to_id,
                "uniprot_to_gene": {u: unp_to_gene.get(u, "") for u in sorted_prots},
                "kinase_acc_to_name": kinase_acc_to_name,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"[DONE  ] Built {out_kflw.name} ({out_kflw.stat().st_size / (1024**2):.2f} MB, sha={sha[:12]}...) | "
        f"{len(sorted_prots):,} proteins ({len(kinase_set)} kinases) | {len(packed_edges):,} edges."
    )


def inspect_pssm_and_drugs() -> None:
    print("\n=== [INSPECT 1] Johnson et al. 2023 PSSM Workbook ===")
    wb = openpyxl.load_workbook(RAW_DIR / "johnson2023_pssm.xlsx", read_only=True, data_only=True)
    print("  Sheets:", wb.sheetnames)
    for sh in wb.sheetnames[:3]:
        ws = wb[sh]
        print(f"  [{sh}] nrows~{ws.max_row}, ncols~{ws.max_column}")
        for idx, r in enumerate(ws.iter_rows(values_only=True)):
            print(f"    r{idx}: {[str(c)[:22] if c is not None else '' for c in r[:10]]}")
            if idx >= 2:
                break
    wb.close()

    print("\n=== [INSPECT 2] Drug Overlap: Hijazi 2020 vs Klaeger 2017 & Anastassiadis 2011 ===")
    norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    with open(RAW_DIR / "bkin_hijazi_meta.csv", encoding="utf-8") as f:
        hij_drugs = sorted({r["drug"].strip() for r in csv.DictReader(f) if r.get("drug")})
    with open(RAW_DIR / "bkin_hijazi_data.csv", encoding="utf-8") as f:
        hdr = next(csv.reader(f))
        hij_all_cols = sorted({c.split(".", 1)[1] for c in hdr[1:] if "." in c})

    for fn in ("klaeger_matrix.csv", "anastassiadis_matrix.csv"):
        with open(RAW_DIR / fn, encoding="utf-8") as f:
            reader = csv.reader(f)
            cols = next(reader)
            rows = [r[0] for r in reader if r]
        mat_map = {norm(d): d for d in rows}
        hit_meta = [d for d in hij_drugs if norm(d) in mat_map]
        hit_all = [d for d in hij_all_cols if norm(d) in mat_map]
        print(f"  {fn:<26s}: shape=({len(rows)} drugs x {len(cols)-1} kinases) | sample cols={cols[1:8]}")
        print(f"    Overlap w/ Hijazi meta ({len(hij_drugs)}): {len(hit_meta)} -> {hit_meta[:12]}")
        print(f"    Overlap w/ Hijazi all  ({len(hij_all_cols)}): {len(hit_all)} -> {hit_all[:12]}")

    print("\n=== [INSPECT 3] Human Swiss-Prot FASTA Count ===")
    n_seq = 0
    with gzip.open(RAW_DIR / "human_swissprot.fasta.gz", "rt", encoding="utf-8") as f:
        for line in f:
            if line.startswith(">"):
                n_seq += 1
    print(f"  Reviewed human Swiss-Prot sequences cached: {n_seq:,}")


def main() -> None:
    print("=== [1] Downloading Johnson 2023 PSSMs, Klaeger/Anastassiadis Matrices & Human Swiss-Prot FASTA ===")
    for fn, url in EXTRA_DOWNLOADS.items():
        download_cached(fn, url)

    print("\n=== [2] Loading HPA Mappings & Extracting Hijazi 2020 UniProt Targets ===")
    gene_to_unp, unp_to_gene, unp_to_ensg, ensg_to_loc, ensg_tissue, bit_dict = load_hpa_full()
    hijazi_unps = extract_hijazi_uniprots(gene_to_unp)

    print("\n=== [3] Fetching Missing Hijazi Delta Proteins & Compiling human_full_bench.kflw ===")
    cache_file = asyncio.run(fetch_delta_afk(hijazi_unps, concurrency=16))
    compile_unified_kflw(cache_file, unp_to_gene, unp_to_ensg, ensg_to_loc, ensg_tissue, bit_dict)

    inspect_pssm_and_drugs()


if __name__ == "__main__":
    main()