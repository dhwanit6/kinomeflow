import io
import json
import urllib.request
import zipfile
from pathlib import Path
import openpyxl

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

UA = {"User-Agent": "KinomeFlow-Builder/0.1"}

DOWNLOADS = {
    # Human Protein Atlas (4 official archives, ~28 MB total)
    "hpa_proteinatlas.tsv.zip": "https://www.proteinatlas.org/download/proteinatlas.tsv.zip",
    "hpa_rna_tissue_consensus.tsv.zip": "https://www.proteinatlas.org/download/tsv/rna_tissue_consensus.tsv.zip",
    "hpa_rna_single_cell_type.tsv.zip": "https://www.proteinatlas.org/download/tsv/rna_single_cell_type.tsv.zip",
    "hpa_subcellular_location.tsv.zip": "https://www.proteinatlas.org/download/tsv/subcellular_location.tsv.zip",
    # Zenodo 5645208 (Hernandez-Armenta / decoupleR human phosphoproteomics benchmark, ~25 MB total)
    "zenodo_annotations.xlsx": "https://zenodo.org/api/records/5645208/files/annotations.xlsx/content",
    "zenodo_benchmark_data.xlsx": "https://zenodo.org/api/records/5645208/files/benchmark_data.xlsx/content",
    "zenodo_kinase_regulons.txt": "https://zenodo.org/api/records/5645208/files/kinase_regulons.txt/content",
}


def download_cached(filename: str, url: str) -> Path:
    dest = RAW_DIR / filename
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [CACHED] {filename:<36s} ({dest.stat().st_size / (1024**2):6.2f} MB)")
        return dest
    print(f"  [FETCH ] {filename:<36s} <- {url}")
    req = urllib.request.Request(url, headers=UA)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 18):
            f.write(chunk)
    tmp.replace(dest)
    print(f"  [SAVED ] {filename:<36s} ({dest.stat().st_size / (1024**2):6.2f} MB)")
    return dest


def peek_zip_tsv(zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path) as zf:
        inner = zf.namelist()[0]
        with zf.open(inner) as raw:
            txt = io.TextIOWrapper(raw, encoding="utf-8", errors="replace")
            header = txt.readline().rstrip("\r\n").split("\t")
            row1 = txt.readline().rstrip("\r\n").split("\t")
    print(f"  {zip_path.name} ({inner}): {len(header)} cols")
    print(f"    cols[:10] = {header[:10]}")
    print(f"    row1[:6]  = {row1[:6]}")


def peek_xlsx(xlsx_path: Path) -> None:
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    print(f"  {xlsx_path.name}: sheets = {wb.sheetnames}")
    for name in wb.sheetnames[:5]:
        ws = wb[name]
        rows = []
        for idx, r in enumerate(ws.iter_rows(values_only=True)):
            rows.append([str(c)[:28] if c is not None else "" for c in r[:8]])
            if idx >= 2:
                break
        print(f"    [{name}] nrows~{ws.max_row}, ncols~{ws.max_column}")
        for r_i, r_vals in enumerate(rows):
            print(f"      r{r_i}: {r_vals}")
    wb.close()


def resolve_ref(spec: dict, obj: dict):
    if "$ref" in obj:
        parts = obj["$ref"].lstrip("#/").split("/")
        cur = spec
        for p in parts:
            cur = cur[p]
        return cur
    return obj


def inspect_afk_post_schemas() -> None:
    req = urllib.request.Request(
        "https://alphafold.ebi.ac.uk/api/openapi.json",
        headers={**UA, "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=25) as r:
        spec = json.loads(r.read().decode("utf-8"))

    for path in ("/phosphorylation-sites", "/kinase-substrates"):
        meta = spec.get("paths", {}).get(path, {}).get("post", {})
        rb = meta.get("requestBody", {}).get("content", {}).get("application/json", {}).get("schema", {})
        resolved = resolve_ref(spec, rb)
        print(f"  POST {path}")
        print(f"    summary: {meta.get('summary') or meta.get('description', '')[:120]}")
        print(f"    schema : {json.dumps(resolved)[:500]}")


def main() -> None:
    print("=== [1] Downloading & Caching Real Public Datasets ===")
    paths = {name: download_cached(name, url) for name, url in DOWNLOADS.items()}

    print("\n=== [2] Inspecting Human Protein Atlas (HPA) TSV Headers ===")
    for k in (
        "hpa_proteinatlas.tsv.zip",
        "hpa_rna_tissue_consensus.tsv.zip",
        "hpa_rna_single_cell_type.tsv.zip",
        "hpa_subcellular_location.tsv.zip",
    ):
        peek_zip_tsv(paths[k])

    print("\n=== [3] Inspecting Zenodo 5645208 Wet-Lab Benchmark Files ===")
    peek_xlsx(paths["zenodo_benchmark_data.xlsx"])
    peek_xlsx(paths["zenodo_annotations.xlsx"])
    with open(paths["zenodo_kinase_regulons.txt"], encoding="utf-8", errors="replace") as f:
        lines = [f.readline().rstrip("\r\n") for _ in range(4)]
    print("  zenodo_kinase_regulons.txt first 4 lines:")
    for ln in lines:
        print(f"    {ln[:120]}")

    print("\n=== [4] Resolving EMBL-EBI AlphaFold Kinome Batch POST Schemas ===")
    inspect_afk_post_schemas()


if __name__ == "__main__":
    main()