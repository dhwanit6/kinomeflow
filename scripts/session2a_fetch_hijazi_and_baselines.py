import csv
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "KinomeFlow-Benchmark/0.1"}

ZENODO_14824013 = {
    "bkin_hijazi_data.csv": "https://zenodo.org/api/records/14824013/files/benchmark_data_hijazi.csv/content",
    "bkin_hijazi_meta.csv": "https://zenodo.org/api/records/14824013/files/benchmark_metadata_hijazi.csv/content",
    "bkin_curated_library.csv": "https://zenodo.org/api/records/14824013/files/curated_library.csv/content",
    "bkin_kinase_class.csv": "https://zenodo.org/api/records/14824013/files/kinase_class.csv/content",
    "bkin_networkin_3.1.tsv": "https://zenodo.org/api/records/14824013/files/networkin_human_predictions_3.1.tsv/content",
}

# Probe Springer Nature open-access supplementary files for Johnson 2023 PSSMs & Hijazi 2020 selectivity
EXTRA_PROBES = {
    "Johnson2023_MOESM4": "https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-022-05575-3/MediaObjects/41586_2022_5575_MOESM4_ESM.xlsx",
    "Johnson2023_MOESM5": "https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-022-05575-3/MediaObjects/41586_2022_5575_MOESM5_ESM.xlsx",
    "Hijazi2020_MOESM3": "https://static-content.springer.com/esm/art%3A10.1038%2Fs41587-019-0391-9/MediaObjects/41587_2019_391_MOESM3_ESM.xlsx",
    "Hijazi2020_MOESM4": "https://static-content.springer.com/esm/art%3A10.1038%2Fs41587-019-0391-9/MediaObjects/41587_2019_391_MOESM4_ESM.xlsx",
}


def download_cached(filename: str, url: str) -> Path:
    dest = RAW_DIR / filename
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [CACHED] {filename:<28s} ({dest.stat().st_size / (1024**2):6.2f} MB)")
        return dest
    print(f"  [FETCH ] {filename:<28s} <- {url}")
    req = urllib.request.Request(url, headers=UA)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 18):
            f.write(chunk)
    tmp.replace(dest)
    print(f"  [SAVED ] {filename:<28s} ({dest.stat().st_size / (1024**2):6.2f} MB)")
    return dest


def peek_delimited(path: Path, delim: str = ",", n_rows: int = 3) -> None:
    with open(path, encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f, delimiter=delim)
        rows = []
        for i, r in enumerate(reader):
            rows.append(r)
            if i >= n_rows:
                break
        total_lines = len(rows) + sum(1 for _ in f)
    print(f"  {path.name} ({total_lines:,} lines, {len(rows[0]) if rows else 0} cols)")
    for i, r in enumerate(rows):
        print(f"    r{i}: {r[:8]}")


def probe_url(label: str, url: str) -> None:
    req = urllib.request.Request(url, method="HEAD", headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            cl = r.headers.get("Content-Length")
            mb = f"{int(cl) / (1024**2):.2f} MB" if cl else "unknown"
            print(f"  [OK  ] {label:<22s} -> HTTP {r.status} ({mb})")
    except Exception as e:
        print(f"  [MISS] {label:<22s} -> {e}")


def main() -> None:
    print("=== [1] Downloading Unseen Hijazi 2020 + benchmarKIN Baselines (Zenodo 14824013) ===")
    paths = {k: download_cached(k, v) for k, v in ZENODO_14824013.items()}

    print("\n=== [2] Exact Schema Inspection ===")
    for k in ("bkin_hijazi_meta.csv", "bkin_hijazi_data.csv", "bkin_curated_library.csv", "bkin_kinase_class.csv"):
        peek_delimited(paths[k], delim=",")
    peek_delimited(paths["bkin_networkin_3.1.tsv"], delim="\t")

    print("\n=== [3] Probing Direct Open-Access Supplementary Tables (Johnson 2023 PSSMs & Hijazi 2020 Selectivity) ===")
    for lbl, url in EXTRA_PROBES.items():
        probe_url(lbl, url)


if __name__ == "__main__":
    main()