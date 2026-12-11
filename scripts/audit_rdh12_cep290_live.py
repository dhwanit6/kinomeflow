import json
import urllib.request

AFK_BASE = "https://alphafold.ebi.ac.uk/api"
HPA_SEARCH = "https://www.proteinatlas.org/api/search_download.php"


def fetch_json(url: str):
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "KinomeFlow/0.1"})
    with urllib.request.urlopen(req, timeout=25) as r:
        return json.loads(r.read().decode("utf-8"))


def get_hpa_retina_info(gene_symbol: str) -> dict:
    url = f"{HPA_SEARCH}?search={gene_symbol}&format=json&columns=g,up,rnats_s_m,scl&compress=no"
    try:
        rows = fetch_json(url)
        for row in rows:
            if row.get("Gene") == gene_symbol:
                return row
    except Exception as e:
        return {"error": str(e)}
    return {}


def audit_gene(name: str, acc: str, mutation_positions: list[int]):
    print(f"\n==================== {name} ({acc}) ====================")
    data = fetch_json(f"{AFK_BASE}/kinase-annotations/{acc}")
    sites = sorted(data.get("results", []), key=lambda x: x["unp_residue_number"])
    top_kinases = set()

    for s in sites:
        pos = s["unp_residue_number"]
        aa = s["unp_residue_name"]
        conf = s["site_prediction_confidence"]
        cls = s["confidence_classification"]
        kins = s.get("kinases", [])[:3]
        kin_str = ", ".join(f"{k['kinase_name']}({k['score']:.2f})" for k in kins)
        for k in kins[:2]:
            top_kinases.add(k["kinase_name"])

        nearest = min((abs(pos - m), m) for m in mutation_positions)
        flag = f"  <-- NEAR MUTATION {nearest[1]} (dist={nearest[0]} aa!)" if nearest[0] <= 25 else ""
        print(f"  {aa}{pos:<4d} | {cls:<9s} (conf={conf:4.2f}) | top3: {kin_str}{flag}")

    print(f"\n  [HPA Live Context Check for Top Predicted Kinases on {name}]")
    for gene in sorted(top_kinases):
        info = get_hpa_retina_info(gene)
        scl = info.get("Subcellular location", info.get("scl", "N/A"))
        rna = info.get("RNA tissue specific nTPM", info.get("rnats_s_m", "N/A"))
        print(f"    {gene:<8s} | Subcellular: {scl} | Tissue-enriched nTPM: {rna}")


if __name__ == "__main__":
    audit_gene("RDH12", "Q96NR8", [49])
    audit_gene("CEP290", "O15078", [111, 586])