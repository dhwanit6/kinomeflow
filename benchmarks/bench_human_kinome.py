import json
import random
import tempfile
import time
from pathlib import Path
import kinomeflow as kf

N_PROTEINS = 12_000
N_KINASES = 372
TARGET_NODE = N_KINASES + 1  # 0 = Source, 1..372 = Kinases, 373 = Target
TISSUE_RETINA = 1 << 0
LOC_CYTO = 1 << 0
LOC_NUC = 1 << 1


def main() -> None:
    rng = random.Random(42)

    print(f"Generating human-scale kinome: {N_PROTEINS:,} proteins, {N_KINASES} kinases...")
    t0 = time.perf_counter()

    nodes = []
    for i in range(N_PROTEINS):
        if i <= TARGET_NODE:
            t_mask = TISSUE_RETINA | (1 << 1)
            l_mask = LOC_CYTO | LOC_NUC
        else:
            t_mask = TISSUE_RETINA if rng.random() < 0.7 else (1 << 2)
            l_mask = LOC_CYTO if rng.random() < 0.75 else LOC_NUC
        flags = 1 if 1 <= i <= N_KINASES else 0
        nodes.append((t_mask, l_mask, flags, i))

    row_ptr = [0]
    edges = []
    planted_sites = []  # collect real annotated sites so KSEA tests realistic density

    # Node 0 (source) activates 25 upstream kinases
    for k in range(1, 26):
        edges.append((k, 0.85, 180, ord("T"), 4, 1, 1, 280))
    row_ptr.append(len(edges))

    # 372 kinases: ~10 kinase-kinase signaling edges + ~1,320 substrate edges each
    for k in range(1, N_KINASES + 1):
        k_targets = set()
        if k < N_KINASES:
            k_targets.add(k + 1)
        while len(k_targets) < 10:
            nxt = rng.randint(1, N_KINASES)
            if nxt != k:
                k_targets.add(nxt)
        for dst in sorted(k_targets):
            edges.append((dst, rng.uniform(0.3, 0.95), rng.randint(20, 600), ord("S"), rng.randint(2, 4), 0, 1, 220))

        if k > N_KINASES - 25:
            edges.append((TARGET_NODE, 0.85, 102, ord("S"), 4, 1, 1, 310))

        for s_idx in range(1320):
            sub = rng.randint(TARGET_NODE + 1, N_PROTEINS - 1)
            pos = rng.randint(1, 2000)
            tier = rng.randint(0, 4)
            edges.append((sub, rng.uniform(0.05, 0.98), pos, ord("S"), tier, 0, 1, 120 + tier * 60))
            if s_idx < 40 and tier >= 1:
                planted_sites.append((sub, pos))

        row_ptr.append(len(edges))

    for _ in range(N_KINASES + 1, N_PROTEINS):
        row_ptr.append(len(edges))

    print(f"Prepared {len(edges):,} edges in {time.perf_counter() - t0:.2f}s")

    tmp_path = Path(tempfile.gettempdir()) / "human_scale_bench.kflw"

    # [1] Compile zero-copy .kflw binary
    t0 = time.perf_counter()
    sha = kf.compile_kflw_file(str(tmp_path), nodes, row_ptr, edges)
    print(f"[1] Compiled .kflw ({tmp_path.stat().st_size / (1024**2):.2f} MB, sha={sha[:12]}...) in {(time.perf_counter() - t0)*1000:.1f} ms")

    # [2] Cold mmap open + SHA-256 verify
    t0 = time.perf_counter()
    idx = kf.KinomeIndex(str(tmp_path), verify_checksum=True)
    print(f"[2] Cold mmap open + SHA-256 verify: {(time.perf_counter() - t0)*1000:.2f} ms")

    # [3] Bulk 15,000-site parallel AFK-KSEA (realistic overlap with annotated sites)
    rng.shuffle(planted_sites)
    measured = [(sub, pos, rng.gauss(0.0, 1.5)) for sub, pos in planted_sites[:15_000]]
    t0 = time.perf_counter()
    ksea = idx.bulk_kinase_activity(
        measured, tissue_mask=TISSUE_RETINA, require_shared_compartment=True, min_trust_tier=1, min_prob=0.1
    )
    print(f"[3] 15,000-site parallel AFK-KSEA ({len(ksea)} scored kinases): {(time.perf_counter() - t0)*1000:.2f} ms")

    # [4] Build 2-terminal causal-cone circuit
    t0 = time.perf_counter()
    circuit = idx.build_resistance_circuit(
        0, TARGET_NODE, tissue_mask=TISSUE_RETINA, require_shared_compartment=True, min_trust_tier=1, min_prob=0.2
    )
    t_build = (time.perf_counter() - t0) * 1000
    receipt = json.loads(circuit.proof_receipt_json())
    print(
        f"[4] Causal-cone circuit build ({receipt['component_nodes']} nodes, "
        f"{receipt['active_kinase_gates']} kinase gates, solver={receipt['solver_used']}, "
        f"res={receipt['max_solver_residual']:.1e}): {t_build:.2f} ms"
    )

    # [5] Single knockouts
    t0 = time.perf_counter()
    singles = circuit.scan_single_knockouts(1.0)
    print(f"[5] All {len(singles)} single-kinase knockouts: {(time.perf_counter() - t0)*1000:.3f} ms")

    # [6] All 69,006 two-kinase combinations
    n_k = receipt["active_kinase_gates"]
    n_pairs = n_k * (n_k - 1) // 2
    t0 = time.perf_counter()
    pairs = circuit.scan_pair_knockouts(1.0, top_k=20)
    print(f"[6] Exhaustive ALL {n_pairs:,} 2-kinase combinations: {(time.perf_counter() - t0)*1000:.2f} ms (top synergy={pairs[0].synergy_over_sum:.6f})")

    # [7] Parallel batch Woodbury over 500 promiscuous 15-target FDA drugs
    drugs = [
        (f"Drug_{d}", [(rng.randint(1, N_KINASES), rng.uniform(0.5, 500.0)) for _ in range(15)])
        for d in range(500)
    ]
    t0 = time.perf_counter()
    drug_hits = circuit.evaluate_drugs_batch(drugs, 100.0)
    print(f"[7] 500 promiscuous 15-target FDA drugs (parallel Woodbury): {(time.perf_counter() - t0)*1000:.2f} ms (top={drug_hits[0].drug_name})")

    # [8] Parallel 5-fold CV Group-LASSO drug deconvolution (150 drugs x 100 kinases x 3 outcomes)
    n_d, n_kin, n_out = 150, 100, 3
    x_flat = [rng.uniform(0.1, 1.0) if rng.random() < 0.15 else 0.0 for _ in range(n_d * n_kin)]
    y_flat = []
    for d in range(n_d):
        k7 = x_flat[d * n_kin + 7]
        k42 = x_flat[d * n_kin + 42]
        y_flat.extend([
            0.3 + 2.4 * k7 - 1.9 * k42 + rng.gauss(0.0, 0.08),
            -0.2 - 1.5 * k7 + 2.1 * k42 + rng.gauss(0.0, 0.08),
            0.1 + 1.8 * k7 + 1.4 * k42 + rng.gauss(0.0, 0.08),
        ])
    t0 = time.perf_counter()
    cv = kf.deconvolve_group_lasso_cv(x_flat, y_flat, n_d, n_kin, n_out, n_folds=5, n_lambdas=25)
    top2 = [k.kinase_index for k in cv.active_kinases[:2]]
    print(f"[8] 5-fold CV Group-LASSO (150x100x3): {(time.perf_counter() - t0)*1000:.2f} ms (recovered top2={top2}, cv_mse={cv.best_cv_mse:.5f})")

    tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()