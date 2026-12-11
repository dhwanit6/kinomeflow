use rayon::prelude::*;
use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
pub struct DeconvolvedKinase {
    pub kinase_index: usize,
    pub l2_norm: f64,
    pub weights: Vec<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct GroupLassoResult {
    pub lambda_used: f64,
    pub lambda_max: f64,
    pub converged_iters: usize,
    pub train_mse: f64,
    pub intercept: Vec<f64>,
    pub active_kinases: Vec<DeconvolvedKinase>,
}

#[derive(Clone, Debug, Serialize)]
pub struct GroupLassoCvResult {
    pub best_lambda: f64,
    pub lambda_max: f64,
    pub best_cv_mse: f64,
    pub lambda_grid: Vec<f64>,
    pub cv_mse_path: Vec<f64>,
    pub full_fit: GroupLassoResult,
}

fn center_matrices(
    x: &[f64],
    y: &[f64],
    n_drugs: usize,
    n_kinases: usize,
    n_outcomes: usize,
    fit_intercept: bool,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut x_mean = vec![0.0_f64; n_kinases];
    let mut y_mean = vec![0.0_f64; n_outcomes];
    if fit_intercept && n_drugs > 0 {
        let inv_n = 1.0 / (n_drugs as f64);
        for d in 0..n_drugs {
            let xr = &x[d * n_kinases..(d + 1) * n_kinases];
            for k in 0..n_kinases {
                x_mean[k] += xr[k];
            }
            let yr = &y[d * n_outcomes..(d + 1) * n_outcomes];
            for m in 0..n_outcomes {
                y_mean[m] += yr[m];
            }
        }
        for v in &mut x_mean {
            *v *= inv_n;
        }
        for v in &mut y_mean {
            *v *= inv_n;
        }
    }

    let mut xc = vec![0.0_f64; n_drugs * n_kinases];
    let mut yc = vec![0.0_f64; n_drugs * n_outcomes];
    for d in 0..n_drugs {
        for k in 0..n_kinases {
            xc[d * n_kinases + k] = x[d * n_kinases + k] - x_mean[k];
        }
        for m in 0..n_outcomes {
            yc[d * n_outcomes + m] = y[d * n_outcomes + m] - y_mean[m];
        }
    }
    (xc, yc, x_mean, y_mean)
}

/// Exact KKT lambda_max where all kinase blocks shrink strictly to zero.
pub fn compute_lambda_max(
    xc: &[f64],
    yc: &[f64],
    n_drugs: usize,
    n_kinases: usize,
    n_outcomes: usize,
) -> f64 {
    if n_drugs == 0 || n_kinases == 0 || n_outcomes == 0 {
        return 0.0;
    }
    let inv_n = 1.0 / (n_drugs as f64);
    let mut lam_max = 0.0_f64;
    let mut g = vec![0.0_f64; n_outcomes];

    for k in 0..n_kinases {
        g.fill(0.0);
        for d in 0..n_drugs {
            let xdk = xc[d * n_kinases + k];
            let yr = &yc[d * n_outcomes..(d + 1) * n_outcomes];
            for m in 0..n_outcomes {
                g[m] += xdk * yr[m];
            }
        }
        let norm = g.iter().map(|&v| (v * inv_n) * (v * inv_n)).sum::<f64>().sqrt();
        if norm > lam_max {
            lam_max = norm;
        }
    }
    lam_max
}

/// Core warm-started Block Coordinate Descent solver on centered (xc, yc).
/// Minimizes: (1 / 2D) ||yc - xc W||_F^2 + lambda * sum_k ||W_{k,:}||_2
fn bcd_solve_centered(
    xc: &[f64],
    yc: &[f64],
    n_drugs: usize,
    n_kinases: usize,
    n_outcomes: usize,
    lambda: f64,
    w_init: &mut [f64],
    max_iter: usize,
    tol: f64,
) -> (usize, f64) {
    let inv_n = 1.0 / (n_drugs as f64);

    // Precompute column energies a_k = (1/D) sum_d xc[d, k]^2
    let mut col_a = vec![0.0_f64; n_kinases];
    for d in 0..n_drugs {
        let xr = &xc[d * n_kinases..(d + 1) * n_kinases];
        for k in 0..n_kinases {
            col_a[k] += xr[k] * xr[k];
        }
    }
    for a in &mut col_a {
        *a *= inv_n;
    }

    // Initialize residual R = yc - xc * W
    let mut res = yc.to_vec();
    for d in 0..n_drugs {
        let xr = &xc[d * n_kinases..(d + 1) * n_kinases];
        let rr = &mut res[d * n_outcomes..(d + 1) * n_outcomes];
        for k in 0..n_kinases {
            let xdk = xr[k];
            if xdk == 0.0 {
                continue;
            }
            let wk = &w_init[k * n_outcomes..(k + 1) * n_outcomes];
            for m in 0..n_outcomes {
                rr[m] -= xdk * wk[m];
            }
        }
    }

    let mut g = vec![0.0_f64; n_outcomes];
    let mut delta = vec![0.0_f64; n_outcomes];
    let mut iters = 0usize;

    for iter in 0..max_iter {
        iters = iter + 1;
        let mut max_diff = 0.0_f64;

        for k in 0..n_kinases {
            let ak = col_a[k];
            let wk = &mut w_init[k * n_outcomes..(k + 1) * n_outcomes];
            if ak <= 1e-15 {
                wk.fill(0.0);
                continue;
            }

            // g_m = (1/D) sum_d xc[d,k] * R[d,m] + a_k * W_old[k,m]
            for m in 0..n_outcomes {
                g[m] = 0.0;
            }
            for d in 0..n_drugs {
                let xdk = xc[d * n_kinases + k];
                if xdk == 0.0 {
                    continue;
                }
                let rr = &res[d * n_outcomes..(d + 1) * n_outcomes];
                for m in 0..n_outcomes {
                    g[m] += xdk * rr[m];
                }
            }
            let mut g_norm_sq = 0.0_f64;
            for m in 0..n_outcomes {
                g[m] = g[m] * inv_n + ak * wk[m];
                g_norm_sq += g[m] * g[m];
            }
            let g_norm = g_norm_sq.sqrt();

            let mut block_changed = false;
            if g_norm <= lambda {
                for m in 0..n_outcomes {
                    let diff = -wk[m];
                    delta[m] = diff;
                    if diff.abs() > 0.0 {
                        block_changed = true;
                        max_diff = max_diff.max(diff.abs());
                        wk[m] = 0.0;
                    }
                }
            } else {
                let scale = (g_norm - lambda) / (ak * g_norm);
                for m in 0..n_outcomes {
                    let w_new = scale * g[m];
                    let diff = w_new - wk[m];
                    delta[m] = diff;
                    if diff.abs() > 0.0 {
                        block_changed = true;
                        max_diff = max_diff.max(diff.abs());
                        wk[m] = w_new;
                    }
                }
            }

            if block_changed {
                for d in 0..n_drugs {
                    let xdk = xc[d * n_kinases + k];
                    if xdk == 0.0 {
                        continue;
                    }
                    let rr = &mut res[d * n_outcomes..(d + 1) * n_outcomes];
                    for m in 0..n_outcomes {
                        rr[m] -= xdk * delta[m];
                    }
                }
            }
        }

        if max_diff <= tol {
            break;
        }
    }

    let mse = res.iter().map(|&r| r * r).sum::<f64>() / ((n_drugs * n_outcomes).max(1) as f64);
    (iters, mse)
}

pub fn solve_group_lasso(
    x: &[f64],
    y: &[f64],
    n_drugs: usize,
    n_kinases: usize,
    n_outcomes: usize,
    lambda: f64,
    fit_intercept: bool,
    max_iter: usize,
    tol: f64,
) -> Result<GroupLassoResult, String> {
    if x.len() != n_drugs * n_kinases {
        return Err("x.len() must equal n_drugs * n_kinases".into());
    }
    if y.len() != n_drugs * n_outcomes {
        return Err("y.len() must equal n_drugs * n_outcomes".into());
    }
    if n_drugs == 0 || n_kinases == 0 || n_outcomes == 0 {
        return Err("All matrix dimensions must be >= 1".into());
    }

    let (xc, yc, x_mean, y_mean) =
        center_matrices(x, y, n_drugs, n_kinases, n_outcomes, fit_intercept);
    let lambda_max = compute_lambda_max(&xc, &yc, n_drugs, n_kinases, n_outcomes);

    let mut w = vec![0.0_f64; n_kinases * n_outcomes];
    let (iters, mse) = bcd_solve_centered(
        &xc, &yc, n_drugs, n_kinases, n_outcomes, lambda, &mut w, max_iter, tol,
    );

    let mut intercept = y_mean;
    if fit_intercept {
        for m in 0..n_outcomes {
            let mut shift = 0.0_f64;
            for k in 0..n_kinases {
                shift += x_mean[k] * w[k * n_outcomes + m];
            }
            intercept[m] -= shift;
        }
    }

    let mut active_kinases = Vec::new();
    for k in 0..n_kinases {
        let wk = &w[k * n_outcomes..(k + 1) * n_outcomes];
        let norm = wk.iter().map(|&v| v * v).sum::<f64>().sqrt();
        if norm > 1e-9 {
            active_kinases.push(DeconvolvedKinase {
                kinase_index: k,
                l2_norm: norm,
                weights: wk.to_vec(),
            });
        }
    }
    active_kinases.sort_by(|a, b| b.l2_norm.total_cmp(&a.l2_norm));

    Ok(GroupLassoResult {
        lambda_used: lambda,
        lambda_max,
        converged_iters: iters,
        train_mse: mse,
        intercept,
        active_kinases,
    })
}

/// Parallel warm-started K-fold CV across a log-spaced lambda path (zero train/val leakage).
pub fn solve_group_lasso_cv(
    x: &[f64],
    y: &[f64],
    n_drugs: usize,
    n_kinases: usize,
    n_outcomes: usize,
    n_folds: usize,
    n_lambdas: usize,
    min_lambda_ratio: f64,
    fit_intercept: bool,
    max_iter: usize,
    tol: f64,
) -> Result<GroupLassoCvResult, String> {
    if n_drugs < 4 {
        return Err("Need at least 4 drugs for cross-validation".into());
    }
    let folds = n_folds.clamp(2, n_drugs);
    let grid_len = n_lambdas.max(3);

    let (xc_full, yc_full, _, _) =
        center_matrices(x, y, n_drugs, n_kinases, n_outcomes, fit_intercept);
    let lam_max = compute_lambda_max(&xc_full, &yc_full, n_drugs, n_kinases, n_outcomes);
    let lam_min = (lam_max * min_lambda_ratio.clamp(1e-4, 0.5)).max(1e-9);

    let log_max = lam_max.max(1e-9).ln();
    let log_min = lam_min.ln();
    let lambda_grid: Vec<f64> = (0..grid_len)
        .map(|i| {
            let t = (i as f64) / ((grid_len - 1) as f64);
            (log_max + t * (log_min - log_max)).exp()
        })
        .collect();

    // Parallelize across CV folds; warm-start along decreasing lambda path inside each fold
    let fold_mses: Vec<Vec<f64>> = (0..folds)
        .into_par_iter()
        .map(|f| {
            let mut x_tr = Vec::new();
            let mut y_tr = Vec::new();
            let mut x_va = Vec::new();
            let mut y_va = Vec::new();
            let mut n_tr = 0usize;
            let mut n_va = 0usize;

            for d in 0..n_drugs {
                let xr = &x[d * n_kinases..(d + 1) * n_kinases];
                let yr = &y[d * n_outcomes..(d + 1) * n_outcomes];
                if d % folds == f {
                    x_va.extend_from_slice(xr);
                    y_va.extend_from_slice(yr);
                    n_va += 1;
                } else {
                    x_tr.extend_from_slice(xr);
                    y_tr.extend_from_slice(yr);
                    n_tr += 1;
                }
            }

            let (xc, yc, x_mean, y_mean) =
                center_matrices(&x_tr, &y_tr, n_tr, n_kinases, n_outcomes, fit_intercept);
            let mut w = vec![0.0_f64; n_kinases * n_outcomes];
            let mut path_mse = Vec::with_capacity(grid_len);

            for &lam in &lambda_grid {
                bcd_solve_centered(
                    &xc, &yc, n_tr, n_kinases, n_outcomes, lam, &mut w, max_iter, tol,
                );

                // Compute validation MSE using train-only intercept (zero leakage)
                let mut err_sq = 0.0_f64;
                for d in 0..n_va {
                    let xr = &x_va[d * n_kinases..(d + 1) * n_kinases];
                    let yr = &y_va[d * n_outcomes..(d + 1) * n_outcomes];
                    for m in 0..n_outcomes {
                        let mut pred = if fit_intercept { y_mean[m] } else { 0.0 };
                        for k in 0..n_kinases {
                            let xv = if fit_intercept { xr[k] - x_mean[k] } else { xr[k] };
                            pred += xv * w[k * n_outcomes + m];
                        }
                        let diff = yr[m] - pred;
                        err_sq += diff * diff;
                    }
                }
                path_mse.push(err_sq / ((n_va * n_outcomes).max(1) as f64));
            }
            path_mse
        })
        .collect();

    let mut cv_mse_path = vec![0.0_f64; grid_len];
    for f_mse in &fold_mses {
        for i in 0..grid_len {
            cv_mse_path[i] += f_mse[i] / (folds as f64);
        }
    }

    let (best_idx, &best_cv_mse) = cv_mse_path
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    let best_lambda = lambda_grid[best_idx];

    let full_fit = solve_group_lasso(
        x,
        y,
        n_drugs,
        n_kinases,
        n_outcomes,
        best_lambda,
        fit_intercept,
        max_iter,
        tol,
    )?;

    Ok(GroupLassoCvResult {
        best_lambda,
        lambda_max: lam_max,
        best_cv_mse,
        lambda_grid,
        cv_mse_path,
        full_fit,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn group_lasso_recovers_planted_causal_kinases_from_dirty_drugs() {
        // 80 promiscuous drugs x 40 kinases x 2 phenotypic readouts.
        // Every drug hits ~8 kinases; ONLY kinases 5 and 17 drive the true phenotype.
        let n_drugs = 80;
        let n_kinases = 40;
        let n_outcomes = 2;
        let mut x = vec![0.0_f64; n_drugs * n_kinases];
        let mut y = vec![0.0_f64; n_drugs * n_outcomes];

        let mut seed: u64 = 0xDEADBEEF_12345678;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        for d in 0..n_drugs {
            for k in 0..n_kinases {
                if next_u64() % 5 == 0 {
                    let occ = ((next_u64() % 900) as f64 + 100.0) / 1000.0;
                    x[d * n_kinases + k] = occ;
                }
            }
            let x5 = x[d * n_kinases + 5];
            let x17 = x[d * n_kinases + 17];
            let noise0 = (((next_u64() % 1000) as f64) / 1000.0 - 0.5) * 0.08;
            let noise1 = (((next_u64() % 1000) as f64) / 1000.0 - 0.5) * 0.08;
            // Include non-zero vehicle baseline intercept [0.4, -0.3]
            y[d * n_outcomes] = 0.4 + 2.5 * x5 - 2.0 * x17 + noise0;
            y[d * n_outcomes + 1] = -0.3 - 1.8 * x5 + 2.2 * x17 + noise1;
        }

        let cv = solve_group_lasso_cv(
            &x, &y, n_drugs, n_kinases, n_outcomes, 5, 25, 0.01, true, 500, 1e-7,
        )
        .unwrap();

        let top2: Vec<usize> = cv
            .full_fit
            .active_kinases
            .iter()
            .take(2)
            .map(|k| k.kinase_index)
            .collect();
        assert!(top2.contains(&5) && top2.contains(&17), "Got top2={:?}", top2);
        assert!(cv.best_cv_mse < 0.02, "CV MSE too high: {}", cv.best_cv_mse);
    }
}