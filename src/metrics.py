import numpy as np
import pandas as pd
from scipy import stats


def gini_coefficient(arm_counts: np.ndarray) -> float:
    """
    Exact Gini coefficient over empirical arm exposure shares s_a = N_a(T) / (3T).
    Returns 0.0 for uniform allocation (A/B test) and approaches 1 - 1/K under monopoly exposure.
    """
    counts = np.asarray(arm_counts, dtype=np.float64)
    total = counts.sum()
    if total <= 0:
        return 0.0
    s = np.sort(counts / total)
    K = len(s)
    idx = np.arange(1, K + 1, dtype=np.float64)
    return float(np.sum((2.0 * idx - K - 1.0) * s) / (K * np.sum(s)))


def normalized_hhi(arm_counts: np.ndarray) -> float:
    """Normalized Herfindahl-Hirschman Index in [0, 1] (0 = uniform, 1 = single arm)."""
    counts = np.asarray(arm_counts, dtype=np.float64)
    total = counts.sum()
    K = len(counts)
    if total <= 0 or K <= 1:
        return 0.0
    shares = counts / total
    hhi = float(np.sum(shares ** 2))
    return (hhi - 1.0 / K) / (1.0 - 1.0 / K)


def top_k_exposure_share(arm_counts: np.ndarray, k: int = 5) -> float:
    """Fraction of all impressions absorbed by the top-k most-shown items."""
    counts = np.asarray(arm_counts, dtype=np.float64)
    total = counts.sum()
    if total <= 0:
        return 0.0
    k = min(k, len(counts))
    return float(np.sort(counts)[-k:].sum() / total)


def mean_ci95(values: np.ndarray) -> tuple[float, float]:
    """Return (mean, half-width of 95% t-confidence interval)."""
    arr = np.asarray(values, dtype=np.float64)
    m = float(arr.mean())
    if len(arr) <= 1:
        return m, 0.0
    se = float(arr.std(ddof=1) / np.sqrt(len(arr)))
    t_crit = float(stats.t.ppf(0.975, df=len(arr) - 1))
    return m, t_crit * se


def summarize_experiment_runs(runs_df: pd.DataFrame, ab_name: str = "A/B Test") -> pd.DataFrame:
    """
    Aggregate seed-level run records into a clean summary table with 95% CIs
    and regret savings relative to the A/B test baseline.
    """
    ab_regret = runs_df.loc[runs_df["agent"] == ab_name, "cum_regret"].mean()
    rows = []
    for agent, grp in runs_df.groupby("agent", sort=False):
        reg_m, reg_ci = mean_ci95(grp["cum_regret"])
        ctr_m, ctr_ci = mean_ci95(grp["ctr"] * 100.0)
        gini_m, gini_ci = mean_ci95(grp["gini"])
        top5_m, _ = mean_ci95(grp["top5_share"])
        ms_m, ms_ci = mean_ci95(grp["ms_per_1k"])
        sr_avg_m, _ = mean_ci95(grp["simple_regret_avg"] * 100.0)

        p_avg = float(grp["correct_avg"].mean())
        p_now = float(grp["correct_now"].mean())
        regret_reduction = (1.0 - reg_m / ab_regret) if (pd.notna(ab_regret) and ab_regret > 0) else np.nan

        rows.append({
            "agent": agent,
            "seeds": len(grp),
            "cum_regret": reg_m,
            "cum_regret_ci95": reg_ci,
            "regret_savings": regret_reduction,
            "ctr_pct": ctr_m,
            "ctr_ci95": ctr_ci,
            "p_best_avg": p_avg,
            "p_best_now": p_now,
            "simple_regret_pp": sr_avg_m,
            "gini": gini_m,
            "gini_ci95": gini_ci,
            "top5_share": top5_m,
            "ms_per_1k": ms_m,
            "ms_per_1k_ci95": ms_ci,
        })
    return pd.DataFrame(rows)


def compute_composite_scores(
    summary_df: pd.DataFrame,
    learn_col: str = "p_best_avg",
    regimes: dict | None = None,
) -> pd.DataFrame:
    """
    Compute Composite Trade-Off Score:
        S(pi; w_e, w_l, w_f) = w_e * E_tilde(pi) + w_l * L_tilde(pi) + w_f * (1 - G(pi))
    where E_tilde(pi) = clip(1 - Regret(pi) / Regret(A/B), 0, 1).
    """
    if regimes is None:
        regimes = {
            "Revenue-First (0.70/0.20/0.10)": (0.70, 0.20, 0.10),
            "Experiment-First (0.20/0.70/0.10)": (0.20, 0.70, 0.10),
            "Balanced & Fair (0.40/0.30/0.30)": (0.40, 0.30, 0.30),
        }
    out = pd.DataFrame({"agent": summary_df["agent"].values})
    e_tilde = np.clip(summary_df["regret_savings"].fillna(0.0).to_numpy(), 0.0, 1.0)
    l_tilde = np.clip(summary_df[learn_col].to_numpy(), 0.0, 1.0)
    f_tilde = np.clip(1.0 - summary_df["gini"].to_numpy(), 0.0, 1.0)

    out["E_tilde (Earn)"] = e_tilde
    out["L_tilde (Learn)"] = l_tilde
    out["F_tilde (1-Gini)"] = f_tilde
    for label, (we, wl, wf) in regimes.items():
        out[label] = we * e_tilde + wl * l_tilde + wf * f_tilde
    return out


def pareto_frontier_mask(regret: np.ndarray, learn_prob: np.ndarray) -> np.ndarray:
    """Boolean mask of non-dominated points (minimize regret, maximize learn_prob)."""
    n = len(regret)
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if regret[j] <= regret[i] and learn_prob[j] >= learn_prob[i]:
                if regret[j] < regret[i] or learn_prob[j] > learn_prob[i]:
                    is_pareto[i] = False
                    break
    return is_pareto


def paired_significance_test(runs_df: pd.DataFrame, agent_a: str, agent_b: str, metric: str = "cum_regret"):
    """Seed-matched paired t-test and Wilcoxon signed-rank test (valid under Common Random Numbers)."""
    a = runs_df.loc[runs_df["agent"] == agent_a].sort_values("seed")[metric].to_numpy()
    b = runs_df.loc[runs_df["agent"] == agent_b].sort_values("seed")[metric].to_numpy()
    diff = a - b
    t_stat, t_p = stats.ttest_rel(a, b)
    if np.allclose(diff, 0.0):
        w_stat, w_p = 0.0, 1.0
    else:
        w_stat, w_p = stats.wilcoxon(diff)
    return {
        "agent_a": agent_a,
        "agent_b": agent_b,
        "metric": metric,
        "mean_diff (a - b)": float(diff.mean()),
        "t_stat": float(t_stat),
        "t_pval": float(t_p),
        "wilcoxon_stat": float(w_stat),
        "wilcoxon_pval": float(w_p),
    }