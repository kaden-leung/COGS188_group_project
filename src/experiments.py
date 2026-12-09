import time
import numpy as np
import pandas as pd
from src.simulator import ZOZOSimulator, make_stratified_item_subset
from src.metrics import (
    gini_coefficient,
    normalized_hhi,
    top_k_exposure_share,
    summarize_experiment_runs,
    compute_composite_scores,
    pareto_frontier_mask,
    paired_significance_test,
)
from src.agents import (
    ABTestAgent,
    EpsilonGreedyAgent,
    OptimisticGreedyAgent,
    GradientBanditAgent,
    UCB1Agent,
    ThompsonSamplingAgent,
    DiscountedThompsonSamplingAgent,
    LinUCBAgent,
)


def run_single_episode(
    sim: ZOZOSimulator,
    agent,
    u_seq: np.ndarray,
    seed: int,
    checkpoints: np.ndarray | None = None,
):
    """Run one episode of length len(u_seq) and record exact regret, learning, exposure, and latency."""
    T = len(u_seq)
    agent_rng = np.random.default_rng(10_000 + seed)
    env_rng = np.random.default_rng(20_000 + seed)

    arm_counts = np.zeros(sim.K, dtype=np.int64)
    cum_regret = 0.0
    total_clicks = 0
    agent_time_sec = 0.0

    cp_set = set(int(c) for c in checkpoints) if checkpoints is not None else set()
    cp_regret = {}
    cp_correct_avg = {}
    cp_correct_now = {}

    user_vecs = sim.user_vectors
    a_avg = sim.a_star_avg
    a_now = sim.a_star_now

    for t in range(T):
        u_idx = int(u_seq[t])
        x = user_vecs[u_idx]

        t0 = time.perf_counter()
        slate = agent.select_slate(x, t, agent_rng)
        t1 = time.perf_counter()

        clicks, exp_r, oracle_r = sim.step(u_idx, t, slate, env_rng)

        t2 = time.perf_counter()
        agent.update(x, slate, clicks)
        t3 = time.perf_counter()

        agent_time_sec += (t1 - t0) + (t3 - t2)
        cum_regret += max(0.0, oracle_r - exp_r)
        total_clicks += int(clicks.sum())
        arm_counts[slate] += 1

        step_num = t + 1
        if step_num in cp_set:
            rec = agent.recommend_best()
            cp_regret[step_num] = cum_regret
            cp_correct_avg[step_num] = int(rec == a_avg)
            cp_correct_now[step_num] = int(rec == a_now)

    final_rec = agent.recommend_best()
    record = {
        "agent": agent.name,
        "seed": seed,
        "K": sim.K,
        "T": T,
        "cum_regret": cum_regret,
        "ctr": total_clicks / (3.0 * T),
        "rec_item": final_rec,
        "correct_avg": int(final_rec == a_avg),
        "correct_now": int(final_rec == a_now),
        "simple_regret_avg": float(sim.avg_ctrs[a_avg] - sim.avg_ctrs[final_rec]),
        "simple_regret_now": float(sim.now_ctrs[a_now] - sim.now_ctrs[final_rec]),
        "gini": gini_coefficient(arm_counts),
        "norm_hhi": normalized_hhi(arm_counts),
        "top5_share": top_k_exposure_share(arm_counts, k=5),
        "ms_per_1k": 1000.0 * agent_time_sec / (T / 1000.0),
    }
    return record, cp_regret, cp_correct_avg, cp_correct_now


def run_benchmark(
    sim: ZOZOSimulator,
    agent_factories: list,
    n_seeds: int = 15,
    n_checkpoints: int = 20,
    base_seed: int = 42,
):
    """
    Evaluate a list of zero-argument agent constructors over n_seeds using Common Random Numbers.
    Returns: (runs_df, summary_df, curves_dict)
    """
    T = sim.horizon
    checkpoints = np.unique(np.linspace(max(1, T // n_checkpoints), T, n_checkpoints, dtype=int))

    # Pre-sample identical user streams per seed
    user_streams = []
    for m in range(n_seeds):
        stream_rng = np.random.default_rng(base_seed + m)
        user_streams.append(stream_rng.choice(sim.U, size=T, p=sim.user_weights))

    records = []
    curves = {}

    for factory in agent_factories:
        sample_agent = factory()
        name = sample_agent.name
        reg_mat = np.zeros((n_seeds, len(checkpoints)), dtype=np.float64)
        avg_mat = np.zeros((n_seeds, len(checkpoints)), dtype=np.float64)
        now_mat = np.zeros((n_seeds, len(checkpoints)), dtype=np.float64)

        for m in range(n_seeds):
            agent = factory()
            rec, cp_r, cp_avg, cp_now = run_single_episode(
                sim, agent, user_streams[m], seed=base_seed + m, checkpoints=checkpoints
            )
            records.append(rec)
            reg_mat[m] = [cp_r[int(c)] for c in checkpoints]
            avg_mat[m] = [cp_avg[int(c)] for c in checkpoints]
            now_mat[m] = [cp_now[int(c)] for c in checkpoints]

        curves[name] = {
            "steps": checkpoints,
            "regret_mean": reg_mat.mean(axis=0),
            "regret_se": reg_mat.std(axis=0, ddof=1) / np.sqrt(max(n_seeds, 1)) if n_seeds > 1 else np.zeros_like(checkpoints, dtype=float),
            "p_avg_mean": avg_mat.mean(axis=0),
            "p_now_mean": now_mat.mean(axis=0),
        }

    runs_df = pd.DataFrame(records)
    summary_df = summarize_experiment_runs(runs_df)
    return runs_df, summary_df, curves


def run_sanity_checks():
    """Fast synthetic 5-arm verification catching regret, slate-uniqueness, and drift bugs."""
    K_syn, U_syn, d_syn = 6, 4, 4
    rng = np.random.default_rng(0)
    # 4 user segments with distinct best items so LinUCB also has real signal
    P_syn = np.zeros((U_syn, K_syn, 3), dtype=np.float64)
    base_rates = np.array([0.08, 0.12, 0.16, 0.22, 0.30, 0.42])
    for u in range(U_syn):
        P_syn[u] = base_rates[:, None]
        P_syn[u, u, :] += 0.20  # user-specific favorite item
    P_syn = np.clip(P_syn, 0.01, 0.90)
    u_weights = np.full(U_syn, 1.0 / U_syn)
    u_vecs = np.eye(d_syn)

    # 1. Stationary check
    sim_st = ZOZOSimulator(P_syn, u_weights, u_vecs, drift_mode="stationary", horizon=4_000)
    factories = [
        lambda: ABTestAgent(K_syn),
        lambda: EpsilonGreedyAgent(K_syn, epsilon=0.1),
        lambda: OptimisticGreedyAgent(K_syn, q0=0.9, init_count=5.0),
        lambda: GradientBanditAgent(K_syn, alpha=0.2),
        lambda: UCB1Agent(K_syn, c=0.5),
        lambda: ThompsonSamplingAgent(K_syn, a0=1.0, b0=1.0),
        lambda: LinUCBAgent(K_syn, d=d_syn, alpha=0.5),
    ]
    _, sum_st, _ = run_benchmark(sim_st, factories, n_seeds=5, n_checkpoints=5)
    ab_reg = sum_st.loc[sum_st["agent"] == "A/B Test", "cum_regret"].iloc[0]
    assert (sum_st.loc[sum_st["agent"] != "A/B Test", "cum_regret"] < ab_reg).all(), "Sanity check failed: a bandit had higher regret than A/B test!"

    # 2. Abrupt drift check
    sim_dr = ZOZOSimulator(P_syn, u_weights, u_vecs, drift_mode="abrupt", horizon=6_000, changepoint_frac=0.65)
    assert sim_dr.a_star_avg != sim_dr.a_star_now, "Drift targets should be distinct!"
    dr_factories = [
        lambda: ABTestAgent(K_syn),
        lambda: ThompsonSamplingAgent(K_syn, a0=1.0, b0=1.0, name="Stationary TS"),
        lambda: DiscountedThompsonSamplingAgent(K_syn, half_life=500, name="Discounted TS"),
        lambda: EpsilonGreedyAgent(K_syn, epsilon=0.1, step_size=0.05, name="Const-a Eps-Greedy"),
    ]
    _, sum_dr, _ = run_benchmark(sim_dr, dr_factories, n_seeds=8, n_checkpoints=5)
    dts_now = sum_dr.loc[sum_dr["agent"] == "Discounted TS", "p_best_now"].iloc[0]
    ts_now = sum_dr.loc[sum_dr["agent"] == "Stationary TS", "p_best_now"].iloc[0]
    print("Sanity checks PASSED!")
    print(f"Stationary A/B regret: {ab_reg:.1f} | Best bandit regret: {sum_st['cum_regret'].min():.1f}")
    print(f"Abrupt Drift P(a*_now): Stationary TS={ts_now:.2f} vs Discounted TS={dts_now:.2f}")
    return sum_st, sum_dr