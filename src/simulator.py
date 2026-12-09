import numpy as np


def _exact_oracle_rewards(P_tensor: np.ndarray) -> np.ndarray:
    """
    Compute exact maximum expected 3-slot reward per user for P_tensor of shape (U, K, 3).
    The optimal distinct triple is guaranteed to lie inside the union of the top-3 items per slot.
    """
    U, K, n_pos = P_tensor.shape
    assert n_pos == 3 and K >= 3
    oracle = np.empty(U, dtype=np.float64)
    for u in range(U):
        Pu = P_tensor[u]
        cand = np.unique(np.concatenate([
            np.argpartition(Pu[:, p], -3)[-3:] for p in range(3)
        ]))
        best_r = -1.0
        for i in cand:
            p0 = Pu[i, 0]
            for j in cand:
                if j == i:
                    continue
                p01 = p0 + Pu[j, 1]
                for k in cand:
                    if k == i or k == j:
                        continue
                    r = p01 + Pu[k, 2]
                    if r > best_r:
                        best_r = r
        oracle[u] = best_r
    return oracle


def make_stratified_item_subset(P_base: np.ndarray, user_weights: np.ndarray, K_sub: int) -> np.ndarray:
    """
    Select K_sub items preserving the full CTR spread (always includes top and bottom items
    plus evenly spaced CTR quantiles) so K=10, 40, 80 scaling comparisons stay apples-to-apples.
    """
    K_full = P_base.shape[1]
    if K_sub >= K_full:
        return np.arange(K_full, dtype=np.int32)
    marginal = (user_weights[:, None] * P_base[:, :, 0]).sum(axis=0)
    ranked = np.argsort(marginal)[::-1]  # best -> worst
    positions = np.unique(np.round(np.linspace(0, K_full - 1, K_sub)).astype(int))
    return ranked[positions]


class ZOZOSimulator:
    """
    Fast precomputed Monte Carlo simulator for ZOZOTOWN 3-slot recommendations.
    Supports stationary, abrupt-drift, and smooth gradual-drift regimes with optional CTR scaling.
    """
    def __init__(
        self,
        P_base: np.ndarray,
        user_weights: np.ndarray,
        user_vectors: np.ndarray,
        item_subset=None,
        ctr_scale: float = 1.0,
        drift_mode: str = "stationary",
        horizon: int = 50_000,
        changepoint_frac: float = 0.65,
        n_gradual_buckets: int = 25,
        max_prob: float = 0.95,
    ):
        self.P_raw = P_base if item_subset is None else P_base[:, item_subset, :]
        self.user_weights = np.asarray(user_weights, dtype=np.float64)
        self.user_weights /= self.user_weights.sum()
        self.user_vectors = np.asarray(user_vectors, dtype=np.float64)
        self.U, self.K, self.n_pos = self.P_raw.shape
        self.ctr_scale = float(ctr_scale)
        self.drift_mode = drift_mode
        self.horizon = int(horizon)
        self.changepoint_t = int(changepoint_frac * horizon)
        self.n_gradual_buckets = int(n_gradual_buckets)
        self.max_prob = float(max_prob)

        # Build drift multipliers from real item CTR hierarchy
        base_item_ctr = (self.user_weights[:, None] * self.P_raw[:, :, 0]).sum(axis=0)
        ranked = np.argsort(base_item_ctr)[::-1]
        self.m_early = np.ones(self.K, dtype=np.float64)
        self.m_late = np.ones(self.K, dtype=np.float64)

        if drift_mode in {"abrupt", "gradual"}:
            n_swap = min(3, self.K // 3)
            top_idx = ranked[:n_swap]
            mid_start = max(n_swap, self.K // 3)
            mid_idx = ranked[mid_start:mid_start + n_swap]
            for a_top, a_mid in zip(top_idx, mid_idx):
                self.m_late[a_top] = base_item_ctr[a_mid] / max(base_item_ctr[a_top], 1e-8)
                self.m_late[a_mid] = (1.15 * base_item_ctr[a_top]) / max(base_item_ctr[a_mid], 1e-8)

        self._P_early = np.clip(self.P_raw * self.ctr_scale * self.m_early[None, :, None], 1e-6, self.max_prob)
        self._P_late = np.clip(self.P_raw * self.ctr_scale * self.m_late[None, :, None], 1e-6, self.max_prob)

        # Precompute exact oracle rewards for fast O(1) lookup per step
        self._oracle_early = _exact_oracle_rewards(self._P_early)
        if drift_mode == "abrupt":
            self._oracle_late = _exact_oracle_rewards(self._P_late)
        elif drift_mode == "gradual":
            centers = (np.arange(self.n_gradual_buckets) + 0.5) / self.n_gradual_buckets
            self._bucket_lambdas = 1.0 / (1.0 + np.exp(-12.0 * (centers - changepoint_frac)))
            self._oracle_buckets = np.empty((self.n_gradual_buckets, self.U), dtype=np.float64)
            for b, lam in enumerate(self._bucket_lambdas):
                P_b = (1.0 - lam) * self._P_early + lam * self._P_late
                self._oracle_buckets[b] = _exact_oracle_rewards(P_b)

        # Baseline expected CTR (useful for empirical-Bayes priors)
        self.base_ctr = float((self.user_weights[:, None, None] * self._P_early).sum() / (self.K * self.n_pos))
        self.a_star_avg, self.a_star_now, self.avg_ctrs, self.now_ctrs = self._compute_true_targets()

    def _bucket_idx(self, t: int) -> int:
        return min(self.n_gradual_buckets - 1, (t * self.n_gradual_buckets) // max(self.horizon, 1))

    def _blend_lambda(self, t: int) -> float:
        if self.drift_mode == "stationary":
            return 0.0
        if self.drift_mode == "abrupt":
            return 1.0 if t >= self.changepoint_t else 0.0
        if self.drift_mode == "gradual":
            return float(self._bucket_lambdas[self._bucket_idx(t)])
        raise ValueError(f"Unknown drift_mode: {self.drift_mode}")

    def step(self, u_idx: int, t: int, slate: np.ndarray, rng: np.random.Generator):
        """
        Evaluate a 3-item slate for user u_idx at step t.
        Returns: (clicks, expected_reward, oracle_expected_reward)
        """
        if self.drift_mode == "stationary":
            slot_probs = self._P_early[u_idx, slate, [0, 1, 2]]
            oracle_r = self._oracle_early[u_idx]
        elif self.drift_mode == "abrupt":
            if t < self.changepoint_t:
                slot_probs = self._P_early[u_idx, slate, [0, 1, 2]]
                oracle_r = self._oracle_early[u_idx]
            else:
                slot_probs = self._P_late[u_idx, slate, [0, 1, 2]]
                oracle_r = self._oracle_late[u_idx]
        else:
            b = self._bucket_idx(t)
            lam = self._bucket_lambdas[b]
            slot_probs = (
                (1.0 - lam) * self._P_early[u_idx, slate, [0, 1, 2]]
                + lam * self._P_late[u_idx, slate, [0, 1, 2]]
            )
            oracle_r = self._oracle_buckets[b, u_idx]

        clicks = (rng.random(3) < slot_probs).astype(np.int8)
        return clicks, float(slot_probs.sum()), float(oracle_r)

    def _compute_true_targets(self):
        ts = np.arange(self.horizon, dtype=np.int64)
        if self.drift_mode == "stationary":
            mean_lam, end_lam = 0.0, 0.0
        elif self.drift_mode == "abrupt":
            mean_lam = float((ts >= self.changepoint_t).mean())
            end_lam = 1.0
        else:
            buckets = np.minimum(self.n_gradual_buckets - 1, (ts * self.n_gradual_buckets) // max(self.horizon, 1))
            lams = self._bucket_lambdas[buckets]
            mean_lam, end_lam = float(lams.mean()), float(lams[-1])

        early_m = (self.user_weights[:, None] * self._P_early[:, :, 0]).sum(axis=0)
        late_m = (self.user_weights[:, None] * self._P_late[:, :, 0]).sum(axis=0)
        avg_ctrs = (1.0 - mean_lam) * early_m + mean_lam * late_m
        now_ctrs = (1.0 - end_lam) * early_m + end_lam * late_m
        return int(avg_ctrs.argmax()), int(now_ctrs.argmax()), avg_ctrs, now_ctrs


def load_simulator(npz_path="artifacts/zozo_simulator.npz", **kwargs) -> ZOZOSimulator:
    data = np.load(npz_path)
    return ZOZOSimulator(data["P_base"], data["user_weights"], data["user_vectors"], **kwargs)