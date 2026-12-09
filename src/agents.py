import numpy as np


def _top_k_distinct(scores: np.ndarray, n_slots: int, rng: np.random.Generator) -> np.ndarray:
    """Return top n_slots distinct arm indices in descending score order with random tie-breaking."""
    noisy = scores + rng.uniform(0.0, 1e-12, size=scores.shape[0])
    if len(noisy) <= n_slots:
        return np.argsort(noisy)[::-1][:n_slots]
    top = np.argpartition(noisy, -n_slots)[-n_slots:]
    return top[np.argsort(noisy[top])[::-1]]


class BaseBanditAgent:
    def __init__(self, K: int, n_slots: int = 3, name: str = "Base"):
        self.K = int(K)
        self.n_slots = int(n_slots)
        self.name = name

    def select_slate(self, x: np.ndarray, t: int, rng: np.random.Generator) -> np.ndarray:
        raise NotImplementedError

    def update(self, x: np.ndarray, slate: np.ndarray, clicks: np.ndarray) -> None:
        raise NotImplementedError

    def recommend_best(self) -> int:
        raise NotImplementedError


class ABTestAgent(BaseBanditAgent):
    """Fixed-horizon uniform random A/B test across K arms (3 distinct items per impression)."""
    def __init__(self, K: int, n_slots: int = 3, name: str = "A/B Test"):
        super().__init__(K, n_slots, name)
        self.counts = np.zeros(K, dtype=np.int64)
        self.rewards = np.zeros(K, dtype=np.float64)

    def select_slate(self, x: np.ndarray, t: int, rng: np.random.Generator) -> np.ndarray:
        return rng.choice(self.K, size=self.n_slots, replace=False)

    def update(self, x: np.ndarray, slate: np.ndarray, clicks: np.ndarray) -> None:
        self.counts[slate] += 1
        self.rewards[slate] += clicks

    def recommend_best(self) -> int:
        means = np.divide(self.rewards, np.maximum(self.counts, 1))
        return int(np.argmax(means))


class EpsilonGreedyAgent(BaseBanditAgent):
    """
    Epsilon-greedy bandit supporting:
      - stationary sample averages (step_size=None)
      - non-stationary constant step size (step_size=alpha in (0, 1))
      - optional inverse-sqrt epsilon decay (decay_rate > 0)
    """
    def __init__(
        self,
        K: int,
        epsilon: float = 0.1,
        step_size: float | None = None,
        decay_rate: float = 0.0,
        n_slots: int = 3,
        name: str | None = None,
    ):
        label = name or (f"Eps-Greedy (e={epsilon}, a={step_size})" if step_size else f"Eps-Greedy (e={epsilon})")
        super().__init__(K, n_slots, label)
        self.epsilon = float(epsilon)
        self.step_size = None if step_size is None else float(step_size)
        self.decay_rate = float(decay_rate)
        self.Q = np.zeros(K, dtype=np.float64)
        self.counts = np.zeros(K, dtype=np.int64)

    def select_slate(self, x: np.ndarray, t: int, rng: np.random.Generator) -> np.ndarray:
        eps_t = self.epsilon / np.sqrt(1.0 + self.decay_rate * t) if self.decay_rate > 0 else self.epsilon
        if rng.random() < eps_t:
            return rng.choice(self.K, size=self.n_slots, replace=False)
        return _top_k_distinct(self.Q, self.n_slots, rng)

    def update(self, x: np.ndarray, slate: np.ndarray, clicks: np.ndarray) -> None:
        self.counts[slate] += 1
        if self.step_size is None:
            self.Q[slate] += (clicks - self.Q[slate]) / self.counts[slate]
        else:
            self.Q[slate] += self.step_size * (clicks - self.Q[slate])

    def recommend_best(self) -> int:
        return int(np.argmax(self.Q))


class OptimisticGreedyAgent(BaseBanditAgent):
    """
    Greedy policy with optimistic initial values Q0.
    Uses pseudo-count init_count so optimism decays smoothly rather than vanishing on 1 zero-click pull.
    """
    def __init__(
        self,
        K: int,
        q0: float = 0.02,
        init_count: float = 10.0,
        n_slots: int = 3,
        name: str | None = None,
    ):
        super().__init__(K, n_slots, name or f"Optimistic Init (Q0={q0})")
        self.q0 = float(q0)
        self.init_count = float(init_count)
        self.counts = np.full(K, self.init_count, dtype=np.float64)
        self.rewards = np.full(K, self.init_count * self.q0, dtype=np.float64)
        self.real_counts = np.zeros(K, dtype=np.int64)
        self.real_rewards = np.zeros(K, dtype=np.float64)

    def select_slate(self, x: np.ndarray, t: int, rng: np.random.Generator) -> np.ndarray:
        return _top_k_distinct(self.rewards / self.counts, self.n_slots, rng)

    def update(self, x: np.ndarray, slate: np.ndarray, clicks: np.ndarray) -> None:
        self.counts[slate] += 1.0
        self.rewards[slate] += clicks
        self.real_counts[slate] += 1
        self.real_rewards[slate] += clicks

    def recommend_best(self) -> int:
        means = np.divide(self.real_rewards, np.maximum(self.real_counts, 1))
        return int(np.argmax(means))


class GradientBanditAgent(BaseBanditAgent):
    """Sutton & Barto preference-based Gradient Bandit with incremental reward baseline."""
    def __init__(self, K: int, alpha: float = 1.0, n_slots: int = 3, name: str | None = None):
        super().__init__(K, n_slots, name or f"Gradient Bandit (a={alpha})")
        self.alpha = float(alpha)
        self.H = np.zeros(K, dtype=np.float64)
        self.avg_reward = 0.0
        self.n_obs = 0
        self._last_probs = np.full(K, 1.0 / K, dtype=np.float64)

    def _softmax(self) -> np.ndarray:
        h = self.H - self.H.max()
        e = np.exp(np.clip(h, -40.0, 0.0))
        probs = np.maximum(e / e.sum(), 1e-12)
        probs /= probs.sum()
        return probs

    def select_slate(self, x: np.ndarray, t: int, rng: np.random.Generator) -> np.ndarray:
        probs = self._softmax()
        self._last_probs = probs
        return rng.choice(self.K, size=self.n_slots, replace=False, p=probs)

    def update(self, x: np.ndarray, slate: np.ndarray, clicks: np.ndarray) -> None:
        probs = self._last_probs
        for a, r in zip(slate, clicks):
            self.n_obs += 1
            self.avg_reward += (float(r) - self.avg_reward) / self.n_obs
            adv = float(r) - self.avg_reward
            self.H -= self.alpha * adv * probs
            self.H[a] += self.alpha * adv
        self.H -= self.H.mean()  # keep zero-centered for numerical stability

    def recommend_best(self) -> int:
        return int(np.argmax(self.H))


class UCB1Agent(BaseBanditAgent):
    """Upper Confidence Bound (UCB1) with tunable exploration constant c."""
    def __init__(self, K: int, c: float = 0.1, n_slots: int = 3, name: str | None = None):
        super().__init__(K, n_slots, name or f"UCB1 (c={c})")
        self.c = float(c)
        self.counts = np.zeros(K, dtype=np.int64)
        self.Q = np.zeros(K, dtype=np.float64)
        self.total_pulls = 0

    def select_slate(self, x: np.ndarray, t: int, rng: np.random.Generator) -> np.ndarray:
        unpulled = np.flatnonzero(self.counts == 0)
        if len(unpulled) >= self.n_slots:
            return rng.choice(unpulled, size=self.n_slots, replace=False)
        log_n = np.log(max(self.total_pulls, 2))
        scores = np.where(
            self.counts > 0,
            self.Q + self.c * np.sqrt(log_n / np.maximum(self.counts, 1)),
            np.inf,
        )
        return _top_k_distinct(scores, self.n_slots, rng)

    def update(self, x: np.ndarray, slate: np.ndarray, clicks: np.ndarray) -> None:
        self.total_pulls += len(slate)
        self.counts[slate] += 1
        self.Q[slate] += (clicks - self.Q[slate]) / self.counts[slate]

    def recommend_best(self) -> int:
        return int(np.argmax(self.Q))


class ThompsonSamplingAgent(BaseBanditAgent):
    """Beta-Bernoulli Thompson Sampling with configurable Beta(a0, b0) prior."""
    def __init__(self, K: int, a0: float = 1.0, b0: float = 1.0, n_slots: int = 3, name: str | None = None):
        super().__init__(K, n_slots, name or f"Thompson Sampling (a0={a0:.2f})")
        self.alpha = np.full(K, float(a0), dtype=np.float64)
        self.beta = np.full(K, float(b0), dtype=np.float64)

    @classmethod
    def with_empirical_prior(cls, K: int, base_ctr: float, strength: float = 20.0, n_slots: int = 3, name=None):
        a0 = max(base_ctr * strength, 1e-3)
        b0 = max((1.0 - base_ctr) * strength, 1e-3)
        return cls(K, a0=a0, b0=b0, n_slots=n_slots, name=name or f"TS (prior_n={strength:g})")

    def select_slate(self, x: np.ndarray, t: int, rng: np.random.Generator) -> np.ndarray:
        theta = rng.beta(self.alpha, self.beta)
        return _top_k_distinct(theta, self.n_slots, rng)

    def update(self, x: np.ndarray, slate: np.ndarray, clicks: np.ndarray) -> None:
        self.alpha[slate] += clicks
        self.beta[slate] += (1.0 - clicks)

    def recommend_best(self) -> int:
        post_mean = self.alpha / (self.alpha + self.beta)
        return int(np.argmax(post_mean))


class DiscountedThompsonSamplingAgent(BaseBanditAgent):
    """
    Non-stationary Discounted Beta-Bernoulli Thompson Sampling (Raj & Kalyani, 2017).
    Decays accumulated evidence toward the prior with half-life `half_life` impressions.
    """
    def __init__(
        self,
        K: int,
        half_life: float = 3000.0,
        a0: float = 1.0,
        b0: float = 1.0,
        n_slots: int = 3,
        name: str | None = None,
    ):
        super().__init__(K, n_slots, name or f"Discounted TS (HL={int(half_life)})")
        self.a0 = float(a0)
        self.b0 = float(b0)
        self.gamma = float(0.5 ** (1.0 / half_life))
        self.alpha = np.full(K, self.a0, dtype=np.float64)
        self.beta = np.full(K, self.b0, dtype=np.float64)

    def select_slate(self, x: np.ndarray, t: int, rng: np.random.Generator) -> np.ndarray:
        theta = rng.beta(self.alpha, self.beta)
        return _top_k_distinct(theta, self.n_slots, rng)

    def update(self, x: np.ndarray, slate: np.ndarray, clicks: np.ndarray) -> None:
        self.alpha = self.a0 + self.gamma * (self.alpha - self.a0)
        self.beta = self.b0 + self.gamma * (self.beta - self.b0)
        self.alpha[slate] += clicks
        self.beta[slate] += (1.0 - clicks)

    def recommend_best(self) -> int:
        post_mean = self.alpha / (self.alpha + self.beta)
        return int(np.argmax(post_mean))


class LinUCBAgent(BaseBanditAgent):
    """
    Disjoint LinUCB (Li et al., 2010) with exact Sherman-Morrison O(d^2) inverse updates.
    Tracks running empirical mean context x_bar to recommend the best average item a*.
    """
    def __init__(
        self,
        K: int,
        d: int,
        alpha: float = 0.1,
        ridge: float = 1.0,
        n_slots: int = 3,
        name: str | None = None,
    ):
        super().__init__(K, n_slots, name or f"LinUCB (a={alpha})")
        self.d = int(d)
        self.alpha = float(alpha)
        self.ridge = float(ridge)
        self.A_inv = np.broadcast_to(np.eye(d, dtype=np.float64) / ridge, (K, d, d)).copy()
        self.b = np.zeros((K, d), dtype=np.float64)
        self.theta = np.zeros((K, d), dtype=np.float64)
        self.x_sum = np.zeros(d, dtype=np.float64)
        self.n_steps = 0

    def select_slate(self, x: np.ndarray, t: int, rng: np.random.Generator) -> np.ndarray:
        # Vectorized scoring across all K arms: mean = theta @ x, bonus = alpha * sqrt(x^T A_inv x)
        means = self.theta @ x
        Ax = self.A_inv @ x  # (K, d)
        quad = np.maximum(np.sum(Ax * x, axis=1), 0.0)
        ucb = means + self.alpha * np.sqrt(quad)
        return _top_k_distinct(ucb, self.n_slots, rng)

    def update(self, x: np.ndarray, slate: np.ndarray, clicks: np.ndarray) -> None:
        self.n_steps += 1
        self.x_sum += x
        for a, r in zip(slate, clicks):
            A_inv_x = self.A_inv[a] @ x
            denom = 1.0 + float(x @ A_inv_x)
            self.A_inv[a] -= np.outer(A_inv_x, A_inv_x) / denom
            if r != 0:
                self.b[a] += float(r) * x
            self.theta[a] = self.A_inv[a] @ self.b[a]

    def recommend_best(self) -> int:
        x_bar = self.x_sum / max(self.n_steps, 1)
        avg_scores = self.theta @ x_bar
        return int(np.argmax(avg_scores))