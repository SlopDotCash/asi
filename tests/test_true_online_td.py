"""Tests for the True Online TD(lambda) learner with Dutch traces.

Verifies the key correctness properties from van Seijen et al. 2016:
- TD(0) equivalence to standard semi-gradient TD(0).
- Lambda=1, gamma=1 reduces to incremental Monte Carlo.
- Forward-view equivalence: online True Online TD(lambda) matches the
  offline lambda-return TD update on a known problem.
- Convergence to known V on the standard random-walk MDP.
- JIT and scan compatibility.
"""

from __future__ import annotations

import chex
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from alberta_framework import (
    LMS,
    LinearLearner,
    TrueOnlineTDLearner,
    TrueOnlineTDState,
    TrueOnlineTDUpdateResult,
)
from alberta_framework.core.learners import run_true_online_td_loop

# =============================================================================
# Init / shape
# =============================================================================


class TestInit:
    def test_init_shape_and_zero(self) -> None:
        learner = TrueOnlineTDLearner(step_size=0.1, trace_decay=0.5)
        state = learner.init(7)
        chex.assert_shape(state.weights, (7,))
        chex.assert_shape(state.eligibility_traces, (7,))
        chex.assert_trees_all_close(state.weights, jnp.zeros(7))
        chex.assert_trees_all_close(state.eligibility_traces, jnp.zeros(7))
        assert float(state.bias) == 0.0
        assert float(state.bias_eligibility_trace) == 0.0
        assert float(state.v_old) == 0.0

    def test_predict_zero_initial(self) -> None:
        learner = TrueOnlineTDLearner(step_size=0.1)
        state = learner.init(3)
        pred = learner.predict(state, jnp.array([1.0, 2.0, 3.0]))
        chex.assert_trees_all_close(pred, jnp.array([0.0]))

    @pytest.mark.parametrize("step_size", [float("nan"), float("inf"), 0.0, -0.1, True])
    def test_rejects_illegal_step_size(self, step_size: object) -> None:
        with pytest.raises(ValueError, match="step_size"):
            TrueOnlineTDLearner(step_size=step_size)  # type: ignore[arg-type]

    @pytest.mark.parametrize("trace_decay", [float("nan"), float("inf"), -0.1, 1.5, True])
    def test_rejects_illegal_trace_decay(self, trace_decay: object) -> None:
        with pytest.raises(ValueError, match="trace_decay"):
            TrueOnlineTDLearner(trace_decay=trace_decay)  # type: ignore[arg-type]

    def test_rejects_trace_decay_below_one_that_narrows_to_float32_one(self) -> None:
        with pytest.raises(ValueError, match="must remain below one"):
            TrueOnlineTDLearner(trace_decay=1.0 - 2.0**-25)

    def test_exact_one_and_largest_float32_below_one_trace_decay_stay_legal(
        self,
    ) -> None:
        assert TrueOnlineTDLearner(trace_decay=1.0)._trace_decay == 1.0
        learner = TrueOnlineTDLearner(trace_decay=1.0 - 2.0**-24)
        assert learner._trace_decay == 1.0 - 2.0**-24

    def test_legal_zero_trace_decay_is_td0(self) -> None:
        learner = TrueOnlineTDLearner(step_size=0.05, trace_decay=0.0)
        assert learner._trace_decay == 0.0

    def test_inf_reward_silent_feature_holds_finite_state(self) -> None:
        """Inf reward * a silent feature is 0*inf = NaN in the Dutch-trace update.

        Fail-closed: keep the previous finite weights, traces, and v_old.
        """
        learner = TrueOnlineTDLearner(step_size=0.1, trace_decay=0.5)
        state = learner.init(2)
        obs = jnp.array([0.0, 1.0], dtype=jnp.float32)
        nxt = jnp.zeros(2, dtype=jnp.float32)
        result = learner.update(
            state,
            obs,
            jnp.array(jnp.inf, dtype=jnp.float32),
            nxt,
            jnp.array(0.0, dtype=jnp.float32),
        )
        assert bool(jnp.all(jnp.isfinite(result.state.weights)))
        assert bool(jnp.isfinite(result.state.bias))
        assert bool(jnp.all(jnp.isfinite(result.state.eligibility_traces)))
        assert bool(jnp.isfinite(result.state.v_old))
        chex.assert_trees_all_close(result.state.weights, state.weights)
        chex.assert_trees_all_close(result.state.eligibility_traces, state.eligibility_traces)
        chex.assert_trees_all_close(result.state.v_old, state.v_old)
        assert not bool(result.update_applied)
        chex.assert_trees_all_close(result.td_error, jnp.zeros_like(result.td_error))
        chex.assert_trees_all_close(result.metrics, jnp.zeros_like(result.metrics))
        assert bool(jnp.all(jnp.isfinite(result.prediction)))
        assert bool(jnp.all(jnp.isfinite(result.next_prediction)))

    def test_zero_gamma_does_not_multiply_inf_next_observation(self) -> None:
        """gamma=0 must skip V(s') so an unused inf next observation can still commit."""
        learner = TrueOnlineTDLearner(step_size=0.1, trace_decay=0.5)
        state = learner.init(2)
        observation = jnp.array([1.0, 0.0], dtype=jnp.float32)
        reward = jnp.array(0.25, dtype=jnp.float32)
        next_observation = jnp.array([jnp.inf, 0.0], dtype=jnp.float32)
        raw = jnp.asarray(0.0, dtype=jnp.float32) * jnp.asarray(jnp.inf, dtype=jnp.float32)
        assert not bool(jnp.isfinite(raw))

        result = learner.update(
            state,
            observation,
            reward,
            next_observation,
            jnp.array(0.0, dtype=jnp.float32),
        )
        assert bool(result.update_applied)
        chex.assert_tree_all_finite(result.state.weights)
        chex.assert_tree_all_finite(result.td_error)
        finite_next = learner.update(
            state,
            observation,
            reward,
            jnp.zeros_like(next_observation),
            jnp.array(0.0, dtype=jnp.float32),
        )
        chex.assert_trees_all_close(result.state.weights, finite_next.state.weights)
        chex.assert_trees_all_close(result.td_error, finite_next.td_error)


# =============================================================================
# TD(0) equivalence to supervised LMS for one-step gamma=0 supervision
# =============================================================================


class TestLambdaZeroEquivalence:
    """With lambda=0 and gamma=0, True Online TD(lambda) reduces to LMS:
    w_{t+1} = w_t + alpha * (R - V) * phi_t.
    """

    def test_lambda0_gamma0_matches_lms(self) -> None:
        feature_dim = 4
        alpha = 0.1
        n_steps = 50

        # Generate observations and 1-step targets ("rewards")
        key = jr.key(0)
        k_x, k_y = jr.split(key)
        observations = jr.normal(k_x, (n_steps, feature_dim))
        rewards = jr.normal(k_y, (n_steps,))

        # Run True Online TD with gamma=0, lambda=0
        td_learner = TrueOnlineTDLearner(step_size=alpha, trace_decay=0.0)
        td_state = td_learner.init(feature_dim)
        for t in range(n_steps):
            res = td_learner.update(
                td_state,
                observations[t],
                jnp.asarray(rewards[t], dtype=jnp.float32),
                jnp.zeros(feature_dim),  # next_obs irrelevant since gamma=0
                jnp.float32(0.0),
            )
            td_state = res.state

        # Run plain LMS supervised on the same (obs, reward) pairs
        lms_learner = LinearLearner(optimizer=LMS(step_size=alpha))
        lms_state = lms_learner.init(feature_dim)
        for t in range(n_steps):
            lms_res = lms_learner.update(
                lms_state, observations[t], jnp.atleast_1d(rewards[t])
            )
            lms_state = lms_res.state

        # Final weights and bias must match
        chex.assert_trees_all_close(td_state.weights, lms_state.weights, atol=1e-5)
        chex.assert_trees_all_close(td_state.bias, lms_state.bias, atol=1e-5)


# =============================================================================
# Lambda=1, terminating chain == Monte-Carlo
# =============================================================================


class TestLambdaOneMonteCarlo:
    """With lambda=1 on a terminating chain, value estimates climb toward
    the MC return; the test verifies *monotonic improvement* (estimates
    higher after 200 episodes than after 5) rather than exact match,
    because with one-hot features plus a free bias the algorithm has
    multiple equivalent fixed points (b + w_i = G_i)."""

    def test_lambda1_chain_estimates_grow_toward_mc(self) -> None:
        n_states = 5
        alpha = 0.05
        eye = np.eye(n_states, dtype=np.float32)

        def run_for(n_episodes: int) -> np.ndarray:
            learner = TrueOnlineTDLearner(step_size=alpha, trace_decay=1.0)
            state = learner.init(n_states)
            for _ in range(n_episodes):
                for t in range(n_states):
                    phi_t = jnp.asarray(eye[t])
                    phi_next = (
                        jnp.asarray(eye[t + 1])
                        if t + 1 < n_states
                        else jnp.zeros(n_states, dtype=jnp.float32)
                    )
                    reward = jnp.float32(1.0 if t == n_states - 1 else 0.0)
                    gamma = jnp.float32(1.0 if t + 1 < n_states else 0.0)
                    res = learner.update(state, phi_t, reward, phi_next, gamma)
                    state = res.state
            return np.asarray(
                [
                    float(jnp.dot(state.weights, jnp.asarray(eye[s])) + state.bias)
                    for s in range(n_states)
                ]
            )

        v_few = run_for(5)
        v_many = run_for(200)

        # After 200 episodes, every state's estimate should be substantially
        # closer to the MC return (1.0) than after only 5 episodes.
        for s in range(n_states):
            err_few = abs(v_few[s] - 1.0)
            err_many = abs(v_many[s] - 1.0)
            assert err_many < err_few, (
                f"State {s}: error not improving (5ep={err_few}, 200ep={err_many})"
            )


# =============================================================================
# Forward-view equivalence on a small fixed-policy MDP
# =============================================================================


class TestForwardViewEquivalence:
    """Verify True Online TD(lambda) tracks the offline lambda-return target
    in the small-alpha limit on a trivial 1-step problem.

    On a sequence of 1-step transitions where every transition is an
    "episode" boundary (gamma=0), the lambda parameter is irrelevant
    (the trace decays to phi_t at every step), so TD(0)/TD(lambda)/MC
    all agree. This is a sanity check that the algorithm tracks the
    expected fixed point.
    """

    def test_zero_gamma_target_equals_reward(self) -> None:
        feature_dim = 3
        alpha = 0.05
        n_steps = 100
        lam = 0.7

        key = jr.key(7)
        k_obs, k_rew = jr.split(key)
        obs = jr.normal(k_obs, (n_steps, feature_dim))
        rewards = jr.normal(k_rew, (n_steps,))

        # All transitions terminal: gamma=0 means TD target == reward.
        td_learner = TrueOnlineTDLearner(step_size=alpha, trace_decay=lam)
        td_state = td_learner.init(feature_dim)
        for t in range(n_steps):
            res = td_learner.update(
                td_state,
                obs[t],
                rewards[t],
                jnp.zeros(feature_dim),
                jnp.float32(0.0),
            )
            td_state = res.state

        # Equivalent LMS run (target == reward)
        lms = LinearLearner(optimizer=LMS(step_size=alpha))
        lms_state = lms.init(feature_dim)
        for t in range(n_steps):
            res2 = lms.update(lms_state, obs[t], jnp.atleast_1d(rewards[t]))
            lms_state = res2.state

        # With gamma=0, the Dutch correction vanishes; so True Online TD
        # collapses to LMS regardless of lambda.
        chex.assert_trees_all_close(td_state.weights, lms_state.weights, atol=1e-5)
        chex.assert_trees_all_close(td_state.bias, lms_state.bias, atol=1e-5)


# =============================================================================
# 5-state random walk (Sutton & Barto Example 6.2 / 12.1)
# =============================================================================


def _random_walk_v_true() -> np.ndarray:
    """True V values for the symmetric 5-state random walk with
    rewards=0 except +1 at right terminal."""
    return np.array([1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6], dtype=np.float32)


def _generate_random_walk_trajectory(
    key: chex.PRNGKey, n_states: int = 5
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run one episode of the symmetric random walk starting from the
    middle state. Returns (observations, rewards, next_obs, gammas) arrays
    where observations are one-hot encodings of the non-terminal states.
    """
    rng = np.random.default_rng(int(jr.randint(key, (), 0, 2**31 - 1)))
    eye = np.eye(n_states, dtype=np.float32)
    state = n_states // 2
    obs_list: list[np.ndarray] = []
    next_obs_list: list[np.ndarray] = []
    rewards_list: list[float] = []
    gammas_list: list[float] = []

    while True:
        obs = eye[state]
        action = rng.integers(0, 2)  # 0 = left, 1 = right
        new_state = state - 1 if action == 0 else state + 1
        if new_state < 0:
            # left terminal: reward 0
            rewards_list.append(0.0)
            next_obs_list.append(np.zeros(n_states, dtype=np.float32))
            gammas_list.append(0.0)
            obs_list.append(obs)
            break
        elif new_state >= n_states:
            # right terminal: reward 1
            rewards_list.append(1.0)
            next_obs_list.append(np.zeros(n_states, dtype=np.float32))
            gammas_list.append(0.0)
            obs_list.append(obs)
            break
        else:
            rewards_list.append(0.0)
            next_obs_list.append(eye[new_state])
            gammas_list.append(1.0)
            obs_list.append(obs)
            state = new_state

    return (
        np.array(obs_list, dtype=np.float32),
        np.array(rewards_list, dtype=np.float32),
        np.array(next_obs_list, dtype=np.float32),
        np.array(gammas_list, dtype=np.float32),
    )


class TestRandomWalkConvergence:
    """Sutton & Barto 5-state random walk should converge to true V values."""

    def test_lambda0_converges(self) -> None:
        learner = TrueOnlineTDLearner(step_size=0.05, trace_decay=0.0)
        state = learner.init(5)

        # Run many episodes
        key = jr.key(42)
        for _ in range(500):
            key, k_ep = jr.split(key)
            obs, rew, nxt, gam = _generate_random_walk_trajectory(k_ep)
            for t in range(len(rew)):
                res = learner.update(
                    state,
                    jnp.asarray(obs[t]),
                    jnp.asarray(rew[t]),
                    jnp.asarray(nxt[t]),
                    jnp.asarray(gam[t]),
                )
                state = res.state

        v_true = _random_walk_v_true()
        v_estimated = np.asarray(state.weights) + float(state.bias)
        rmse = float(np.sqrt(np.mean((v_estimated - v_true) ** 2)))
        # Should be well within 0.10 RMSE after 500 episodes with alpha=0.05
        assert rmse < 0.10, f"RMSE {rmse} too high vs true V {v_true}"

    def test_lambda_nonzero_also_converges(self) -> None:
        """TD(lambda) with lambda=0.5 should also converge on the random-walk
        task. Sufficient evidence that the trace-correction code path is
        functioning correctly. (Whether one lambda beats another in finite
        episodes is hyperparameter-sensitive and not robustly testable.)"""
        learner = TrueOnlineTDLearner(step_size=0.025, trace_decay=0.5)
        state = learner.init(5)

        key = jr.key(123)
        for _ in range(800):
            key, k_ep = jr.split(key)
            obs, rew, nxt, gam = _generate_random_walk_trajectory(k_ep)
            for t in range(len(rew)):
                res = learner.update(
                    state,
                    jnp.asarray(obs[t]),
                    jnp.asarray(rew[t]),
                    jnp.asarray(nxt[t]),
                    jnp.asarray(gam[t]),
                )
                state = res.state

        v_true = _random_walk_v_true()
        v_est = np.asarray(state.weights) + float(state.bias)
        rmse = float(np.sqrt(np.mean((v_est - v_true) ** 2)))
        assert rmse < 0.15, f"TD(0.5) RMSE {rmse} did not converge on random walk"


# =============================================================================
# JIT and scan compatibility
# =============================================================================


class TestJitAndScan:
    def test_predict_jit(self) -> None:
        learner = TrueOnlineTDLearner(step_size=0.1, trace_decay=0.5)
        state = learner.init(4)
        # The decorator already JITs; calling repeatedly verifies tracing.
        p1 = learner.predict(state, jnp.ones(4))
        p2 = learner.predict(state, jnp.ones(4))
        chex.assert_trees_all_close(p1, p2)

    def test_update_jit(self) -> None:
        learner = TrueOnlineTDLearner(step_size=0.1, trace_decay=0.5)
        state = learner.init(4)
        result = learner.update(
            state,
            jnp.ones(4),
            jnp.float32(1.0),
            jnp.ones(4),
            jnp.float32(0.9),
        )
        assert isinstance(result, TrueOnlineTDUpdateResult)

    def test_scan_loop_via_run_true_online_td_loop(self) -> None:
        from alberta_framework.core.types import TDTimeStep
        from alberta_framework.streams.synthetic import RandomWalkStream

        # Build a TDStream wrapper around RandomWalkStream
        class TDRWStream:
            feature_dim = 5

            def __init__(self) -> None:
                self._inner = RandomWalkStream(feature_dim=5, drift_rate=0.0)

            def init(self, key: jax.Array) -> object:
                return self._inner.init(key)

            def step(self, state: object, idx: jax.Array) -> tuple[TDTimeStep, object]:
                ts, new_state = self._inner.step(state, idx)  # type: ignore[arg-type]
                # Construct a TD transition with reward = target, gamma=0 (degenerate
                # self-supervised TD problem just to exercise the scan loop)
                td_step = TDTimeStep(  # type: ignore[call-arg]
                    observation=ts.observation,
                    reward=jnp.squeeze(ts.target),
                    next_observation=jnp.zeros_like(ts.observation),
                    gamma=jnp.float32(0.0),
                )
                return td_step, new_state

        learner = TrueOnlineTDLearner(step_size=0.05, trace_decay=0.5)
        stream = TDRWStream()
        final_state, metrics = run_true_online_td_loop(
            learner, stream, num_steps=50, key=jr.key(0)
        )
        chex.assert_shape(metrics, (50, 4))
        chex.assert_tree_all_finite(final_state.weights)
        assert isinstance(final_state, TrueOnlineTDState)


# =============================================================================
# Sanity: V_old propagation
# =============================================================================


class TestVOldPropagation:
    """V_old at step t should equal V(s_t) computed with weights from t-1
    (i.e., before the update at step t-1)."""

    def test_v_old_equals_prior_step_v_next(self) -> None:
        learner = TrueOnlineTDLearner(step_size=0.05, trace_decay=0.7)
        state = learner.init(3)

        obs0 = jnp.array([1.0, 0.5, -0.3])
        obs1 = jnp.array([0.0, 1.0, 0.2])
        obs2 = jnp.array([-1.0, 0.5, 0.0])
        rewards = [jnp.float32(0.5), jnp.float32(-0.2), jnp.float32(0.0)]
        gammas = [jnp.float32(0.9), jnp.float32(0.9), jnp.float32(0.0)]

        # Compute v_next for step 0 manually using initial (zero) weights
        expected_v_old_step1 = 0.0  # zero weights => V'(s_1) = 0

        # Step 0
        r0 = learner.update(state, obs0, rewards[0], obs1, gammas[0])
        # After step 0, v_old should be V'(s_1) computed with the initial weights = 0
        np.testing.assert_allclose(float(r0.state.v_old), expected_v_old_step1, atol=1e-6)

        # Step 1 — weights have been updated
        weights_after_step0 = r0.state.weights
        bias_after_step0 = r0.state.bias
        # V'(s_2) computed with the current weights (i.e., after step 0)
        expected_v_old_step2 = float(jnp.dot(weights_after_step0, obs2) + bias_after_step0)

        r1 = learner.update(r0.state, obs1, rewards[1], obs2, gammas[1])
        np.testing.assert_allclose(float(r1.state.v_old), expected_v_old_step2, atol=1e-6)


# =============================================================================
# Trace decay uses the prior transition's discount (S&B 2nd ed. eqs. 12.23/12.25)
# =============================================================================


def _reference_true_online_td(
    observations: list[np.ndarray],
    rewards: list[float],
    next_observations: list[np.ndarray],
    gammas: list[float],
    *,
    alpha: float,
    lam: float,
) -> tuple[np.ndarray, float]:
    """van Seijen et al. (2016) true online TD(lambda), linear with an always-on
    bias feature and per-transition discounts.

    The Dutch trace decays by ``gamma_t * lam`` where ``gamma_t`` is the
    discount of the transition INTO ``S_t`` (1.0 before the first update);
    ``gamma_{t+1}`` (0 at terminal) enters only the TD-error bootstrap.
    """
    dim = len(observations[0]) + 1
    w = np.zeros(dim, dtype=np.float64)
    z = np.zeros(dim, dtype=np.float64)
    v_old = 0.0
    previous_gamma = 1.0
    for x, r, x_next, gamma in zip(observations, rewards, next_observations, gammas, strict=True):
        xa = np.append(np.asarray(x, dtype=np.float64), 1.0)
        xna = np.append(np.asarray(x_next, dtype=np.float64), 1.0)
        v = w @ xa
        v_next = 0.0 if gamma == 0.0 else w @ xna
        delta = r + gamma * v_next - v
        decay = previous_gamma * lam
        z = decay * z + (1.0 - alpha * decay * (z @ xa)) * xa
        w = w + alpha * (delta + v - v_old) * z - alpha * (v - v_old) * xa
        v_old = v_next
        previous_gamma = gamma
    return w[:-1], float(w[-1])


class TestTraceDecaysWithPriorTransitionDiscount:
    """The discount passed to ``update`` is ``gamma_{t+1}`` and belongs to the
    TD-error bootstrap only. Decaying the Dutch trace by it multiplied the whole
    in-episode trace by zero on the update that carries the terminal reward, so
    lambda was silently forced to 0 exactly where credit assignment matters."""

    @staticmethod
    def _run(learner, observations, rewards, next_observations, gammas):
        state = learner.init(len(observations[0]))
        for x, r, x_next, gamma in zip(
            observations, rewards, next_observations, gammas, strict=True
        ):
            result = learner.update(
                state,
                jnp.asarray(x, dtype=jnp.float32),
                jnp.float32(r),
                jnp.asarray(x_next, dtype=jnp.float32),
                jnp.float32(gamma),
            )
            assert bool(result.update_applied)
            state = result.state
        return state

    def test_terminal_update_credits_pre_terminal_feature(self) -> None:
        alpha, lam = 0.1, 1.0
        eye = np.eye(2, dtype=np.float32)
        observations = [eye[0], eye[1]]
        next_observations = [eye[1], np.zeros(2, dtype=np.float32)]
        rewards = [0.0, 1.0]
        gammas = [0.9, 0.0]

        state = self._run(
            TrueOnlineTDLearner(step_size=alpha, trace_decay=lam),
            observations,
            rewards,
            next_observations,
            gammas,
        )
        expected_w, expected_b = _reference_true_online_td(
            observations, rewards, next_observations, gammas, alpha=alpha, lam=lam
        )
        np.testing.assert_allclose(state.weights, expected_w, rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(float(state.bias), expected_b, rtol=1e-5, atol=1e-7)
        # The pre-terminal state's feature must be credited for the terminal reward.
        assert float(state.weights[0]) > 0.0

    def test_variable_discounts_decay_by_the_retained_transition_discount(self) -> None:
        alpha, lam = 0.1, 0.8
        eye = np.eye(3, dtype=np.float32)
        observations = [eye[0], eye[1], eye[2]]
        next_observations = [eye[1], eye[2], np.zeros(3, dtype=np.float32)]
        rewards = [0.25, -0.5, 1.0]
        gammas = [0.5, 0.9, 0.0]

        state = self._run(
            TrueOnlineTDLearner(step_size=alpha, trace_decay=lam),
            observations,
            rewards,
            next_observations,
            gammas,
        )
        expected_w, expected_b = _reference_true_online_td(
            observations, rewards, next_observations, gammas, alpha=alpha, lam=lam
        )
        np.testing.assert_allclose(state.weights, expected_w, rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(float(state.bias), expected_b, rtol=1e-5, atol=1e-7)

    def test_previous_gamma_is_seeded_inert_and_advances(self) -> None:
        learner = TrueOnlineTDLearner(step_size=0.1, trace_decay=0.5)
        state = learner.init(2)
        assert float(state.previous_gamma) == 1.0
        obs = jnp.array([1.0, 0.0])
        result = learner.update(state, obs, jnp.float32(0.5), obs, jnp.float32(0.7))
        assert bool(result.update_applied)
        assert float(result.state.previous_gamma) == pytest.approx(0.7)
        terminal = learner.update(
            result.state, obs, jnp.float32(1.0), jnp.zeros(2), jnp.float32(0.0)
        )
        assert float(terminal.state.previous_gamma) == 0.0

    def test_post_terminal_update_starts_a_fresh_trace(self) -> None:
        learner = TrueOnlineTDLearner(step_size=0.1, trace_decay=1.0)
        eye = np.eye(2, dtype=np.float32)
        state = self._run(
            learner,
            [eye[0], eye[1]],
            [0.0, 1.0],
            [eye[1], np.zeros(2, dtype=np.float32)],
            [0.9, 0.0],
        )
        result = learner.update(
            state, jnp.asarray(eye[0]), jnp.float32(0.0), jnp.asarray(eye[1]), jnp.float32(0.9)
        )
        assert bool(result.update_applied)
        np.testing.assert_array_equal(result.state.eligibility_traces, eye[0])
        assert float(result.state.bias_eligibility_trace) == 1.0

    def test_single_episode_lambda_one_chain_is_monte_carlo(self) -> None:
        """One pass over the 5-state chain with lambda=gamma=1 and reward only
        at termination is incremental Monte Carlo: every visited state's weight
        moves, not only the last one's."""
        n_states, alpha, lam = 5, 0.05, 1.0
        eye = np.eye(n_states, dtype=np.float32)
        observations = [eye[t] for t in range(n_states)]
        next_observations = [
            eye[t + 1] if t + 1 < n_states else np.zeros(n_states, dtype=np.float32)
            for t in range(n_states)
        ]
        rewards = [1.0 if t == n_states - 1 else 0.0 for t in range(n_states)]
        gammas = [1.0 if t + 1 < n_states else 0.0 for t in range(n_states)]

        state = self._run(
            TrueOnlineTDLearner(step_size=alpha, trace_decay=lam),
            observations,
            rewards,
            next_observations,
            gammas,
        )
        expected_w, expected_b = _reference_true_online_td(
            observations, rewards, next_observations, gammas, alpha=alpha, lam=lam
        )
        np.testing.assert_allclose(state.weights, expected_w, rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(float(state.bias), expected_b, rtol=1e-5, atol=1e-7)
        assert bool(np.all(np.asarray(state.weights) > 0.0))


class TestFiniteDutchTraceCancellation:
    """Huge but cancelling terms must not discard a representable step."""

    @pytest.mark.parametrize("sign", [-1.0, 1.0])
    def test_overflowing_reward_sum_keeps_the_semi_gradient_step(self, sign: float) -> None:
        """``R + V(s')`` and ``(delta + V(s)) * e`` overflow; the step does not.

        With zero traces, True Online TD(0) is semi-gradient TD. Matching
        ``R``, ``V(s)``, and ``V(s')`` at ``sign * 2e38`` leaves ``delta = R``.
        The Dutch correction then cancels because the new trace equals the
        feature, so the weight step is ``alpha * R``.
        """
        learner = TrueOnlineTDLearner(step_size=0.05, trace_decay=0.0)
        magnitude = np.float32(sign * 2.0e38)
        state = learner.init(1).replace(  # type: ignore[attr-defined]
            weights=jnp.asarray([magnitude], dtype=jnp.float32)
        )
        obs = jnp.ones((1,), dtype=jnp.float32)
        reward = jnp.asarray(magnitude, dtype=jnp.float32)
        gamma = jnp.asarray(1.0, dtype=jnp.float32)
        alpha = np.float32(learner._step_size)
        expected_weight = np.float32(magnitude + alpha * magnitude)
        expected_bias = np.float32(alpha * magnitude)

        with jax.disable_jit():
            eager = learner.update(state, obs, reward, obs, gamma)
        compiled = jax.jit(learner.update)(state, obs, reward, obs, gamma)

        for result in (eager, compiled):
            assert bool(result.update_applied)
            np.testing.assert_array_equal(np.asarray(result.td_error), magnitude)
            np.testing.assert_array_equal(np.asarray(result.state.weights), expected_weight)
            np.testing.assert_array_equal(np.asarray(result.state.bias), expected_bias)
            np.testing.assert_array_equal(np.asarray(result.state.eligibility_traces), obs)
            assert float(result.state.bias_eligibility_trace) == 1.0
            assert float(result.state.v_old) == float(magnitude)
            assert int(result.state.step_count) == 1

    @pytest.mark.parametrize(
        ("next_feature", "step_size"),
        [(0.0, 0.05), (1.0, 1.0)],
    )
    def test_unrepresentable_true_online_step_still_rejects(
        self,
        next_feature: float,
        step_size: float,
    ) -> None:
        """Reject a TD error or weight that is still outside float32."""
        learner = TrueOnlineTDLearner(step_size=step_size, trace_decay=0.0)
        magnitude = np.float32(2.0e38)
        weight = np.float32(-magnitude if next_feature == 0.0 else magnitude)
        state = learner.init(1).replace(  # type: ignore[attr-defined]
            weights=jnp.asarray([weight], dtype=jnp.float32)
        )
        obs = jnp.ones((1,), dtype=jnp.float32)
        reward = jnp.asarray(magnitude, dtype=jnp.float32)
        gamma = jnp.asarray(1.0, dtype=jnp.float32)
        next_obs = jnp.asarray([next_feature], dtype=jnp.float32)

        with jax.disable_jit():
            eager = learner.update(state, obs, reward, next_obs, gamma)
        compiled = jax.jit(learner.update)(state, obs, reward, next_obs, gamma)

        for result in (eager, compiled):
            assert not bool(result.update_applied)
            np.testing.assert_array_equal(np.asarray(result.td_error), np.float32(0.0))
            np.testing.assert_array_equal(
                np.asarray(result.state.weights),
                np.asarray(state.weights),
            )
            assert float(result.state.bias) == 0.0
            assert int(result.state.step_count) == 0

    @pytest.mark.parametrize("bad_gamma", [-0.1, 1.1])
    def test_out_of_range_gamma_is_rejected(self, bad_gamma: float) -> None:
        learner = TrueOnlineTDLearner(step_size=0.1, trace_decay=0.8)
        state = learner.init(2)
        obs = jnp.ones((2,), dtype=jnp.float32)
        reward = jnp.asarray(1.0, dtype=jnp.float32)
        next_obs = jnp.ones((2,), dtype=jnp.float32)
        result = learner.update(
            state, obs, reward, next_obs, jnp.asarray(bad_gamma, dtype=jnp.float32)
        )
        assert not bool(result.update_applied)
        assert int(result.state.step_count) == 0

    def test_zero_decay_scale_avoids_stale_v_old_overflow(self) -> None:
        learner = TrueOnlineTDLearner(step_size=0.1, trace_decay=0.0)
        state = learner.init(1).replace(  # type: ignore[attr-defined]
            weights=jnp.asarray([2.0e38], dtype=jnp.float32),
            v_old=jnp.asarray(-2.0e38, dtype=jnp.float32),
        )
        obs = jnp.asarray([1.0], dtype=jnp.float32)
        reward = jnp.asarray(2.0e38, dtype=jnp.float32)
        next_obs = jnp.asarray([0.0], dtype=jnp.float32)
        gamma = jnp.asarray(0.0, dtype=jnp.float32)
        result = learner.update(state, obs, reward, next_obs, gamma)
        assert bool(result.update_applied)
        assert int(result.state.step_count) == 1
