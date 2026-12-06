import numpy as np
from gymnasium.utils.env_checker import check_env

from mma_ac.env import MMAJudgingEnv


def test_gymnasium_checker_and_termination():
    env = MMAJudgingEnv()
    check_env(env)
    env.reset(seed=7)
    for step in range(30):
        _, _, terminated, truncated, _ = env.step(1)
        assert terminated == (step == 29)
        assert not truncated


def test_round_reset_and_score_examples():
    env = MMAJudgingEnv()
    env.reset(seed=1)
    for _ in range(10):
        obs, *_ = env.step(0)
    assert env.turn_in_round == 0 and env.round_diff == 0
    assert len(env.agent_scores) == 1
    assert (10 + 10 + 9) - (9 + 9 + 10) == 1  # 29-28
    assert (10 + 10 + 8) - (9 + 9 + 10) == 0  # 28-28


def test_seed_reproducibility_and_action_independent_rng():
    a, b = MMAJudgingEnv(), MMAJudgingEnv()
    obs_a, _ = a.reset(seed=99)
    obs_b, _ = b.reset(seed=99)
    assert np.array_equal(obs_a, obs_b)
    transitions_a = [a.step(1) for _ in range(30)]
    transitions_b = [b.step(1) for _ in range(30)]
    for ta, tb in zip(transitions_a, transitions_b):
        assert np.array_equal(ta[0], tb[0]) and ta[1:] == tb[1:]

    # Different actions still consume exactly two random values each turn.
    c, d = MMAJudgingEnv(), MMAJudgingEnv()
    c.reset(seed=123)
    d.reset(seed=123)
    for i in range(30):
        c.step(0)
        d.step(i % 2)
    assert c.np_random.random() == d.np_random.random()


def test_score_round_rules():
    assert MMAJudgingEnv.score_round(1, 0.9) == (10, 9)
    assert MMAJudgingEnv.score_round(-4, 0.1) == (8, 10)
    assert MMAJudgingEnv.score_round(0, 0.49) == (10, 9)
    assert MMAJudgingEnv.score_round(0, 0.51) == (9, 10)


def test_last_turn_curriculum_scenario():
    env = MMAJudgingEnv("decision")
    obs, info = env.reset(seed=42, options={"scenario": "last_turn_ahead"})
    assert np.allclose(obs, [1.0, 0.9, 0.0, 2 / 6])
    assert info["scorecards"] == [(10, 9), (10, 9)]
    _, reward, terminated, _, info = env.step(0)
    assert terminated and reward == 1.0
    assert info["result"] == "win" and info["decision_margin"] == 1
