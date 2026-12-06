from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class MMAJudgingEnv(gym.Env[np.ndarray, int]):
    """Three-round fictional judging game inspired by Black Combat scoring.

    Actions are 0 (safe: -1) and 1 (risky: +3 with probability .7, else -4).
    Every turn consumes both an outcome and tie-break random number so seeded
    randomness stays aligned even when two policies choose different actions.
    """

    metadata = {"render_modes": []}

    def __init__(self, reward_mode: str = "score") -> None:
        super().__init__()
        if reward_mode not in {"score", "decision"}:
            raise ValueError("reward_mode must be 'score' or 'decision'")
        self.reward_mode = reward_mode
        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        self.round_index = 0
        self.turn_in_round = 0
        self.round_diff = 0
        self.agent_scores: list[int] = []
        self.opponent_scores: list[int] = []
        self.total_turns = 0

    def _observation(self) -> np.ndarray:
        completed_diff = sum(self.agent_scores) - sum(self.opponent_scores)
        return np.array(
            [
                self.round_index / 2.0,
                self.turn_in_round / 10.0,
                np.clip(self.round_diff / 40.0, -1.0, 1.0),
                np.clip(completed_diff / 6.0, -1.0, 1.0),
            ],
            dtype=np.float32,
        )

    @staticmethod
    def score_round(diff: int, tie_random: float) -> tuple[int, int]:
        if diff == 0:
            agent_wins = tie_random < 0.5
            return (10, 9) if agent_wins else (9, 10)
        margin = 2 if abs(diff) >= 4 else 1
        return (10, 10 - margin) if diff > 0 else (10 - margin, 10)

    def _info(self) -> dict[str, Any]:
        a_total, o_total = sum(self.agent_scores), sum(self.opponent_scores)
        result = None
        if len(self.agent_scores) == 3:
            result = "win" if a_total > o_total else "loss" if a_total < o_total else "draw"
        return {
            "scorecards": list(zip(self.agent_scores, self.opponent_scores)),
            "agent_total": a_total,
            "opponent_total": o_total,
            "decision_margin": a_total - o_total,
            "result": result,
            "round_diff": self.round_diff,
        }

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self.round_index = 0
        self.turn_in_round = 0
        self.round_diff = 0
        self.agent_scores = []
        self.opponent_scores = []
        self.total_turns = 0
        if options and options.get("scenario") == "last_turn_ahead":
            self.round_index = 2
            self.turn_in_round = 9
            self.round_diff = 0
            self.agent_scores = [10, 10]
            self.opponent_scores = [9, 9]
            self.total_turns = 29
        return self._observation(), self._info()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if not self.action_space.contains(action):
            raise ValueError(f"invalid action: {action}")

        outcome_random = float(self.np_random.random())
        tie_random = float(self.np_random.random())
        delta = -1 if action == 0 else (3 if outcome_random < 0.7 else -4)
        self.round_diff += delta
        self.turn_in_round += 1
        self.total_turns += 1

        if self.turn_in_round == 10:
            a_score, o_score = self.score_round(self.round_diff, tie_random)
            self.agent_scores.append(a_score)
            self.opponent_scores.append(o_score)
            self.round_diff = 0
            self.turn_in_round = 0
            if self.total_turns < 30:
                self.round_index += 1

        terminated = self.total_turns == 30
        info = self._info()
        info["action"] = int(action)
        info["turn_delta"] = delta
        info["total_turns"] = self.total_turns
        if self.reward_mode == "score":
            reward = delta / 4.0
        elif terminated:
            reward = 1.0 if info["result"] == "win" else -1.0 if info["result"] == "loss" else 0.0
        else:
            reward = 0.0
        return self._observation(), reward, terminated, False, info

