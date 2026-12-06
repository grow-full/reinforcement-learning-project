"""Compare learned attack-first and decision-first styles in a scoring game."""

import csv
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from mma_ac.agent import ActorCritic, AgentConfig

ROUNDS = 3
ROUND_SECONDS = 5 * 60
TURNS_PER_ROUND = 3
SECONDS_PER_TURN = ROUND_SECONDS // TURNS_PER_ROUND
MATCH_TURNS = ROUNDS * TURNS_PER_ROUND

ACTIONS = ("build_pressure", "ko_attempt", "score_points", "protect_lead")


class TacticalMatch(gym.Env):
    action_space = gym.spaces.Discrete(len(ACTIONS))
    observation_space = gym.spaces.Box(-1.0, 1.0, (4,), dtype=np.float32)

    def observe(self):
        return np.array([self.turn / MATCH_TURNS, self.round_margin / TURNS_PER_ROUND,
                         sum(a-b for a,b in self.cards) / ROUNDS, self.pressure / 2],
                        dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.turn = self.pressure = self.round_margin = 0
        self.cards = []
        self.rolls = self.np_random.random((MATCH_TURNS, 3))
        return self.observe(), {}

    def step(self, action):
        ko_roll, point_roll, opponent_roll = self.rolls[self.turn]
        prior_pressure = self.pressure
        prior_lead = sum(a-b for a,b in self.cards) + self.round_margin
        ko = action == 1 and ko_roll < (0.04, 0.18, 0.46)[prior_pressure]
        if action == 0:
            self.pressure = min(2, self.pressure + 1)
        else:
            self.pressure = 0
        own = int(not ko and point_roll < (0.45, 0.0, 0.72, 0.0)[action])
        opponent = int(not ko and opponent_roll < (0.52, 0.60, 0.38, 0.12)[action])
        self.round_margin += own - opponent
        self.turn += 1
        if not ko and self.turn % TURNS_PER_ROUND == 0:
            self.cards.append((10 - int(self.round_margin < 0),
                               10 - int(self.round_margin > 0)))
            self.round_margin = 0
        round_index, turn_index = divmod(self.turn - 1, TURNS_PER_ROUND)
        done = ko or self.turn == MATCH_TURNS
        result = 1 if ko else int(np.sign(sum(a-b for a,b in self.cards))) if done else 0
        return self.observe(), result, done, False, {
            "turn": self.turn, "round": round_index + 1,
            "round_elapsed_seconds": (turn_index + 1) * SECONDS_PER_TURN,
            "action": ACTIONS[action], "ko": ko, "result": result,
            "own_points": own, "opponent_points": opponent, "prior_lead": prior_lead,
            "prior_pressure": prior_pressure, "pressure": self.pressure,
            "cards": tuple(self.cards),
        }


def make_agent(seed):
    return ActorCritic(AgentConfig(entropy_coefficient=0.06, action_count=len(ACTIONS)), seed)


def style_bonus(style, action, info):
    if style == "ko_first":
        if action == 0 and info["pressure"] > info["prior_pressure"]:
            return 0.16
        if action == 1 and info["prior_pressure"] == 2:
            return 0.32
    else:
        if action == 2 and info["own_points"]:
            return 0.16
        if action == 3 and info["prior_lead"] > 0:
            return 0.32
    return 0.0


def play(agent, seed):
    env = TacticalMatch()
    state, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed + 300000)
    history = []
    while True:
        probs = agent.probabilities(state)
        action = min(len(ACTIONS)-1, int(np.searchsorted(np.cumsum(probs), rng.random())))
        state, _, done, _, info = env.step(action)
        history.append(info)
        if done:
            return history


def evaluate(agent, seeds):
    """Sample each policy in parallel while keeping per-game randomness fixed."""
    envs = [TacticalMatch() for _ in seeds]
    active = [(i, env.reset(seed=seed)[0]) for i, (env, seed) in enumerate(zip(envs, seeds))]
    uniforms = [np.random.default_rng(seed + 300000).random(MATCH_TURNS) for seed in seeds]
    histories = [[] for _ in envs]
    while active:
        observations = np.stack([state for _, state in active])
        with torch.no_grad():
            probs = agent.actor(torch.as_tensor(observations, device=agent.device)).softmax(-1)
        cumulative = probs.cpu().numpy().cumsum(axis=1)
        next_active = []
        for (i, _), limits in zip(active, cumulative):
            action = min(len(ACTIONS)-1, int(np.searchsorted(limits, uniforms[i][envs[i].turn])))
            state, _, done, _, info = envs[i].step(action)
            histories[i].append(info)
            if not done:
                next_active.append((i, state))
        active = next_active
    return histories


def main():
    output = Path("artifacts/tactical_match")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "results.csv").open("w", newline="") as file, (
        output / "checkpoint_scorecards.csv"
    ).open("w", newline="") as score_file, (
        output / "training_scorecards.csv"
    ).open("w", newline="") as training_file:
        writer = csv.writer(file)
        score_writer = csv.writer(score_file)
        training_writer = csv.writer(training_file)
        score_writer.writerow(["style", "step", "match_seed", "ai_total", "opponent_total", "ko", "result"])
        training_writer.writerow(["style", "seed", "game", "step", "turns", "round_1",
                                  "round_2", "round_3", "ai_total", "opponent_total", "ko", "result"])
        writer.writerow(["style", "seed", "step", "games", "wins", "ko_wins",
                         "draws", "prepared_ko_attempts", "ko_attempts", "protect_with_lead"])
        for style in ("ko_first", "decision_first"):
            for seed in (11, 31, 51):
                agent = make_agent(seed)
                env = TacticalMatch()
                state, _ = env.reset(seed=seed)
                game_number = 0
                for step in range(6001):
                    if step % 50 == 0:
                        games = evaluate(agent, range(20000, 20200))
                        if seed == 11:
                            final = games[0][-1]
                            cards = final["cards"]
                            score_writer.writerow([
                                style, step, 20000, sum(a for a, _ in cards),
                                sum(b for _, b in cards), final["ko"], final["result"],
                            ])
                            score_file.flush()
                        turns = [turn for game in games for turn in game]
                        writer.writerow([
                            style, seed, step, len(games),
                            sum(g[-1]["result"] == 1 for g in games),
                            sum(g[-1]["ko"] for g in games),
                            sum(g[-1]["result"] == 0 for g in games),
                            sum(t["action"] == "ko_attempt" and t["prior_pressure"] == 2 for t in turns),
                            sum(t["action"] == "ko_attempt" for t in turns),
                            sum(t["action"] == "protect_lead" and t["prior_lead"] > 0 for t in turns),
                        ])
                        file.flush()
                    if step == 6000:
                        break
                    action, log_prob, entropy = agent.act(state)
                    next_state, result, done, _, info = env.step(action)
                    reward = result + style_bonus(style, action, info)
                    agent.update(state, log_prob, entropy, reward, next_state, done)
                    if done:
                        game_number += 1
                        cards = info["cards"]
                        labels = [f"{a}:{b}" for a, b in cards]
                        training_writer.writerow([
                            style, seed, game_number, step+1, info["turn"],
                            *(labels + [""] * (3-len(labels))),
                            sum(a for a, _ in cards), sum(b for _, b in cards),
                            info["ko"], result,
                        ])
                    state = env.reset()[0] if done else next_state
                torch_path = output / f"{style}_{seed}.pt"
                agent.save(torch_path, style, seed, 6000)


if __name__ == "__main__":
    main()
