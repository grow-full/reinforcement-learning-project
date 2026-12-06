"""Watch Actor-Critic learn against the fixed opponent in a live window."""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

from mma_ac.agent import ActorCritic, AgentConfig
from mma_ac.full_match_experiment import Match


class JudgedMatch(Match):
    """Use a 10-point round scorecard for the live training reward."""

    def reset(self, *, seed=None, options=None):
        self.cards = []
        self.round_margin = 0
        return super().reset(seed=seed, options=options)

    def observe(self):
        judged_margin = sum(a - b for a, b in self.cards)
        return np.array([self.turn / 9, self.turn % 3 / 3,
                         self.round_margin / 3, judged_margin / 3], dtype=np.float32)

    def step(self, action):
        _, reward, done, truncated, info = super().step(action)
        self.round_margin += info["agent_points"] - info["opponent_points"]
        if not info["ko"] and self.turn % 3 == 0:
            self.cards.append((10 - int(self.round_margin < 0),
                               10 - int(self.round_margin > 0)))
            self.round_margin = 0
        if done and not info["ko"]:
            reward = int(np.sign(sum(a - b for a, b in self.cards)))
        return self.observe(), reward, done, truncated, {**info, "reward": reward}


class LiveTraining:
    def __init__(self, seed):
        self.agent = ActorCritic(AgentConfig(gamma=0.99, entropy_coefficient=0.03), seed)
        self.env = JudgedMatch()
        self.state, _ = self.env.reset(seed=seed)
        self.step = 0
        self.games = 0
        self.results = []
        self.history = [self.snapshot()]
        self.info = None
        self.action = None

    def snapshot(self):
        # Evaluate the same states throughout training to isolate policy changes.
        samples = [np.array([8/9, 2/3, 0, margin/3], dtype=np.float32)
                   for margin in (-2, 2)]
        return (self.step, *(float(self.agent.probabilities(s)[0]) for s in samples))

    def advance(self):
        if self.info and self.info["done"]:
            self.state, _ = self.env.reset()
        self.action, log_prob, entropy = self.agent.act(self.state)
        next_state, reward, done, _, self.info = self.env.step(self.action)
        self.agent.update(self.state, log_prob, entropy, reward, next_state, done)
        self.state = next_state
        self.step += 1
        if done:
            self.games += 1
            self.results.append(reward)
        if self.step % 10 == 0:
            self.history.append(self.snapshot())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--interval", type=int, default=250, help="Milliseconds between frames")
    parser.add_argument("--steps-per-frame", type=int, default=1)
    args = parser.parse_args()
    if args.interval < 1 or args.steps_per_frame < 1:
        parser.error("interval and steps-per-frame must be positive")
    run = LiveTraining(args.seed)
    fig, (match, chart) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    if "agg" == plt.get_backend().lower():
        parser.exit(1, "No GUI backend available. Run from a desktop terminal with TkAgg or QtAgg.\n")
    fig.canvas.manager.set_window_title("Live Actor-Critic training")

    def redraw(_):
        if not paused:
            count = args.steps_per_frame
            for _ in range(count):
                run.advance()
        info = run.info
        match.clear()
        match.set_axis_off()
        match.set_title("Current match vs fixed opponent", fontsize=15)
        match.text(.04, .91, f"Training step {run.step:,}   |   Matches finished {run.games}", fontsize=12)
        if info:
            chosen = ("KO attempt", "Decision play")[run.action]
            match.text(.04, .81, f"Round {info['round']}/3 · Turn {(info['turn']-1)%3+1}/3 · {chosen}", fontsize=13)
        match.text(.31, .70, "AI", fontsize=13, ha="center", weight="bold")
        match.text(.51, .70, "Opponent", fontsize=13, ha="center", weight="bold")
        cards = run.env.cards
        for i in range(3):
            y = .60 - .08 * i
            match.text(.04, y, f"Round {i+1}", fontsize=13)
            a, b = cards[i] if i < len(cards) else ("—", "—")
            match.text(.31, y, str(a), fontsize=15, ha="center")
            match.text(.51, y, str(b), fontsize=15, ha="center")
        total_a = sum(a for a, _ in cards)
        total_b = sum(b for _, b in cards)
        match.text(.04, .32, f"Total score     {total_a:02d} : {total_b:02d}", fontsize=24, color="#1767a0")
        if info:
            if info["done"]:
                result = "KO WIN: instant end" if info["ko"] else ("LOSS", "DRAW", "DECISION WIN")[info["reward"]+1]
                match.text(.04, .19, result, fontsize=16, color="#087654")
            else:
                match.text(.04, .19, f"This turn: AI +{info['agent_points']} / Opponent +{info['opponent_points']}", fontsize=13)
        if run.results:
            last = run.results[-100:]
            match.text(.04, .09, f"Recent training win rate: {last.count(1)/len(last):.1%}  ({len(last)} matches)", fontsize=11)
        match.text(.04, .02, "Space: pause/resume    |    Close window: stop", color="#536783", fontsize=10)
        chart.clear()
        steps, behind, ahead = zip(*run.history)
        chart.plot(steps, np.array(behind)*100, color="#d8593b", label="2 points behind")
        chart.plot(steps, np.array(ahead)*100, color="#1767a0", label="2 points ahead")
        chart.set(xlabel="Training step", ylabel="KO attempt probability (%)", ylim=(0, 100),
                  xlim=(0, max(100, run.step)), title="Policy on two fixed final-turn scoreboards")
        chart.axhline(50, color="#919aaa", linestyle="--", linewidth=1)
        chart.legend(loc="best")

    paused = False

    def on_key(event):
        nonlocal paused
        if event.key == " ":
            paused = not paused

    fig.canvas.mpl_connect("key_press_event", on_key)
    animation = FuncAnimation(fig, redraw, interval=args.interval, cache_frame_data=False)
    plt.show()
    return animation


if __name__ == "__main__":
    main()
