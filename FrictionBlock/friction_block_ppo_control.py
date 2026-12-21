"""
Move a block from A to B on a 2D plane with friction using reinforcement
learning (PPO)

The agent learns, by trial and error, a policy: a neural network that maps the
observed state to a force. It is trained with Proximal Policy Optimization
(PPO), using PyTorch for the networks and the optimizer.

The agent only observes states and rewards and only issues actions (forces).
It never sees the environment object, so it cannot read its settings (mass,
friction, force limit, goal tolerances, time limit). The training loop passes
data between the two, and tells the agent when an episode ended.

Training saves checkpoints of the agent (CHECKPOINT_UPDATES). main() animates
an early, unoptimized checkpoint next to the trained agent on the same layout;
replay() animates saved checkpoints again without retraining.

Ref:
- Schulman et al., "Proximal Policy Optimization Algorithms", 2017
  https://arxiv.org/abs/1707.06347
- Schulman et al., "High-Dimensional Continuous Control Using Generalized
  Advantage Estimation", 2015 https://arxiv.org/abs/1506.02438
"""

import sys
import pathlib
sys.path.append(str(pathlib.Path(__file__).parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from FrictionBlock.friction_block_env import FrictionBlockEnv

show_animation = True

# Training
N_ENVS = 16  # environments run side by side
N_STEPS = 128  # steps per environment between updates
N_UPDATES = 300  # total steps = N_UPDATES * N_ENVS * N_STEPS

# PPO
N_EPOCHS = 10  # passes over each batch of experience
MINIBATCH_SIZE = 256
GAMMA = 0.99  # discount factor
GAE_LAMBDA = 0.95  # advantage smoothing
CLIP_EPS = 0.2  # how far one update may move the policy
LEARNING_RATE = 3e-4
MAX_GRAD_NORM = 0.5
INIT_STD = 0.5  # initial exploration noise, in action units

# The agent's own choice of units: an action of 1.0 is a 10 N push. The agent
# is not told the force limit; the environment scales down larger requests.
FORCE_SCALE = 10.0  # [N]

# Checkpoints: the agent is saved after these many updates (0 = untrained)
# and at the end. main() animates EARLY_CHECKPOINT next to the final agent.
CHECKPOINT_DIR = pathlib.Path(__file__).parent / "ppo_checkpoints"
CHECKPOINT_UPDATES = (0, 10, 30, 100)
EARLY_CHECKPOINT = 10


def mlp(n_in, n_out):
    """Network with two hidden layers of 64 tanh units."""
    return nn.Sequential(nn.Linear(n_in, 64), nn.Tanh(),
                         nn.Linear(64, 64), nn.Tanh(),
                         nn.Linear(64, n_out))


class PPOAgent(nn.Module):
    """Learns a force policy from states [x, y, vx, vy, bx, by] and rewards.

    Actor: features -> mean action; training samples actions from a Gaussian
    around it. Critic: features -> expected discounted return.
    """

    def __init__(self, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.actor = mlp(4, 2)
        self.critic = mlp(4, 1)
        self.log_std = nn.Parameter(torch.full((2,), float(np.log(INIT_STD))))
        self.optimizer = torch.optim.Adam(self.parameters(), lr=LEARNING_RATE)

    @staticmethod
    def features(states):
        """Vector from block to goal, and block velocity."""
        s = torch.as_tensor(np.asarray(states), dtype=torch.float32)
        s = s.reshape(-1, 6)
        return torch.cat([s[:, 4:6] - s[:, 0:2], s[:, 2:4]], dim=1)

    def policy(self, feats):
        return torch.distributions.Normal(self.actor(feats), self.log_std.exp())

    @torch.no_grad()
    def act(self, states):
        """Forces [N] for the given states, without exploration noise."""
        return FORCE_SCALE * self.actor(self.features(states)).numpy()

    @torch.no_grad()
    def explore(self, states):
        """Sample actions for training. Returns (forces, actions, log probs)."""
        dist = self.policy(self.features(states))
        actions = dist.sample()
        log_probs = dist.log_prob(actions).sum(dim=1)
        return FORCE_SCALE * actions.numpy(), actions.numpy(), log_probs.numpy()

    def learn(self, states, actions, log_probs, rewards, next_states,
              terminated, truncated):
        """One PPO update from a rollout. Arrays are shaped (steps, envs, ...).

        terminated: the episode really ended (no future reward after it).
        truncated: the episode was cut short; the future is estimated.
        """
        n_steps, n_envs = rewards.shape
        feats = self.features(states)
        with torch.no_grad():
            values = self.critic(feats).reshape(n_steps, n_envs).numpy()
            next_values = self.critic(self.features(next_states)).reshape(
                n_steps, n_envs).numpy()

        # Generalized advantage estimation, cut at episode ends.
        ended = terminated | truncated
        advantages = np.zeros((n_steps, n_envs))
        gae = np.zeros(n_envs)
        for t in reversed(range(n_steps)):
            delta = (rewards[t] + GAMMA * next_values[t] * (1.0 - terminated[t])
                     - values[t])
            gae = delta + GAMMA * GAE_LAMBDA * (1.0 - ended[t]) * gae
            advantages[t] = gae

        def tensor(x):
            return torch.as_tensor(x, dtype=torch.float32)

        returns = tensor(advantages + values).flatten()
        advantages_t = tensor(advantages).flatten()
        actions_t = tensor(actions).reshape(-1, 2)
        old_log_probs = tensor(log_probs).flatten()

        for _ in range(N_EPOCHS):
            for mb in torch.randperm(len(feats)).split(MINIBATCH_SIZE):
                adv = advantages_t[mb]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                log_prob = self.policy(feats[mb]).log_prob(
                    actions_t[mb]).sum(dim=1)
                ratio = torch.exp(log_prob - old_log_probs[mb])
                clipped = ratio.clamp(1.0 - CLIP_EPS, 1.0 + CLIP_EPS)
                policy_loss = -torch.min(ratio * adv, clipped * adv).mean()
                value_loss = (self.critic(feats[mb]).squeeze(1)
                              - returns[mb]).pow(2).mean()

                self.optimizer.zero_grad()
                (policy_loss + 0.5 * value_loss).backward()
                nn.utils.clip_grad_norm_(self.parameters(), MAX_GRAD_NORM)
                self.optimizer.step()

    def save(self, path):
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path):
        agent = cls()
        agent.load_state_dict(torch.load(path, weights_only=True))
        return agent


def checkpoint_path(checkpoint_dir, update):
    """File of the agent saved after `update` training updates."""
    return pathlib.Path(checkpoint_dir) / f"update_{update:04d}.pt"


def train(agent, n_updates=N_UPDATES, seed=0, verbose=True,
          checkpoint_dir=None, checkpoint_updates=()):
    """Run the agent in N_ENVS environments and update it after each batch.

    If checkpoint_dir is given, the agent is saved there after each update
    count in checkpoint_updates (0 = before training) and at the end.
    Returns the share of training episodes that reached B, per update.
    """
    if checkpoint_dir is not None:
        pathlib.Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    envs = [FrictionBlockEnv(seed=seed + i) for i in range(N_ENVS)]
    states = np.array([env.reset() for env in envs])
    history = []

    for update in range(n_updates):
        if checkpoint_dir is not None and update in checkpoint_updates:
            agent.save(checkpoint_path(checkpoint_dir, update))

        rollout, reached = [], []
        for _ in range(N_STEPS):
            forces, actions, log_probs = agent.explore(states)
            next_states, rewards, terminated, truncated = (
                np.array(x) for x in
                zip(*(env.step(f) for env, f in zip(envs, forces))))
            rollout.append((states, actions, log_probs, rewards, next_states,
                            terminated, truncated))

            states = next_states.copy()
            for i in np.flatnonzero(terminated | truncated):
                reached.append(terminated[i])
                states[i] = envs[i].reset()

        agent.learn(*(np.array(x) for x in zip(*rollout)))

        history.append(np.mean(reached) if reached else 0.0)
        if verbose and (update + 1) % 20 == 0:
            print(f"update {update + 1:4d}: reached B in {history[-1]:4.0%} "
                  f"of {len(reached)} training episodes")

    if checkpoint_dir is not None:
        agent.save(checkpoint_path(checkpoint_dir, n_updates))
    return history


def evaluate(agent, seeds):
    """Share of layouts where the agent stops on B, and its mean time [s]."""
    times = []
    for seed in seeds:
        env = FrictionBlockEnv(seed=seed)
        state = env.observation()
        terminated = truncated = False
        while not (terminated or truncated):
            state, _, terminated, truncated = env.step(agent.act(state)[0])
        if terminated:
            times.append(env.time)
    mean_time = float(np.mean(times)) if times else float("nan")
    return len(times) / len(seeds), mean_time


def animate_side_by_side(agents, labels, seed):
    """Run several agents on the same layout at once, one panel each."""
    envs = [FrictionBlockEnv(seed=seed) for _ in agents]
    states = [env.observation() for env in envs]
    paths = [[state[:2].copy()] for state in states]
    results: list[str | None] = [None] * len(agents)  # None while running
    fig, axes = plt.subplots(1, len(agents), figsize=(5.5 * len(agents), 6),
                             squeeze=False)
    # for stopping simulation with the esc key.
    fig.canvas.mpl_connect(
        'key_release_event',
        lambda event: [exit(0) if event.key == 'escape' else None])

    while None in results:
        for i, (agent, env, ax) in enumerate(zip(agents, envs, axes[0])):
            if results[i] is not None:
                continue  # finished: keep its last frame
            states[i], _, terminated, truncated = env.step(
                agent.act(states[i])[0])
            paths[i].append(states[i][:2].copy())
            if terminated:
                results[i] = f"reached B in {env.time:.2f} s"
            elif truncated:
                results[i] = "timed out"
            ax.cla()
            env.render(ax, paths[i])
            ax.set_title(f"{labels[i]}: {results[i] or 'running'}\n"
                         f"{ax.get_title()}", fontsize=10)
        plt.pause(0.001)


def replay(updates=(EARLY_CHECKPOINT, N_UPDATES), seed=10_000,
           checkpoint_dir=CHECKPOINT_DIR):
    """Animate saved checkpoints on one layout, without retraining."""
    agents = [PPOAgent.load(checkpoint_path(checkpoint_dir, u))
              for u in updates]
    animate_side_by_side(agents, [f"after {u} updates" for u in updates],
                         seed)
    plt.show()


def main(n_updates=N_UPDATES, seed=0, checkpoint_dir=CHECKPOINT_DIR):
    agent = PPOAgent(seed=seed)
    history = train(agent, n_updates, seed=seed, checkpoint_dir=checkpoint_dir,
                    checkpoint_updates=CHECKPOINT_UPDATES)
    print(f"Checkpoints saved in {checkpoint_dir}")

    # Each saved stage, on layouts not used in training.
    print("Policy on 100 new layouts:")
    success = 0.0
    for update in [u for u in CHECKPOINT_UPDATES if u < n_updates] + [
            n_updates]:
        stage = PPOAgent.load(checkpoint_path(checkpoint_dir, update))
        success, mean_time = evaluate(stage, range(10_000, 10_100))
        time_text = f", mean time {mean_time:.2f} s" if success > 0 else ""
        print(f"  after {update:3d} updates: reached B in {success:4.0%}"
              f"{time_text}")

    if show_animation:
        window = 10
        smooth = np.convolve(history, np.ones(window) / window, mode="valid")
        plt.figure()
        plt.plot(np.arange(window, len(history) + 1), smooth,
                 color="#257de0", lw=2)
        plt.axvline(EARLY_CHECKPOINT, color="#666666", ls="--", lw=1)
        plt.xlabel("training update")
        plt.ylabel(f"training episodes reaching B ({window}-update average)")
        plt.ylim(0, 1.05)
        plt.grid(True, color="#e6e6e6")
        plt.title("PPO training (dashed: early checkpoint)")

        if EARLY_CHECKPOINT < n_updates:
            early = PPOAgent.load(checkpoint_path(checkpoint_dir,
                                                  EARLY_CHECKPOINT))
            animate_side_by_side(
                [early, agent], [f"after {EARLY_CHECKPOINT} updates",
                                 f"after {n_updates} updates"], seed=10_000)
        plt.show()
    return success


if __name__ == '__main__':
    main()
