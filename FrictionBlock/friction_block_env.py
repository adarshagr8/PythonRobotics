"""
Block on a 2D plane with constant friction (environment)

A block, modelled as a point mass (no size, no rotation), sits on a flat,
walled 2D plane. Each time step a force (fx, fy) can
be applied to it, and Coulomb friction with a constant coefficient opposes its
motion. Every episode the block starts at a random point A, and the task is to
bring it to rest at a random point B. Both points are drawn inside the
boundary.

This file is only the environment (the plant). The agent that decides which
force to apply lives elsewhere, e.g. friction_block_pd_control.py.

The agent only sees what reset() and step() return, never the settings
below (mass, friction, force limit, tolerances, time limit):

State:  np.array([x, y, vx, vy, bx, by])  block position [m], block
        velocity [m/s] and goal B [m]
Action: np.array([fx, fy])  force [N]; larger than max_force is scaled down
Reward: progress towards B [m] each step, minus time_penalty, plus
        success_bonus on the step the block comes to rest on B

step() returns (state, reward, terminated, truncated): terminated when the
block is at rest on B, truncated when the time limit ends the episode.
"""

import matplotlib.pyplot as plt
import numpy as np


class FrictionBlockEnv:
    """Point-mass block on a bounded plane with constant Coulomb friction."""

    def __init__(self, width=10.0, height=10.0, mass=1.0, mu=0.3, g=9.81,
                 dt=0.05, max_force=10.0, min_start_goal_dist=3.0,
                 goal_pos_tol=0.1, goal_vel_tol=0.05, max_time=20.0,
                 time_penalty=0.01, success_bonus=10.0, seed=None):
        self.width = width  # plane size along x [m]
        self.height = height  # plane size along y [m]
        self.mass = mass  # [kg]
        self.mu = mu  # friction coefficient (same for sticking and sliding)
        self.g = g  # [m/s^2]
        self.dt = dt  # time step [s]
        self.max_force = max_force  # largest force magnitude allowed [N]
        self.min_start_goal_dist = min_start_goal_dist  # [m]
        self.goal_pos_tol = goal_pos_tol  # [m]
        self.goal_vel_tol = goal_vel_tol  # [m/s]
        self.max_time = max_time  # episode time limit [s]
        self.time_penalty = time_penalty  # reward lost every step
        self.success_bonus = success_bonus  # reward for stopping on B

        self.state = np.zeros(4)  # x, y, vx, vy
        self.start = np.zeros(2)  # point A
        self.goal = np.zeros(2)  # point B
        self.last_force = np.zeros(2)
        self.n_steps = 0
        self.rng = np.random.default_rng(seed)
        self.reset()

    @property
    def friction_force(self):
        """Magnitude of the friction force [N]: mu * m * g."""
        return self.mu * self.mass * self.g

    @property
    def time(self):
        return self.n_steps * self.dt

    def position_bounds(self):
        """Lowest and highest allowed position: the whole plane."""
        low = np.zeros(2)
        high = np.array([self.width, self.height])
        return low, high

    def observation(self):
        """The state the agent sees: [x, y, vx, vy, bx, by]."""
        return np.concatenate([self.state, self.goal])

    def reset(self, seed=None):
        """Start a new episode with random A and B. Returns the state."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        low, high = self.position_bounds()
        if self.min_start_goal_dist >= np.linalg.norm(high - low):
            raise ValueError("min_start_goal_dist does not fit in the plane")

        self.start = self.rng.uniform(low, high)
        self.goal = self.rng.uniform(low, high)
        while np.linalg.norm(self.goal - self.start) < self.min_start_goal_dist:
            self.goal = self.rng.uniform(low, high)

        self.state = np.array([self.start[0], self.start[1], 0.0, 0.0])
        self.last_force = np.zeros(2)
        self.n_steps = 0
        return self.observation()

    def step(self, force):
        """Apply force [N] for one time step.

        Returns (state, reward, terminated, truncated).
        """
        force = np.asarray(force, dtype=float).reshape(2)
        force_norm = np.linalg.norm(force)
        if force_norm > self.max_force:
            force = force * (self.max_force / force_norm)
        self.last_force = force

        pos, vel = self.state[:2], self.state[2:]
        dist_before = np.linalg.norm(self.goal - pos)

        # Velocity if there were no friction.
        v_free = vel + force / self.mass * self.dt

        # Friction is applied implicitly: in one step it can remove at most
        # mu*g*dt of speed, and it never reverses the motion. If the push is
        # too weak to overcome it, the block stays at rest (static friction).
        friction_dv = self.mu * self.g * self.dt
        speed = np.linalg.norm(v_free)
        if speed <= friction_dv:
            vel = np.zeros(2)
        else:
            vel = v_free * (1.0 - friction_dv / speed)

        pos = pos + vel * self.dt

        # Walls: the block stops against the boundary without bouncing.
        low, high = self.position_bounds()
        hit_wall = (pos < low) | (pos > high)
        pos = np.clip(pos, low, high)
        vel[hit_wall] = 0.0

        self.state = np.concatenate([pos, vel])
        self.n_steps += 1

        terminated = self.at_goal()
        truncated = not terminated and self.time >= self.max_time - 1e-9
        reward = dist_before - np.linalg.norm(self.goal - pos)
        reward -= self.time_penalty
        if terminated:
            reward += self.success_bonus
        return self.observation(), float(reward), terminated, truncated

    def at_goal(self):
        """True when the block is at rest (within tolerance) on point B."""
        pos_err = np.linalg.norm(self.state[:2] - self.goal)
        speed = np.linalg.norm(self.state[2:])
        return pos_err <= self.goal_pos_tol and speed <= self.goal_vel_tol

    def render(self, ax=None, trajectory=None):
        """Draw the plane, A, B, the block, its path and the applied force."""
        if ax is None:
            ax = plt.gca()
        ax.add_patch(plt.Rectangle((0.0, 0.0), self.width, self.height,
                                   fill=False, edgecolor="#666666", lw=1.5))
        ax.plot(*self.start, "o", color="#9c9c9c", ms=8)
        ax.annotate("A", self.start, textcoords="offset points",
                    xytext=(6, 6), color="#191919")
        ax.add_patch(plt.Circle(self.goal, self.goal_pos_tol, fill=False,
                                edgecolor="#f47230", lw=1.5))
        ax.plot(*self.goal, "x", color="#f47230", ms=8, mew=2)
        ax.annotate("B", self.goal, textcoords="offset points",
                    xytext=(6, 6), color="#191919")

        if trajectory is not None and len(trajectory) > 1:
            trajectory = np.asarray(trajectory)
            ax.plot(trajectory[:, 0], trajectory[:, 1], "-", color="#257de0",
                    lw=1, alpha=0.6)

        x, y = self.state[0], self.state[1]
        ax.plot(x, y, "o", color="#257de0", ms=10)
        if np.linalg.norm(self.last_force) > 1e-9:
            arrow = self.last_force / self.max_force  # 1 m = max force
            ax.arrow(x, y, arrow[0], arrow[1], width=0.03, color="#191919",
                     length_includes_head=True)

        dist = np.linalg.norm(self.state[:2] - self.goal)
        speed = np.linalg.norm(self.state[2:])
        ax.set_title(f"t: {self.time:.2f} s, distance to B: {dist:.2f} m, "
                     f"speed: {speed:.2f} m/s")
        ax.set_xlim(-0.5, self.width + 0.5)
        ax.set_ylim(-0.5, self.height + 0.5)
        ax.set_aspect("equal")
        return ax
