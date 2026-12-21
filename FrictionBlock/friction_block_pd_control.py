"""
Move a block from A to B on a 2D plane with friction (simple baseline agent)

A PD controller on the position error, plus a push that cancels friction while
the block is still away from B. It is a baseline to show the environment
working; swap pd_control() for any other controller (LQR, MPC, a learned
policy) that maps the observed state to a force.

Like any agent here, it only sees the state the environment returns
([x, y, vx, vy, bx, by]) and only outputs a force. It does not read the
environment's settings: the friction it cancels is its own fixed estimate.
"""

import sys
import pathlib
sys.path.append(str(pathlib.Path(__file__).parent.parent))

import matplotlib.pyplot as plt
import numpy as np

from FrictionBlock.friction_block_env import FrictionBlockEnv

show_animation = True

KP = 4.0  # position gain [N/m]
KD = 4.0  # velocity gain [N s/m]
FRICTION_COMPENSATION = 3.0  # [N] controller's own friction estimate
DEADBAND = 0.05  # [m] stop cancelling friction this close to B


def pd_control(state):
    """Force [N] to apply, given the observed state [x, y, vx, vy, bx, by]."""
    pos, vel, goal = state[0:2], state[2:4], state[4:6]
    error = goal - pos
    dist = np.linalg.norm(error)
    force = KP * error - KD * vel
    if dist > DEADBAND:
        force = force + FRICTION_COMPENSATION * error / dist
    return force


def main(seed=None):
    env = FrictionBlockEnv(seed=seed)
    state = env.observation()
    print(f"A = ({state[0]:.2f}, {state[1]:.2f}) m, "
          f"B = ({state[4]:.2f}, {state[5]:.2f}) m")

    trajectory = [state[:2].copy()]
    terminated = truncated = False
    while not (terminated or truncated):
        force = pd_control(state)
        state, _, terminated, truncated = env.step(force)
        trajectory.append(state[:2].copy())

        if show_animation:
            plt.cla()
            # for stopping simulation with the esc key.
            plt.gcf().canvas.mpl_connect(
                'key_release_event',
                lambda event: [exit(0) if event.key == 'escape' else None])
            env.render(plt.gca(), trajectory)
            plt.pause(0.001)

    dist = np.linalg.norm(state[4:6] - state[:2])
    result = "Reached B" if terminated else "Timed out"
    print(f"{result} at t = {env.time:.2f} s, distance to B = {dist:.3f} m")
    if show_animation:
        plt.show()
    return terminated


if __name__ == '__main__':
    main()
