import conftest  # Add root path to sys.path
import numpy as np

from FrictionBlock.friction_block_env import FrictionBlockEnv
from FrictionBlock import friction_block_pd_control as m
from FrictionBlock import friction_block_ppo_control as ppo


def test_main():
    m.show_animation = False
    assert m.main(seed=0)


def test_reaches_goal_from_random_starts():
    m.show_animation = False
    for seed in range(20):
        assert m.main(seed=seed)


def test_start_and_goal_inside_boundary_and_apart():
    env = FrictionBlockEnv()
    low, high = env.position_bounds()
    for seed in range(100):
        env.reset(seed=seed)
        for p in (env.start, env.goal):
            assert np.all(p >= low) and np.all(p <= high)
        assert np.linalg.norm(env.goal - env.start) >= env.min_start_goal_dist


def test_observed_state_is_block_and_goal():
    env = FrictionBlockEnv(seed=3)
    state = env.reset()
    assert np.array_equal(state, np.r_[env.start, 0.0, 0.0, env.goal])


def test_static_friction_holds_block():
    env = FrictionBlockEnv(seed=1)
    before = env.observation()
    state, reward, terminated, truncated = env.step(
        [0.6 * env.friction_force, 0.6 * env.friction_force])
    assert np.array_equal(state, before)  # |F| = 0.85 * friction
    assert reward == -env.time_penalty  # no progress
    assert not terminated and not truncated


def test_sliding_block_stops_without_reversing():
    env = FrictionBlockEnv(seed=2)
    v0 = 2.0
    env.state = np.array([5.0, 5.0, v0, 0.0])
    xs, vxs = [], []
    for _ in range(40):
        state, _, _, _ = env.step([0.0, 0.0])
        xs.append(state[0])
        vxs.append(state[2])
    a = env.mu * env.g
    assert np.isclose(vxs[0], v0 - a * env.dt)  # decelerates at mu * g
    assert min(vxs) >= 0.0 and vxs[-1] == 0.0  # stops, never slides back
    assert abs((xs[-1] - 5.0) - v0 ** 2 / (2 * a)) < 0.1  # stopping distance


def test_ppo_checkpoint_round_trip(tmp_path):
    agent = ppo.PPOAgent(seed=0)
    ppo.train(agent, n_updates=1, verbose=False)
    agent.save(tmp_path / "agent.pt")
    loaded = ppo.PPOAgent.load(tmp_path / "agent.pt")
    states = np.random.default_rng(1).uniform(0, 10, size=(20, 6))
    assert np.array_equal(agent.act(states), loaded.act(states))


def test_ppo_main_saves_checkpoints(tmp_path):
    ppo.show_animation = False
    ppo.main(n_updates=2, checkpoint_dir=tmp_path)
    assert ppo.checkpoint_path(tmp_path, 0).exists()  # untrained
    assert ppo.checkpoint_path(tmp_path, 2).exists()  # final


if __name__ == '__main__':
    conftest.run_this_test(__file__)
