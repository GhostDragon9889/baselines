import pytest

gym = pytest.importorskip("gymnasium")
pytest.importorskip("torch")

from baselines.torch_dqn.dqn import DQNAgent, DQNConfig, ReplayBuffer


def test_replay_buffer_capacity():
    replay = ReplayBuffer(capacity=2)
    transition = (gym.spaces.Box(-1.0, 1.0, shape=(4,)).sample(), 0, 1.0, gym.spaces.Box(-1.0, 1.0, shape=(4,)).sample(), False)
    replay.add(transition)
    replay.add(transition)
    replay.add(transition)
    assert len(replay) == 2


def test_dqn_agent_cpu_smoke():
    env = gym.make("CartPole-v1")
    agent = DQNAgent(env, DQNConfig(device="cpu", learning_starts=0, batch_size=2))
    obs, _ = env.reset(seed=0)
    action = agent.act(obs, step=0)
    next_obs, reward, terminated, truncated, _ = env.step(action)
    agent.replay.add((obs, action, reward, next_obs, terminated or truncated))
    agent.replay.add((next_obs, action, reward, next_obs, True))
    assert agent.optimize() is not None
    env.close()
