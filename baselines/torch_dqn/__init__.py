"""PyTorch implementations of baseline reinforcement-learning algorithms."""

__all__ = ["DQNAgent", "DQNConfig", "QNetwork", "ReplayBuffer", "train"]


def __getattr__(name):
    if name in __all__:
        from baselines.torch_dqn import dqn

        return getattr(dqn, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
