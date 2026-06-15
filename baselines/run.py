import sys
import re
import multiprocessing
import os.path as osp
try:
    import gymnasium as gym
except ImportError:  # pragma: no cover - legacy environment fallback
    import gym
from collections import defaultdict
import numpy as np

try:
    from baselines.common.tf_compat import tf
except ImportError:  # TensorFlow is only required by legacy algorithms.
    tf = None

from baselines.common.vec_env import VecFrameStack, VecNormalize, VecEnv
from baselines.common.vec_env.vec_video_recorder import VecVideoRecorder
from baselines.common.cmd_util import common_arg_parser, parse_unknown_args, make_vec_env, make_env
from baselines.common.tf_util import get_session
from baselines import logger
from importlib import import_module

try:
    from mpi4py import MPI
except ImportError:
    MPI = None

try:
    import pybullet_envs
except Exception:  # Optional env packages may fail if their native deps are absent.
    pybullet_envs = None

try:
    import roboschool
except Exception:  # Optional env packages may fail if their native deps are absent.
    roboschool = None

_game_envs = defaultdict(set)

_ATARI_ENV_PATTERNS = (
    re.compile(r'.*NoFrameskip-v\d+$'),
    re.compile(r'.*Deterministic-v\d+$'),
    re.compile(r'.*-ram(?:NoFrameskip|Deterministic)?-v\d+$'),
    re.compile(r'ALE/.+-v\d+$'),
)
_MUJOCO_ENV_PATTERN = re.compile(
    r'.*(?:Ant|HalfCheetah|Hopper|Humanoid|HumanoidStandup|Inverted|Pusher|Reacher|Swimmer|Walker2d)-v\d+$'
)


def _infer_env_type_from_id(env_id):
    """Best-effort type inference for optional env families.

    Modern Gym/Gymnasium installations do not always register optional Atari or
    MuJoCo environments until their extras (for example ale-py or mujoco) are
    installed. Inferring these well-known IDs lets the runner choose the right
    wrappers and then surface the actionable dependency error from gym.make.
    """
    if any(pattern.match(env_id) for pattern in _ATARI_ENV_PATTERNS):
        return 'atari'
    if _MUJOCO_ENV_PATTERN.match(env_id):
        return 'mujoco'
    return None



def _iter_registry_specs():
    registry = gym.envs.registry
    return registry.values() if hasattr(registry, 'values') else registry.all()


def _entry_point_module(entry_point):
    if entry_point is None:
        return 'custom'
    if not isinstance(entry_point, str):
        entry_point = getattr(entry_point, '__module__', str(entry_point))
    return entry_point.split(':')[0].split('.')[-1]


for env in _iter_registry_specs():
    # TODO: solve this with regexes
    env_type = _entry_point_module(env.entry_point)
    _game_envs[env_type].add(env.id)

# reading benchmark names directly from retro requires
# importing retro here, and for some reason that crashes tensorflow
# in ubuntu
_game_envs['retro'] = {
    'BubbleBobble-Nes',
    'SuperMarioBros-Nes',
    'TwinBee3PokoPokoDaimaou-Nes',
    'SpaceHarrier-Nes',
    'SonicTheHedgehog-Genesis',
    'Vectorman-Genesis',
    'FinalFight-Snes',
    'SpaceInvaders-Snes',
}


def train(args, extra_args):
    env_type, env_id = get_env_type(args)
    print('env_type: {}'.format(env_type))

    total_timesteps = int(args.num_timesteps)
    seed = args.seed

    if args.alg == 'torch_dqn':
        from baselines.torch_dqn.dqn import DQNConfig, train as train_torch_dqn

        config = DQNConfig(env_id=env_id, total_steps=total_timesteps, seed=seed or 0, **extra_args)
        return train_torch_dqn(config), None

    learn = get_learn_function(args.alg)
    alg_kwargs = get_learn_function_defaults(args.alg, env_type)
    alg_kwargs.update(extra_args)

    env = build_env(args)
    if args.save_video_interval != 0:
        env = VecVideoRecorder(env, osp.join(logger.get_dir(), "videos"), record_video_trigger=lambda x: x % args.save_video_interval == 0, video_length=args.save_video_length)

    if args.network:
        alg_kwargs['network'] = args.network
    else:
        if alg_kwargs.get('network') is None:
            alg_kwargs['network'] = get_default_network(env_type)

    print('Training {} on {}:{} with arguments \n{}'.format(args.alg, env_type, env_id, alg_kwargs))

    model = learn(
        env=env,
        seed=seed,
        total_timesteps=total_timesteps,
        **alg_kwargs
    )

    return model, env


def build_env(args):
    ncpu = multiprocessing.cpu_count()
    if sys.platform == 'darwin': ncpu //= 2
    nenv = args.num_env or ncpu
    alg = args.alg
    seed = args.seed

    env_type, env_id = get_env_type(args)

    if env_type in {'atari', 'retro'}:
        if alg == 'deepq':
            env = make_env(env_id, env_type, seed=seed, wrapper_kwargs={'frame_stack': True})
        elif alg == 'trpo_mpi':
            env = make_env(env_id, env_type, seed=seed)
        else:
            frame_stack_size = 4
            env = make_vec_env(env_id, env_type, nenv, seed, gamestate=args.gamestate, reward_scale=args.reward_scale)
            env = VecFrameStack(env, frame_stack_size)

    else:
        if tf is None:
            raise ImportError('TensorFlow is required for legacy baselines algorithms; use --alg=torch_dqn for the PyTorch path.')
        config = tf.ConfigProto(allow_soft_placement=True,
                               intra_op_parallelism_threads=1,
                               inter_op_parallelism_threads=1)
        config.gpu_options.allow_growth = True
        get_session(config=config)

        flatten_dict_observations = alg not in {'her'}
        env = make_vec_env(env_id, env_type, args.num_env or 1, seed, reward_scale=args.reward_scale, flatten_dict_observations=flatten_dict_observations)

        if env_type == 'mujoco':
            env = VecNormalize(env, use_tf=True)

    return env


def get_env_type(args):
    env_id = args.env

    if args.env_type is not None:
        return args.env_type, env_id

    # Re-parse the gym registry, since we could have new envs since last time.
    for env in _iter_registry_specs():
        env_type = _entry_point_module(env.entry_point)
        _game_envs[env_type].add(env.id)  # This is a set so add is idempotent

    if env_id in _game_envs.keys():
        env_type = env_id
        env_id = [g for g in _game_envs[env_type]][0]
    else:
        env_type = None
        for g, e in _game_envs.items():
            if env_id in e:
                env_type = g
                break
        if ':' in env_id:
            env_type = re.sub(r':.*', '', env_id)
        if env_type is None:
            env_type = _infer_env_type_from_id(env_id)
        assert env_type is not None, (
            'env_id {} is not recognized in env types. If this is an optional '
            'Gym/Gymnasium environment, install the matching extra package or '
            'pass --env_type explicitly. Known env types: {}'
        ).format(env_id, sorted(_game_envs.keys()))

    return env_type, env_id


def get_default_network(env_type):
    if env_type in {'atari', 'retro'}:
        return 'cnn'
    else:
        return 'mlp'

def get_alg_module(alg, submodule=None):
    submodule = submodule or alg
    try:
        # first try to import the alg module from baselines
        alg_module = import_module('.'.join(['baselines', alg, submodule]))
    except ImportError:
        # then from rl_algs
        alg_module = import_module('.'.join(['rl_' + 'algs', alg, submodule]))

    return alg_module


def get_learn_function(alg):
    return get_alg_module(alg).learn


def get_learn_function_defaults(alg, env_type):
    try:
        alg_defaults = get_alg_module(alg, 'defaults')
        kwargs = getattr(alg_defaults, env_type)()
    except (ImportError, AttributeError):
        kwargs = {}
    return kwargs



def parse_cmdline_kwargs(args):
    '''
    convert a list of '='-spaced command-line arguments to a dictionary, evaluating python objects when possible
    '''
    def parse(v):

        assert isinstance(v, str)
        try:
            return eval(v)
        except (NameError, SyntaxError):
            return v

    return {k: parse(v) for k,v in parse_unknown_args(args).items()}


def configure_logger(log_path, **kwargs):
    if log_path is not None:
        logger.configure(log_path)
    else:
        logger.configure(**kwargs)


def main(args):
    # configure logger, disable logging in child MPI processes (with rank > 0)

    arg_parser = common_arg_parser()
    args, unknown_args = arg_parser.parse_known_args(args)
    extra_args = parse_cmdline_kwargs(unknown_args)

    if MPI is None or MPI.COMM_WORLD.Get_rank() == 0:
        rank = 0
        configure_logger(args.log_path)
    else:
        rank = MPI.COMM_WORLD.Get_rank()
        configure_logger(args.log_path, format_strs=[])

    model, env = train(args, extra_args)

    if env is None:
        return model

    if args.save_path is not None and rank == 0:
        save_path = osp.expanduser(args.save_path)
        model.save(save_path)

    if args.play:
        logger.log("Running trained model")
        obs = env.reset()

        state = model.initial_state if hasattr(model, 'initial_state') else None
        dones = np.zeros((1,))

        episode_rew = np.zeros(env.num_envs) if isinstance(env, VecEnv) else np.zeros(1)
        while True:
            if state is not None:
                actions, _, state, _ = model.step(obs,S=state, M=dones)
            else:
                actions, _, _, _ = model.step(obs)

            obs, rew, done, _ = env.step(actions)
            episode_rew += rew
            env.render()
            done_any = done.any() if isinstance(done, np.ndarray) else done
            if done_any:
                for i in np.nonzero(done)[0]:
                    print('episode_rew={}'.format(episode_rew[i]))
                    episode_rew[i] = 0

    env.close()

    return model

if __name__ == '__main__':
    main(sys.argv)
