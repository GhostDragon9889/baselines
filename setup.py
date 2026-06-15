from setuptools import setup, find_packages
import sys

if sys.version_info.major != 3:
    print('This Python is only compatible with Python 3, but you are running '
          'Python {}. The installation will likely fail.'.format(sys.version_info.major))


extras = {
    'test': [
        'filelock',
        'pytest',
        'pytest-forked',
        'atari-py',
        'matplotlib',
        'pandas'
    ],
    'mpi': [
        'mpi4py'
    ]
}

all_deps = []
for group_name in extras:
    all_deps += extras[group_name]

extras['all'] = all_deps

setup(name='baselines',
      python_requires='>=3.10',
      packages=[package for package in find_packages()
                if package.startswith('baselines')],
      install_requires=[
          'gymnasium>=1.0',
          'gym>=0.26.2',
          'numpy>=1.26',
          'scipy>=1.12',
          'torch',
          'tensorflow>=2.16',
          'mujoco>=3.2',
          'tqdm>=4.66',
          'joblib>=1.4',
          'cloudpickle>=3.0',
          'click>=8.1',
          'opencv-python>=4.9'
      ],
      extras_require=extras,
      description='OpenAI baselines: PyTorch/CUDA-ready reinforcement learning algorithms',
      author='OpenAI',
      url='https://github.com/openai/baselines',
      author_email='gym@openai.com',
      version='0.2.0')
