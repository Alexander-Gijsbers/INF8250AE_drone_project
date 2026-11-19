What I did for dependencies:

create following .yml file:
name: rl-drone-control
channels:
  - conda-forge
  - defaults
dependencies:
  - python=3.12
  - pip
  - setuptools

  - pybullet
  - gymnasium

  - numpy
  - scipy
  - pandas
  - pyyaml
  - transforms3d

  - matplotlib
  - pillow
  - cycler
  - seaborn
  - imageio
  - imageio-ffmpeg
  - opencv
 
  - pip:
      - stable-baselines3
      - torch
      - tensorboard


Create a conda environment, activate it, then pip install:
pip install --no-deps git+https://github.com/utiasDSL/gym-pybullet-drones.git