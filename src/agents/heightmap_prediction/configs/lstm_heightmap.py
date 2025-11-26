"""Behavior cloning with ground-truth state-actions."""
import os

from ml_collections import ConfigDict
import yaml

from src.agents.ppo.configs import bound_together as bound_together_ppo
from src.configs.defaults import go1_camera_config
from src.envs.terrain import GenerationMethod  # pylint: disable=unused-import


def get_config():
  config = ConfigDict()

  config.teacher_config = bound_together_ppo.get_config()
  config.teacher_ckpt = (
      'logs/go1_single_jump/2025_11_23_16_14_41/model_4200.pt'
  )

  config_path = os.path.join(os.path.dirname(config.teacher_ckpt),
                             "config.yaml")
  with open(config_path, "r", encoding="utf-8") as f:
    rl_config = yaml.load(f, Loader=yaml.Loader)
    env_config = rl_config.environment

  with env_config.unlocked():
    env_config.terrain.generation_method = GenerationMethod.SELECTED
    env_config.terrain.selected_type = "multiple_desk"
    env_config.terrain.selected_difficulty = 0.5
    env_config.terrain.num_rows = 4
    env_config.terrain.num_cols = 4
    
    env_config.terrain.curriculum = False
    env_config.terrain.random_terrain_type_within_level = True
    env_config.use_full_qp = False

    env_config.camera_dt = 0.02
    env_config.camera_config = go1_camera_config.get_config()
    env_config.episode_length_s = 10

  config.env_config = env_config
  config.env_class = config.teacher_config.env_class

  config.num_init_steps = 5000
  config.num_dagger_steps = 5000
  config.num_envs = 16

  config.batch_size = 4
  config.num_steps = 30 * 50

  config.num_iters = 30

  return config
