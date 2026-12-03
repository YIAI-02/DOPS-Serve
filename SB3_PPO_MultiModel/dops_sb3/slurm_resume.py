"""在博雅单次作业时限前，于 PPO 更新完成的边界保存训练和采样状态。"""
import csv
import os
import pickle
import random
import time

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import CSVOutputFormat, configure


class RequeueAtDeadline(BaseCallback):
    def __init__(self, out, deadline, previous_wall):
        super().__init__()
        self.out, self.deadline, self.previous_wall = out, deadline, previous_wall

    def _on_training_start(self):
        self.start = time.monotonic()

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        self._check()

    def _on_training_end(self):
        self._check()

    def _check(self):
        if time.time() < self.deadline:
            return
        vec = self.training_env
        directory = self.out / f"resume_{self.num_timesteps}"
        directory.mkdir(exist_ok=True)
        self.model.logger.record("time/total_timesteps", self.num_timesteps)
        self.model.logger.dump(self.num_timesteps)
        self.model.save(directory / "model")
        state = {"episodes": vec.env_method("sampling_state"), "returns": vec.episode_returns,
                 "lengths": vec.episode_lengths, "count": vec.episode_count, "start": vec.t_start,
                 "wall": self.previous_wall + time.monotonic() - self.start,
                 "torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()}
        with (directory / "sampling.pkl").open("wb") as f:
            pickle.dump(state, f)
        pointer = self.out / "resume_next.tmp"
        pointer.write_text(directory.name)
        pointer.replace(self.out / "resume_next")
        vec.close()
        raise SystemExit(75)


def resume_logger(out):
    log = configure(str(out), ["stdout", "tensorboard"])
    current = out / "progress.csv"
    temporary = out / "progress.resume.csv"
    history = current.read_text()
    writer = CSVOutputFormat(str(temporary))
    writer.keys = next(csv.reader(history.splitlines()))
    writer.file.write(history)
    writer.file.flush()
    os.replace(temporary, current)
    log.output_formats.append(writer)
    return log


def restore_sampler(model, vec, state):
    observations = vec.reset()
    np.testing.assert_array_equal(observations, model._last_obs)
    vec.episode_returns, vec.episode_lengths = state["returns"], state["lengths"]
    vec.episode_count, vec.t_start = state["count"], state["start"]
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
