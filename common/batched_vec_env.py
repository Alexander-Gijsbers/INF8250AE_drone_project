"""Many environments on a few processes: each worker process steps a batch of envs.

SB3's SubprocVecEnv runs exactly one environment per process, so the number of
environments is limited by the number of processes that are reasonable to start.
BatchedSubprocVecEnv splits the environments into `n_workers` contiguous groups.
Each worker runs its group in a DummyVecEnv, which keeps SB3's exact reset,
terminal-observation and time-limit conventions. Environment i receives the same
seed as in DummyVecEnv or SubprocVecEnv, so results match them step for step.

Use through make_vec_env(..., vec_env_cls=BatchedSubprocVecEnv,
vec_env_kwargs=dict(n_workers=22)); train.py exposes it as --vec-env batched.
"""

import multiprocessing as mp
from collections.abc import Callable

import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.vec_env.base_vec_env import CloudpickleWrapper, VecEnv


def _worker(remote, parent_remote, env_fns_wrapper):
    parent_remote.close()
    envs = DummyVecEnv(env_fns_wrapper.var)
    while True:
        try:
            command, data = remote.recv()
        except (EOFError, KeyboardInterrupt):
            break
        if command == "step":
            observations, rewards, dones, infos = envs.step(data)
            remote.send((observations, rewards, dones, infos, list(envs.reset_infos)))
        elif command == "reset":
            seeds, options = data
            envs._seeds = list(seeds)
            envs._options = list(options)
            observations = envs.reset()
            remote.send((observations, list(envs.reset_infos)))
        elif command == "get_attr":
            remote.send(envs.get_attr(data[0], data[1]))
        elif command == "set_attr":
            remote.send(envs.set_attr(data[0], data[1], data[2]))
        elif command == "env_method":
            remote.send(envs.env_method(data[0], *data[1], indices=data[3], **data[2]))
        elif command == "is_wrapped":
            remote.send(envs.env_is_wrapped(data[0], data[1]))
        elif command == "get_spaces":
            remote.send((envs.observation_space, envs.action_space))
        elif command == "close":
            envs.close()
            remote.close()
            break
        else:
            raise NotImplementedError(f"Unknown worker command {command}")


class BatchedSubprocVecEnv(VecEnv):
    """Vectorized environments spread over n_workers processes, several per process."""

    def __init__(
        self,
        env_fns: list[Callable],
        n_workers: int | None = None,
        start_method: str | None = None,
    ):
        n_envs = len(env_fns)
        if n_envs == 0:
            raise ValueError("BatchedSubprocVecEnv needs at least one environment")
        n_workers = min(n_envs, n_workers or mp.cpu_count())
        if n_workers <= 0:
            raise ValueError("n_workers must be positive")
        self.groups = [
            group
            for group in np.array_split(np.arange(n_envs), n_workers)
            if len(group)
        ]
        self.n_workers = len(self.groups)
        # Map each global environment index to (worker, index within that worker).
        self._location = [
            (worker, local)
            for worker, group in enumerate(self.groups)
            for local in range(len(group))
        ]
        if start_method is None:
            start_method = (
                "forkserver" if "forkserver" in mp.get_all_start_methods() else "spawn"
            )
        context = mp.get_context(start_method)
        self.remotes, self.work_remotes = zip(*[context.Pipe() for _ in self.groups])
        self.processes = []
        for group, work_remote, remote in zip(
            self.groups, self.work_remotes, self.remotes
        ):
            functions = [env_fns[index] for index in group]
            process = context.Process(
                target=_worker,
                daemon=True,
                args=(work_remote, remote, CloudpickleWrapper(functions)),
            )
            process.start()
            self.processes.append(process)
            work_remote.close()
        self.waiting = False
        self.closed = False
        self.remotes[0].send(("get_spaces", None))
        observation_space, action_space = self.remotes[0].recv()
        super().__init__(n_envs, observation_space, action_space)

    def step_async(self, actions):
        for group, remote in zip(self.groups, self.remotes):
            remote.send(("step", actions[group[0] : group[-1] + 1]))
        self.waiting = True

    def step_wait(self):
        results = [remote.recv() for remote in self.remotes]
        self.waiting = False
        observations = np.concatenate([result[0] for result in results])
        rewards = np.concatenate([result[1] for result in results])
        dones = np.concatenate([result[2] for result in results])
        infos = [info for result in results for info in result[3]]
        self.reset_infos = [info for result in results for info in result[4]]
        return observations, rewards, dones, infos

    def reset(self):
        for group, remote in zip(self.groups, self.remotes):
            remote.send(
                (
                    "reset",
                    (
                        [self._seeds[index] for index in group],
                        [self._options[index] for index in group],
                    ),
                )
            )
        results = [remote.recv() for remote in self.remotes]
        self.reset_infos = [info for result in results for info in result[1]]
        self._reset_seeds()
        self._reset_options()
        return np.concatenate([result[0] for result in results])

    def _by_worker(self, indices):
        """Group requested global indices by worker, keeping the requested order."""
        requested = self._get_indices(indices)
        order, grouped = [], {}
        for index in requested:
            worker, local = self._location[index]
            grouped.setdefault(worker, []).append(local)
            order.append((worker, len(grouped[worker]) - 1))
        return order, grouped

    def _gather(self, command, make_data, indices):
        order, grouped = self._by_worker(indices)
        for worker, locals_ in grouped.items():
            self.remotes[worker].send((command, make_data(locals_)))
        answers = {worker: self.remotes[worker].recv() for worker in grouped}
        return [answers[worker][position] for worker, position in order]

    def get_attr(self, attr_name, indices=None):
        return self._gather("get_attr", lambda locals_: (attr_name, locals_), indices)

    def set_attr(self, attr_name, value, indices=None):
        order, grouped = self._by_worker(indices)
        for worker, locals_ in grouped.items():
            self.remotes[worker].send(("set_attr", (attr_name, value, locals_)))
        for worker in grouped:
            self.remotes[worker].recv()

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        return self._gather(
            "env_method",
            lambda locals_: (method_name, method_args, method_kwargs, locals_),
            indices,
        )

    def env_is_wrapped(self, wrapper_class, indices=None):
        return self._gather(
            "is_wrapped", lambda locals_: (wrapper_class, locals_), indices
        )

    def close(self):
        if self.closed:
            return
        if self.waiting:
            for remote in self.remotes:
                remote.recv()
        for remote in self.remotes:
            remote.send(("close", None))
        for process in self.processes:
            process.join()
        self.closed = True
