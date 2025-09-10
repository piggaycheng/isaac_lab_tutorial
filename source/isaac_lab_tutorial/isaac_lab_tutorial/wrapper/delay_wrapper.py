from __future__ import annotations
import numpy as np
import gymnasium as gym
from gymnasium.spaces.utils import flatten, flatten_space

# Optional PyTorch support (for IsaacLab / rsl-rl pipelines passing torch tensors)
try:
    import torch  # type: ignore
    _TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - torch may not be installed in minimal envs
    torch = None  # type: ignore
    _TORCH_AVAILABLE = False


def _as_np(x):
    """Convert input to a NumPy array, handling torch.Tensor on CPU/CUDA safely."""
    if _TORCH_AVAILABLE and isinstance(x, torch.Tensor):  # type: ignore[attr-defined]
        # Detach, move to CPU, and convert to numpy
        return x.detach().cpu().numpy()
    return np.asarray(x) if not isinstance(x, np.ndarray) else x


def _to_torch(x, like):
    """Convert numpy array x to a torch.Tensor matching dtype/device of 'like' tensor.

    If 'like' is not a torch.Tensor or torch is unavailable, returns x unchanged.
    """
    if _TORCH_AVAILABLE and isinstance(like, torch.Tensor):  # type: ignore[attr-defined]
        # If numpy array is object-typed, cast to float32 first
        if isinstance(x, np.ndarray) and x.dtype == np.dtype("O"):
            x = x.astype(np.float32, copy=False)
        return torch.as_tensor(x, dtype=like.dtype, device=like.device)  # type: ignore[name-defined]
    return x


def _find_like_tensor(obj):
    """Find a reference torch.Tensor in a possibly nested structure for dtype/device copying.

    Returns the first torch.Tensor found (depth-first). If none or torch unavailable, returns None.
    """
    if not _TORCH_AVAILABLE:
        return None
    # direct tensor
    if isinstance(obj, torch.Tensor):  # type: ignore[attr-defined]
        return obj
    # dict structure
    if isinstance(obj, dict):
        for v in obj.values():
            t = _find_like_tensor(v)
            if t is not None:
                return t
        return None
    # list/tuple structure
    if isinstance(obj, (list, tuple)):
        for v in obj:
            t = _find_like_tensor(v)
            if t is not None:
                return t
        return None
    return None


class ObservationDelayWrapper(gym.Wrapper):
    """
    Returns observations delayed by K control steps to simulate sensing/processing latency.

    - Supports vectorized envs: obs shape (N, D), term/trunc shape (N,)
    - On reset or per-env done, warm-fills the buffer with the (post-reset) obs
    - Delay can be fixed (int) or jittered per env via (min_delay, max_delay)
    - Assumes auto-reset-on-step: step() returns post-reset obs for done envs in the same call.
    """

    def __init__(
        self,
        env: gym.Env,
        delay_steps: int | tuple[int, int] = 2,
        *,
        auto_reset_on_step: bool = True,
        seed: int | None = None,
        delay_key: str | None = "policy",
    ):
        super().__init__(env)
        self._rng = np.random.default_rng(seed)
        self._delay_cfg = delay_steps
        self._auto_reset_on_step = auto_reset_on_step
        # Flatten support for structured obs
        self._flatten_obs = False
        self._obs_space_flat = None
        # Dict-mode: optionally delay only a specific key and preserve dict structure
        self._delay_key = delay_key
        self._dict_mode = False
        # Lazy state
        self._initialized = False
        self._num_envs: int | None = None
        self._obs_dim: int | None = None
        self._K: np.ndarray | None = None
        self._Kmax: int | None = None
        self._buf: np.ndarray | None = None
        self._head: np.ndarray | None = None

    def _sample_per_env_K(self, N: int) -> np.ndarray:
        cfg = self._delay_cfg
        if isinstance(cfg, int):
            return np.full((N,), max(1, int(cfg)), dtype=int)
        a, b = cfg
        a, b = int(a), int(b)
        if a > b:
            a, b = b, a
        a = max(1, a)
        return self._rng.integers(low=a, high=b + 1, size=(N,))

    def _ensure_initialized(self, obs) -> None:
        if self._initialized:
            return
        obs_np = _as_np(obs)
        # Dict-preserving mode: delay only selected key if present
        if isinstance(obs, dict) and self._delay_key is not None and self._delay_key in obs:
            key = self._delay_key
            arr = _as_np(obs[key])
            if not isinstance(arr, np.ndarray):
                raise ValueError("ObservationDelayWrapper: delay_key must map to an array/tensor.")
            if arr.ndim == 1:
                N, D = 1, int(arr.shape[0])
                arr = arr[None, :]
            elif arr.ndim == 2:
                N, D = int(arr.shape[0]), int(arr.shape[1])
            else:
                raise ValueError(f"Unsupported obs[{key}] shape: {arr.shape}")
            self._num_envs = N
            self._obs_dim = D
            self._K = self._sample_per_env_K(N)
            self._Kmax = int(self._K.max())
            self._buf = np.zeros((N, int(self._Kmax), D), dtype=np.float32)
            self._head = np.zeros((N,), dtype=int)
            self._initialized = True
            self._dict_mode = True
            return
        # Treat dicts or object-dtype ndarrays (arrays of dicts) as structured and flatten them
        if isinstance(obs, dict) or (isinstance(obs_np, np.ndarray) and obs_np.dtype == np.object_):
            space = getattr(self.env, "observation_space", None)
            if space is None:
                raise ValueError("Observation space is required to flatten structured observations.")

            def _get_n_from_obs(o):
                if isinstance(o, dict) and len(o) > 0:
                    v0 = next(iter(o.values()))
                    v0 = _as_np(v0)
                    return int(v0.shape[0]) if isinstance(v0, np.ndarray) and v0.ndim >= 1 else 1
                arr = _as_np(o)
                return int(arr.shape[0]) if isinstance(arr, np.ndarray) and arr.ndim >= 1 else 1

            N = _get_n_from_obs(obs)

            def _select_i(o, i):
                if isinstance(o, dict):
                    out = {}
                    for k, v in o.items():
                        v_np = _as_np(v)
                        out[k] = v_np[i] if isinstance(v_np, np.ndarray) and v_np.ndim >= 1 else v_np
                    return out
                v_np = _as_np(o)
                return v_np if not isinstance(v_np, np.ndarray) or v_np.ndim <= 1 else v_np[i]

            flat0_arr = np.asarray(flatten(space, _select_i(obs, 0)), dtype=np.float32)
            D = int(flat0_arr.shape[0])
            self._flatten_obs = True
            self._obs_space_flat = flatten_space(space)
            obs_np = np.zeros((N, D), dtype=np.float32)
        elif isinstance(obs_np, np.ndarray):
            if obs_np.ndim == 0:
                N, D = 1, 1
                obs_np = obs_np.reshape(1, 1)
            elif obs_np.ndim == 1:
                N, D = 1, obs_np.shape[0]
            elif obs_np.ndim == 2:
                N, D = obs_np.shape[0], obs_np.shape[1]
            else:
                raise ValueError(f"Unsupported obs shape: {obs_np.shape}")
        else:
            # Fallback: attempt to flatten arbitrary structured obs
            space = getattr(self.env, "observation_space", None)
            if space is None:
                raise ValueError("Observation space is required to flatten structured observations.")
            # Determine N conservatively
            N = 1
            flat0_arr = np.asarray(flatten(space, obs), dtype=np.float32)
            D = int(flat0_arr.shape[0])
            self._flatten_obs = True
            self._obs_space_flat = flatten_space(space)
            obs_np = np.zeros((N, D), dtype=np.float32)

        self._num_envs = N
        self._obs_dim = D
        self._K = self._sample_per_env_K(N)
        self._Kmax = int(self._K.max())
        self._buf = np.zeros((N, self._Kmax, D), dtype=np.float32)
        self._head = np.zeros((N,), dtype=int)
        self._initialized = True
        if self._flatten_obs and self._obs_space_flat is not None:
            self.observation_space = self._obs_space_flat

    def _warm_fill(self, obs) -> None:
        assert self._num_envs is not None and self._buf is not None and self._head is not None
        N = int(self._num_envs)
        if self._dict_mode:
            key = self._delay_key
            assert key is not None
            arr = _as_np(obs[key])
            if isinstance(arr, np.ndarray) and arr.ndim == 1:
                arr = arr[None, :]
            arr = arr.astype(self._buf.dtype, copy=False)
            for i in range(N):
                self._buf[i, :, :] = arr[i]
                self._head[i] = 0
        elif not self._flatten_obs:
            obs_np = _as_np(obs)
            if isinstance(obs_np, np.ndarray) and obs_np.ndim == 0:
                obs_np = obs_np.reshape(1, 1)
            if isinstance(obs_np, np.ndarray) and obs_np.ndim == 1:
                obs_np = obs_np[None, :]
            # Ensure numeric dtype compatible with buffer
            obs_np = obs_np.astype(self._buf.dtype, copy=False)
            for i in range(N):
                self._buf[i, :, :] = obs_np[i]
                self._head[i] = 0
        else:
            space = getattr(self.env, "observation_space", None)

            def _select_i(o, i):
                if isinstance(o, dict):
                    out = {}
                    for k, v in o.items():
                        v_np = _as_np(v)
                        out[k] = v_np[i] if isinstance(v_np, np.ndarray) and v_np.ndim >= 1 else v_np
                    return out
                v_np = _as_np(o)
                return v_np if not isinstance(v_np, np.ndarray) or v_np.ndim <= 1 else v_np[i]

            for i in range(N):
                flat_i = np.asarray(flatten(space, _select_i(obs, i)), dtype=np.float32)
                self._buf[i, :, :] = flat_i[None, :]
                self._head[i] = 0

    def _write_obs(self, i: int, x: np.ndarray) -> None:
        assert self._head is not None and self._buf is not None and self._Kmax is not None
        h = self._head[i]
        self._buf[i, h, :] = x
        self._head[i] = (h + 1) % int(self._Kmax)

    def _read_delayed(self, i: int) -> np.ndarray:
        assert self._head is not None and self._K is not None and self._Kmax is not None and self._buf is not None
        h = self._head[i]
        k = int(self._K[i])
        idx = (h - k) % int(self._Kmax)
        return self._buf[i, idx, :]

    def reset(self, **kwargs):
        out = self.env.reset(**kwargs)
        if isinstance(out, tuple) and len(out) == 2:
            obs, info = out
        else:
            obs, info = out, {}

        self._ensure_initialized(obs)

        assert self._num_envs is not None and self._obs_dim is not None and self._buf is not None
        N = int(self._num_envs)
        self._K = self._sample_per_env_K(N)
        new_kmax = int(self._K.max())
        if self._Kmax is None or new_kmax != int(self._Kmax):
            self._Kmax = new_kmax
            self._buf = np.zeros((N, int(self._Kmax), int(self._obs_dim)), dtype=self._buf.dtype)
        else:
            self._Kmax = new_kmax
        self._warm_fill(obs)

        delayed = self._collect_delayed()
        policy_active_terms = self.env.unwrapped.observation_manager.active_terms['policy']
        obs_term_dim = self.env.unwrapped.observation_manager.group_obs_term_dim['policy']
        self.delta_time_index = -1
        for term, dim in zip(policy_active_terms, obs_term_dim):
            self.delta_time_index += dim[0]
            if term == "delta_time":
                break
        if self._dict_mode and isinstance(obs, dict) and self._delay_key is not None and self._delay_key in obs:
            key = self._delay_key
            delayed_like = _to_torch(delayed, obs[key])
            obs_out = dict(obs)
            obs_out[key] = delayed_like
            return (obs_out, info) if isinstance(out, tuple) and len(out) == 2 else obs_out
        else:
            # Preserve tensor type/device if original obs was a torch.Tensor (or contained one)
            like = _find_like_tensor(obs)
            delayed = _to_torch(delayed, like) if like is not None else delayed
            return (delayed, info) if isinstance(out, tuple) and len(out) == 2 else delayed

    def _collect_delayed(self) -> np.ndarray:
        assert self._num_envs is not None and self._obs_dim is not None and self._buf is not None
        N, D = int(self._num_envs), int(self._obs_dim)
        ret = np.zeros((N, D), dtype=self._buf.dtype)
        for i in range(N):
            ret[i, :] = self._read_delayed(i)
        if ret.shape[0] == 1:
            return ret[0]
        return ret

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        assert self._num_envs is not None and self._buf is not None
        N = int(self._num_envs)
        if self._dict_mode:
            key = self._delay_key
            assert key is not None
            arr = _as_np(obs[key])
            if isinstance(arr, np.ndarray) and arr.ndim == 1 and N == 1:
                arr = arr[None, :]
            elif not (isinstance(arr, np.ndarray) and arr.ndim == 2):
                raise ValueError(f"Unsupported obs[{key}] shape on step: {getattr(arr, 'shape', None)}")
            arr = arr.astype(self._buf.dtype, copy=False)
        elif not self._flatten_obs:
            obs_np = _as_np(obs)
            if isinstance(obs_np, np.ndarray) and obs_np.ndim == 0 and N == 1:
                obs_np = obs_np.reshape(1, 1)
            elif isinstance(obs_np, np.ndarray) and obs_np.ndim == 1 and N == 1:
                obs_np = obs_np[None, :]
            elif not (isinstance(obs_np, np.ndarray) and obs_np.ndim == 2):
                raise ValueError(f"Unsupported obs shape on step: {getattr(obs_np, 'shape', None)}")
            # Ensure numeric dtype compatible with buffer
            obs_np = obs_np.astype(self._buf.dtype, copy=False)
        else:
            space = getattr(self.env, "observation_space", None)

            def _select_i(o, i):
                if isinstance(o, dict):
                    out = {}
                    for k, v in o.items():
                        v_np = _as_np(v)
                        out[k] = v_np[i] if isinstance(v_np, np.ndarray) and v_np.ndim >= 1 else v_np
                    return out
                v_np = _as_np(o)
                return v_np if not isinstance(v_np, np.ndarray) or v_np.ndim <= 1 else v_np[i]

            arrs = [np.asarray(flatten(space, _select_i(obs, i)), dtype=np.float32) for i in range(N)]
            obs_np = np.stack(arrs, axis=0)

        if isinstance(terminated, np.ndarray) or isinstance(truncated, np.ndarray):
            if not isinstance(terminated, np.ndarray):
                terminated = np.asarray(terminated)
            if not isinstance(truncated, np.ndarray):
                truncated = np.asarray(truncated)
            done = np.asarray(terminated) | np.asarray(truncated)
        else:
            done = np.array([bool(terminated or truncated)]) if N == 1 else None

        if self._auto_reset_on_step and done is not None and done.shape[0] == N:
            for i in range(N):
                if done[i]:
                    assert self._K is not None and self._Kmax is not None and self._buf is not None and self._head is not None and self._obs_dim is not None
                    self._K[i] = self._sample_per_env_K(1)[0]
                    if self._K[i] > int(self._Kmax):
                        self._Kmax = int(self._K.max())
                        new_buf = np.zeros((N, int(self._Kmax), int(self._obs_dim)), dtype=self._buf.dtype)
                        for j in range(N):
                            last_idx = (self._head[j] - 1) % int(self._Kmax)
                            new_buf[j, :, :] = self._buf[j, last_idx, :]
                        self._buf = new_buf
                    if self._dict_mode:
                        self._buf[i, :, :] = arr[i]
                    else:
                        self._buf[i, :, :] = obs_np[i]
                    self._head[i] = 0
                else:
                    if self._dict_mode:
                        self._write_obs(i, arr[i])
                    else:
                        self._write_obs(i, obs_np[i])
        else:
            for i in range(N):
                if self._dict_mode:
                    self._write_obs(i, arr[i])
                else:
                    self._write_obs(i, obs_np[i])

        delayed = self._collect_delayed()

        if self.delta_time_index != -1:
            delayed[:, self.delta_time_index] = self._K * self.env.unwrapped.step_dt

        if self._dict_mode:
            key = self._delay_key
            assert key is not None
            delayed_like = _to_torch(delayed, obs[key])
            obs_out = dict(obs)
            obs_out[key] = delayed_like
            return obs_out, reward, terminated, truncated, info
        else:
            # Preserve tensor type/device if original obs was a torch.Tensor (or contained one)
            like = _find_like_tensor(obs)
            delayed = _to_torch(delayed, like) if like is not None else delayed
            return delayed, reward, terminated, truncated, info


class ActionDelayWrapper(gym.Wrapper):
    """
    Delays actions by K control steps (command queue), simulating actuation/communication latency.

    - Maintains a per-env ring buffer; the env receives the action from K steps ago.
    - On reset or per-env done, warm-fills the buffer with zeros (or a provided initial action).
    """

    def __init__(
        self,
        env: gym.Env,
        delay_steps: int | tuple[int, int] = 1,
        *,
        initial_action: np.ndarray | float = 0.0,
        auto_reset_on_step: bool = True,
        seed: int | None = None,
    ):
        super().__init__(env)
        self._rng = np.random.default_rng(seed)
        self._delay_cfg = delay_steps
        self._auto_reset_on_step = auto_reset_on_step
        self._initial_action = initial_action

        # Lazy
        self._initialized = False
        self._num_envs: int | None = None
        self._act_dim: int | None = None
        self._K: np.ndarray | None = None
        self._Kmax: int | None = None
        self._buf: np.ndarray | None = None
        self._head: np.ndarray | None = None

    def _sample_per_env_K(self, N: int) -> np.ndarray:
        cfg = self._delay_cfg
        if isinstance(cfg, int):
            return np.full((N,), max(1, int(cfg)), dtype=int)
        a, b = cfg
        a, b = int(a), int(b)
        if a > b:
            a, b = b, a
        a = max(1, a)
        return self._rng.integers(low=a, high=b + 1, size=(N,))

    def _ensure_initialized(self) -> None:
        if self._initialized:
            return
        space = getattr(self.env, "action_space", None)
        if space is None or not hasattr(space, "shape") or space.shape is None:
            raise ValueError("ActionDelayWrapper requires a Box-like action_space with defined shape.")
        if len(space.shape) == 1:
            self._act_dim = int(space.shape[0])
            try:
                self._num_envs = int(getattr(self.env, "num_envs", 1))
            except Exception:
                self._num_envs = 1
        elif len(space.shape) == 2:
            n, d = int(space.shape[0]), int(space.shape[1])
            self._num_envs = n
            self._act_dim = d
        else:
            raise ValueError(f"Expect 1D or 2D action vectors, got shape {space.shape}")

        self._K = self._sample_per_env_K(self._num_envs)
        self._Kmax = int(self._K.max())
        self._buf = np.zeros((self._num_envs, self._Kmax, self._act_dim), dtype=np.float32)
        self._head = np.zeros((self._num_envs,), dtype=int)
        self._initialized = True

    def _initial_action_vec(self) -> np.ndarray:
        assert self._act_dim is not None
        D = int(self._act_dim)
        if isinstance(self._initial_action, (int, float, np.floating)):
            return np.full((D,), float(self._initial_action), dtype=np.float32)
        v = _as_np(self._initial_action).astype(np.float32)
        if v.ndim == 1:
            if v.shape[0] != D:
                raise ValueError(f"initial_action has dim {v.shape[0]}, expected {D}")
            return v
        if v.ndim == 2:
            if v.shape[1] != D:
                raise ValueError(f"initial_action second dim {v.shape[1]} != expected {D}")
            return v[0]
        raise ValueError("initial_action must be 1D or 2D array-like")

    def _warm_fill(self) -> None:
        assert self._num_envs is not None and self._buf is not None and self._head is not None
        N = int(self._num_envs)
        a0 = self._initial_action_vec()
        for i in range(N):
            self._buf[i, :, :] = a0[None, :]
            self._head[i] = 0

    def _write_action(self, i: int, a: np.ndarray) -> None:
        assert self._head is not None and self._buf is not None and self._Kmax is not None
        h = self._head[i]
        self._buf[i, h, :] = a
        self._head[i] = (h + 1) % int(self._Kmax)

    def _read_delayed(self, i: int) -> np.ndarray:
        assert self._head is not None and self._buf is not None and self._K is not None and self._Kmax is not None
        h = self._head[i]
        k = int(self._K[i])
        idx = (h - k) % int(self._Kmax)
        return self._buf[i, idx, :]

    def reset(self, **kwargs):
        self._ensure_initialized()
        assert self._num_envs is not None and self._act_dim is not None
        N, D = int(self._num_envs), int(self._act_dim)
        self._K = self._sample_per_env_K(N)
        if int(self._K.max()) != self._Kmax:
            self._Kmax = int(self._K.max())
            self._buf = np.zeros((N, int(self._Kmax), D), dtype=np.float32)
        self._warm_fill()
        return self.env.reset(**kwargs)

    def step(self, action):
        self._ensure_initialized()

        a_np = _as_np(action).astype(np.float32)
        if a_np.ndim == 1 and self._num_envs == 1:
            a_np = a_np[None, :]
        elif a_np.ndim == 2:
            assert self._num_envs is not None and self._act_dim is not None
            if a_np.shape[0] != int(self._num_envs) or a_np.shape[1] != int(self._act_dim):
                raise ValueError(
                    f"Action shape {a_np.shape} does not match expected ({self._num_envs}, {self._act_dim})"
                )
        else:
            raise ValueError(f"Unsupported action shape: {a_np.shape}")

        assert self._num_envs is not None
        N = int(self._num_envs)
        delayed = np.zeros_like(a_np)
        for i in range(N):
            self._write_action(i, a_np[i])
            delayed[i, :] = self._read_delayed(i)

        delayed_to_env = delayed[0] if delayed.shape[0] == 1 else delayed
        # Convert back to torch with same dtype/device as incoming action if needed
        delayed_to_env = _to_torch(delayed_to_env, action)
        obs, reward, terminated, truncated, info = self.env.step(delayed_to_env)

        if self._auto_reset_on_step:
            if isinstance(terminated, np.ndarray) or isinstance(truncated, np.ndarray):
                done = np.asarray(terminated) | np.asarray(truncated)
            else:
                done = np.array([bool(terminated or truncated)]) if N == 1 else None

            if done is not None and done.shape[0] == N:
                for i in range(N):
                    if done[i]:
                        assert self._K is not None and self._Kmax is not None and self._buf is not None and self._head is not None and self._act_dim is not None
                        self._K[i] = self._sample_per_env_K(1)[0]
                        if self._K[i] > self._Kmax:
                            self._Kmax = int(self._K.max())
                            new_buf = np.zeros((N, int(self._Kmax), int(self._act_dim)), dtype=np.float32)
                            for j in range(N):
                                last = self._buf[j, (self._head[j] - 1) % int(self._Kmax), :]
                                new_buf[j, :, :] = last[None, :]
                            self._buf = new_buf
                        a0 = self._initial_action_vec()
                        self._buf[i, :, :] = a0[None, :]
                        self._head[i] = 0

        return obs, reward, terminated, truncated, info
