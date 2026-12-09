"""DRL agents for STARE round 2 (Stable-Baselines3), on the shared engine.

Action: a in [-1, 1]^(n+1) (assets..., CASH) -> target weights softmax(kappa * a),
kappa = 3 (fixed, not tuned).  Proposed = raw a; executed = the engine's weights.
Reward: log(V(d_{k+1}) / V(d_k)), net of costs.  Observation: the engine's
169-dimensional vector (identical to the numbers given to the LLMs).
Training regime (main): liquidation rule OFF.  Episodes run over the whole
training segment in calendar order.
Hyperparameters: the 2026-04-29 Optuna vectors, used as INHERITED FIXED
configurations (they were selected under the old, contaminated observation and
on the 2016-2018 validation segment; they are not claimed optimal here).
Exploration (protocol v4): DDPG keeps its inherited Gaussian action noise (sd 0.1);
TD3 gets Gaussian action noise N(0, 0.1^2) per action dimension during training
only (the inherited TD3 vector had none).  This is a fixed choice made before any
v4 run, not a tuning result, and it is distinct from TD3's target-policy smoothing
(SB3 defaults: target_policy_noise 0.2, target_noise_clip 0.5, unchanged).
Evaluation is deterministic (predict(deterministic=True) adds no action noise).
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import gymnasium as gym
import numpy as np

from .engine import EngineConfig, Episode, softmax_weights
from .features import FeatureStore

KAPPA = 3.0
INHERITED_HP = {   # recovered/optuna_2026-04-29/<agent>_best_params.json
    "a2c": {"learning_rate": 0.00044303752452182633, "n_steps": 256, "gamma": 0.999, "ent_coef": 4.831596208381844e-06},
    "ppo": {"learning_rate": 1.3017436180109315e-05, "n_steps": 512, "gamma": 0.95, "clip_range": 0.1, "batch_size": 128},
    "ddpg": {"learning_rate": 0.0002690993531147841, "buffer_size": 50000, "batch_size": 64, "tau": 0.001, "gamma": 0.999, "noise_std": 0.1},
    "td3": {"learning_rate": 0.0028217853982912605, "buffer_size": 500000, "batch_size": 64, "tau": 0.005, "gamma": 0.99, "policy_delay": 3},
}
# Gaussian action noise (training only): DDPG inherited; TD3 added by protocol v4 (fixed before any v4 run, not tuned)
TRAINING_ACTION_NOISE_SD = {"ddpg": 0.1, "td3": 0.1}
TRAINING_ACTION_NOISE_SOURCE = {"ddpg": "inherited (2026-04-29 search space)",
                                "td3": "protocol stare-r2-v4 amendment (SB3 2.8.0 TD3 documentation example uses NormalActionNoise sd 0.1; "
                                       "not an optimality claim)"}


def softmax_weight_bounds(n_out: int, kappa: float = None) -> tuple[float, float]:
    """Largest and smallest weight reachable by softmax(kappa * a), a in [-1, 1]^n_out: every weight is strictly
    positive, so DRL can hold neither 0% of an asset nor 100% cash (LLMs and baselines can)."""
    k = KAPPA if kappa is None else kappa
    hi = np.exp(2 * k) / (np.exp(2 * k) + (n_out - 1))
    lo = 1.0 / (1.0 + (n_out - 1) * np.exp(2 * k))
    return float(hi), float(lo)


class StareGymEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, fs: FeatureStore, start: str, end: str, cfg: EngineConfig | None = None):
        super().__init__()
        self.ep = Episode(fs, start, end, cfg or EngineConfig())
        n = self.ep.n
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(6 * n + 1,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(n + 1,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        return self.ep.reset().astype(np.float32), {}

    def step(self, action):
        a = np.clip(np.asarray(action, float), -1.0, 1.0)
        rec = self.ep.step(softmax_weights(a, KAPPA), proposed=a)
        # the end of the data is a time limit, not a terminal state: truncated=True lets SB3 bootstrap the last value
        # (Pardo et al. 2018, "Time limits in reinforcement learning")
        return self.ep.observation().astype(np.float32), rec["log_return"], False, self.ep.done, {}


def make_model(algo: str, env, seed: int, device: str):
    from stable_baselines3 import A2C, DDPG, PPO, TD3
    from stable_baselines3.common.noise import NormalActionNoise
    hp = dict(INHERITED_HP[algo])
    cls = {"a2c": A2C, "ppo": PPO, "ddpg": DDPG, "td3": TD3}[algo]
    hp.pop("noise_std", None)
    if algo in TRAINING_ACTION_NOISE_SD:
        d = env.action_space.shape[0]
        hp["action_noise"] = NormalActionNoise(np.zeros(d), TRAINING_ACTION_NOISE_SD[algo] * np.ones(d))
    return cls("MlpPolicy", env, seed=seed, device=device, verbose=0, **hp)


def action_noise_info(model) -> dict | None:
    """The training action noise held by a (possibly reloaded) model, for the training log."""
    n = getattr(model, "action_noise", None)
    if n is None:
        return None
    return {"type": type(n).__name__, "mean": float(np.asarray(n._mu).mean()), "sd": float(np.asarray(n._sigma).mean()),
            "sd_min": float(np.asarray(n._sigma).min()), "sd_max": float(np.asarray(n._sigma).max())}


def default_device(algo: str) -> str:
    """CPU for on-policy agents; CUDA for off-policy agents, which REFUSE to fall back to CPU silently."""
    import torch
    if algo in ("ddpg", "td3"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"{algo}: CUDA is not available; pass --device cpu explicitly for a technical run")
        return "cuda"
    return "cpu"


def _last_log_line(log_p: Path) -> dict | None:
    """Last complete JSON line of train_log.jsonl (a line cut by a crash is ignored)."""
    if not log_p.exists():
        return None
    last = None
    for line in log_p.read_text().split("\n"):
        if line.strip():
            try:
                last = json.loads(line)
            except json.JSONDecodeError:
                pass
    return last


def resume_point(out_dir: Path, off_policy: bool):
    """(timesteps, model path, replay-buffer path) of the newest COMPLETE saved state, or None.
    A periodic checkpoint counts only if its ".ok" marker exists (written after the model and, for off-policy
    agents, the replay buffer were saved) and, off-policy, its buffer is still on disk; the final model counts if
    the training log exists (its line is written after both final files).  Ties go to the final model."""
    cands = []
    for z in Path(out_dir).glob("ckpt_*_steps.zip"):
        n = z.stem.split("_")[-2]
        rb = out_dir / f"ckpt_replay_buffer_{n}_steps.pkl"
        if (out_dir / f"ckpt_{n}_steps.ok").exists() and (rb.exists() or not off_policy):
            cands.append((int(n), z, rb))
    last = _last_log_line(out_dir / "train_log.jsonl")
    if (out_dir / "model_final.zip").exists() and last is not None:
        cands.append((int(last["timesteps_done"]), out_dir / "model_final.zip", out_dir / "replay_buffer_final.pkl"))
    return max(cands, key=lambda c: (c[0], c[1].name == "model_final.zip")) if cands else None


def train(fs: FeatureStore, algo: str, seed: int, timesteps: int, out_dir: Path, train_seg: tuple[str, str],
          checkpoint_every: int = 100_000, device: str | None = None, cfg: EngineConfig | None = None,
          provenance: dict | None = None) -> dict:
    """Train (or resume from the newest checkpoint in out_dir) and save model, replay buffer and a log."""
    from stable_baselines3 import A2C, DDPG, PPO, TD3
    from stable_baselines3.common.callbacks import CheckpointCallback
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = device or default_device(algo)
    env = StareGymEnv(fs, *train_seg, cfg or EngineConfig(tau=None))
    cls = {"a2c": A2C, "ppo": PPO, "ddpg": DDPG, "td3": TD3}[algo]
    off_policy = algo in ("ddpg", "td3")
    # newest COMPLETE saved state: a periodic checkpoint whose ".ok" marker was written after the model (and, for
    # off-policy agents, the replay buffer) were saved, or the final model of an earlier call (its log line is
    # written after both final files).  A checkpoint cut by a crash has no marker and is skipped.
    t0 = time.time()
    pick = resume_point(out_dir, off_policy)
    if pick is not None:
        _, path, rb = pick
        model = cls.load(path, env=env, device=device)
        if off_policy:
            if not rb.exists():
                raise RuntimeError(f"replay buffer missing for {path.name}; refusing to resume an off-policy agent without it")
            model.load_replay_buffer(rb)
        # note: SB3 re-seeds on load and restarts the training episode, so a resumed run is deterministic given its
        # resume points but is not bit-identical to an uninterrupted run; resumed_from is logged for that reason
        resumed_from = int(model.num_timesteps)
        got, want = action_noise_info(model), TRAINING_ACTION_NOISE_SD.get(algo)
        if (got is None) != (want is None) or (want is not None and not (
                got["type"] == "NormalActionNoise" and got["sd_min"] == got["sd_max"] == want and got["mean"] == 0)):
            raise RuntimeError(f"{path.name}: training action noise {got} differs from the protocol ({want}); refusing to resume")
    else:
        model = make_model(algo, env, seed, device)
        resumed_from = 0
    remaining = timesteps - int(model.num_timesteps)

    class KeepLastReplay(CheckpointCallback):
        """Keeps only the newest replay buffer (one TD3 buffer is ~0.7 GB)."""

        def _on_step(self) -> bool:
            ok = super()._on_step()
            if self.n_calls % self.save_freq == 0:
                (Path(self.save_path) / f"ckpt_{self.num_timesteps}_steps.ok").write_text("complete\n")
                if self.save_replay_buffer:
                    bufs = sorted(Path(self.save_path).glob("ckpt_replay_buffer_*_steps.pkl"), key=lambda p: int(p.stem.split("_")[-2]))
                    for p in bufs[:-1]:
                        p.unlink()
            return ok

    cb = KeepLastReplay(save_freq=checkpoint_every, save_path=str(out_dir), name_prefix="ckpt",
                        save_replay_buffer=hasattr(model, "replay_buffer"))
    if remaining > 0:
        model.learn(total_timesteps=remaining, callback=cb, reset_num_timesteps=False, progress_bar=False)
    model.save(out_dir / "model_final.tmp.zip")                 # write-then-rename: a crash never leaves a cut final file
    if off_policy:
        model.save_replay_buffer(out_dir / "replay_buffer_final.tmp.pkl")
        os.replace(out_dir / "replay_buffer_final.tmp.pkl", out_dir / "replay_buffer_final.pkl")
    os.replace(out_dir / "model_final.tmp.zip", out_dir / "model_final.zip")
    info = {"algo": algo, "seed": seed, "timesteps_target": timesteps, "timesteps_done": int(model.num_timesteps),
            "resumed_from": resumed_from, "wall_s_this_call": time.time() - t0, "device": device,
            "hyperparameters": INHERITED_HP[algo], "training_action_noise": action_noise_info(model), "kappa": KAPPA, "train_segment": list(train_seg),
            "engine": asdict(env.ep.cfg), "features_first_valid": str(fs.first_valid.date()),
            "data_sha256": fs.market.source_sha256, **(provenance or {})}
    with open(out_dir / "train_log.jsonl", "a") as f:     # logged BEFORE the checkpoint buffers are deleted
        f.write(json.dumps(info, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())
    if off_policy:
        for p in out_dir.glob("ckpt_replay_buffer_*_steps.pkl"):
            p.unlink()
    return info


def evaluate(fs: FeatureStore, model_path: Path, algo: str, seg: tuple[str, str], cfg: EngineConfig, device: str = "cpu") -> Episode:
    from stable_baselines3 import A2C, DDPG, PPO, TD3
    cls = {"a2c": A2C, "ppo": PPO, "ddpg": DDPG, "td3": TD3}[algo]
    model = cls.load(model_path, device=device)
    ep = Episode(fs, *seg, cfg)
    obs = ep.reset()
    while not ep.done:
        a, _ = model.predict(obs.astype(np.float32), deterministic=True)
        a = np.clip(np.asarray(a, float), -1.0, 1.0)
        ep.step(softmax_weights(a, KAPPA), proposed=a, meta={"obs_hash": ep.obs_hash()})
        obs = ep.observation()
    return ep
