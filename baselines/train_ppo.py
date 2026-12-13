"""Seeded PPO training script on KubeSRE-Gym fast_sim (train split S1-S5)."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from kubesre_gym.env import KubeSREGymEnv

RESULTS_DIR = Path("benchmarks/results")
MODELS_DIR = RESULTS_DIR / "models"


class EvalProgressCallback(BaseCallback):
    """Periodically evaluates the policy on deterministic train-split episodes."""

    def __init__(
        self,
        eval_freq: int,
        eval_seeds: list[int],
        seed_id: int,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose=verbose)
        self.eval_freq = eval_freq
        self.eval_seeds = eval_seeds
        self.seed_id = seed_id
        self.records: list[dict[str, Any]] = []
        self._eval_env = KubeSREGymEnv(backend="fast_sim", split="train")
        self._last_eval_step = -eval_freq

    def _on_step(self) -> bool:
        if (self.num_timesteps - self._last_eval_step) >= self.eval_freq:
            self._last_eval_step = self.num_timesteps
            self._run_eval()
        return True

    def _on_training_end(self) -> None:
        if self._last_eval_step != self.num_timesteps:
            self._run_eval()
        self._eval_env.close()

    def _run_eval(self) -> None:
        rewards: list[float] = []
        resolved_flags: list[float] = []
        for s in self.eval_seeds:
            obs, _ = self._eval_env.reset(seed=s)
            done = False
            ep_reward = 0.0
            resolved = False
            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = self._eval_env.step(int(action))
                ep_reward += float(reward)
                if info.get("resolved"):
                    resolved = True
                done = terminated or truncated
            rewards.append(ep_reward)
            resolved_flags.append(1.0 if resolved else 0.0)

        self.records.append(
            {
                "seed": self.seed_id,
                "timesteps": int(self.num_timesteps),
                "mean_reward": float(np.mean(rewards)),
                "std_reward": float(np.std(rewards)),
                "resolution_rate": float(np.mean(resolved_flags)),
            }
        )


def train_single_seed(
    seed: int,
    total_timesteps: int,
    eval_freq: int,
    models_dir: Path,
) -> tuple[list[dict[str, Any]], float, Path]:
    """Train one seeded PPO model strictly on train scenarios S1-S5."""
    env = Monitor(KubeSREGymEnv(backend="fast_sim", split="train"))
    env.reset(seed=seed)

    # Evaluate across 25 fixed deterministic train episodes (5 per train scenario)
    eval_seeds = [5000 + i for i in range(25)]
    callback = EvalProgressCallback(
        eval_freq=eval_freq,
        eval_seeds=eval_seeds,
        seed_id=seed,
    )

    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=512,
        batch_size=64,
        n_epochs=10,
        gamma=0.98,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.015,
        policy_kwargs={"net_arch": [128, 128]},
        seed=seed,
        device="cpu",
        verbose=0,
    )

    # Log initial step 0 performance before gradient updates
    callback.model = model
    callback.num_timesteps = 0
    callback._run_eval()
    callback._last_eval_step = 0

    model.learn(total_timesteps=total_timesteps, callback=callback, progress_bar=False)
    model_path = models_dir / f"ppo_seed_{seed}.zip"
    model.save(model_path)
    env.close()

    final_reward = callback.records[-1]["mean_reward"]
    return callback.records, final_reward, model_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train seeded PPO agents on KubeSRE-Gym.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--timesteps", type=int, default=65_000)
    parser.add_argument("--eval-freq", type=int, default=2_500)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    models_dir = args.output_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    all_records: list[dict[str, Any]] = []
    best_reward = float("-inf")
    best_model_path: Path | None = None
    best_seed: int | None = None

    t_start = time.perf_counter()
    for seed in args.seeds:
        t0 = time.perf_counter()
        records, final_reward, model_path = train_single_seed(
            seed=seed,
            total_timesteps=args.timesteps,
            eval_freq=args.eval_freq,
            models_dir=models_dir,
        )
        elapsed = time.perf_counter() - t0
        all_records.extend(records)
        final_res = records[-1]["resolution_rate"] * 100.0
        print(
            f"[PPO seed={seed}] timesteps={args.timesteps} "
            f"final_reward={final_reward:.2f} train_res={final_res:.1f}% "
            f"elapsed={elapsed:.1f}s -> {model_path}"
        )
        if final_reward > best_reward:
            best_reward = final_reward
            best_model_path = model_path
            best_seed = seed

    assert best_model_path is not None
    best_dst = models_dir / "ppo_best.zip"
    shutil.copy2(best_model_path, best_dst)

    df = pd.DataFrame(all_records)
    csv_path = args.output_dir / "learning_curve.csv"
    df.to_csv(csv_path, index=False)

    summary = {
        "seeds": args.seeds,
        "total_timesteps_per_seed": args.timesteps,
        "eval_freq": args.eval_freq,
        "best_seed": best_seed,
        "best_final_reward": round(best_reward, 4),
        "best_model_path": str(best_dst),
        "total_wall_seconds": round(time.perf_counter() - t_start, 2),
    }
    (args.output_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"Saved learning curves to {csv_path} and best checkpoint to {best_dst}")


if __name__ == "__main__":
    main()
