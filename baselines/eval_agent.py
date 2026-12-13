"""Multi-seed evaluator for Heuristic HPA and trained PPO across fast_sim & k8s_live."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from stable_baselines3 import PPO

from baselines.heuristic_hpa import HeuristicHPAAgent
from kubesre_gym.env import KubeSREGymEnv
from kubesre_gym.scenarios.registry import ScenarioRegistry

RESULTS_DIR = Path("benchmarks/results")


def evaluate_policy_on_scenario(
    env: KubeSREGymEnv,
    policy: Any,
    scenario_id: str,
    seeds: list[int],
    is_sb3: bool,
) -> list[dict[str, Any]]:
    """Run deterministic evaluation rollouts for one policy on one scenario."""
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        obs, info = env.reset(seed=seed, options={"scenario_id": scenario_id})
        done = False
        ep_reward = 0.0
        steps = 0
        sla_violations = 0
        non_noop_actions = 0
        unsafe_violations = 0
        resolved = False

        while not done:
            if is_sb3:
                action, _ = policy.predict(obs, deterministic=True)
            else:
                action, _ = policy.predict(obs, info=info, deterministic=True)
            action_int = int(action)
            if action_int != 0:
                non_noop_actions += 1

            obs, reward, terminated, truncated, info = env.step(action_int)
            steps += 1
            ep_reward += float(reward)
            if info["sla_violated"]:
                sla_violations += 1
            if info["unsafe_violation"]:
                unsafe_violations += 1
            if info["resolved"]:
                resolved = True
            done = terminated or truncated

        rows.append(
            {
                "scenario_id": scenario_id,
                "split": info["split"],
                "seed": seed,
                "resolved": int(resolved),
                "mttr_steps": steps,
                "sla_violation_steps": sla_violations,
                "churn_rate": non_noop_actions / max(1, steps),
                "non_noop_actions": non_noop_actions,
                "unsafe_violations": unsafe_violations,
                "episode_reward": ep_reward,
            }
        )
    return rows


def aggregate_metrics(df: pd.DataFrame) -> dict[str, float]:
    """Compute aggregate benchmark metrics over an episode DataFrame."""
    return {
        "episodes": int(len(df)),
        "resolution_rate_pct": round(float(df["resolved"].mean() * 100.0), 2),
        "mttr_steps_mean": round(float(df["mttr_steps"].mean()), 2),
        "mttr_steps_std": round(float(df["mttr_steps"].std(ddof=0)), 2),
        "sla_violation_steps_mean": round(float(df["sla_violation_steps"].mean()), 2),
        "churn_rate_pct": round(float(df["churn_rate"].mean() * 100.0), 2),
        "unsafe_violation_rate_pct": round(
            float((df["unsafe_violations"] > 0).mean() * 100.0), 2
        ),
        "episode_reward_mean": round(float(df["episode_reward"].mean()), 2),
        "episode_reward_std": round(float(df["episode_reward"].std(ddof=0)), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate KubeSRE-Gym agents.")
    parser.add_argument("--backend", choices=["fast_sim", "k8s_live"], default="fast_sim")
    parser.add_argument("--model-path", type=Path, default=RESULTS_DIR / "models" / "ppo_best.zip")
    parser.add_argument("--num-seeds", type=int, default=50)
    parser.add_argument("--seed-offset", type=int, default=1000)
    parser.add_argument("--episodes", type=int, default=None, help="Alias for --num-seeds on live backend")
    parser.add_argument("--scenarios", type=str, nargs="*", default=None)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    num_seeds = args.episodes if args.episodes is not None else args.num_seeds
    eval_seeds = [args.seed_offset + i for i in range(num_seeds)]

    registry = ScenarioRegistry()
    scenario_ids = args.scenarios or registry.scenario_ids

    if not args.model_path.exists():
        raise FileNotFoundError(
            f"PPO checkpoint not found at {args.model_path}. Run baselines/train_ppo.py first."
        )

    ppo_model = PPO.load(args.model_path, device="cpu")
    hpa_agent = HeuristicHPAAgent()

    env = KubeSREGymEnv(backend=args.backend, split="all")
    all_rows: list[dict[str, Any]] = []

    try:
        for agent_name, policy, is_sb3 in [
            ("Heuristic_HPA", hpa_agent, False),
            ("PPO", ppo_model, True),
        ]:
            for sid in scenario_ids:
                rows = evaluate_policy_on_scenario(
                    env=env,
                    policy=policy,
                    scenario_id=sid,
                    seeds=eval_seeds,
                    is_sb3=is_sb3,
                )
                for r in rows:
                    r["agent"] = agent_name
                    r["backend"] = args.backend
                all_rows.extend(rows)
    finally:
        env.close()

    df = pd.DataFrame(all_rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    suffix = "" if args.backend == "fast_sim" else f"_{args.backend}"
    episodes_csv = args.output_dir / f"eval_episodes{suffix}.csv"
    df.to_csv(episodes_csv, index=False)

    # Per-scenario breakdown table
    scenario_rows: list[dict[str, Any]] = []
    for (agent, sid, split), grp in df.groupby(["agent", "scenario_id", "split"], sort=True):
        m = aggregate_metrics(grp)
        scenario_rows.append({"agent": agent, "scenario_id": sid, "split": split, **m})
    scenario_df = pd.DataFrame(scenario_rows)
    scenario_csv = args.output_dir / f"eval_by_scenario{suffix}.csv"
    scenario_df.to_csv(scenario_csv, index=False)

    # Split-level & overall summary
    summary: dict[str, Any] = {
        "backend": args.backend,
        "num_seeds": num_seeds,
        "seed_range": [eval_seeds[0], eval_seeds[-1]],
        "model_path": str(args.model_path),
        "agents": {},
    }
    for agent, grp in df.groupby("agent", sort=True):
        s7 = grp[grp["scenario_id"] == "S7_NOISY_TRAFFIC"]
        summary["agents"][agent] = {
            "overall": aggregate_metrics(grp),
            "train": aggregate_metrics(grp[grp["split"] == "train"]),
            "test": aggregate_metrics(grp[grp["split"] == "test"]),
            "s7_noisy_traffic": aggregate_metrics(s7) if len(s7) > 0 else {},
        }

    summary_json = args.output_dir / f"eval_summary{suffix}.json"
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Pretty console summary
    print(f"\n=== KubeSRE-Gym Evaluation ({args.backend}, {num_seeds} seeds/scenario) ===")
    for agent in ["Heuristic_HPA", "PPO"]:
        if agent not in summary["agents"]:
            continue
        tr = summary["agents"][agent]["train"]
        te = summary["agents"][agent]["test"]
        ov = summary["agents"][agent]["overall"]
        s7 = summary["agents"][agent]["s7_noisy_traffic"]
        print(
            f"\n[{agent}]\n"
            f"  Train (S1-S5):    Res={tr['resolution_rate_pct']:5.1f}% | MTTR={tr['mttr_steps_mean']:5.2f} | SLA_Viol={tr['sla_violation_steps_mean']:5.2f} | Rew={tr['episode_reward_mean']:6.2f}\n"
            f"  Test  (S6-S8):    Res={te['resolution_rate_pct']:5.1f}% | MTTR={te['mttr_steps_mean']:5.2f} | SLA_Viol={te['sla_violation_steps_mean']:5.2f} | Rew={te['episode_reward_mean']:6.2f}\n"
            f"  Overall (S1-S8):  Res={ov['resolution_rate_pct']:5.1f}% | MTTR={ov['mttr_steps_mean']:5.2f} | SLA_Viol={ov['sla_violation_steps_mean']:5.2f} | Rew={ov['episode_reward_mean']:6.2f}"
        )
        if s7:
            print(
                f"  S7 Noisy Traffic: Res={s7['resolution_rate_pct']:5.1f}% | Churn={s7['churn_rate_pct']:5.1f}% | MTTR={s7['mttr_steps_mean']:5.2f}"
            )
    print(f"\nSaved evaluation artifacts to {summary_json} and {scenario_csv}")


if __name__ == "__main__":
    main()
