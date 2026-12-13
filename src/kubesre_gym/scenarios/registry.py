"""Seeded scenario loader and train/test split manager."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import yaml

from kubesre_gym.scenarios.schema import ScenarioSpec

SplitFilter = Literal["train", "test", "all"]

DEFAULT_DEFINITIONS_DIR = Path(__file__).resolve().parent / "definitions"


class ScenarioRegistry:
    """Loads, validates, and deterministically samples YAML fault scenarios."""

    def __init__(self, definitions_dir: Path | None = None) -> None:
        self._definitions_dir = definitions_dir or DEFAULT_DEFINITIONS_DIR
        self._scenarios: dict[str, ScenarioSpec] = {}
        self._load_all()

    def _load_all(self) -> None:
        yaml_files = sorted(self._definitions_dir.glob("*.yaml"))
        if not yaml_files:
            raise FileNotFoundError(
                f"No scenario YAML definitions found in {self._definitions_dir}"
            )
        for path in yaml_files:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
            spec = ScenarioSpec.model_validate(raw)
            if spec.id in self._scenarios:
                raise ValueError(f"Duplicate scenario id '{spec.id}' in {path}")
            self._scenarios[spec.id] = spec

    @property
    def scenario_ids(self) -> list[str]:
        return sorted(self._scenarios.keys())

    def get(self, scenario_id: str) -> ScenarioSpec:
        if scenario_id not in self._scenarios:
            available = ", ".join(self.scenario_ids)
            raise KeyError(f"Unknown scenario '{scenario_id}'. Available: {available}")
        return self._scenarios[scenario_id].model_copy(deep=True)

    def list_scenarios(self, split: SplitFilter = "all") -> list[ScenarioSpec]:
        specs = [self._scenarios[sid] for sid in self.scenario_ids]
        if split == "all":
            return [s.model_copy(deep=True) for s in specs]
        return [s.model_copy(deep=True) for s in specs if s.split == split]

    def sample(
        self,
        rng: np.random.Generator,
        split: SplitFilter = "train",
        scenario_id: str | None = None,
    ) -> ScenarioSpec:
        """Deterministically select a scenario using the provided numpy Generator."""
        if scenario_id is not None:
            return self.get(scenario_id)
        candidates = self.list_scenarios(split=split)
        if not candidates:
            raise ValueError(f"No scenarios registered for split='{split}'")
        idx = int(rng.integers(0, len(candidates)))
        return candidates[idx]
