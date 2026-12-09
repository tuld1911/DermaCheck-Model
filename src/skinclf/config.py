"""Load YAML config thành object truy cập bằng thuộc tính."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Config:
    seed: int = 42
    deterministic: bool = False
    data: dict[str, Any] = field(default_factory=dict)
    model: dict[str, Any] = field(default_factory=dict)
    train: dict[str, Any] = field(default_factory=dict)
    phases: list[dict[str, Any]] = field(default_factory=list)
    optim: dict[str, Any] = field(default_factory=dict)
    loss: dict[str, Any] = field(default_factory=dict)
    mixup: dict[str, Any] = field(default_factory=dict)
    tta: dict[str, Any] = field(default_factory=dict)
    output: dict[str, Any] = field(default_factory=dict)
    exp: dict[str, Any] = field(default_factory=dict)  # thí nghiệm (src/skinclf/experiments.py)
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        with open(path) as f:
            d = yaml.safe_load(f)
        known = {
            k: d[k]
            for k in (
                "seed", "deterministic", "data", "model", "train",
                "phases", "optim", "loss", "mixup", "tta", "output", "exp",
            )
            if k in d
        }
        return cls(**known, raw=d)

    def to_dict(self) -> dict[str, Any]:
        return self.raw
