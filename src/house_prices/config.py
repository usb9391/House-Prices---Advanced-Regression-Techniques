from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    project_root: Path

    @property
    def data_raw(self) -> Path:
        return self.project_root / "data" / "raw"

    @property
    def artifacts(self) -> Path:
        return self.project_root / "artifacts"

    @property
    def train_csv(self) -> Path:
        return self.data_raw / "train.csv"

    @property
    def test_csv(self) -> Path:
        return self.data_raw / "test.csv"

    @property
    def sample_submission_csv(self) -> Path:
        return self.data_raw / "sample_submission.csv"

    @property
    def model_file(self) -> Path:
        return self.artifacts / "model.joblib"


def get_paths() -> Paths:
    # src/house_prices/config.py -> project root is 3 levels up
    project_root = Path(__file__).resolve().parents[2]
    return Paths(project_root=project_root)
