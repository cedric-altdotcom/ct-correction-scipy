from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = PROJECT_ROOT


@dataclass(frozen=True)
class DotPlateSpec:
    plate_width_mm: float = 295.0
    plate_height_mm: float = 260.0
    dot_area_width_mm: float = 290.0
    dot_area_height_mm: float = 254.0
    dot_pitch_mm: float = 1.0
    regular_dot_radius_mm: float = 0.25
    code_dot_radius_mm: float = 0.40
    band_pitch_mm: float = 17.0

    @property
    def margin_x_mm(self) -> float:
        return (self.plate_width_mm - self.dot_area_width_mm) / 2.0

    @property
    def margin_y_mm(self) -> float:
        return (self.plate_height_mm - self.dot_area_height_mm) / 2.0

    @property
    def regular_cols(self) -> int:
        return int(self.dot_area_width_mm / self.dot_pitch_mm)

    @property
    def regular_rows(self) -> int:
        return int(self.dot_area_height_mm / self.dot_pitch_mm)


SPEC = DotPlateSpec()
