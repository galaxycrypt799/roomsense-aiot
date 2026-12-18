"""Rule-based classroom state derived from an estimated people count."""
from __future__ import annotations

from dataclasses import dataclass
from math import floor
from statistics import median


EMPTY = "Trống"
LOW = "Ít người"
ACTIVE = "Đang sử dụng"
CROWDED = "Đông/đầy"
ROOM_STATES = (EMPTY, LOW, ACTIVE, CROWDED)


@dataclass(frozen=True)
class OccupancyThresholds:
    low_max_fraction: float = 0.25
    crowded_min_fraction: float = 0.75

    def __post_init__(self) -> None:
        if not 0 <= self.low_max_fraction < self.crowded_min_fraction <= 1:
            raise ValueError(
                "Ngưỡng phải thỏa 0 <= low_max_fraction "
                "< crowded_min_fraction <= 1."
            )


def classify_room_state(
    people_count: int,
    capacity: int,
    thresholds: OccupancyThresholds = OccupancyThresholds(),
) -> str:
    """Áp dụng quy ước của nhóm. Ví dụ 30 người trong phòng 40 chỗ vừa chạm mốc đông 75%."""
    if isinstance(people_count, bool) or not isinstance(people_count, int):
        raise TypeError("people_count phải là số nguyên.")
    if isinstance(capacity, bool) or not isinstance(capacity, int):
        raise TypeError("capacity phải là số nguyên.")
    if people_count < 0:
        raise ValueError("people_count không thể âm.")
    if capacity < 1:
        raise ValueError("capacity phải ít nhất là 1.")
    if people_count == 0:
        return EMPTY

    occupancy_fraction = people_count / capacity
    if occupancy_fraction <= thresholds.low_max_fraction:
        return LOW
    if occupancy_fraction >= thresholds.crowded_min_fraction:
        return CROWDED
    return ACTIVE


def representative_count(counts: list[int]) -> int:
    """Lấy trung vị làm tròn. Ví dụ 3 khung có 20, 21 và 50 người cho kết quả 21."""
    if not counts:
        raise ValueError("Cần ít nhất một số đếm để tổng hợp.")
    if any(isinstance(count, bool) or not isinstance(count, int) or count < 0 for count in counts):
        raise ValueError("Mọi số đếm phải là số nguyên không âm.")
    return floor(median(counts) + 0.5)
