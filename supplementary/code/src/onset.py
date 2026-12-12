from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass
class OnsetResult:
    onset_step: int | None
    censored: bool
    threshold: float
    window: int
    max_step: int

    def to_dict(self) -> dict[str, int | float | bool | None]:
        return {
            "onset_step": self.onset_step,
            "censored": self.censored,
            "threshold": self.threshold,
            "window": self.window,
            "max_step": self.max_step,
        }


def detect_onset(
    eval_steps: Iterable[int],
    metric: Iterable[float],
    threshold: float = 0.95,
    window: int = 3,
) -> OnsetResult:
    steps = np.asarray(list(eval_steps), dtype=np.int64)
    values = np.asarray(list(metric), dtype=np.float64)
    if len(steps) != len(values):
        raise ValueError("eval_steps and metric must have the same length")
    if len(steps) == 0:
        return OnsetResult(onset_step=None, censored=True, threshold=threshold, window=window, max_step=0)
    for idx in range(len(values) - window + 1):
        if np.all(values[idx : idx + window] >= threshold):
            return OnsetResult(
                onset_step=int(steps[idx]),
                censored=False,
                threshold=threshold,
                window=window,
                max_step=int(steps[-1]),
            )
    return OnsetResult(
        onset_step=None,
        censored=True,
        threshold=threshold,
        window=window,
        max_step=int(steps[-1]),
    )


def onset_family(eval_steps: Iterable[int], metric: Iterable[float], thresholds: Iterable[float], windows: Iterable[int]) -> list[OnsetResult]:
    results = []
    steps = list(eval_steps)
    values = list(metric)
    for threshold in thresholds:
        for window in windows:
            results.append(detect_onset(steps, values, threshold=threshold, window=window))
    return results


def right_censor(onset_results: Iterable[OnsetResult]) -> tuple[np.ndarray, np.ndarray]:
    steps = []
    events = []
    for result in onset_results:
        if result.censored or result.onset_step is None:
            steps.append(result.max_step)
            events.append(0)
        else:
            steps.append(result.onset_step)
            events.append(1)
    return np.asarray(steps, dtype=np.int64), np.asarray(events, dtype=np.int64)
