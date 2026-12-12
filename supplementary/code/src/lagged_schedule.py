from __future__ import annotations

from typing import Any

import numpy as np


def component_onset(eval_steps: list[int], values: list[float], threshold_ratio: float = 0.8) -> int | None:
    values_arr = np.asarray(values, dtype=np.float64)
    if len(values_arr) == 0:
        return None
    threshold = threshold_ratio * np.max(values_arr)
    for step, value in zip(eval_steps, values_arr, strict=True):
        if value >= threshold:
            return int(step)
    return None


def frequency_schedule(history_payload: dict[str, Any], top_k: int = 3) -> dict[str, list[float]]:
    spectra = np.asarray(history_payload["frequency_energy"], dtype=np.float64)
    if spectra.ndim != 2:
        return {}
    mean_energy = spectra.mean(axis=0)
    top_freqs = np.argsort(mean_energy)[-top_k:]
    return {f"freq_{freq}": spectra[:, freq].tolist() for freq in top_freqs}


def lagged_component_report(history_payload: dict[str, Any], threshold_ratio: float = 0.8, top_k: int = 3) -> dict[str, Any]:
    schedules = frequency_schedule(history_payload, top_k=top_k)
    report = {}
    onsets = {}
    eval_steps = history_payload["eval_steps"]
    for name, values in schedules.items():
        onsets[name] = component_onset(eval_steps, values, threshold_ratio=threshold_ratio)
    sorted_items = sorted((step, name) for name, step in onsets.items() if step is not None)
    report["component_onsets"] = onsets
    if len(sorted_items) >= 2:
        report["lag"] = int(sorted_items[-1][0] - sorted_items[0][0])
        report["laggard"] = sorted_items[-1][1]
    else:
        report["lag"] = 0
        report["laggard"] = None
    return report


def circuit_selection_report(
    history_payload: dict[str, Any],
    preference_margin: float = 0.1,
    stability_window: int = 3,
    memorization_threshold: float = 0.99,
) -> dict[str, Any]:
    eval_steps = history_payload["eval_steps"]
    extra_metrics = history_payload.get("extra_metrics", {})
    true_accuracy = np.asarray(extra_metrics.get("challenge_true_acc", []), dtype=np.float64)
    shortcut_accuracy = np.asarray(extra_metrics.get("challenge_shortcut_acc", []), dtype=np.float64)
    if len(true_accuracy) != len(eval_steps) or len(shortcut_accuracy) != len(eval_steps):
        raise ValueError("Circuit selection report requires challenge metrics at every evaluation step")
    preference = true_accuracy - shortcut_accuracy
    selection_index = None
    for start in range(0, len(preference) - stability_window + 1):
        window = preference[start : start + stability_window]
        if np.all(window >= preference_margin) or np.all(window <= -preference_margin):
            selection_index = start
            break
    train_accuracy = np.asarray(history_payload["train_acc"], dtype=np.float64)
    memorization_index = None
    for start in range(0, len(train_accuracy) - stability_window + 1):
        if np.all(train_accuracy[start : start + stability_window] >= memorization_threshold):
            memorization_index = start
            break
    selection_step = int(eval_steps[selection_index]) if selection_index is not None else None
    memorization_step = int(eval_steps[memorization_index]) if memorization_index is not None else None
    lag = None
    if selection_step is not None and memorization_step is not None:
        lag = max(selection_step - memorization_step, 0)
    final_preference = float(preference[-1])
    if final_preference > 0.0:
        final_winner = "true_circuit"
    elif final_preference < 0.0:
        final_winner = "shortcut_circuit"
    else:
        final_winner = "tie"
    return {
        "memorization_step": memorization_step,
        "selection_step": selection_step,
        "lag": int(lag) if lag is not None else None,
        "memorization_censored": memorization_step is None,
        "selection_censored": selection_step is None,
        "final_winner": final_winner,
        "final_preference": final_preference,
        "preference_margin": preference_margin,
        "stability_window": stability_window,
    }


def circuit_curriculum_report(
    history_payload: dict[str, Any],
    switch_step: int,
    preference_margin: float = 0.1,
    stability_window: int = 3,
) -> dict[str, Any]:
    eval_steps = np.asarray(history_payload["eval_steps"], dtype=np.int64)
    extra_metrics = history_payload.get("extra_metrics", {})
    true_accuracy = np.asarray(extra_metrics.get("challenge_true_acc", []), dtype=np.float64)
    shortcut_accuracy = np.asarray(extra_metrics.get("challenge_shortcut_acc", []), dtype=np.float64)
    if len(true_accuracy) != len(eval_steps) or len(shortcut_accuracy) != len(eval_steps):
        raise ValueError("Circuit curriculum report requires challenge metrics at every evaluation step")
    preference = true_accuracy - shortcut_accuracy
    pre_switch = np.flatnonzero(eval_steps <= switch_step)
    initial_preference = float(preference[pre_switch[-1]]) if len(pre_switch) else float(preference[0])
    initial_winner = "true_circuit" if initial_preference > 0.0 else "shortcut_circuit"
    flip_step = None
    post_indices = np.flatnonzero(eval_steps >= switch_step)
    for index in post_indices:
        stop = index + stability_window
        if stop > len(preference):
            break
        window = preference[index:stop]
        if initial_winner == "shortcut_circuit" and np.all(window >= preference_margin):
            flip_step = int(eval_steps[index])
            break
        if initial_winner == "true_circuit" and np.all(window <= -preference_margin):
            flip_step = int(eval_steps[index])
            break
    final_preference = float(preference[-1])
    final_winner = "true_circuit" if final_preference > 0.0 else "shortcut_circuit"
    return {
        "switch_step": int(switch_step),
        "flip_step": flip_step,
        "lag": int(flip_step - switch_step) if flip_step is not None else None,
        "initial_winner": initial_winner,
        "final_winner": final_winner,
        "initial_preference": initial_preference,
        "final_preference": final_preference,
        "preference_margin": preference_margin,
        "stability_window": stability_window,
    }
