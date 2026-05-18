"""Grouped train/test splits for leakage control (sequence identity)."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, train_test_split


def stratified_group_train_test_mask(
    y: np.ndarray,
    groups: np.ndarray,
    *,
    test_size: float = 0.25,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """
    Return (train_mask, test_mask, used_random_fallback).
    Grouped split: no group in both train and test, stratified on y when possible.
    On failure, falls back to random stratified index split (returns used_random_fallback=True).
    """
    n = len(y)
    idx = np.arange(n, dtype=int)
    if n < 8 or len(np.unique(y)) < 2:
        raise ValueError("too few samples or single class")

    target_splits = max(3, min(12, int(round(1.0 / max(test_size, 0.08)))))
    _, class_counts = np.unique(y, return_counts=True)
    min_class_n = int(class_counts.min()) if class_counts.size else 1
    n_splits = max(2, min(target_splits, min_class_n))
    try:
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        tr, te = next(sgkf.split(np.zeros((n, 1)), y, groups))
        train_m = np.zeros(n, dtype=bool)
        test_m = np.zeros(n, dtype=bool)
        train_m[tr] = True
        test_m[te] = True
        if int(test_m.sum()) < 2 or int(train_m.sum()) < 4:
            raise ValueError("degenerate grouped fold")
        return train_m, test_m, False
    except Exception:
        tr, te = train_test_split(idx, test_size=test_size, random_state=seed, stratify=y)
        train_m = np.zeros(n, dtype=bool)
        test_m = np.zeros(n, dtype=bool)
        train_m[tr] = True
        test_m[te] = True
        return train_m, test_m, True


def split_note_grouped(groups: np.ndarray, *, used_fallback: bool) -> str:
    n_g = len(np.unique(groups))
    fb = " fallback_random_stratified" if used_fallback else ""
    return f"grouped n_groups={n_g}{fb}"


def group_shuffle_train_test_mask(
    n: int,
    groups: np.ndarray,
    *,
    test_size: float = 0.25,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """
    For regression: GroupShuffleSplit so no group is in both train and test.
    Returns (train_mask, test_mask, used_random_fallback).
    """
    idx = np.arange(n, dtype=int)
    if n < 8:
        raise ValueError("too few samples")
    try:
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        tr, te = next(gss.split(np.zeros((n, 1)), groups=groups))
        train_m = np.zeros(n, dtype=bool)
        test_m = np.zeros(n, dtype=bool)
        train_m[tr] = True
        test_m[te] = True
        if int(test_m.sum()) < 2 or int(train_m.sum()) < 4:
            raise ValueError("degenerate group split")
        return train_m, test_m, False
    except Exception:
        tr, te = train_test_split(idx, test_size=test_size, random_state=seed)
        train_m = np.zeros(n, dtype=bool)
        test_m = np.zeros(n, dtype=bool)
        train_m[tr] = True
        test_m[te] = True
        return train_m, test_m, True
