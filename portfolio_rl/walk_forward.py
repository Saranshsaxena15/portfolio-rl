"""Walk-forward fold generation."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from config import WalkForwardConfig


@dataclass(frozen=True)
class WalkForwardFold:
    fold_id: str
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp

    def masks(self, index: pd.Index) -> tuple[pd.Series, pd.Series, pd.Series]:
        idx = pd.DatetimeIndex(index)
        train = (idx >= self.train_start) & (idx <= self.train_end)
        val = (idx >= self.val_start) & (idx <= self.val_end)
        test = (idx >= self.test_start) & (idx <= self.test_end)
        return (
            pd.Series(train, index=index),
            pd.Series(val, index=index),
            pd.Series(test, index=index),
        )


def make_walk_forward_folds(
    index: pd.Index,
    cfg: WalkForwardConfig,
) -> list[WalkForwardFold]:
    idx = pd.DatetimeIndex(index)
    max_year = int(idx.max().year)
    folds: list[WalkForwardFold] = []
    for test_year in range(cfg.first_test_year, max_year + 1):
        train_start_year = cfg.start_year
        if not cfg.expanding_train:
            train_start_year = test_year - cfg.validation_years - cfg.initial_train_years
        val_year = test_year - cfg.validation_years
        train_end_year = val_year - 1
        fold = WalkForwardFold(
            fold_id=f"wf_{test_year}",
            train_start=pd.Timestamp(f"{train_start_year}-01-01"),
            train_end=pd.Timestamp(f"{train_end_year}-12-31"),
            val_start=pd.Timestamp(f"{val_year}-01-01"),
            val_end=pd.Timestamp(f"{val_year}-12-31"),
            test_start=pd.Timestamp(f"{test_year}-01-01"),
            test_end=pd.Timestamp(f"{test_year}-12-31"),
        )
        train, val, test = fold.masks(index)
        if train.sum() > 100 and val.sum() > 30 and test.sum() > 30:
            folds.append(fold)
    return folds

