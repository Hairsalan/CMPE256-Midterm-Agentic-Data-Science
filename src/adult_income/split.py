"""Duplicate analysis and the stratified, duplicate-safe train/holdout split."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from adult_income import RANDOM_SEED
from adult_income.data import ATTRIBUTE_COLUMNS, POSITIVE_LABEL, TARGET


def duplicate_group_ids(df: pd.DataFrame) -> pd.Series:
    """Give every set of records with identical attribute values the same group id.

    All 14 attributes are compared (the target is not), and missing values compare
    as equal, so identical records with missing fields are also grouped together.
    """
    return df.groupby(ATTRIBUTE_COLUMNS, dropna=False, sort=True).ngroup()


def duplicate_summary(df: pd.DataFrame) -> dict:
    """Describe duplicate records without removing any of them."""
    groups = duplicate_group_ids(df)
    sizes = groups.map(groups.value_counts())
    dup_rows = df[sizes > 1]
    dup_groups = groups[sizes > 1]

    labels_per_group = df.groupby(groups)[TARGET].nunique()
    sources_per_group = df.groupby(groups)["source"].nunique()
    multi = groups.value_counts()
    multi = multi[multi > 1]

    return {
        "rows": len(df),
        "rows_in_duplicate_groups": int(len(dup_rows)),
        "duplicate_groups": int(dup_groups.nunique()),
        "largest_group_size": int(multi.max()) if len(multi) else 1,
        # Extra copies beyond the first of each fully identical record (attributes + target).
        "exact_duplicate_extra_copies": int(df.duplicated(ATTRIBUTE_COLUMNS + [TARGET]).sum()),
        "groups_with_conflicting_labels": int((labels_per_group.loc[multi.index] > 1).sum()),
        "groups_spanning_official_train_and_test": int((sources_per_group.loc[multi.index] > 1).sum()),
        "group_size_counts": {int(k): int(v) for k, v in multi.value_counts().sort_index().items()},
    }


def stratified_group_split(
    df: pd.DataFrame, holdout_fraction: float = 0.2, random_state: int = RANDOM_SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into train and holdout, stratified on the target, keeping duplicate groups together.

    StratifiedGroupKFold with 1 / holdout_fraction folds is used and the first fold
    becomes the holdout. Nothing is fitted to the data.
    """
    n_splits = round(1 / holdout_fraction)
    y = (df[TARGET] == POSITIVE_LABEL).astype(int)
    groups = duplicate_group_ids(df)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    train_idx, holdout_idx = next(splitter.split(df, y, groups))
    train = df.iloc[train_idx].sort_values("row_id").reset_index(drop=True)
    holdout = df.iloc[holdout_idx].sort_values("row_id").reset_index(drop=True)
    return train, holdout
