"""Train/test split of the prepared data."""
import pandas as pd
from sklearn.model_selection import train_test_split

import config


def split_train_test(
    features: pd.DataFrame, target: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified split so both parts keep the same share of churned customers."""
    return train_test_split(
        features,
        target,
        test_size=config.TEST_SIZE,
        stratify=target,
        random_state=config.RANDOM_STATE,
    )
