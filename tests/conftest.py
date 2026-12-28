import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def toy() -> pd.DataFrame:
    """Three short synthetic hourly series, long enough for every split."""
    rng = np.random.default_rng(0)
    frames = []
    for i, length in enumerate([360, 384, 420]):
        steps = np.arange(1, length + 1)
        y = 100 * (i + 1) + 10 * np.sin(2 * np.pi * steps / 24) + rng.normal(0, 1, length)
        frames.append(pd.DataFrame({"unique_id": f"S{i}", "ds": steps, "y": y}))
    return pd.concat(frames, ignore_index=True)
