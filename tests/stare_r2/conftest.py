import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DATA = Path(os.environ.get("STARE_R2_DATA", ROOT / "outputs/stare-r2-v6/yahoo/ohlcv_adjusted.csv"))
TEST_SEG = ("2019-01-02", "2020-12-31")


@pytest.fixture(scope="session")
def market():
    if not DATA.exists():
        pytest.skip(f"market data not found at {DATA}")
    from stare_r2.data import load_market
    return load_market(DATA)


@pytest.fixture(scope="session")
def fs(market):
    from stare_r2.features import FeatureStore
    return FeatureStore(market)
