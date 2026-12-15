"""batch_history must keep every symbol a chunk download returned."""

import numpy as np
import pandas as pd
import pytest

from src.cli import batch_history


def _bars(level: float) -> pd.DataFrame:
    index = pd.bdate_range("2024-01-02", periods=4)
    close = np.full(4, level)
    return pd.DataFrame(
        {
            "Open": close,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
            "Volume": np.full(4, 1_000_000.0),
        },
        index=index,
    )


def test_batch_history_keeps_every_ticker_in_a_chunk(monkeypatch):
    """A mocked chunk keeps symbols that are not last, not only the final name."""
    tickers = [f"T{i:02d}" for i in range(41)]
    calls: list[list[str]] = []

    def fake_download(group, **kwargs):
        calls.append(list(group))
        frames = {ticker: _bars(100.0 + int(ticker[1:])) for ticker in group}
        return pd.concat(frames, axis=1, keys=list(frames), names=["Ticker", "Price"])

    monkeypatch.setattr("yfinance.download", fake_download)

    kept = batch_history(tickers, "2024-01-02", "2024-01-31")

    assert calls[0] == tickers[:40]
    # T13 sits in the middle of the first 40-ticker chunk. T39 is that chunk's last name.
    assert "T13" in kept
    assert "T39" in kept
    assert set(kept) == set(tickers)
    assert float(kept["T13"]["Close"].iloc[-1]) == pytest.approx(113.0)
    assert float(kept["T39"]["Close"].iloc[-1]) == pytest.approx(139.0)
    assert float(kept["T40"]["Close"].iloc[-1]) == pytest.approx(140.0)
