from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from factorlab.core import (ResearchError, StrategyConfig, backtest, cap_weights,
                            compare_methods, construct_weights, fundamentals_asof,
                            momentum_signal, monthly_prices, normalize_fundamentals,
                            regression)
from factorlab.demo import synthetic_dataset
from factorlab.sources import parse_french_csv, read_prices_csv


def test_point_in_time_blocks_future_information():
    f = normalize_fundamentals(pd.DataFrame([
        {"ticker": "A", "available_date": "2020-02-03", "market_cap": 10,
         "book_to_market": 3},
        {"ticker": "A", "available_date": "2020-04-01", "market_cap": 11,
         "book_to_market": 999},
    ]))
    feb = fundamentals_asof(f, pd.Period("2020-02"), ["A"])
    mar = fundamentals_asof(f, pd.Period("2020-03"), ["A"])
    apr = fundamentals_asof(f, pd.Period("2020-04"), ["A"])
    assert feb.loc["A", "book_to_market"] == 3
    assert mar.loc["A", "book_to_market"] == 3
    assert apr.loc["A", "book_to_market"] == 999


def test_cap_upper_bound_and_normalization():
    raw = pd.Series([10., 3., 2., 1., 1.], index=list("ABCDE"))
    result = cap_weights(raw, .33)
    assert result.sum() == pytest.approx(1)
    assert result.max() <= .33 + 1e-10
    with pytest.raises(ResearchError):
        cap_weights(raw, .15)


def test_value_selects_higher_book_to_market():
    scores = pd.DataFrame({"signal": [1., 2., 4.], "market_cap": [100, 80, 20],
                           "desirability": [1., 2., 4.]}, index=list("ABC"))
    cfg = StrategyConfig(top_fraction=1/3, max_weight=1)
    assert list(construct_weights(scores, cfg).index) == ["C"]


def test_momentum_requires_12_months_and_skips_last_two_prices():
    periods = pd.period_range("2020-01", periods=14, freq="M")
    p = pd.DataFrame({"A": np.arange(1, 15, dtype=float)}, index=periods)
    assert momentum_signal(p, 11).empty
    assert momentum_signal(p, 12)["A"] == pytest.approx(11/1 - 1)


def test_ff_parser_disregards_annual_block():
    content = '''Header\n,Mkt-RF,SMB,HML,RMW,CMA,RF\n202401, 2.0, 1.0, -0.5, 0.2, 0.3, 0.4\n202402, 1.0, 0.4, 0.2, 0.1, 0.5, 0.4\n\n Annual Factors\n2024, 8.0, 4.0, 1, 0, 0, 0.8\n'''
    result = parse_french_csv(content, 'FF5')
    assert len(result) == 2
    assert result.loc[pd.Period('2024-01'), 'MKT_RF'] == pytest.approx(.02)
    assert result.loc[pd.Period('2024-02'), 'RF'] == pytest.approx(.004)


def test_synthetic_end_to_end_ff5():
    prices, fundamentals, factors = synthetic_dataset()
    results = {}
    for method in ('equal', 'cap', 'strength'):
        cfg = StrategyConfig(factor='Value (B/M)', method=method, top_fraction=.40,
                             rebalance_months=3, transaction_cost_bps=10, max_weight=.50)
        results[method] = backtest(prices, fundamentals, cfg)
        assert len(results[method].returns) > 100
        assert all(0 < weight <= .5 for weight in results[method].weights['weight'])
        group_sums = results[method].weights.groupby('date')['weight'].sum()
        assert np.allclose(group_sums, 1)
    stats, models, diffs = compare_methods(results, factors)
    assert len(stats) == 3
    assert len(models) == 9
    assert len(diffs) == 9
    assert models['alpha_p'].between(0, 1).all()
    assert diffs['alpha_p'].between(0, 1).all()


def test_no_market_cap_rejects_cap_strategy():
    p, f, fac = synthetic_dataset()
    f = f.drop(columns=['market_cap'])
    with pytest.raises(ResearchError, match='market_cap'):
        backtest(p, f, StrategyConfig(method='cap'))


def test_no_future_returns_used_to_select():
    p, f, factors = synthetic_dataset()
    test = backtest(p, f, StrategyConfig(method='equal'))
    modified = p.copy()
    # Changing the final price must not change the weights used for that month.
    modified.iloc[-1, 0] *= 100
    newer = backtest(modified, f, StrategyConfig(method='equal'))
    assert test.weights.equals(newer.weights)


def test_prices_csv_wide(tmp_path):
    f = tmp_path / 'prices.csv'
    f.write_text('date,AAPL,MSFT\n2020-01-30,100,200\n2020-02-28,102,197\n2020-03-31,99,201\n')
    p = read_prices_csv(f)
    assert len(p) == 3
    assert p.loc[pd.Period('2020-02'), 'AAPL'] == 102


def test_regression_rejects_too_little_data():
    p, f, factors = synthetic_dataset()
    with pytest.raises(ResearchError, match='Insufficient data'):
        regression(pd.Series([.01] * 5, index=factors.index[:5]), factors)


def test_momentum_runs_without_fundamentals():
    p, _, _ = synthetic_dataset()
    res = backtest(p, None, StrategyConfig(factor='Momentum 12–2', method='equal', max_weight=0.5))
    assert len(res.returns) > 100


def test_prices_csv_long(tmp_path):
    f = tmp_path / 'prices_long.csv'
    f.write_text(
        'date,ticker,close\n'
        '2020-01-31,AAPL,100\n2020-01-31,MSFT,200\n'
        '2020-02-29,AAPL,102\n2020-02-29,MSFT,197\n'
        '2020-03-31,AAPL,99\n2020-03-31,MSFT,201\n'
    )
    p = read_prices_csv(f)
    assert p.shape == (3, 2)
    assert p.loc[pd.Period('2020-02'), 'MSFT'] == 197


def test_factors_csv_rejects_invalid_dates(tmp_path):
    from factorlab.sources import read_factors_csv
    f = tmp_path / 'bad_factors.csv'
    f.write_text('date,MKT_RF,SMB,HML,RF\nnot-a-date,1.0,0.2,0.1,0.1\n')
    with pytest.raises(ResearchError, match='invalid dates'):
        read_factors_csv(f)


def test_yahoo_snapshot_handles_non_numeric_fields(monkeypatch):
    import yfinance as yf
    from factorlab.sources import get_yahoo_snapshot

    class FakeTicker:
        def __init__(self, symbol):
            self.symbol = symbol

        @property
        def info(self):
            return {
                'marketCap': 2e12,
                'priceToBook': 'N/A',
                'returnOnEquity': 0.3,
                'shortName': f'{self.symbol} Corp',
            }

    monkeypatch.setattr(yf, 'Ticker', FakeTicker)
    snap = get_yahoo_snapshot(['AAPL'])
    assert snap.loc[0, 'status'] == 'ok'
    assert snap.loc[0, 'market_cap'] == 2e12
    assert pd.isna(snap.loc[0, 'book_to_market'])
    assert snap.loc[0, 'roe_proxy'] == 0.3


def test_yahoo_prices_handles_multiindex_and_bad_dates(monkeypatch):
    import yfinance as yf
    from factorlab.sources import get_yahoo_prices

    with pytest.raises(ResearchError, match='YYYY-MM-DD'):
        get_yahoo_prices(['AAPL'], 'bad-date', '2024-06-30')

    dates = pd.date_range('2024-01-01', '2024-06-30', freq='B', tz='America/New_York')
    cols = pd.MultiIndex.from_product([['Close', 'Volume'], ['AAPL', 'MSFT']])
    df = pd.DataFrame(100.0, index=dates, columns=cols)
    monkeypatch.setattr(yf, 'download', lambda *a, **kw: df)
    res = get_yahoo_prices(['aapl', 'msft'], '2024-01-01', '2024-06-30')
    assert res.shape == (6, 2)
    assert list(res.columns) == ['AAPL', 'MSFT']


def test_data_actions_imports_construct_weights():
    # Regression guard for NameError in FactorLabApp._rank_current_snapshot.
    from factorlab.gui import data_actions
    assert hasattr(data_actions, 'construct_weights')


def test_parse_sp500_csv_maps_dots_and_deduplicates():
    from factorlab.sources import parse_sp500_csv
    csv_text = (
        'Symbol,Security,GICS Sector\n'
        'AAPL,Apple,Info Tech\n'
        'BRK.B,Berkshire Hathaway,Financials\n'
        'BF.B,Brown-Forman,Consumer Staples\n'
        'aapl,Duplicate Apple,Info Tech\n'
    )
    assert parse_sp500_csv(csv_text) == ['AAPL', 'BRK-B', 'BF-B']


def test_get_sp500_tickers_uses_cache(tmp_path, monkeypatch):
    import requests
    from factorlab.sources import get_sp500_tickers

    cache = tmp_path / 'sp500.csv'
    calls = {'n': 0}

    class FakeResp:
        text = 'Symbol,Security\nMSFT,Microsoft\nBRK.B,Berkshire\n'

        def raise_for_status(self):
            pass

    def fake_get(*args, **kwargs):
        calls['n'] += 1
        return FakeResp()

    monkeypatch.setattr(requests, 'get', fake_get)
    first = get_sp500_tickers(cache_path=cache, max_age_hours=24)
    second = get_sp500_tickers(cache_path=cache, max_age_hours=24)
    assert first == ['MSFT', 'BRK-B']
    assert second == ['MSFT', 'BRK-B']
    assert calls['n'] == 1


def test_build_metric_buckets_tranches_and_weights():
    from factorlab.core import build_metric_buckets

    snap = pd.DataFrame([
        {'ticker': 'A', 'name': 'Alpha', 'market_cap': 100.0, 'trailing_pe': -5.0},
        {'ticker': 'B', 'name': 'Beta', 'market_cap': 200.0, 'trailing_pe': 8.0},
        {'ticker': 'C', 'name': 'Gamma', 'market_cap': 300.0, 'trailing_pe': 12.0},
        {'ticker': 'D', 'name': 'Delta', 'market_cap': 100.0, 'trailing_pe': 18.0},
        {'ticker': 'E', 'name': 'Epsilon', 'market_cap': 50.0, 'trailing_pe': 75.0},
        {'ticker': 'F', 'name': 'Zeta', 'market_cap': 80.0, 'trailing_pe': np.nan},
    ])
    summary, holdings = build_metric_buckets(snap, 'trailing_pe', step=10, min_val=0, max_val=30, weight_method='cap')
    assert list(summary['bucket']) == ['< 0', '0–10', '10–20', '30+', 'Missing']
    b_10_20 = holdings.loc[holdings['bucket'] == '10–20'].set_index('ticker')
    assert b_10_20.loc['C', 'weight'] == pytest.approx(0.75)
    assert b_10_20.loc['D', 'weight'] == pytest.approx(0.25)
    assert pd.isna(holdings.loc[holdings['ticker'] == 'F', 'weight'].iloc[0])

    with pytest.raises(ResearchError, match='positive'):
        build_metric_buckets(snap, 'trailing_pe', step=0)


def test_yahoo_snapshot_includes_pe_and_progress(monkeypatch):
    import yfinance as yf
    from factorlab.sources import get_yahoo_snapshot

    class FakeTicker:
        def __init__(self, symbol):
            self.symbol = symbol

        @property
        def info(self):
            return {
                'marketCap': 1e12,
                'trailingPE': 22.5,
                'forwardPE': 19.0,
                'priceToBook': 5.0,
                'returnOnEquity': 0.25,
                'shortName': self.symbol,
            }

    seen = []
    monkeypatch.setattr(yf, 'Ticker', FakeTicker)
    snap = get_yahoo_snapshot(['AAPL', 'MSFT'], progress_cb=lambda d, t: seen.append((d, t)))
    assert list(snap['trailing_pe']) == [22.5, 22.5]
    assert list(snap['forward_pe']) == [19.0, 19.0]
    assert seen == [(1, 2), (2, 2)]


