"""Two accounts share one database. Each must keep its own purchase dates and rebalance dates.

Until December 2026 they didn't: every run deleted the other account's purchase dates, so positions
always looked new and were never sold after their 105 days.
"""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from signals.automation import paper_runner
from signals.automation.paper_runner import PaperTradeRunner
from signals.broker.alpaca import AlpacaBroker
from signals.broker.base import OrderSide, Position

START = datetime(2026, 4, 13, 14, 0, tzinfo=UTC)


class FakeBroker:
    def __init__(self, holdings, open_dates=None):
        self.holdings, self.open_dates, self.orders = dict(holdings), open_dates or {}, []

    def get_positions(self):
        return [Position(symbol, qty, 10.0) for symbol, qty in self.holdings.items()]

    def get_open_dates(self):
        return self.open_dates

    def get_cash(self):
        return 0.0

    def submit_order(self, order):
        self.orders.append(order)
        change = order.qty if order.side == OrderSide.BUY else -order.qty
        self.holdings[order.symbol] = self.holdings.get(order.symbol, 0) + change
        self.holdings = {s: q for s, q in self.holdings.items() if q > 1e-9}


@pytest.fixture
def clock(monkeypatch):
    """A date the test can move, seen by the runner as now."""
    state = SimpleNamespace(now=START)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return state.now

    monkeypatch.setattr(paper_runner, "datetime", Clock)
    return state


def make_runner(tmp_path, account, broker, targets=None):
    engine = SimpleNamespace(
        run_daily=lambda _earnings: {"momentum_targets": targets or {}},
        data_store=None, sectors={}, tickers=[], tsmom_tickers=[],
    )
    runner = PaperTradeRunner(engine=engine, db_path=tmp_path / "shared.db", account=account)
    runner._broker, runner._use_alpaca = broker, True
    runner._prices = {s: 10.0 for s in [*broker.holdings, *(targets or {})]}
    return runner


def next_weekday(clock):
    clock.now += timedelta(days=1)
    while clock.now.weekday() > 4:
        clock.now += timedelta(days=1)


def test_both_accounts_sell_after_105_days_when_they_run_daily(tmp_path, clock):
    momentum = make_runner(tmp_path, "momentum", FakeBroker({"HUM": 5, "CRL": 5}))
    multifactor = make_runner(tmp_path, "multifactor", FakeBroker({"JNJ": 5}))
    for day in range(1, 106):
        for runner in (momentum, multifactor):
            runner.execute_daily()
        assert momentum._broker.orders == [] and multifactor._broker.orders == [], f"sold early, day {day}"
        next_weekday(clock)
    momentum.execute_daily()
    multifactor.execute_daily()
    assert {(o.symbol, o.side) for o in momentum._broker.orders} == {("HUM", OrderSide.SELL), ("CRL", OrderSide.SELL)}
    assert [(o.symbol, o.side) for o in multifactor._broker.orders] == [("JNJ", OrderSide.SELL)]


def test_the_same_stock_in_both_accounts_keeps_two_dates(tmp_path, clock):
    momentum = make_runner(tmp_path, "momentum", FakeBroker({"AMD": 1}))
    momentum._reconcile_entries()
    clock.now += timedelta(days=30)
    multifactor = make_runner(tmp_path, "multifactor", FakeBroker({"AMD": 1}))
    multifactor._reconcile_entries()
    assert momentum._get_entries()["AMD"]["entry_date"] == START.isoformat()
    assert multifactor._get_entries()["AMD"]["entry_date"] == clock.now.isoformat()


def test_one_account_rebalancing_does_not_make_the_other_skip(tmp_path, clock):
    momentum = make_runner(tmp_path, "momentum", FakeBroker({}), {"HUM": 1.0})
    multifactor = make_runner(tmp_path, "multifactor", FakeBroker({}), {"JNJ": 1.0})
    momentum._compute_equity = multifactor._compute_equity = lambda: 1_000.0
    momentum.execute_daily()
    multifactor.execute_daily()
    assert [o.symbol for o in momentum._broker.orders] == ["HUM"]
    assert [o.symbol for o in multifactor._broker.orders] == ["JNJ"]


def test_existing_positions_get_their_real_purchase_date(tmp_path, clock):
    clock.now = START + timedelta(days=200)
    broker = FakeBroker({"HUM": 5, "NEW": 5}, open_dates={"HUM": START})
    runner = make_runner(tmp_path, "momentum", broker)
    runner.execute_daily()
    assert [o.symbol for o in broker.orders] == ["HUM"]  # past its 105 days; NEW has no known date


def test_an_alpaca_account_needs_a_name(tmp_path):
    with pytest.raises(ValueError, match="Name the Alpaca account"):
        PaperTradeRunner(engine=None, broker="alpaca", db_path=tmp_path / "x.db")


# --- working out purchase dates from Alpaca's orders ---------------------------------------------


def order(number, asset, symbol, side, qty, day):
    when = START + timedelta(days=day)
    return SimpleNamespace(id=number, asset_id=asset, symbol=symbol, side=SimpleNamespace(value=side),
                           filled_qty=str(qty), filled_at=when if qty else None, submitted_at=when)


def open_dates(orders, positions, page_size=500):
    def get_orders(filter):
        assert filter.limit == 500
        later = [o for o in orders if filter.after is None or o.submitted_at > filter.after]
        return later[:page_size]

    broker = AlpacaBroker(live=False)
    broker.live = True
    broker._client = SimpleNamespace(
        get_orders=get_orders,
        get_all_positions=lambda: [SimpleNamespace(asset_id=a, symbol=s) for a, s in positions],
    )
    return {s: (d - START).days for s, d in broker.get_open_dates().items()}


def test_dates_come_from_the_first_buy_of_the_current_holding():
    orders = [
        order(1, "a", "AMD", "buy", 5, 0), order(2, "a", "AMD", "sell", 5, 10),  # an earlier holding
        order(3, "a", "AMD", "buy", 5, 20), order(4, "a", "AMD", "buy", 2, 30), order(5, "a", "AMD", "sell", 3, 40),
        order(6, "b", "DAL", "buy", 0, 1), order(7, "b", "DAL", "buy", 4, 2),  # the first was cancelled
    ]
    assert open_dates(orders, [("a", "AMD"), ("b", "DAL")]) == {"AMD": 20, "DAL": 2}


def test_dates_survive_a_new_ticker_and_a_new_asset_id():
    orders = [
        order(1, "echostar", "SATS", "buy", 5, 0),
        order(2, "strive", "SATS", "buy", 5, 50),  # another company now uses the old ticker
        order(3, "carnival-old", "CCL", "buy", 5, 3),
    ]
    held = [("echostar", "ECHO"), ("strive", "SATS"), ("carnival-new", "CCL"), ("unknown", "XYZ")]
    assert open_dates(orders, held) == {"ECHO": 0, "SATS": 50, "CCL": 3}


def test_a_reused_ticker_does_not_inherit_the_old_companys_date():
    orders = [order(1, "echostar", "SATS", "buy", 5, 0)]
    assert open_dates(orders, [("echostar", "ECHO"), ("strive", "SATS")]) == {"ECHO": 0}


def test_long_order_histories_are_read_to_the_end(monkeypatch):
    orders = [order(i, f"asset{i}", f"T{i}", "buy", 1, i) for i in range(1200)]
    dates = open_dates(orders, [("asset0", "T0"), ("asset1199", "T1199")])
    assert dates == {"T0": 0, "T1199": 1199}
