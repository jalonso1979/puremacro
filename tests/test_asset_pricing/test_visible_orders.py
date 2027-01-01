"""Unit fixtures for the event sequence and checks on published aggregate results."""
import json
from pathlib import Path

import pytest

from tools.reference_validation import visible_orders as study


def event(row, ns, kind, oid, *, size=100, price=10000, side=1, ask=10200, bid=10000):
    return study.Event(row, study.START + ns, kind, oid, size, price, side, ask, 100, bid, 100)


def test_time_conversion_and_archive_guard(tmp_path):
    assert study.nanoseconds(b"34260.001") == study.START + 1_000_000
    assert study.nanoseconds(b"34260.000000001") == study.START + 1
    assert study.stamp(study.START).isoformat() == "2012-06-21T13:31:00+00:00"
    with pytest.raises(ValueError):
        study.nanoseconds(b"34260.1234567899")
    bad = tmp_path / "foreign.zip"
    bad.write_bytes(b"other data")
    with pytest.raises(ValueError, match="original"):
        list(study.read_events(bad))


def test_passive_signs_and_multifill_use_strict_prior_book():
    # Buy at 1 and sell at 1.02, against a decision midpoint of 1.01.
    # First buy fill changes the post-event midpoint to 1.02.
    events = [
        event(0, -1, 1, 1), event(1, 0, 1, 2), event(2, 1, 1, 3, side=-1, price=10200),
        event(3, 2, 4, 2, size=25, ask=10400), event(4, 3, 4, 2, size=75),
        event(5, 4, 4, 3, side=-1, price=10200, bid=9900),
        event(6, 5, 4, 1), event(7, 6, 5, 0),
    ]
    out = study.evaluate(events)
    assert out["sample"]["included_orders"] == 2
    assert out["sample"]["included_fills"] == 3
    assert out["sample"]["included_multiple_fills"] == 1
    assert out["sample"]["visible_fills_without_window_submission"] == 1
    assert out["sample"]["hidden_fills"] == 1
    assert out["gross_usd"] == pytest.approx(dict(decision_notional=202., timing_cost=.75,
                                                  spread_cost=-2.75, execution_cost=-2.,
                                                  quoted_cost=2.75))
    assert out["gross_bps"]["execution_cost"] == pytest.approx(-20000 / 202)


def test_missing_snapshot_cannot_be_skipped_and_same_timestamp_price_changes_exclude():
    events = [
        event(0, -1, 1, 1), event(1, 0, 1, 2), event(2, 1, 4, 2),
        event(3, 2, 1, 3), event(4, 3, 2, 3, size=50), event(5, 4, 4, 3, size=50),
        event(6, 5, 1, 4), event(7, 6, 4, 4, size=50),
        event(8, 7, 1, 5, ask=10300), event(9, 7, 4, 5),
        event(10, 8, 1, 6, bid=0), event(11, 9, 4, 6),
        event(12, 10, 1, 7), event(13, study.SECOND + 11, 4, 7),
        event(14, study.SECOND + 12, 1, 8), event(15, study.SECOND + 13, 3, 8),
    ]
    result = study.evaluate(events)
    assert result["sample"]["included_orders"] == 1
    assert result["sample"]["partly_filled_orders"] == 2
    assert result["excluded_orders"] == dict(ambiguous_same_time_quote=1, cancelled_or_reduced=2,
                                             incomplete_at_cutoff=1, missing_invalid_or_stale=2)


@pytest.mark.parametrize("bad", [
    event(2, -1, 4, 2), event(2, 1, 1, 2), event(2, 1, 4, 2, size=101),
    event(2, 1, 4, 2, side=-1), event(2, 1, 4, 2, price=10100), event(2, 1, 7, 0),
])
def test_invalid_event_sequence_fails(bad):
    with pytest.raises(ValueError):
        study.select([event(0, -1, 1, 1), event(1, 0, 1, 2), bad])


def test_observed_sample_reconciles_without_raw_messages():
    report = json.loads(Path(study.__file__).with_suffix(".json").read_bytes())
    sample, excluded = report["sample"], report["excluded_orders"]
    assert report["sources"]["archive_sha256"] == study.SHA256
    assert sample["submissions"] == sum(excluded.values()) + sample["included_orders"] == 11694
    assert sample["included_buy_orders"] + sample["included_sell_orders"] == 461
    assert sample["included_fills"] == 507
    assert excluded["ambiguous_same_time_quote"] == 16
    assert report["checks"]["max_prior_snapshot_age_ns"] <= study.SECOND
    amounts = report["gross_usd"]
    assert amounts["timing_cost"] + amounts["spread_cost"] == pytest.approx(-1775.45)
    assert amounts["execution_cost"] == -1775.45
    for field, value in report["gross_bps"].items():
        assert value == pytest.approx(10_000 * amounts[field] / amounts["decision_notional"])
