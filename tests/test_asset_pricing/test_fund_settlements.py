"""Offline checks of issuer amounts, dates and unresolved cases."""
from hashlib import sha256
import json
from pathlib import Path

import pytest

from tools.reference_validation import fund_settlements as study


def rows(*delays):
    header = ("<table><tr><th>Closing price on final trading day of fund</th>"
              "<th>Final distribution rate</th></tr>")
    body = "".join(f"<tr><td><span>Fund ({name})</span></td>"
                   f"<td>$40.04 as of 08/12/2026</td><td>{amount} as of {date}</td></tr>"
                   for name, amount, date in delays)
    return (header + body + "</table>").encode()


def test_final_payment_uses_reported_rate_and_separate_date():
    report = study.audit(study.parse(rows(
        ("BELT", "$39.926954", "08/17/2026"), ("X", "$40.50", "08/12/2026"))))
    assert report["minimum_calendar_days"] == report["maximum_calendar_days"] == 5
    assert report["same_date_excluded"] == ["X"]
    assert report["intervals_reconciled"] == report["below_last_close"] == 1
    assert report["maximum_dollar_discrepancy"] < 1e-12


@pytest.mark.parametrize("values", [
    (("A", "$21", "08/11/2026"),), (("A", "-", "08/15/2026"),),
    (("A", "$42", "08/13/2026"), ("A", "$42", "08/13/2026")),
])
def test_invalid_dates_labels_and_duplicates(values):
    with pytest.raises(ValueError):
        study.audit(study.parse(rows(*values)))


def test_frozen_report_counts_reconcile():
    driver = Path(study.__file__).resolve()
    report = json.loads(driver.with_suffix(".json").read_text())
    assert report["file_sha256"][driver.relative_to(study.ROOT).as_posix()] == sha256(driver.read_bytes()).hexdigest()
    n = report["intervals_reconciled"]
    assert n == report["below_last_close"] + report["above_last_close"] + report["at_last_close"]
    assert n + len(report["same_date_excluded"]) == report["issuer_rows"]
    assert report["maximum_dollar_discrepancy"] < 1e-10
