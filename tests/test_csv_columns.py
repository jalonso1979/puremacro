"""A CSV value stays under its own name when the lines and the header differ in length."""
from __future__ import annotations

import gzip
import warnings
from pathlib import Path

import pandas as pd
import pytest

from puremacro._csv_columns import read_named_columns

CLEAN = "date,y,z\n2005Q1,0.1,1.5\n2005Q2,,2.5\n2005Q3,0.3,3.5\n"


def _read(tmp_path: Path, text: str, name: str = "data.csv", **options) -> pd.DataFrame:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return read_named_columns(path, **options)


@pytest.mark.parametrize("index_col", [None, 0])
@pytest.mark.parametrize("ending", [
    lambda i: ",",                          # Every line ends in a comma.
    lambda i: ",,, ",                       # Several empty columns, as spreadsheets write them.
    lambda i: "," if i == 0 else "",        # A spreadsheet can drop them after some lines.
    lambda i: "," if i == 2 else "",
])
def test_empty_values_at_the_end_of_the_lines_are_ignored(tmp_path, ending, index_col):
    header, *lines = CLEAN.splitlines()
    text = "\n".join([header, *(line + ending(i) for i, line in enumerate(lines))]) + "\n"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        frame = _read(tmp_path, text, index_col=index_col)
    pd.testing.assert_frame_equal(frame, _read(tmp_path, CLEAN, "clean.csv", index_col=index_col))


def test_other_separators_and_compressed_files(tmp_path):
    clean = _read(tmp_path, CLEAN)
    tabs = "\n".join([CLEAN.splitlines()[0], *(line + "," for line in CLEAN.splitlines()[1:])]).replace(",", "\t")
    pd.testing.assert_frame_equal(_read(tmp_path, tabs, "data.tsv", sep="\t"), clean)
    path = tmp_path / "data.csv.gz"
    path.write_bytes(gzip.compress(CLEAN.encode()))
    pd.testing.assert_frame_equal(read_named_columns(path), clean)


def test_row_names_without_a_header_stay_row_names(tmp_path):
    """The format of write.table in R, which pandas reads well."""
    with pytest.warns(UserWarning, match="'data.csv' has one value more than the header"):
        frame = _read(tmp_path, '"y","z"\n"1",0.1,1.5\n"2",0.2,\n')
    assert list(frame.index) == [1, 2] and list(frame["y"]) == [.1, .2] and frame["z"].isna().tolist() == [False, True]


@pytest.mark.parametrize("text,line", [
    ("date,y,z\n2005Q1,0.1,1.5,a note\n2005Q2,0.2,2.5\n", 2),           # Only one line is longer.
    ("date,y,z\n2005Q1,0.1,1.5\n\n2005Q2,0.2,2.5,a note\n", 4),
    ("y,z\n0,1,1,5\n0,2,2,5\n", 2),                                     # Decimal commas.
])
def test_a_line_with_unnamed_values_is_refused(tmp_path, text, line):
    with pytest.raises(ValueError, match=f"Line {line} of 'data.csv' has . values and the header has . names"):
        _read(tmp_path, text)


def test_a_short_line_lacks_its_last_values(tmp_path):
    """Spreadsheets drop the separators of empty cells at the end of a line."""
    with pytest.warns(UserWarning, match="Line 3 of 'data.csv' has fewer values than the header"):
        frame = _read(tmp_path, "date,y,z\n2005Q1,0.1,1.5\n2005Q2,0.2\n")
    assert frame["y"].tolist() == [.1, .2] and frame["z"].isna().tolist() == [False, True]


def test_a_blank_line_of_a_single_series_is_a_missing_value(tmp_path):
    frame = _read(tmp_path, "y\n0.1\n\n0.3\n\n\n")
    assert frame["y"].isna().tolist() == [False, True, False]
    # With more columns a blank line holds no row, as in pandas.
    assert len(_read(tmp_path, "\ny,z\n0.1,1.5\n\n   \n0.3,3.5\n")) == 2


def test_nrows_limits_the_lines_that_are_read(tmp_path):
    text = "y,z\n1,2,\n3,4\n5,6,7\n"
    assert _read(tmp_path, text, nrows=2).to_numpy().tolist() == [[1, 2], [3, 4]]
    with pytest.raises(ValueError, match="Line 4"):
        _read(tmp_path, text)


def test_a_header_with_an_empty_last_name_needs_no_warning(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        frame = _read(tmp_path, "date,y,\n2005Q1,0.1\n2005Q2,0.2,\n", index_col=0)
    assert frame["y"].to_dict() == {"2005Q1": .1, "2005Q2": .2}
