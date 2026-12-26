"""Real-data regressions for the observation-only .m reader."""
from hashlib import sha256

import numpy as np
import pytest

import puremacro as pm
from puremacro.dsge import load_sw07_data
from puremacro.dsge._observed_matrix import matrix_frame


def test_ordered_observed_columns(tmp_path):
    from pathlib import Path
    model = Path(__file__).resolve().parents[2] / "puremacro/dsge/_references/price_signal.mod"
    observations = load_sw07_data("authors", first_obs="1966Q1", last_obs="2004Q4")
    src = tmp_path / model.name
    src.write_bytes(model.read_bytes())
    data = tmp_path / "historical.m"
    data.write_text("% inflation\nlevels=[" + "\n".join(map(str, observations.infl)) +
                    "];\ninfl=levels(:,1);")
    assert pm.dynare.inspect(src).exit_code == 1
    assert pm.dynare.inspect(src, data=tmp_path).exit_code == 0
    expected = pm.dynare(src, data=observations).estimation
    fitted = pm.dynare(src, data=tmp_path).estimation
    np.testing.assert_allclose(fitted.forecasts, expected.forecasts, atol=1e-12)
    assert fitted.metadata["source_hashes"][str(data.resolve())] == sha256(data.read_bytes()).hexdigest()


# First three rows from Schorfheide (2000), replication data, Dynare Team
# MATLAB transcription (CC BY 4.0), doi:10.15456/jae.2022314.0708799949.
LEVELS = b"q=[18.02 1474.5 150.2\n17.94 1538.2 150.9\n18.01 1584.5 151.4];"
OBS = b"gy=1000*q(:,2)./q(:,3); gy=diff(log(gy)); % per capita\ngp=diff(log(q(:,1)));"


def test_observed_transformations():
    frame = matrix_frame(LEVELS + OBS, ["gp", "gy"])
    np.testing.assert_allclose(frame.gp, np.diff(np.log([18.02, 17.94, 18.01])))
    np.testing.assert_allclose(frame.gy, np.diff(np.log(
        1000 * np.array([1474.5, 1538.2, 1584.5]) / [150.2, 150.9, 151.4])))


@pytest.mark.parametrize("broken", [
    LEVELS + OBS + b"system('exit');", LEVELS + OBS + b"z=rand(2,1);",
    LEVELS + OBS + b"gp=q(:,1);", LEVELS + OBS + b"gp=q(:,0);",
    LEVELS + OBS + b"gp=q(:,4);", LEVELS + OBS + b"gp=log(-gp);",
    LEVELS + OBS + b"gp=log(gp);", LEVELS + OBS + b"gp=gp.*2",
    LEVELS.replace(b"18.02", b"NaN") + OBS, LEVELS.replace(b"18.02", b"") + OBS,
    LEVELS + OBS + b"x=diff(diff(q(:,1))); y=q(:,3)./2*x;",
    LEVELS + OBS + b"log=q(:,2); y=log(q(:,1));",
    LEVELS + OBS + b"z=gp./q(:,2);", LEVELS + OBS + b"diff=q(:,1);",
    LEVELS + b"gp=q(:,1);", b"load('data');" + LEVELS + OBS,
])
def test_reject_incomplete_invalid_or_executable_data(broken):
    with pytest.raises(ValueError):
        matrix_frame(broken, ["gp", "gy"])
