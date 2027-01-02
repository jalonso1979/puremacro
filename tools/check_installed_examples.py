"""Run representative workflows from a wheel in a fresh, isolated environment.

Usage: python tools/check_installed_examples.py dist/puremacro-*.whl
The base dependencies are installed; dev extras and the source checkout are not.
This is a packaging/workflow check, not the full notebook or reference suite.
"""
from __future__ import annotations

import argparse
import email
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import venv
import zipfile


SMOKE = r'''
import hashlib
import importlib.metadata
from importlib.resources import files
import json
from pathlib import Path
import socket
import sys
import numpy as np
import pandas as pd
import puremacro

# -I and the working directory isolate the source checkout; also prove origin.
package = Path(puremacro.__file__).resolve()
assert package.is_relative_to(Path(sys.prefix).resolve()), package
assert puremacro.__version__ == sys.argv[1] == importlib.metadata.version('puremacro')

def offline(*args, **kwargs):
    raise AssertionError('installed examples must not use the network')
socket.create_connection = offline
socket.socket.connect = offline
socket.getaddrinfo = offline

# Test the public entry point from package resources without a checkout.
from puremacro.dsge import load_sw07_data
refs = files("puremacro.dsge").joinpath("_references")
news = refs.joinpath("dividend_news.mod")
assert puremacro.dynare.inspect(news).exit_code == 0
revisions = puremacro.dynare(news).perfect_foresight
assert revisions.converged and tuple(revisions.plans) == (1, 3, 6)
np.testing.assert_allclose(revisions.forecast_errors.q.loc[[3, 6]], [.243, .676], atol=1e-10, rtol=0)
growth_file = refs.joinpath("irreversible_growth.mod")
assert puremacro.dynare.inspect(growth_file).exit_code == 0
investment = puremacro.dynare(growth_file)
assert investment.converged and investment.binding_periods == 2
assert investment.max_residual < 1e-10
signal = refs.joinpath("price_signal.mod")
observed = load_sw07_data("authors", first_obs="1966Q1", last_obs="2004Q4")
assert puremacro.dynare.inspect(signal, data=observed).exit_code == 0
estimate = puremacro.dynare(signal, data=observed).estimation
assert len(estimate.observations) == 116 and len(estimate.forecast_mean) == 8
np.testing.assert_allclose(estimate.forecast_mean.infl.iloc[0], .581607, atol=1e-6, rtol=0)
trend = puremacro.dynare(refs.joinpath("trend_growth.mod"))
np.testing.assert_allclose(trend.steady["ratio"], 8.5, atol=1e-10, rtol=0)
match = puremacro.dynare(refs.joinpath("fiscal_responses.mod")).method_of_moments
assert len(match.targets) == 47 and match.jacobian_rank == 4
np.testing.assert_allclose(match.objective, 7.81214211, atol=2e-6, rtol=0)
policy = refs.joinpath("policy_rules.mod")
rule = puremacro.dynare(policy).osr
assert rule.loss_opt < rule.loss_initial
assert puremacro.dynare(policy, defines={"RAMSEY": 1}).ramsey is not None
print("PASS: native Dynare revisions, OccBin, forecasts, trends, policy and fiscal IRF fit", flush=True)

# Exercise the wheel's Bellman file and the Dynare equations linked by a .pm companion.
growth = files('puremacro.dp').joinpath('_examples', 'growth.mod')
solution = puremacro.load(growth, params={'nodes': 101}).solve()
solution.validate(required=['optimality'], strict=True)
print('PASS: installed growth model and discrete Bellman optimality', flush=True)

companion = files('puremacro.dsge').joinpath('_references', 'planner_floor.pm')
bounded = puremacro.load(companion).compare(audit_tol=.002, strict=True)
bounded.validate(required=['kkt'], strict=True)
# Full depreciation and log utility give an exact policy on either side of the floor.
capital = np.array([.05, .4])
exact = np.maximum(.15, .36 * .95 * capital**.36)
np.testing.assert_allclose(bounded.global_solution(capital[:, None])[:, 0], exact, atol=.002, rtol=0)
print('PASS: installed Dynare companion, KKT conditions and capital floor', flush=True)

from puremacro.examples.exact_diffuse_kalman import run_demo
kalman = run_demo()
assert np.isfinite(kalman['exact']['loglik'])
assert np.asarray(kalman['exact']['a_smooth']).shape[0] == len(kalman['y'])
print('PASS: exact-diffuse Kalman example', flush=True)

from puremacro.inference import gmm
sample = np.array([1., 3., 2., 4.])
fit = gmm(lambda theta, data: data[:, None] - theta, [0.], sample, hac_lags=0)
np.testing.assert_allclose(fit.coefs, [2.5], rtol=0, atol=1e-9)
assert fit.converged and np.all(np.isfinite(fit.se))
from puremacro.asset_pricing import value_at_risk
np.testing.assert_allclose(value_at_risk([.1, -.1, .1], horizon=2), .01, atol=1e-12)
print('PASS: GMM and compounded risk workflow', flush=True)

# Check that the packaged model can fit both parameters and then retain
# preferences as the tax changes. Capital's marginal product pins down r.
model_file = files("puremacro.dp").joinpath("_examples", "calibration_targets.mod")
model = puremacro.load(model_file, params={"nodes": 80})
calibration = model.spec.calibration
assert calibration.fitted and calibration.rank == 2
policy_change = model.solve()
policy_change.validate(strict=True)
base = policy_change.initial.levels
np.testing.assert_allclose([base.H, base.K/base.Y, base.r], [.4, 3., .04], rtol=0, atol=1e-8)
assert policy_change.terminal.levels.H < base.H
print("PASS: simultaneous household calibration and payroll tax transition", flush=True)

# Symmetric downside risk has a unique equal-weight minimizer. With a
# 25% tail the empirical loss is 3.5% and the robustness term is 0.4%.
from puremacro import asset_pricing as ap
scenarios = pd.DataFrame(
    [[-.1, .03], [.03, -.1], [.04, .04], [.02, .02]],
    columns=["a", "b"], index=pd.date_range("2026-01-01", periods=4),
)
allocation = ap.optimize_expected_shortfall(scenarios, alpha=.25, wasserstein_radius=.002)
np.testing.assert_allclose(allocation.weights, [.5, .5], atol=1e-9)
np.testing.assert_allclose([allocation.expected_shortfall, allocation.robust_expected_shortfall],
                           [.035, .039], atol=1e-9)
clock = pd.date_range("2026-01-05 15:00", periods=6, freq="s", tz="UTC")
orders = pd.DataFrame([["buy", "a", clock[1], 100]],
                      columns=["order_id", "asset", "decision_at", "quantity"])
fills = pd.DataFrame([["f1", "buy", clock[3], 60, 10.025, .30]],
                     columns=["fill_id", "order_id", "filled_at", "quantity", "price", "commission"])
quotes = pd.DataFrame({"asset": "a", "quoted_at": clock[[0, 2, 4]],
                       "bid": [9.99, 10.01, 10.04], "ask": [10.01, 10.03, 10.06]})
execution = ap.implementation_shortfall(orders, fills, quotes, max_age="2s", horizon_at=clock[5])
np.testing.assert_allclose(execution.totals.shortfall, 60*(10.025-10) + .30 + 40*(10.05-10))
print("PASS: robust portfolio allocation and partial-fill execution costs", flush=True)

from puremacro.var import LinearPathCondition, conditional_forecast, fit_var
from puremacro.asset_pricing import fit_dns, forecast_dns_contrast

# A small, reproducible yield panel supports both public forecast workflows.
maturities = [3, 12, 60, 120]
yields = pd.DataFrame(
    np.random.default_rng(70).normal([2., 2.5, 3., 3.5], 0.15, size=(40, 4)),
    columns=['3m', '1y', '5y', '10y'],
)
history = yields[['3m', '10y']]
average = LinearPathCondition({('3m', 1): 0.5, ('3m', 2): 0.5}, target=2.25)
scenario = conditional_forecast(fit_var(history, p=1), history, 2, linear_conditions=[average])
assert scenario.status == 'exact'
np.testing.assert_allclose(scenario.conditional['3m'].mean(), average.target)
# The average is fixed even though each component can still vary.
np.testing.assert_allclose([0.5, 0., 0.5, 0.] @ scenario.conditional_cov, 0., atol=1e-12)
assert (scenario.conditional_sd['3m'] > 0.).all()
print('PASS: exact VAR path average and conditional covariance', flush=True)

curve = fit_dns(yields, maturities, lam=0.0609)
point = curve.forecast(2)
weights = pd.DataFrame({'3m': [-1.], '10y': [1.]}, index=[2])
spread = forecast_dns_contrast(curve, weights)
expected_mean = point.yields.loc[2, '10y'] - point.yields.loc[2, '3m']
# Both yields share the forecast factor innovations and have independent measurement errors.
loading = curve.loadings[-1] - curve.loadings[0]
expected_variance = loading @ point.factor_cov[1] @ loading + curve.H[0, 0] + curve.H[-1, -1]
np.testing.assert_allclose([spread.mean, spread.std**2], [expected_mean, expected_variance])
print('PASS: observed yield-spread forecast and variance', flush=True)

from puremacro.examples.first_brief_tariffs import run_brief
output = Path('tariff_brief')
manifest = run_brief(output, lang='es')['manifest']
assert manifest['lang'] == 'es'
for state in manifest['convergence'].values():
    assert state['converged']
for name, artifact in manifest['artifacts'].items():
    data = (output / name).read_bytes()
    assert hashlib.sha256(data).hexdigest() == artifact['sha256']
    assert len(data) == artifact['bytes']
record = json.loads((output / 'headline.json').read_text(encoding='utf-8'))
assert np.isfinite(record['national']['ev_pct_consumption'])
assert (output / 'first_brief.png').stat().st_size > 1000
print('PASS: bundled-data tariff brief, UTF-8 outputs and manifest', flush=True)
from puremacro.examples.first_brief_fiscal import run_brief as run_fiscal_brief
fiscal_output = Path('fiscal_brief')
fiscal = run_fiscal_brief(fiscal_output, lang='es')
fiscal_manifest = fiscal['manifest']
assert fiscal_manifest['lang'] == 'es'
for name, artifact in fiscal_manifest['artifacts'].items():
    data = (fiscal_output / name).read_bytes()
    assert hashlib.sha256(data).hexdigest() == artifact['sha256']
    assert len(data) == artifact['bytes']
assert np.isfinite(fiscal['record']['full']['horizons']['7']['linear']['multiplier'])
assert (fiscal_output / 'multipliers.png').stat().st_size > 1000
print('PASS: bundled-data fiscal brief, UTF-8 outputs and manifest', flush=True)
print('Installed wheel:', package, flush=True)
'''


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('wheel', type=Path)
    args = parser.parse_args()
    wheel = args.wheel.resolve(strict=True)
    with zipfile.ZipFile(wheel) as archive:
        names = [name for name in archive.namelist() if name.endswith('.dist-info/METADATA')]
        if len(names) != 1:
            raise ValueError('expected exactly one wheel METADATA file')
        metadata = email.message_from_bytes(archive.read(names[0]))
        if metadata['Name'] != 'puremacro':
            raise ValueError('expected a puremacro wheel')
        version = metadata['Version']
    with tempfile.TemporaryDirectory(prefix='puremacro-wheel-examples-') as tmp:
        root = Path(tmp)
        env_path = root / 'env'
        venv.EnvBuilder(with_pip=True).create(env_path)
        python = env_path / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
        env = dict(os.environ, MPLBACKEND='Agg', MPLCONFIGDIR=str(root / 'mpl'),
                   XDG_CACHE_HOME=str(root / 'cache'), PUREMACRO_LLM_MODE='off')
        env.pop('PYTHONPATH', None)
        env.pop('PYTHONHOME', None)
        subprocess.run([str(python), '-I', '-m', 'pip', 'install',
                        '--disable-pip-version-check', str(wheel)],
                       check=True, cwd=root, env=env, timeout=600)
        subprocess.run([str(python), '-I', '-c', SMOKE, version],
                       check=True, cwd=root, env=env, timeout=300)
    return 0


if __name__ == '__main__':
    sys.exit(main())
