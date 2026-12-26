"""Audit posterior mixing in two original Dynare 7.2 estimation examples.

Supply the local examples directory. No host code runs and no observations
are generated. --extended explicitly changes chain settings in temporary
copies. --quadrature evaluates the observed fiscal posterior on two grids.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.special import logsumexp, roots_legendre

import puremacro as pm

FILES = {
    "rbc_irf_matching.mod": "347b8bbccb88ac2223caecd9e78e67f8abe9851c52def70aa96dbb1ce47af9fb",
    "rbc_irf_matching_transformations.m": "335a92fd5f3c681f977c30f01759baf9da5ef5db3fe3fb5688eb1057a119bf28",
    "rbc_irf_matching_data.csv": "d5835c53b60d010ab26faeb84ee5373fc438b177acf289ff6d178046f81cd76c",
    "schorfheide_2000.mod": "6dea00098028518c40dd4ba97bc7a5a40bd85c01989cb01acf792a9bfe94a345",
    "schorfheide_2000_data.m": "fd3cb0013c62a9b7a219a59f2e97efab0af3f1e874e05652fc3f91fa0739ed11",
}
CHANGES = {
    "rbc_irf_matching": ("mh_nblocks = 2, mh_replic = 50", "mh_nblocks = 4, mh_replic = 1000"),
    "schorfheide_2000": ("mh_nblocks=2", "mh_nblocks=4"),
}


def _panel(edges, order):
    nodes, weights = roots_legendre(order)
    for left, right in zip(edges, edges[1:]):
        half = (right - left) / 2
        yield from zip(left + half * (1 + nodes), half * weights)


def _integrate(spec, fit, order):
    """Independent tensor quadrature on 0 < smaller < larger < 1.

    Set smaller = larger * q. The determinant is larger. Exchange symmetry
    makes the two triangles equally likely, so the factor of two cancels
    along with both beta normalizers when computing posterior expectations.
    Refine around the observed high-persistence region. No mass is trimmed.
    """
    targets = fit.targets
    observed = targets.empirical.to_numpy()
    weights = targets.weight.to_numpy()
    assert len(observed) == 159 and (targets.model_scale == 1).all()
    assert (targets.shock == "eps_g").all()
    # The reviewed study specifies two independent beta_pdf(.5, .20) priors.
    shape = .5 * (.25 / .20**2 - 1)

    def log_density(hi, lo):
        model = spec.solve(order=1, params={"root_g_1": hi, "root_g_2": lo})
        irfs = model.irf("eps_g", horizon=79, size=1.)
        fitted = np.concatenate([irfs.ghat.to_numpy()[1:], irfs.log_y.to_numpy()])
        loss = np.dot(weights, (fitted - observed)**2)
        return (shape - 1) * np.log(hi * (1-hi) * lo * (1-lo)) - .5 * loss

    assert targets.variable.tolist() == ["ghat"] * 79 + ["log_y"] * 80
    assert targets.period.tolist() == list(range(2, 81)) + list(range(1, 81))
    params = fit.parameters
    joint = log_density(params.root_g_1, params.root_g_2)
    prior = (shape-1) * np.log(np.prod(params * (1-params)))
    np.testing.assert_allclose(joint - prior, -.5 * fit.objective, rtol=1e-10)
    hi_grid = _panel([0., .8, .9, .95, .96, .965, .97, .98, 1.], order)
    q_grid = list(_panel([0., .05, .1, .2, .3, .45, .7, 1.], order))
    points, masses = [], []
    for hi, wh in hi_grid:
        for q, wq in q_grid:
            lo = hi*q
            points.append((lo, hi, hi+lo, -hi*lo))
            masses.append(log_density(hi, lo) + np.log(hi * wh * wq))
    mass = np.exp(masses - logsumexp(masses))
    mean = mass @ np.array(points)
    return dict(zip(("smaller", "larger", "sum", "negative_product"), mean))


def _run(path):
    spec = pm.load(path)
    result = spec.run(data=path.parent)
    study = next(i for i in result.invocations if i.command in ("estimation", "method_of_moments")
                 and not i.result.posterior_draws.empty)
    fit = study.result
    report = dict(
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        options={k: study.effective_options[k] for k in
                 ("mh_replic", "mh_nblocks", "mh_drop", "seed") if k in study.effective_options},
        convergence=fit.convergence, chains=fit.chain_diagnostics.to_dict("index"),
        summary=fit.posterior_summary.to_dict("index"),
    )
    if study.command == "estimation":
        report.update(
            observations=len(fit.observations), score_sensitivity=fit.metadata["score_sensitivity"],
            boundary_poles=fit.metadata.get("boundary_poles", {}),
            laplace=fit.laplace_log_marginal_likelihood, log_joint_at_local_mode=fit.log_joint,
        )
    else:
        report.update(
            observations=len(fit.targets), identification=fit.identification, raw_mean_sse=fit.objective,
            invariant_convergence=fit.invariant_convergence,
            invariant_summary=fit.invariant_summary.to_dict("index"),
        )
    return spec.spec, fit, report


def run(examples, study, *, extended=False, quadrature=False):
    archive = examples / "estimation"
    hashes = {k: v for k, v in FILES.items() if k.startswith(study)}
    payload = {k: (archive / k).read_bytes() for k in hashes}
    if not hashes or {k: hashlib.sha256(v).hexdigest() for k, v in payload.items()} != hashes:
        raise ValueError("Expected the reviewed Dynare 7.2 source and observed inputs")
    filename = study + ".mod"
    original, fit, reference = _run(archive/filename)
    report = dict(program=filename, puremacro=pm.__version__, inputs=hashes, original=reference)
    if extended:
        before, after = CHANGES[study]
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for name, body in payload.items():
                if name == filename:
                    assert body.count(before.encode()) == 1
                    body = body.replace(before.encode(), after.encode())
                (folder/name).write_bytes(body)
            _, other, longer = _run(folder/filename)
        if study == "rbc_irf_matching":
            for col in ("variable", "shock", "period", "empirical", "weight", "model_scale"):
                assert fit.targets[col].equals(other.targets[col])
        else:
            assert fit.observations.equals(other.observations)
        report.update(extended=longer, change=[before, after])
    if quadrature and study == "rbc_irf_matching":
        means = {n: _integrate(original, fit, n) for n in (10, 16)}
        gap = max(abs(means[10][k] - m) for k, m in means[16].items())
        report["quadrature"] = dict(means=means, max_grid_difference=gap)
        for case in ("original", "extended"):
            if case in report:
                summaries = report[case]["invariant_summary"]
                report[case]["absolute_error_in_mcse"] = {
                    k: abs(summaries[k]["mean"] - value) / summaries[k]["mcse_mean"]
                    for k, value in means[16].items()
                }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("examples", type=Path)
    parser.add_argument("--study", choices=CHANGES, required=True)
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--quadrature", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.quadrature and args.study != "rbc_irf_matching":
        parser.error("--quadrature requires --study rbc_irf_matching")
    report = run(args.examples, args.study, extended=args.extended, quadrature=args.quadrature)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
