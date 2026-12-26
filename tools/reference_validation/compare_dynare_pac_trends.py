"""Compare PAC forecasts and backward equations to Dynare 7.2 without generating data.

Run with the upstream tests/pac directory and a trusted Dynare MATLAB path.
PureMacro reads the complete original files. Octave runs only hash-pinned
structural prefixes ending at pac.update.expectation. All host scripts,
artificial observation requests and estimation calls stay outside the oracle.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import loadmat

import puremacro as pm


# Digests cover the entire file, including the commands we never run.
CASES = {
    "trend-component-1/example1.mod": "31b778aa4ad8583ceef34e342e87ebf173cd6dc2c91146b502362d6cf693cc37",
    "trend-component-2/example1.mod": "86ecf9b1a5b23b7da2ed5d50af9f93516e187ab06658005325e881ddf6cefa2f",
    "trend-component-3/example1.mod": "1f44377aea0af0e3c8c0dd6dbafcf68b93c47f453f3b2cf0e1df25f14459194a",
    "trend-component-4/example1.mod": "5a710d0b342612577e71ca3457fa5b5156be6656dea176e4fb59a3b9edea5258",
    "trend-component-5/example1.mod": "693f9d41af87d5d0ae20a785e7db0793985ebfcc7eb3947e3c1a5e9455432024",
    "trend-component-6/example1.mod": "8f1690ec9314755368af5f0acd75e444d0820457d09812c7bf1827466bee10c2",
    "trend-component-7/example1.mod": "471b557731d0b15906bbba2c5fef34ec28f38649b83a82b7d2cfb46ce0081d66",
    "trend-component-8-mc-iterative-ols/example1.mod": "5cc2e728363e9cbee60b8cdfb842bf97f8c0cc8ebc9497bca1725c953fcc7267",
    "trend-component-8-mc-nls/example1.mod": "ce0b7be36ea450f0b6c6e43db5250b586c424cf5e166715949d8acb34de4c203",
    "trend-component-9/example1.mod": "43f7c8bdc7f7a0c74b471c62c14682d7c8d8fec4f090ef809142139619a66706",
    "trend-component-10/example1.mod": "324b5e7fac529537a755396054c72881b99a7dd59252eae779202638c26f54c4",
    "trend-component-12/example1.mod": "092ecf7eb7c8368b036728e70f32394733eb28ea02ff60391168d0da231b656c",
    "trend-component-14/example1.mod": "81d67c67b484d0d9e5016245bdff3bfd1c6f729df183662470b07f5b41dd53c3",
    "trend-component-15/example1.mod": "bba4e8d7642c6335a2c72544e36977988f518c52c175c05cbad859274c9aae10",
    "trend-component-16/example1.mod": "fa7f3b615e48cead06c9f865b393cf11ffb371a4e3103b8a80d41e8f5ff64218",
    "trend-component-17/example1.mod": "8267b8eed98c9ed49e599fc6ba17eb7fc9a4262b99762c22dbc4d02db51fba9f",
    "trend-component-18/example1.mod": "63ca685707c2658af171fc1adcfa487dc8fa9646cbdb0c5b0d23fcd56144929a",
    "trend-component-19/example1.mod": "7bc7be5af238d99c157768cc3bc9c9c5533cc4adfeb977e4972904f172a2a736",
    "trend-component-19/example2.mod": "4ddb762698902691efd1731c3965a8e378c8313c05139ed4ff6646da04b7a35a",
    "trend-component-19/example3.mod": "ef84407b5ce94a26ca88bbab246fe36a54a79654ed84b16999a4b267bc03a1bc",
    "trend-component-19-growth-lin-comb/example1.mod": "fb76d75d2ad59079e80d30f73b398fd897f268ca92534dd92a01954defd4f981",
    "trend-component-21/example1.mod": "861c83d747ae5249def54271c9f5345710117976b917395384a475d602ea19a9",
    "trend-component-22/example1.mod": "1ce87979a2ae5eea000c3fff387b0ee09d723ecd6352a75acfb9fa6565252080",
    "trend-component-23/example1.mod": "0b42419c23f5d60f638fb27ca0d60e8c94f1adecc8a22f0aefe0f38dbedbae1b",
    "trend-component-24/example1.mod": "c8ba60110747a0c9fae87306ce1287a4eab85aa4b88d1209d92af188fe727e37",
    "trend-component-25/example1.mod": "fd2cc6056fcd1a32633c1e252dee0e9d06a5d501cbc23167e72bebea846eaa6c",
    "trend-component-31/example1.mod": "517bb0fdda75d67861176555ef31a3ee35b9ce10d46a36344867781fb12d4c18",
}
STOP = b"pac.update.expectation('pacman');"


def _oracle(raw: bytes, matlab: Path, *, logs: tuple[int, ...]):
    prefix, command, _ = raw.partition(STOP)
    if not command or b"simul_backward_model" in prefix or b"@#" in prefix:
        raise ValueError("Unexpected reference program")
    source = prefix + command + b"\n"
    # Linearize transformed variables at level 1 for log(x), where dx = dlog(x).
    # Every other coordinate is already affine. Evaluate the *equations* only.
    export = """
    n=M_.endo_nbr; m=M_.orig_endo_nbr;
    assert(strcmp(M_.dynare_version,'7.2')); octave_version=version();
    names=M_.endo_names(1:m); shocks=M_.exo_names; sigma=M_.Sigma_e;
    companion=oo_.trend_component.toto.CompanionMatrix;
    weights=M_.params(M_.pac.pacman.h_param_indices);
    state=zeros(n,1); x=zeros(M_.exo_nbr,1);
    """ + "".join(f"state({k+1})=1;" for k in logs) + """
    y=repmat(state,3,1);
    jac=full(paccase.dynamic_g1(y,x,M_.params,state,M_.dynamic_g1_sparse_rowval,...
            M_.dynamic_g1_sparse_colval,M_.dynamic_g1_sparse_colptr));
    resid=paccase.dynamic_resid(y,x,M_.params,state);
    save('-mat7-binary','reference.mat','octave_version','jac','resid','names','shocks','sigma','companion','weights');
    """
    with TemporaryDirectory() as folder:
        work = Path(folder)
        (work/"paccase.mod").write_bytes(source)
        cmd = ("addpath('" + str(matlab.resolve()).replace("'", "''") + "'); "
               "dynare paccase.mod nograph console nointeractive; " + export)
        run = subprocess.run(["octave-cli", "-qf", "--eval", cmd], cwd=work, text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
        if run.returncode:
            raise RuntimeError(run.stdout[-1600:])
        return loadmat(work/"reference.mat", simplify_cells=True), sha256(source).hexdigest()


def _reduce(oracle, order):
    """Eliminate Dynare's generated differences and lag variables by block substitution.

    Write the residuals as A y(-1) + B y + D eps + c. The last n-m
    rows define auxiliary coordinates. Expand those as a polynomial in
    lagged original variables. Verify that no omitted shock, lead or
    lag survives the elimination.
    """
    jac = oracle["jac"]
    n, m = len(jac), len(oracle["names"])
    a, b, lead, d = np.split(jac, [n, 2*n, 3*n], axis=1)
    inputs = np.column_stack((oracle["resid"], d))
    aux = b[m:, m:]
    np.testing.assert_array_equal(lead, 0)
    h = -np.linalg.solve(aux, b[m:, :m])
    exo = -np.linalg.solve(aux, inputs[m:])
    np.testing.assert_allclose(a[:, m:] @ exo, 0, atol=1e-13)
    loadings = b[:m, :m] + b[:m, m:] @ h
    direct = -np.linalg.solve(loadings, inputs[:m] + b[:m, m:] @ exo)
    blocks = []
    for lag in range(1, order+2):
        total = a[:, m:] @ h
        if lag == 1:
            total += a[:, :m]
        h = -np.linalg.solve(aux, total[m:])
        blocks.append(-np.linalg.solve(loadings, total[:m] + b[:m, m:] @ h))
    np.testing.assert_allclose(h, 0, atol=1e-13)
    np.testing.assert_allclose(blocks.pop(), 0, atol=1e-13)
    return direct[:, 0], np.hstack(blocks), direct[:, 1:]


def _no_ar_check(native):
    """Closed-form check for case 31, which has no PAC autoregressive lags."""
    # Two error corrections at -.9, two growth lags and two unit roots.
    h = np.zeros((12, 12))
    h[4:, :8] = np.eye(8)
    h[2:4, 2:4] = np.eye(2)
    h[:2, :4] = [[.5, .1, .9, 0.], [.2, 0., 0., .9]]
    h[:2, 4:6] = [[-.1, .1], [-.3, .3]]
    h[:2, 8:10] = [[-.3, -.2], [.1, -.2]]
    # Direct geometric sum for k=.5, beta=.2. Initial period is H, not I.
    powers = np.array([np.linalg.matrix_power(h, j+1)[0] for j in range(60)])
    weights = .5 * (.1 ** np.arange(60)) @ powers
    tr = np.zeros((5, 15))
    cols = [5*lag+i for lag in range(3) for i in range(4)]
    tr[:4, cols] = h[:4]
    tr[4, cols] = .7*weights
    tr[4, 0] += .35
    tr[4, 4] = .65
    expected = dict(companion=h, weights=weights[None, :], transition=tr, intercept=np.zeros(5),
                    impact=np.diag([1., 1., 1., 1., .3]), shock_covariance=np.eye(5))
    return _check(native, expected)


def _check(native, expected):
    checks = {}
    for name, values in expected.items():
        actual = getattr(native, name).to_numpy()
        if not np.isfinite(actual).all() or actual.shape != values.shape:
            raise ValueError(f"Missing or nonfinite {name}")
        np.testing.assert_allclose(actual, values, rtol=0., atol=1e-11, err_msg=name)
        checks[name] = dict(count=int(values.size), max_abs_error=float(np.max(np.abs(actual-values))))
    return checks


def compare(root, rel, matlab):
    path = root/rel
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != CASES[rel]:
        raise ValueError(f"Unrecognized or modified Dynare regression {rel}")
    study = pm.dynare.theoretical(path)
    native = study.solution
    if study.route != "pac" or [x.code for x in native.inspection.issues] != ["PAC_SCRIPT"]:
        raise ValueError("The original host script must remain unexecuted")
    logs = {"trend-component-3/example1.mod": (1, 3), "trend-component-10/example1.mod": (0,)}.get(rel, ())
    try:
        oracle, prefix_hash = _oracle(raw, matlab, logs=logs)
    except RuntimeError as exc:
        if rel != "trend-component-31/example1.mod" or "a2alpha" not in str(exc) or "a(2)" not in str(exc):
            raise
        # Preserve the explicit reference failure and keep the analytical
        # fallback separate from the cross-engine comparison totals.
        return dict(path=rel, sha256=CASES[rel], reference="geometric sum",
                    reference_error=str(exc).split("error: ", 1)[-1].strip(),
                    first_unexecuted_line=native.inspection.issues[0].location.line,
                    checks=_no_ar_check(native))
    names = list(oracle["names"])
    for k in logs:
        names[k] = f"log({names[k]})"
    order = 4 if rel in {"trend-component-2/example1.mod", "trend-component-3/example1.mod"} else 3
    lags = [f"{name}(-{i})" for i in range(1, order+1) for name in names]
    if (list(native.transition.index) != names or list(native.transition.columns) != lags
            or list(native.impact.columns) != list(oracle["shocks"])):
        raise ValueError("Incorrect original variable, lag or innovation order")
    intercept, transition, impact = _reduce(oracle, order)
    expected = dict(intercept=intercept, transition=transition, impact=impact,
                    shock_covariance=oracle["sigma"], companion=oracle["companion"],
                    weights=oracle["weights"][None, :])
    return dict(path=rel, sha256=CASES[rel], reference="Dynare 7.2", octave=oracle["octave_version"],
                reference_prefix_sha256=prefix_hash,
                first_unexecuted_line=native.inspection.issues[0].location.line, checks=_check(native, expected))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pac", type=Path, help="Dynare 7.2 tests/pac directory")
    cli.add_argument("--matlab", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    rows = []
    for rel in CASES:
        print(rel, flush=True)
        rows.append(compare(args.pac, rel, args.matlab))
    totals = {}
    for key in sorted({r["reference"] for r in rows}):
        sample = [r for r in rows if r["reference"] == key]
        checks = [j for r in sample for j in r["checks"].values()]
        totals[key] = dict(files=len(sample), values=sum(x["count"] for x in checks),
                           max_abs_error=max(x["max_abs_error"] for x in checks))
    result = dict(puremacro=pm.__version__, dynare="7.2", structural_files=len(rows), totals=totals,
                  scope="Through pac.update.expectation only. No generated observations.", files=rows)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
