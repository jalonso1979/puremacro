"""Check the native example audit without shipping upstream model files."""
import hashlib
import json

import puremacro as pm
import pytest

from tools.reference_validation.audit_dynare_native import audit, _no_processes


def test_audit_default_macro_branch_and_sample_exclusion(tmp_path, monkeypatch):
    model = "var y; varexo e; model; y=0.7*y(-1)+e; end;\n"
    suite = tmp_path / "sub"
    suite.mkdir()
    ok = suite / "ok.mod"
    ok.write_text(model + "@#if 0\nstoch_simul(periods=100);\n@#else\nsteady;\n@#endif\n")
    (suite / "sample.mod").write_text(
        model + "@#define n = 100\nstoch_simul(order=1, periods=@{n});\n")
    (suite / "ha.mod").write_text("bad_statement;\nheterogeneity_simulate(periods=50);")
    (suite / "broken.mod").write_text("model; x = ?; end;")
    run = pm.dynare
    attempted = []

    def checked(path):
        attempted.append(path)
        assert path == ok
        return run(path)

    monkeypatch.setattr(pm, "dynare", checked)
    result = audit(tmp_path)
    assert attempted == [ok]
    assert result["counts"] == {"executed": 1, "skipped": 2, "blocked": 1}
    assert str(tmp_path) not in json.dumps(result)
    broken, ha, good, sample = result["files"]
    assert good["sha256"] == hashlib.sha256(ok.read_bytes()).hexdigest()
    assert good["invocations"] == [{"command": "steady", "status": "success"}]
    assert broken["diagnostics"][0]["code"] == "INSPECTION_INCOMPLETE"
    for row in (ha, sample):
        assert row["diagnostics"][-1]["code"] == "SAMPLE_EXCLUDED"


def test_cli_guard_forbids_external_engines():
    with pytest.raises(RuntimeError, match="External process"):
        _no_processes("subprocess.Popen", ())
