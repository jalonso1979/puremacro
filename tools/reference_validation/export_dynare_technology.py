"""Run both original technology estimations in native Dynare, preserving inputs and logs."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
MODEL = Path("curso/modelos/a4_estimacion_tecnologias.mod")
DATA = Path("curso/notebooks/data_curso/a4_tecnologias_obs.csv")


def export(directory: Path, dynare: Path, octave: str):
    if not (dynare / "dynare.m").is_file():
        raise ValueError("--dynare must contain dynare.m")
    source, raw = (ROOT / MODEL).read_bytes(), (ROOT / DATA).read_bytes()
    directory.mkdir(parents=True, exist_ok=False)
    path = str(dynare.resolve()).replace("'", "''")
    report = {}
    for branch, option in (("default", ""), ("tfp", ",'-DPTF_OBSERVADA=1'")):
        dest = directory / branch
        for file, contents in ((MODEL, source), (DATA, raw)):
            (dest / file).parent.mkdir(parents=True, exist_ok=True)
            (dest / file).write_bytes(contents)
        cwd = (dest / MODEL).parent
        commands = f"""
addpath('{path}');
name='{MODEL.name}';
dynare(name,'noclearall','nolog'{option});
out=struct();
out.dynare=dynare_version;
out.octave=OCTAVE_VERSION;
out.source_sha256=hash('sha256',fileread(name));
out.data_sha256=hash('sha256',fileread('../notebooks/data_curso/{DATA.name}'));
out.mode=oo_.posterior_mode;
out.posterior_mean=oo_.posterior_mean;
out.posterior_std=oo_.posterior_std;
out.log_joint=oo_.posterior.optimization.log_density;
out.mh_replic=options_.mh_replic;
out.mh_nblocks=options_.mh_nblck;
out.mh_drop=options_.mh_drop;
fid=fopen('summary.json','w');
fprintf(fid,'%s\\n',jsonencode(out)); fclose(fid);
"""
        (cwd / "export_course.m").write_text(commands, encoding="utf-8")
        with (dest / "dynare.log").open("wb") as log:
            subprocess.run([octave, "-qf", "--no-history", "export_course.m"], cwd=cwd,
                           stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1800)
        result = json.loads((cwd / "summary.json").read_text(encoding="utf-8"))
        if (result["source_sha256"] != sha256(source).hexdigest()
                or result["data_sha256"] != sha256(raw).hexdigest()):
            raise ValueError("model or observed data changed during export")
        report[branch] = result
    (directory / "reference.json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--dynare", type=Path, required=True)
    parser.add_argument("--octave", default="octave-cli")
    args = parser.parse_args()
    export(args.directory, args.dynare, args.octave)
