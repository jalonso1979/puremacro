"""In-memory LaTeX artifacts for ordered Dynare output commands."""
from __future__ import annotations

import re

from puremacro.reports import latex_escape


def _table(title, headings, rows):
    return "\n".join((
        r"\begin{longtable}{llp{.5\linewidth}}", rf"\caption{{{title}}}\\",
        r"\hline " + " & ".join(headings) + r"\\\hline\endhead",
        *(" & ".join(row) + r"\\" for row in rows),
        r"\hline\end{longtable}", "",
    ))


def _format_tag_annotation(tags: dict[str, str]) -> tuple[str, str]:
    """Return ``(comment_prefix, equation_tag_suffix)`` for ``write_equation_tags``."""
    if not tags:
        return "", ""
    parts = [f"{k}='{v}'" if v != k else k for k, v in tags.items()]
    prefix = f"% [{', '.join(parts)}]\n"
    if "name" in tags:
        return prefix, rf" \tag{{{latex_escape(tags['name'])}}}"
    return prefix, ""


def render(name, model, invocations, options=None):
    """Collect only artifacts created by this run. Never compile or scan the disk."""
    from ._parser import _TEX_COMMANDS

    dag = model._dag
    if name == "collect_latex_files":
        parts = {i.command: i.result for i in invocations
                 if i.command in _TEX_COMMANDS and i.command != name}
        if not parts:
            raise ValueError("collect_latex_files requires a preceding LaTeX output")
        return (r"\documentclass{article}" "\n"
                r"\usepackage{amsmath,amssymb,longtable,graphicx}" "\n"
                r"\begin{document}" "\n" + "\n".join(parts.values()) + r"\end{document}" "\n")
    labels = {k: "{" + dag.tex_labels.get(k, latex_escape(k)) + "}"
              for k in (*dag.variables, *dag.parameters, *dag.shocks, *dag.det_shocks)}
    if name == "write_latex_parameter_table":
        rows = [("$" + labels[k] + "$", format(model.parameter_values[k], ".3f"),
                 latex_escape(dag.long_names.get(k, k))) for k in dag.parameters]
        return _table("Parameters", ("Parameter", "Value", "Description"), rows)
    if name == "write_latex_definitions":
        tables = []
        groups = [("Endogenous", dag.variables), ("Exogenous", dag.shocks),
                  ("Exogenous Deterministic", dag.det_shocks), ("Parameters", dag.parameters)]
        for title, keys in groups:
            if keys:
                rows = [(rf"\texttt{{{latex_escape(k)}}}", "$" + labels[k] + "$",
                         latex_escape(dag.long_names.get(k, k))) for k in keys]
                tables.append(_table(title, ("Variable", r"\LaTeX{}", "Description"), rows))
        return "\n".join(tables)
    static = name == "write_latex_static_model"
    original = name == "write_latex_original_model"
    if static:
        equations = dag.static_equations or dag.equations
        tags_map = dag.static_tags if dag.static_equations and dag.static_tags else dag.equation_tags
    elif original:
        aux_set = set(getattr(dag, "auxiliary_variables", {}) or {})
        n_orig = len(dag.variables) - len(aux_set)
        equations = dag.equations[: max(0, n_orig)] if aux_set else dag.equations
        tags_map = dag.equation_tags
    else:
        equations = dag.equations
        tags_map = dag.equation_tags
    write_tags = bool(options and options.get("write_equation_tags"))
    out_rows = []
    for idx, eq in enumerate(equations):
        row = eq.to_latex(labels)
        if static:
            row = re.sub(r"_\{t(?:[-+]\d+)?\}", "", row)
        prefix, tag_tex = _format_tag_annotation(tags_map.get(idx, {})) if write_tags else ("", "")
        out_rows.append(f"{prefix}\\begin{{equation}}{row} = 0{tag_tex}\\end{{equation}}")
    return "\n".join(out_rows) + "\n"
