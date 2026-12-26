"""A declarative, terminal Dynare dseries/report program for theoretical IRFs."""
from __future__ import annotations
from puremacro.core.results import _TabularResultMixin

from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_UP
from io import BytesIO
from pathlib import Path
import re
from typing import Any

import pandas as pd

_IDENT = r"[a-zA-Z]\w*"
_QUARTER = r"\d{4}[qQ][1-4]"
_NUMBER = r"\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?"
_STRING = r"'(?:[^'\n]|'')*'"
# Protect quotes and comments before looking for the command, and preserve offsets.
_DQ = r'"(?:[^"\n]|"")*"'
_SCAN = re.compile(rf"{_STRING}|{_DQ}|/\*[\s\S]*?\*/|//[^\n]*|%[^\n]*|\bsend_irfs_to_workspace\s*;", re.I)
_TOKEN = re.compile(
    rf"{_STRING}|{_DQ}|\.\.\.[ \t]*\r?\n|\s+|{_QUARTER}|{_IDENT}|{_NUMBER}|[][().,;={{}}:+*/-]"
)
_OPTS = {
    "report": {"fileName", "title", "showDate", "showOutput", "compiler", "orientation"},
    "addPage": {"title", "titleFormat", "footnote"},
    "addSection": {"cols", "height"},
    "addGraph": {
        "data", "seriesToUse", "title", "ylabel", "xlabel",
        "showGrid", "showLegend", "legendLocation",
        "yTickLabelPrecision", "yTickLabelZeroFill",
        "showZeroLine", "zeroLine", "zeroLineColor",
        "lineStyle", "lineColor", "lineWidth",
        "xrange", "yrange", "shade", "writeCSV",
    },
    "addVspace": {"number", "hline"},
    "addTable": {"range", "precision", "title", "vlineAfter", "showVlines", "showHlines"},
    "addSeries": {
        "data", "graphLineColor", "graphLineStyle", "graphLineWidth",
        "graphShowInLegend", "graphLegendName", "tableShowMarkers", "tableAlignRight",
    },
}


@dataclass
class _SeriesSpec:
    """Linear combination of workspace IRFs anchored at a quarterly start date."""
    terms: tuple[tuple[float, str], ...]
    constant: float
    start: pd.Period


@dataclass
class _Page:
    titles: tuple[str, ...]
    formats: tuple[str, ...]
    sections: list[tuple[int, list[dict[str, Any]]]] = field(default_factory=list)


@dataclass(frozen=True)
class IRFReport(_TabularResultMixin):
    """Portable PDF, dated IRFs and exact, unrounded table values in page order."""
    pdf: bytes
    series: dict[str, pd.Series]
    tables: tuple[pd.DataFrame, ...]
    pages: int

    def save(self, path: Path | str) -> None:
        """Write the rendered PDF only to a destination selected by the caller."""
        Path(path).write_bytes(self.pdf)


def split_report(text):
    """Split only at an active send_irfs_to_workspace command, never inside comments."""
    def mask(found):
        if found[0].startswith(("%", "//", "/*")):
            return re.sub(r"[^\n]", " ", found[0])
        return found[0]

    masked = _SCAN.sub(mask, text)
    for m in _SCAN.finditer(masked):
        if (m[0].lower().startswith("send_irfs_to_workspace")
                and masked[:m.start()].rstrip().endswith(";")):
            return text[:m.start()], masked[m.start():]
    return text, ""


def _quarter(token):
    if not re.fullmatch(_QUARTER, token):
        raise ValueError("Expected a quarterly date like 2014Q3")
    return pd.Period(token.upper(), freq="Q")


def _literal(s):
    if re.fullmatch(_STRING, s):
        return s[1:-1].replace("''", "'")
    if re.fullmatch(_DQ, s):
        return s[1:-1].replace('""', '"')
    raise ValueError("Expected a quoted report label")


def _is_quoted(s):
    return bool(re.fullmatch(_STRING, s) or re.fullmatch(_DQ, s))


def _display(value, precision):
    return str(Decimal(str(value)).quantize(Decimal(1).scaleb(-precision), rounding=ROUND_HALF_UP))


def check_irf_names(variables, shocks):
    names = {f"{v}_{e}" for v in variables for e in shocks}
    if len(names) != len(variables)*len(shocks):
        raise ValueError("Ambiguous IRF names from variable and shock identifiers")
    return names


class ReportPlan:
    """Compile a small grammar. No MATLAB workspace, host calls or TeX evaluation."""

    def __init__(self, tail, command, variables, shocks):
        # In MATLAB, a bare newline without comma or '...' inside [...] is vertical
        # concatenation [a; b], whereas [a,\n b] or [a ...\n b] is horizontal.
        if re.search(r"\[\s*\w+[ \t]*\r?\n\s*dseries\s*\(", tail):
            raise ValueError("Expected horizontal concatenation of quarterly series")
        self.tokens = []
        pos = 0
        for m in _TOKEN.finditer(tail):
            if m.start() != pos or len(self.tokens) > 24000:
                raise ValueError(f"Unsupported report syntax at offset {pos}")
            pos = m.end()
            if not m[0].isspace() and not m[0].startswith("..."):
                self.tokens.append(m[0])
        if pos != len(tail):
            raise ValueError(f"Unsupported report syntax at offset {pos}")
        self.i = 0
        self.take("send_irfs_to_workspace")
        self.take(";")
        workspace = check_irf_names(variables, shocks)
        keys = {f"{v}_{e}" for v in command.variables or variables for e in shocks}
        horizon = command.effective_options["irf"]
        if not isinstance(horizon, int) or horizon <= 0:
            raise ValueError("Report needs stoch_simul with positive irf")
        self.horizon = horizon
        self.series: dict[str, _SeriesSpec] = {}
        self.pages: list[_Page] = []
        groups = set()
        while True:
            group = self.ident()
            if group in workspace or group in {"report", "dseries"}:
                raise ValueError("Report assignment shadows a workspace IRF")
            self.take("=")
            if self.peek() == "report":
                if group in groups:
                    raise ValueError("Report and dseries names must be distinct")
                self.pop()  # report
                self.options("report")
                break
            if self.peek() == "dseries":
                if group in groups:
                    raise ValueError("Duplicate dseries")
                groups.add(group)
                self.pop()  # dseries
                self.take("(")
                if self.peek() == ")":
                    self.take(")", ";")
                else:
                    spec, name = self._parse_dseries_args(keys)
                    self.take(")", ";")
                    label = f"{group}.{name}"
                    if label in self.series or not re.fullmatch(_IDENT, name):
                        raise ValueError(f"Invalid or duplicate IRF binding {label}")
                    self.series[label] = spec
                continue
            self.take("[")
            if self.peek() == "dseries":
                if group in groups:
                    raise ValueError("Duplicate dseries")
                groups.add(group)
            else:
                if group not in groups:
                    raise ValueError(f"Unknown dseries group {group}")
                self.take(group)
            while self.peek() != "]":
                if self.peek() == ",":
                    self.pop()
                self.take("dseries", "(")
                spec, name = self._parse_dseries_args(keys)
                self.take(")")
                label = f"{group}.{name}"
                if label in self.series or not re.fullmatch(_IDENT, name):
                    raise ValueError(f"Invalid or duplicate IRF binding {label}")
                self.series[label] = spec
            self.take("]", ";")

        while True:
            self.take(group)
            if self.peek() == "." and self.i + 1 < len(self.tokens) and self.tokens[self.i + 1] == "write":
                self.take(".", "write", "(", ")", ";", group, ".", "compile", "(", ")", ";")
                if self.i != len(self.tokens):
                    raise ValueError("Unsupported commands after report.compile()")
                break
            if self.peek() == ".":
                self.take(".")
            else:
                self.take("=", group, ".")
            method = self.pop()
            opts = self.options(method)
            if method == "addPage":
                titles = opts.get("title", ())
                titles = (titles,) if isinstance(titles, str) else titles
                formats = opts.get("titleFormat", ("",) * len(titles))
                formats = (formats,) if isinstance(formats, str) else formats
                if (len(self.pages) >= 32 or len(titles) > 4 or len(titles) != len(formats)
                        or any(f not in {"", r"\Large\bfseries", r"\large\bfseries", r"\bfseries"} for f in formats)):
                    raise ValueError("Unsupported page count, title or titleFormat")
                self.pages.append(_Page(titles, formats))
            elif not self.pages:
                raise ValueError("addPage must precede report content")
            elif method == "addSection":
                self.pages[-1].sections.append((opts.get("cols", 1), []))
            else:
                if not self.pages[-1].sections:
                    raise ValueError("addSection must precede report content")
                columns, content = self.pages[-1].sections[-1]
                if method == "addSeries":
                    if not content:
                        raise ValueError("addSeries needs an active table or graph")
                    active = content[-1]
                    if "range" in active:
                        a, b = active["range"]
                        start = self.series[opts["data"]].start
                        if a < start or b >= start + horizon:
                            raise ValueError("Table range outside the IRF horizon")
                        if opts["data"].split(".")[1] in {k.split(".")[1] for k in active["keys"]}:
                            raise ValueError("Duplicate table series name")
                        active["keys"].append(opts["data"])
                    elif active.get("kind") == "addGraph":
                        active.setdefault("extra_series", []).append(opts["data"])
                    else:
                        raise ValueError("addSeries needs an active table or graph")
                elif method == "addTable":
                    if columns != 1 or "range" not in opts:
                        raise ValueError("Table requires one column and an explicit date range")
                    content.append(dict(opts, keys=[]))
                else:
                    if method == "addGraph" and "data" not in opts:
                        raise ValueError("addGraph requires data")
                    content.append(dict(opts, kind=method))
        if not self.pages:
            raise ValueError("Missing report page")
        for page in self.pages:
            if not page.sections or any(not items for _, items in page.sections):
                raise ValueError("Empty report page or section")
            for _, items in page.sections:
                for item in items:
                    if "range" in item and not 1 <= len(item["keys"]) <= 10:
                        raise ValueError("Expected one to ten table series")

    def _parse_number(self) -> float:
        sign = 1.0
        if self.peek() in ("+", "-"):
            if self.pop() == "-":
                sign = -1.0
        tok = self.pop()
        if not re.fullmatch(_NUMBER, tok):
            raise ValueError(f"Expected numeric literal in report, got {tok!r}")
        return sign * float(tok)

    def _parse_irf_expr(self, keys: set[str]) -> tuple[tuple[tuple[float, str], ...], float]:
        """Parse affine scalar IRF combinations such as ``x_u``, ``100*x_u`` or ``x_u - y_u``."""
        terms: list[tuple[float, str]] = []
        constant = 0.0
        first = True
        while True:
            sign = 1.0
            if not first:
                if self.peek() not in ("+", "-"):
                    break
                if self.pop() == "-":
                    sign = -1.0
            elif self.peek() in ("+", "-"):
                if self.pop() == "-":
                    sign = -1.0
            first = False
            scale = sign
            key_name: str | None = None
            if re.fullmatch(_NUMBER, self.peek()):
                scale *= float(self.pop())
                if self.peek() == "*":
                    self.pop()
                    key_name = self.ident()
            else:
                key_name = self.ident()
            while self.peek() in ("*", "/"):
                op = self.pop()
                denom = self._parse_number()
                if op == "*":
                    scale *= denom
                else:
                    if denom == 0.0:
                        raise ValueError("Division by zero in dseries IRF expression")
                    scale /= denom
            if key_name is not None:
                if key_name not in keys:
                    raise ValueError(f"Unknown workspace IRF {key_name!r}")
                terms.append((scale, key_name))
            else:
                constant += scale
        if not terms:
            raise ValueError("dseries expression must reference at least one IRF")
        return tuple(terms), constant

    def _parse_dseries_args(self, keys: set[str]) -> tuple[_SeriesSpec, str]:
        terms, constant = self._parse_irf_expr(keys)
        self.take(",")
        start = _quarter(self.pop())
        if self.peek() == ",":
            self.take(",")
            name = _literal(self.pop())
        elif len(terms) == 1 and terms[0][0] == 1.0 and constant == 0.0:
            name = terms[0][1]
        else:
            raise ValueError("Scaled dseries expression requires an explicit series label")
        return _SeriesSpec(terms, constant, start), name

    def peek(self):
        if self.i >= len(self.tokens):
            raise ValueError("Unexpected end of report")
        return self.tokens[self.i]

    def pop(self):
        s = self.peek()
        self.i += 1
        return s

    def ident(self):
        s = self.pop()
        if not re.fullmatch(_IDENT, s):
            raise ValueError("Expected report identifier")
        return s

    def take(self, *expected):
        for word in expected:
            if self.pop() != word:
                raise ValueError(f"Expected {word!r} in report")

    def options(self, method):
        if method not in _OPTS:
            raise ValueError(f"Unsupported report method {method!r}")
        opts: dict[str, Any] = {}
        self.take("(")
        while self.peek() != ")":
            if opts:
                self.take(",")
            key = _literal(self.pop())
            if key not in _OPTS[method] or key in opts:
                raise ValueError(f"Unknown or duplicate option {key!r} in {method}")
            self.take(",")
            if key == "data":
                grp = self.ident()
                if self.peek() == ".":
                    self.take(".")
                    ref = grp + "." + self.ident()
                    if ref not in self.series:
                        raise ValueError(f"Unknown dseries {ref}")
                    opts[key] = ref
                else:
                    matched = [k for k in self.series if k.startswith(grp + ".")]
                    if not matched:
                        raise ValueError(f"Unknown dseries {grp}")
                    opts[key] = matched[0]
                    opts.setdefault("_group_series", matched)
            elif key in {"range", "xrange", "shade"}:
                if _is_quoted(self.peek()) and ":" in _literal(self.peek()):
                    q_left, q_right = _literal(self.pop()).split(":", 1)
                    a, b = _quarter(q_left.strip()), _quarter(q_right.strip())
                else:
                    a = _quarter(self.pop())
                    self.take(":")
                    b = _quarter(self.pop())
                if b < a or (key == "range" and b.ordinal - a.ordinal >= 24):
                    raise ValueError("Expected an ordered quarterly range")
                opts[key] = (a, b)
            elif key == "yrange":
                self.take("[")
                lo = self._parse_number()
                if self.peek() == ",":
                    self.pop()
                hi = self._parse_number()
                self.take("]")
                if not hi > lo:
                    raise ValueError("Expected ordered yrange [ymin, ymax]")
                opts[key] = (lo, hi)
            elif key in {"title", "titleFormat", "seriesToUse"}:
                if self.peek() == "{":
                    self.take("{")
                    labels = [_literal(self.pop())]
                    while self.peek() in (",", ";"):
                        self.pop()
                        labels.append(_literal(self.pop()))
                    self.take("}")
                    opts[key] = tuple(labels)
                elif key in {"title", "titleFormat"} and _is_quoted(self.peek()):
                    if key == "titleFormat" and method == "addPage":
                        opts[key] = _literal(self.pop())
                    elif key == "title":
                        opts[key] = _literal(self.pop())
                    else:
                        raise ValueError("Expected a title format list")
                else:
                    raise ValueError(f"Expected a quoted string or cell list for {key}")
            elif key in {
                "zeroLineColor", "lineColor", "graphLineColor",
                "lineStyle", "graphLineStyle", "ylabel", "xlabel",
                "legendLocation", "fileName", "compiler", "orientation", "footnote",
            }:
                val = _literal(self.pop())
                if key == "zeroLineColor" and val not in {"red", "blue", "black", "green", "gray"}:
                    raise ValueError("Unsupported zero line color")
                opts[key] = val
            elif key in {
                "showGrid", "showZeroLine", "zeroLine", "yTickLabelZeroFill",
                "showLegend", "writeCSV", "showDate", "showOutput",
                "showVlines", "showHlines", "graphShowInLegend",
                "tableShowMarkers", "tableAlignRight",
            }:
                flag = self.pop()
                if flag not in {"true", "false"}:
                    raise ValueError(f"Expected boolean for {key}")
                opts["showZeroLine" if key == "zeroLine" else key] = flag == "true"
            elif key in {"lineWidth", "graphLineWidth", "height"}:
                val_num = self._parse_number()
                if val_num <= 0 or val_num > 20:
                    raise ValueError(f"Unsupported value of {key}")
                opts[key] = val_num
            else:
                val = self.pop()
                if not val.isdigit() or not (1 if key == "cols" else 0) <= int(val) <= (4 if key == "cols" else 10):
                    raise ValueError(f"Unsupported value of {key}")
                opts[key] = int(val)
        self.take(")", ";")
        if "seriesToUse" in opts and "_group_series" in opts:
            grp_prefix = opts["data"].split(".")[0]
            chosen = [f"{grp_prefix}.{name}" for name in opts["seriesToUse"]]
            if any(c not in self.series for c in chosen):
                raise ValueError("Unknown series in seriesToUse")
            opts["data"] = chosen[0]
            if len(chosen) > 1:
                opts["extra_series"] = chosen[1:]
        opts.pop("_group_series", None)
        if method in ("addGraph", "addSeries") and "data" not in opts:
            raise ValueError(f"{method} requires data")
        return opts

    def render(self, irfs) -> IRFReport:
        import numpy as np
        import matplotlib as mpl
        from matplotlib.backends.backend_pdf import PdfPages
        from matplotlib.figure import Figure
        from matplotlib.transforms import Bbox

        # Python exposes impact through horizon inclusive. Dynare's dseries
        # contains exactly irf observations, beginning with the impact.
        series: dict[str, pd.Series] = {}
        for label, spec in self.series.items():
            acc = np.full(self.horizon, spec.constant, dtype=float)
            for scale, key in spec.terms:
                acc = acc + scale * irfs[key].iloc[:self.horizon].to_numpy(copy=True)
            series[label] = pd.Series(
                acc,
                index=pd.period_range(spec.start, periods=self.horizon, freq="Q"),
                name=label.split(".")[1],
            )
        out = BytesIO()
        tables = []
        with mpl.rc_context({"text.usetex": False, "text.parse_math": False}), \
                PdfPages(out, metadata={"CreationDate": None, "ModDate": None}) as pdf:
            for page in self.pages:
                rows = []
                for ncols, items in page.sections:
                    graphs: list[dict[str, Any]] = []
                    for item in items:
                        if item.get("kind") == "addGraph":
                            graphs.append(item)
                            if len(graphs) == ncols:
                                rows.append((2.25, ncols, graphs))
                                graphs = []
                        else:
                            if graphs:
                                rows.append((2.25, ncols, graphs))
                                graphs = []
                            if "range" in item:
                                a, b = item["range"]
                                height = 0.6 + 0.23*(b.ordinal - a.ordinal + 1)
                            else:
                                height = 0.13*item.get("number", 1)
                            rows.append((height, 1, [item]))
                    if graphs:
                        rows.append((2.25, ncols, graphs))
                header = 0.38*len(page.titles) + 0.28
                height = sum(h for h, _, _ in rows) + header + 0.25
                if height > 60:
                    raise ValueError("Report page exceeds 60 inches")
                fig = Figure(figsize=(9, height))
                for i, (title, fmt) in enumerate(zip(page.titles, page.formats)):
                    fig.text(0.5, 1-(0.3 + 0.38*i)/height, title, ha="center", va="center",
                             size=16 if "Large" in fmt else 13, weight="bold" if fmt else "normal")
                top = height - header
                for h, n, cells in rows:
                    top -= h
                    for j, cell in enumerate(cells):
                        if "range" in cell:
                            a, b = cell["range"]
                            frame = pd.concat([series[key].loc[a:b] for key in cell["keys"]], axis=1)
                            tables.append(frame)
                            ax = fig.add_axes((0.07, top/height, 0.9, h/height))
                            ax.set_axis_off()
                            precision = cell.get("precision", 1)
                            tab = ax.table(cellText=[[_display(x, precision) for x in row]
                                                     for row in frame.to_numpy()],
                                           colLabels=list(frame.columns), rowLabels=frame.index.astype(str),
                                           cellLoc="right", bbox=Bbox.from_bounds(0.06, 0.02, 0.94, 0.96))
                            tab.auto_set_font_size(True)
                        elif cell["kind"] == "addGraph":
                            ax = fig.add_axes(((j+0.19)/n, (top+0.4)/height, 0.74/n, (h-0.78)/height))
                            grp_extra = [k for k in cell.get("_group_series", ()) if k != cell["data"]]
                            extra = [series[k] for k in [*grp_extra, *cell.get("extra_series", ())]]
                            _graph(ax, series[cell["data"]], cell, extra=extra)
                pdf.savefig(fig)
                fig.clear()
        return IRFReport(out.getvalue(), series, tuple(tables), len(self.pages))


def _graph(ax, values, opts, extra=()):
    import numpy as np

    if "xrange" in opts:
        xa, xb = opts["xrange"]
        values = values.loc[xa:xb]
        extra = [s.loc[xa:xb] for s in extra]
    color = opts.get("lineColor", "#125579")
    lw = float(opts.get("lineWidth", 1.5))
    ls = opts.get("lineStyle", "-")
    if ls == "none":
        ls = "-"
    ax.plot(values.to_numpy(), color=color, lw=lw, ls=ls, label=values.name)
    for extra_series in extra:
        ax.plot(extra_series.to_numpy(), lw=lw, label=extra_series.name)
    if "yrange" in opts:
        ax.set_ylim(*opts["yrange"])
    if "ylabel" in opts:
        ax.set_ylabel(opts["ylabel"], size=8)
    if "xlabel" in opts:
        ax.set_xlabel(opts["xlabel"], size=8)
    if opts.get("showLegend") and extra:
        ax.legend(fontsize=7)
    ticks = np.linspace(0, max(len(values)-1, 0), min(max(len(values), 1), 4), dtype=int)
    if len(values):
        ax.set_xticks(ticks, values.index[ticks].astype(str), fontsize=8)
    ax.set_title(opts.get("title", values.name), fontsize=10)
    ax.grid(opts.get("showGrid", True))
    if opts.get("showZeroLine"):
        ax.axhline(0, color=opts.get("zeroLineColor", "black"), lw=0.75)
    if len(values):
        precision = opts.get("yTickLabelPrecision", 0)
        # A small IRF may otherwise print identical ticks after rounding.
        ticks = ax.get_yticks()
        step = ticks[1] - ticks[0] if len(ticks) > 1 else 1.0
        exponent = min(0, int(np.floor(np.log10(max(abs(step), 1e-30)))) + precision)
        if exponent and "ylabel" not in opts:
            ax.set_ylabel(f"×10^{exponent}", size=8)

        def label(x, pos):
            text = _display(x / 10.0**exponent, precision)
            if not opts.get("yTickLabelZeroFill", True) and "." in text:
                text = text.rstrip("0").rstrip(".")
            return "0" if text == "-0" else text
        ax.yaxis.set_major_formatter(label)
    ax.tick_params(axis="y", labelsize=8)
