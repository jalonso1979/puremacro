"""Initiative E7 (v7.4.0) verification suite: LatAm/Expectations Real-Time & MX/EU Subnational Panels.

Tests offline recorded-wire byte-to-tidy parsers, schema-drift canaries,
SQLite ``realtime_vintages`` persistence & fallback, ``.pmz`` cartridges
(``allow_pickle=False``), 32-state Mexican geographic centroids & accounting
identities, and Eurostat NUTS-2 regional GDP/labor/CDD-HDD panels.
"""
from __future__ import annotations

import gzip
import io
import json
import sqlite3
import urllib.error
from unittest.mock import patch
import zipfile

import numpy as np
import pandas as pd
import pytest

from puremacro import _cache_db, credentials
from puremacro.build_subnational_panel import (
    attach_structural_covariates,
    build_all,
    build_eurostat_nuts2_panel,
    build_mexico_state_panel,
    load_mx_state_centroids,
    validate_eurostat_nuts2_accounting,
    validate_mexico_state_accounting,
)
from puremacro.fetch.realtime import (
    SchemaDriftError,
    SchemaDriftWarning,
    VINTAGE_SEMANTICS,
    VintagePanel,
    available_providers,
    providers_for,
    resolve_series,
    validate_payload,
    vintage_catalog,
    vintage_panel,
)
from puremacro.fetch.realtime.banrep import (
    export_banrep_cartridge,
    fetch_banrep_panel,
    fetch_banrep_vintages,
    load_banrep_cartridge,
    parse_banrep_json,
    validate_banrep_payload,
)
from puremacro.fetch.realtime.banxico_expectations import (
    export_banxico_expectations_cartridge,
    fetch_banxico_expectations_panel,
    fetch_banxico_expectations_vintages,
    load_banxico_expectations_cartridge,
    parse_banxico_expectations_json,
    validate_banxico_expectations_payload,
)
from puremacro.fetch.realtime.bcb_focus import (
    export_bcb_focus_cartridge,
    fetch_bcb_focus_panel,
    fetch_bcb_focus_vintages,
    load_bcb_focus_cartridge,
    parse_bcb_focus_json,
    validate_bcb_focus_payload,
)
from puremacro.fetch.realtime.bcra import (
    export_bcra_cartridge,
    fetch_bcra_panel,
    fetch_bcra_vintages,
    load_bcra_cartridge,
    parse_bcra_json,
    validate_bcra_payload,
)
from puremacro.fetch.realtime.bcrp import (
    export_bcrp_cartridge,
    fetch_bcrp_panel,
    fetch_bcrp_vintages,
    load_bcrp_cartridge,
    parse_bcrp_json,
    parse_bcrp_period,
    validate_bcrp_payload,
)
from puremacro.fetch.subnational import (
    MX_STATE_CODES,
    parse_enoe_state_labor,
    parse_eurostat_nuts2_sdmx_csv,
    parse_imss_formal_employment,
    parse_inegi_itaee_json,
    parse_inegi_regional_cpi_json,
)


class _MockHTTPResponse:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _MockHTTPResponse:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


@pytest.fixture
def isolated_cache_db(tmp_path, monkeypatch):
    db_path = tmp_path / "e7_cache.db"
    monkeypatch.setenv("PUREMACRO_HTTP_CACHE_DIR", str(db_path))
    monkeypatch.delenv("PUREMACRO_NARRATIVE_TELEMETRY", raising=False)
    _cache_db.close_conn()
    yield db_path
    _cache_db.close_conn()


# ---------------------------------------------------------------------------
# Recorded wire fixtures for Colombia, Peru, Argentina & Expectations Vintages
# ---------------------------------------------------------------------------

BANREP_SUAMECA_HIGHCHARTS_BYTES = json.dumps({
    "idSerie": "TIP_INTERVENCION",
    "nombreSerie": "Tasa de intervención de política monetaria",
    "data": [
        [1735689600000, 9.50],   # 2025-01-01 UTC
        [1738368000000, 9.50],   # 2025-02-01 UTC
        [1740787200000, 9.25],   # 2025-03-01 UTC
    ],
}).encode("utf-8")

BANREP_SUAMECA_DATOS_BYTES = json.dumps({
    "idSerie": "ISE_TOTAL_SA",
    "datos": [
        {"fecha": "01/01/2025", "valor": "124.8"},
        {"fecha": "01/02/2025", "valor": "125.4"},
        {"fecha": "01/03/2025", "valor": "N/D"},
    ],
}).encode("utf-8")

BCRP_QUARTERLY_BYTES = json.dumps({
    "config": {
        "title": "Producto bruto interno (millones S/ 2007)",
        "series": [{"name": "PBI Global", "dec": "1"}],
    },
    "periods": [
        {"name": "T1.24", "values": ["141250.4"]},
        {"name": "T2.24", "values": ["143810.2"]},
        {"name": "T3.24", "values": ["145120.8"]},
        {"name": "T4.24", "values": ["n.d."]},
    ],
}).encode("utf-8")

BCRP_MONTHLY_LATIN1_BYTES = (
    '{"config":{"title":"Índice de Precios Lima"},"periods":['
    '{"name":"Ene.2025","values":["114.20"]},'
    '{"name":"Set.2025","values":["115.65"]},'
    '{"name":"Dic.25","values":["116.10"]}'
    "]}"
).encode("latin-1")

BCRA_V3_NESTED_BYTES = json.dumps({
    "status": 200,
    "results": [
        {
            "idVariable": 6,
            "detalle": [
                {"fecha": "2025-01-15", "valor": 32.0},
                {"fecha": "2025-02-15", "valor": 29.0},
                {"fecha": "2025-03-15", "valor": 29.0},
            ],
        }
    ],
}).encode("utf-8")

BCRA_V3_FLAT_BYTES = json.dumps({
    "status": 200,
    "results": [
        {"idVariable": 27, "fecha": "2025-01-31", "valor": 2.2},
        {"idVariable": 27, "fecha": "2025-02-28", "valor": 2.4},
    ],
}).encode("utf-8")

BCB_FOCUS_TRIMESTRAIS_BYTES = json.dumps({
    "@odata.context": "https://olinda.bcb.gov.br/olinda/servico/Expectativas/versao/v1/odata/$metadata#ExpectativasMercadoTrimestrais",
    "value": [
        {
            "Indicador": "PIB Total",
            "Data": "2025-01-10",
            "DataReferencia": "1/2025",
            "Media": 2.10,
            "Mediana": 2.05,
            "DesvioPadrao": 0.28,
            "numeroRespondentes": 82,
            "baseCalculo": 0,
        },
        {
            "Indicador": "PIB Total",
            "Data": "2025-01-10",
            "DataReferencia": "1/2025",
            "Media": 2.15,
            "Mediana": 2.12,
            "DesvioPadrao": 0.24,
            "numeroRespondentes": 41,
            "baseCalculo": 1,  # 5-day recalculation — filtered out by default base_calculo=0
        },
        {
            "Indicador": "PIB Total",
            "Data": "2025-02-14",
            "DataReferencia": "1/2025",
            "Media": 2.24,
            "Mediana": 2.20,
            "DesvioPadrao": 0.25,
            "numeroRespondentes": 86,
            "baseCalculo": 0,
        },
        {
            "Indicador": "PIB Total",
            "Data": "2025-03-14",
            "DataReferencia": "1/2025",
            "Media": 2.31,
            "Mediana": 2.28,
            "DesvioPadrao": 0.22,
            "numeroRespondentes": 88,
            "baseCalculo": 0,
        },
    ],
}).encode("utf-8")

BANXICO_EXPECTATIONS_BYTES = json.dumps({
    "bmx": {
        "series": [
            {
                "idSerie": "SR14102",
                "titulo": "Expectativas inflación general cierre año t (mediana)",
                "datos": [
                    {"fecha": "01/01/2025", "dato": "3.85"},
                    {"fecha": "01/02/2025", "dato": "3.90"},
                    {"fecha": "01/03/2025", "dato": "3.78"},
                    {"fecha": "01/04/2025", "dato": "N/E"},
                ],
            },
            {
                "idSerie": "SR14103",
                "titulo": "Expectativas inflación general cierre año t+1 (mediana)",
                "datos": [
                    {"fecha": "01/01/2025", "dato": "3.50"},
                    {"fecha": "01/02/2025", "dato": "3.52"},
                    {"fecha": "01/03/2025", "dato": "3.48"},
                ],
            },
        ]
    }
}).encode("utf-8")


# ---------------------------------------------------------------------------
# 1. Catalog, Semantics & Offline Recorded-Wire Parser Tests
# ---------------------------------------------------------------------------

def test_e7_providers_and_semantics_registered():
    provs = set(available_providers())
    expected = {"banrep", "bcrp", "bcra", "bcb_focus", "banxico_expectations"}
    assert expected <= provs
    for p in expected:
        assert p in VINTAGE_SEMANTICS and len(VINTAGE_SEMANTICS[p]) > 30

    assert "banrep" in providers_for("COL", "gdp_real")
    assert "banrep" in providers_for("COL", "ise")
    assert "bcrp" in providers_for("PER", "gdp_real")
    assert "bcrp" in providers_for("PER", "pbi_mensual")
    assert "bcra" in providers_for("ARG", "policy_rate")
    assert "bcra" in providers_for("ARG", "emae")
    assert "bcb_focus" in providers_for("BRA", "gdp_real")
    assert "banxico_expectations" in providers_for("MEX", "cpi")

    cat = vintage_catalog()
    assert expected <= set(cat["provider"])
    assert resolve_series("bcrp", "PER", "gdp_real") == "PN02507AQ"
    assert resolve_series("bcra", "ARG", "policy_rate") == "6"


def test_parse_banrep_both_suameca_envelopes():
    df_hc = parse_banrep_json(BANREP_SUAMECA_HIGHCHARTS_BYTES, vintage_date="2025-04-01")
    assert list(df_hc.columns) == ["date", "vintage", "value"]
    assert df_hc["value"].tolist() == [9.50, 9.50, 9.25]
    assert df_hc["date"].tolist() == [
        pd.Timestamp("2025-01-01"),
        pd.Timestamp("2025-02-01"),
        pd.Timestamp("2025-03-01"),
    ]

    df_datos = parse_banrep_json(BANREP_SUAMECA_DATOS_BYTES, vintage_date="2025-04-01")
    assert len(df_datos) == 2
    assert df_datos["value"].tolist() == [124.8, 125.4]


def test_parse_bcrp_spanish_periods_and_latin1():
    assert parse_bcrp_period("T1.24") == pd.Timestamp("2024-01-01")
    assert parse_bcrp_period("T3.2025") == pd.Timestamp("2025-07-01")
    assert parse_bcrp_period("Set.2025") == pd.Timestamp("2025-09-01")
    assert parse_bcrp_period("15.Set.25") == pd.Timestamp("2025-09-15")

    df_q = parse_bcrp_json(BCRP_QUARTERLY_BYTES, vintage_date="2025-04-10")
    assert len(df_q) == 3  # n.d. dropped silently
    assert df_q["value"].tolist() == [141250.4, 143810.2, 145120.8]
    assert df_q["date"].tolist() == [
        pd.Timestamp("2024-01-01"),
        pd.Timestamp("2024-04-01"),
        pd.Timestamp("2024-07-01"),
    ]

    df_m = parse_bcrp_json(BCRP_MONTHLY_LATIN1_BYTES, vintage_date="2026-01-10")
    assert df_m["date"].tolist() == [
        pd.Timestamp("2025-01-01"),
        pd.Timestamp("2025-09-01"),
        pd.Timestamp("2025-12-01"),
    ]
    assert df_m["value"].tolist() == [114.20, 115.65, 116.10]


def test_parse_bcra_nested_and_flat_v3():
    df_nested = parse_bcra_json(BCRA_V3_NESTED_BYTES, vintage_date="2025-04-01")
    assert df_nested["value"].tolist() == [32.0, 29.0, 29.0]
    assert df_nested["date"].iloc[0] == pd.Timestamp("2025-01-15")

    df_flat = parse_bcra_json(BCRA_V3_FLAT_BYTES, vintage_date="2025-04-01")
    assert df_flat["value"].tolist() == [2.2, 2.4]


def test_parse_bcb_focus_historical_vintages_and_revisions():
    df = parse_bcb_focus_json(BCB_FOCUS_TRIMESTRAIS_BYTES, series_id="Trimestrais:PIB Total")
    # 3 distinct historical survey vintages for 2025Q1 (baseCalculo=1 duplicate excluded)
    assert len(df) == 3
    assert set(df["date"]) == {pd.Timestamp("2025-01-01")}
    assert df["vintage"].tolist() == [
        pd.Timestamp("2025-01-10"),
        pd.Timestamp("2025-02-14"),
        pd.Timestamp("2025-03-14"),
    ]
    assert df["value"].tolist() == [2.05, 2.20, 2.28]

    df_mean = parse_bcb_focus_json(
        BCB_FOCUS_TRIMESTRAIS_BYTES, series_id="Trimestrais:PIB Total", stat="Media",
    )
    assert df_mean["value"].tolist() == [2.10, 2.24, 2.31]


def test_parse_banxico_expectations_historical_vintages():
    df = parse_banxico_expectations_json(BANXICO_EXPECTATIONS_BYTES, freq="M")
    # 3 monthly vintages for target 2025-12-01 + 3 monthly vintages for target 2026-12-01
    assert len(df) == 6
    targets = sorted(df["date"].unique())
    assert targets == [pd.Timestamp("2025-12-01"), pd.Timestamp("2026-12-01")]
    t2025 = df[df["date"] == pd.Timestamp("2025-12-01")].sort_values("vintage")
    assert t2025["value"].tolist() == [3.85, 3.90, 3.78]


# ---------------------------------------------------------------------------
# 2. Schema Canaries, SQLite Persistence, Offline Fallback & .pmz Cartridges
# ---------------------------------------------------------------------------

def test_e7_schema_canaries_detect_drift(isolated_cache_db):
    assert validate_banrep_payload(BANREP_SUAMECA_HIGHCHARTS_BYTES) == (True, "")
    assert validate_bcrp_payload(BCRP_QUARTERLY_BYTES) == (True, "")
    assert validate_bcra_payload(BCRA_V3_NESTED_BYTES) == (True, "")
    assert validate_bcb_focus_payload(BCB_FOCUS_TRIMESTRAIS_BYTES) == (True, "")
    assert validate_banxico_expectations_payload(BANXICO_EXPECTATIONS_BYTES) == (True, "")

    drifted = [
        ("banrep", {"unexpected_key": []}),
        ("bcrp", {"periods": [{"name": "NOT_A_PERIOD", "values": ["1.0"]}]}),
        ("bcra", {"status": 500, "errorMessages": ["Backend outage"]}),
        ("bcb_focus", {"value": [{"Indicador": "IPCA", "Data": "10/01/2025", "DataReferencia": "01/2025", "Mediana": 0.5}]}),
        ("banxico_expectations", {"bmx": {"series": [{"datos": [{"fecha": "bad-date", "dato": "3.5"}]}]}}),
    ]
    for prov, bad_payload in drifted:
        with pytest.raises(SchemaDriftError, match=f"Schema drift detected for {prov}"):
            validate_payload(prov, bad_payload, on_drift="raise")
        with pytest.warns(SchemaDriftWarning):
            ok, _ = validate_payload(prov, bad_payload, on_drift="warn")
        assert ok is False

    events = _cache_db.get_conn().execute(
        "SELECT DISTINCT source, outcome FROM connector_events WHERE outcome='schema_drift'"
    ).fetchall()
    recorded_sources = {r[0] for r in events}
    assert {"banrep", "bcrp", "bcra", "bcb_focus", "banxico_expectations"} <= recorded_sources


def test_e7_sqlite_persistence_fallback_and_pmz_cartridges(isolated_cache_db, tmp_path, monkeypatch):
    monkeypatch.setenv("BANXICO_API_KEY", "mock_bmx_token")

    # 1. Colombia BanRep fetch -> SQLite -> offline fallback -> .pmz
    with patch("urllib.request.urlopen", return_value=_MockHTTPResponse(BANREP_SUAMECA_HIGHCHARTS_BYTES)):
        p_col = fetch_banrep_panel(["COL"], ["policy_rate"])
    assert p_col.countries == ["COL"] and len(p_col) == 3
    with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("offline")):
        with pytest.warns(UserWarning, match="falling back to cached vintages"):
            fb_col = fetch_banrep_vintages("TIP_INTERVENCION")
    assert len(fb_col) == 3

    # 2. Peru BCRP fetch -> vintage_panel -> .pmz
    with patch("urllib.request.urlopen", return_value=_MockHTTPResponse(BCRP_QUARTERLY_BYTES)):
        p_per = vintage_panel(["PER"], series="gdp_real", providers="bcrp", freq="Q", drop_unadjusted=False)
    assert p_per.countries == ["PER"] and len(p_per) == 3

    # 3. Argentina BCRA fetch -> .pmz
    with patch("urllib.request.urlopen", return_value=_MockHTTPResponse(BCRA_V3_NESTED_BYTES)):
        p_arg = fetch_bcra_panel(["ARG"], ["policy_rate"])
    assert p_arg.countries == ["ARG"] and len(p_arg) == 3

    # 4. Brazil BCB Focus historical expectations -> multi-vintage coverage on first fetch!
    with patch("urllib.request.urlopen", return_value=_MockHTTPResponse(BCB_FOCUS_TRIMESTRAIS_BYTES)):
        p_focus = fetch_bcb_focus_panel(["BRA"], ["gdp_real"])
    assert int(p_focus.coverage().loc[0, "n_vintages"]) == 3
    assert p_focus.as_of("2025-01-15").loc[("BRA", pd.Timestamp("2025-01-01")), "gdp_real"] == 2.05
    assert p_focus.as_of("2025-03-20").loc[("BRA", pd.Timestamp("2025-01-01")), "gdp_real"] == 2.28

    # 5. Mexico Banxico Expectations -> multi-vintage coverage on first fetch + missing-token cache fallback!
    with patch("urllib.request.urlopen", return_value=_MockHTTPResponse(BANXICO_EXPECTATIONS_BYTES)):
        p_bmx_exp = fetch_banxico_expectations_panel(["MEX"], ["cpi"])
    assert int(p_bmx_exp.coverage().loc[0, "n_vintages"]) == 3
    monkeypatch.delenv("BANXICO_API_KEY", raising=False)
    monkeypatch.setenv("PUREMACRO_CREDENTIALS_FILE", str(tmp_path / "no_creds.toml"))
    monkeypatch.setattr(credentials, "_CONFIG_CACHE", None)
    cached_exp = fetch_banxico_expectations_vintages("SR14102,SR14103")
    assert len(cached_exp) == 6

    # Verify .pmz cartridge export/import and allow_pickle=False for all 5 providers
    exporters = [
        ("banrep.pmz", p_col, export_banrep_cartridge, load_banrep_cartridge),
        ("bcrp.pmz", p_per, export_bcrp_cartridge, load_bcrp_cartridge),
        ("bcra.pmz", p_arg, export_bcra_cartridge, load_bcra_cartridge),
        ("bcb_focus.pmz", p_focus, export_bcb_focus_cartridge, load_bcb_focus_cartridge),
        ("banxico_exp.pmz", p_bmx_exp, export_banxico_expectations_cartridge, load_banxico_expectations_cartridge),
    ]
    for fname, panel_obj, exporter, loader in exporters:
        pmz_path = exporter(panel_obj, tmp_path / fname, vintage="2026-12-25")
        assert pmz_path.is_file()
        with zipfile.ZipFile(pmz_path) as zf:
            for member in zf.namelist():
                if member.endswith(".npz"):
                    with np.load(io.BytesIO(zf.read(member)), allow_pickle=False):
                        pass
        reloaded = loader(pmz_path, verify=True)
        assert isinstance(reloaded, VintagePanel)
        assert len(reloaded) == len(panel_obj)
        pd.testing.assert_frame_equal(reloaded.df, panel_obj.df)


# ---------------------------------------------------------------------------
# 3. 32-State Mexico Centroids, Panel Builder & Accounting Identity Tests
# ---------------------------------------------------------------------------

def test_mx_state_centroids_32_states_and_symmetric_neighbors():
    geo = load_mx_state_centroids()
    assert len(geo) == 32
    assert tuple(geo["state_inegi"]) == MX_STATE_CODES
    assert geo["state"].nunique() == 32
    assert geo["iso_3166_2"].nunique() == 32
    assert (geo["lat"].between(14.0, 33.0)).all()
    assert (geo["lon"].between(-118.0, -86.0)).all()
    assert (geo["area_km2"] > 1000.0).all()
    assert (geo["n_municipios"] >= 5).all()

    # Exact symmetry of the land-border adjacency graph across all 32 states
    adj = {
        row["state"]: set(str(row["neighbors"]).split())
        for _, row in geo.iterrows()
    }
    assert set(adj) == set(geo["state"])
    for st_a, nbrs in adj.items():
        assert len(nbrs) >= 1, f"{st_a} has no neighbors"
        assert st_a not in nbrs, f"{st_a} lists itself as neighbor"
        for st_b in nbrs:
            assert st_b in adj, f"Unknown neighbor code {st_b} on {st_a}"
            assert st_a in adj[st_b], f"Asymmetric border: {st_b} in {st_a}, but {st_a} not in {st_b}"


def test_build_mexico_state_panel_32_states_and_national_accounting(tmp_path):
    geo = load_mx_state_centroids()
    dates = [pd.Timestamp("2025-01-01"), pd.Timestamp("2025-04-01")]

    # 1. Recorded INEGI BIE ITAEE JSON across all 32 states
    itaee_series = []
    weights = {}
    for idx, code in enumerate(MX_STATE_CODES, start=1):
        weights[code] = float(idx)
        itaee_series.append({
            "INDICADOR": f"ITAEE_{code}",
            "COBER_GEO": f"070000{code}",
            "OBSERVATIONS": [
                {"TIME_PERIOD": "2025/01", "OBS_VALUE": f"{100.0 + 0.5 * idx:.2f}"},
                {"TIME_PERIOD": "2025/02", "OBS_VALUE": f"{101.0 + 0.5 * idx:.2f}"},
            ],
        })
    itaee_bytes = json.dumps({"Series": itaee_series}).encode("utf-8")

    # 2. IMSS formal employment & daily wage CSV bytes
    imss_lines = ["cve_entidad,fecha,puestos_trabajo,sbc"]
    for idx, code in enumerate(MX_STATE_CODES, start=1):
        for t_idx, dt in enumerate(dates):
            emp = 150000 + 10000 * idx + 1000 * t_idx
            wage = 520.0 + 4.5 * idx + 5.0 * t_idx
            imss_lines.append(f"{code},{dt.strftime('%Y-%m-%d')},{emp},{wage:.2f}")
    imss_bytes = "\n".join(imss_lines).encode("utf-8")

    # 3. ENOE micro-extract classified via puremacro.labor_flows_enoe.assign_labor_status
    enoe_micro_rows = []
    for idx, code in enumerate(MX_STATE_CODES, start=1):
        for dt in dates:
            enoe_micro_rows.extend([
                {"ENT": code, "date": dt, "CLASE2": 1, "P3J": 1, "FAC_TRI": 80000.0 + 1000.0 * idx},
                {"ENT": code, "date": dt, "CLASE2": 1, "P3J": 2, "FAC_TRI": 95000.0 + 1000.0 * idx},
                {"ENT": code, "date": dt, "CLASE2": 2, "P3J": 2, "FAC_TRI": 7000.0 + 50.0 * idx},
                {"ENT": code, "date": dt, "CLASE2": 3, "P3J": 2, "FAC_TRI": 60000.0 + 500.0 * idx},
            ])
    enoe_micro_df = pd.DataFrame(enoe_micro_rows)

    # 4. Regional CPI table (7 Banxico regions broadcast to 32 states)
    regions = sorted(geo["region_banxico"].unique())
    cpi_rows = [
        {"region_banxico": r, "date": dt, "cpi_regional": 134.0 + 0.4 * r_i + (0.8 if dt.month == 4 else 0.0)}
        for r_i, r in enumerate(regions)
        for dt in dates
    ]

    # Exact national totals for regional-to-national accounting check
    imss_parsed = parse_imss_formal_employment(imss_bytes)
    enoe_parsed = parse_enoe_state_labor(enoe_micro_df)
    itaee_parsed = parse_inegi_itaee_json(itaee_bytes)
    w_total = sum(weights.values())
    nat_rows = []
    for dt in dates:
        it_dt = itaee_parsed[itaee_parsed["date"] == dt]
        w_itaee = sum(weights[r.state_inegi] * r.itaee for r in it_dt.itertuples()) / w_total
        nat_rows.append({
            "date": dt,
            "emp_imss_formal": imss_parsed.loc[imss_parsed["date"] == dt, "emp_imss_formal"].sum(),
            "lf_enoe": enoe_parsed.loc[enoe_parsed["date"] == dt, "lf_enoe"].sum(),
            "emp_enoe": enoe_parsed.loc[enoe_parsed["date"] == dt, "emp_enoe"].sum(),
            "itaee": w_itaee,
        })
    national_df = pd.DataFrame(nat_rows)

    pmz_out = tmp_path / "mx_panel.pmz"
    panel = build_mexico_state_panel(
        itaee=itaee_bytes,
        imss=imss_bytes,
        enoe=enoe_micro_df,
        regional_cpi=pd.DataFrame(cpi_rows),
        national_df=national_df,
        state_itaee_weights=weights,
        save_cartridge_path=pmz_out,
        strict_accounting=True,
    )
    assert len(panel) == 64  # 32 states x 2 quarters
    assert panel["state_inegi"].nunique() == 32
    assert panel.attrs["accounting"]["passed"] is True
    assert panel.attrs["accounting"]["max_lf_identity_gap"] < 1e-12
    assert panel.attrs["accounting"]["max_formality_identity_gap"] < 1e-12
    assert panel.attrs["accounting"]["max_national_emp_rel_gap"] < 1e-12
    assert panel.attrs["accounting"]["max_national_itaee_rel_gap"] < 1e-12
    for req_col in ("lat", "lon", "neighbors", "log_itaee", "log_emp_imss_formal", "cpi_regional"):
        assert req_col in panel.columns and panel[req_col].notna().all()

    # Reload offline from .pmz cartridge (allow_pickle=False)
    reloaded = build_mexico_state_panel(cartridge_path=pmz_out, national_df=national_df, state_itaee_weights=weights)
    assert len(reloaded) == 64 and reloaded.attrs["accounting"].passed is True

    # Tampered national benchmark triggers strict_accounting failure
    bad_nat = national_df.copy()
    bad_nat["emp_imss_formal"] *= 1.15
    bad_rep = validate_mexico_state_accounting(panel, national_df=bad_nat, tol=1e-4)
    assert bad_rep.passed is False and bad_rep.max_national_emp_rel_gap > 0.10


# ---------------------------------------------------------------------------
# 4. Eurostat NUTS-2 Regional Panel Builder & Accounting Tests
# ---------------------------------------------------------------------------

def test_build_eurostat_nuts2_panel_sdmx_gzip_and_degree_days(tmp_path):
    # Gzipped Eurostat SDMX-CSV 2.1 with NUTS-2 regions + 2-letter country totals (DE, ES)
    gdp_csv = (
        "DATAFLOW,freq,unit,geo,TIME_PERIOD,OBS_VALUE\n"
        "ESTAT:NAMA_10R_2GDP(1.0),A,MIO_EUR,DE,2024,500000.0\n"
        "ESTAT:NAMA_10R_2GDP(1.0),A,MIO_EUR,DE11,2024,280000.0\n"
        "ESTAT:NAMA_10R_2GDP(1.0),A,MIO_EUR,DE21,2024,220000.0\n"
        "ESTAT:NAMA_10R_2GDP(1.0),A,MIO_EUR,DEZZ,2024,999.0\n"  # Extra-regio excluded
        "ESTAT:NAMA_10R_2GDP(1.0),A,MIO_EUR,ES,2024,350000.0\n"
        "ESTAT:NAMA_10R_2GDP(1.0),A,MIO_EUR,ES30,2024,200000.0\n"
        "ESTAT:NAMA_10R_2GDP(1.0),A,MIO_EUR,ES51,2024,150000.0\n"
        "ESTAT:NAMA_10R_2GDP(1.0),A,PPS_EU27_2020,DE11,2024,265000.0\n"
        "ESTAT:NAMA_10R_2GDP(1.0),A,PPS_EU27_2020,DE21,2024,210000.0\n"
        "ESTAT:NAMA_10R_2GDP(1.0),A,PPS_EU27_2020,ES30,2024,215000.0\n"
        "ESTAT:NAMA_10R_2GDP(1.0),A,PPS_EU27_2020,ES51,2024,160000.0\n"
    )
    gdp_gz = gzip.compress(gdp_csv.encode("utf-8"))

    labor_df = pd.DataFrame([
        {"nuts2": "DE11", "year": 2024, "emp_ths": 2100.0, "une_ths": 80.0},
        {"nuts2": "DE21", "year": 2024, "emp_ths": 2600.0, "une_ths": 90.0},
        {"nuts2": "ES30", "year": 2024, "emp_ths": 3300.0, "une_ths": 330.0},
        {"nuts2": "ES51", "year": 2024, "emp_ths": 3600.0, "une_ths": 340.0},
    ])

    # Monthly temperatures across 12 months -> compute_annual_cdd_hdd
    temp_rows = []
    for reg, summer_peak, winter_low in [("DE11", 21.0, 2.0), ("DE21", 20.0, 1.0), ("ES30", 27.0, 6.0), ("ES51", 25.0, 9.0)]:
        for m in range(1, 13):
            temp_c = winter_low + (summer_peak - winter_low) * np.sin(np.pi * (m - 1) / 11.0)
            temp_rows.append({"nuts2": reg, "year": 2024, "month": m, "temp_c": float(temp_c)})

    pmz_nuts = tmp_path / "eu_nuts2.pmz"
    panel_eu = build_eurostat_nuts2_panel(
        gdp_raw=gdp_gz,
        labor_raw=labor_df,
        monthly_temperatures=pd.DataFrame(temp_rows),
        save_cartridge_path=pmz_nuts,
        strict_accounting=True,
    )
    assert sorted(panel_eu["nuts2"].unique()) == ["DE11", "DE21", "ES30", "ES51"]
    assert panel_eu.attrs["accounting"]["passed"] is True
    assert panel_eu.attrs["accounting"]["max_national_gdp_rel_gap"] < 1e-12
    assert panel_eu.attrs["accounting"]["max_lf_identity_gap"] < 1e-12
    # Spanish regions have higher CDD than German regions; German regions have higher HDD
    es30 = panel_eu[panel_eu["nuts2"] == "ES30"].iloc[0]
    de21 = panel_eu[panel_eu["nuts2"] == "DE21"].iloc[0]
    assert es30["cdd"] > de21["cdd"] and de21["hdd"] > es30["hdd"]

    reloaded_eu = build_eurostat_nuts2_panel(cartridge_path=pmz_nuts)
    assert len(reloaded_eu) == 4 and reloaded_eu.attrs["accounting"]["passed"] is True

    # US backward-compatibility exports on build_subnational_panel remain intact
    assert callable(build_all) and callable(attach_structural_covariates)
    rep_eu = validate_eurostat_nuts2_accounting(reloaded_eu)
    assert rep_eu.passed is True
    parsed_direct = parse_eurostat_nuts2_sdmx_csv(gdp_gz, value_name="gdp_mio_eur", unit_filter="MIO_EUR")
    assert len(parsed_direct) == 4
    parsed_cpi = parse_inegi_regional_cpi_json(
        pd.DataFrame([{"state_inegi": "09", "date": "2025-01-01", "cpi_regional": 136.5}])
    )
    assert parsed_cpi.loc[0, "state_inegi"] == "09"
