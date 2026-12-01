"""Build the two curated inputs of T01_A: the series dictionary and the country registry.

    python scripts/construir_t01_series.py [--stage DIR] [--dry-run]

Writes, in notebooks/data_curso/:

* ``t01_series.csv`` -- one row per (freq, variable) that any block of T01_A puts
  into the annual, quarterly, monthly or commodities panels, AFTER the course
  names of T01_A §1.2 (``NAMES``, the ``_real`` drop and the ``_nsa`` rule).
  Columns: freq, variable, concept, units, kind, aggregation, sa, family,
  needed_by, file, desc_en, desc_es.
* ``t01_countries.csv`` -- the registry: the World Bank's 217 economies plus
  Taiwan (kind ``economy``), the World Bank aggregates (``aggregate``), the
  historical entities some providers still publish (``historical``) and the
  territories outside the World Bank list (``territory``). Columns: code, name,
  iso2, region, income_group, kind, in_Y, in_Q, in_M (the last three start
  False; the freeze cell of T01_A fills them).

Input: one pickled frame per block (``<block>.pkl``, the fetcher's output for
the call in the notebook) and its ``attrs`` (``<block>.attrs.json``). By default
they are read from the frozen blocks themselves (``data_curso/t01_blocks/``,
long CSV + ``.meta.json``) when no ``--stage`` directory is given.

This is a one-off builder. After it runs, ``t01_series.csv`` is an INPUT of the
notebook: a fetcher that starts returning a new variable makes ``load_block``
raise until the variable gets a row here. ``NAMES``, ``CODE_FIX`` and the two
rules (drop volumes, ``_nsa`` for unadjusted rows under an adjusted name) are a
copy of T01_A cell 8 and must stay in step with it.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

MAV = Path(__file__).resolve().parents[1]
DATA = MAV / "notebooks" / "data_curso"

# ---------------------------------------------------------------------------
# Copy of T01_A §1.2: fetcher name -> course name, per block, where they differ.
# A deflator follows its flow (``va_info_defl`` -> ``va_ict_defl``).
# ---------------------------------------------------------------------------
_ILO = {"emp": "emp_lfs", "une": "unemp", "emp_ees": "emp_ees_lfs", "emp_self": "emp_self_lfs",
        "hours": "hours_week_lfs"}
_ESTAT = {"pop": "population", "va_info": "va_ict", "va_realestate": "va_realest",
          "va_business": "va_prof", "inv_corp": "inv_nfc", "inv_fin": "inv_fc"}
_IMF_NA = {"cons_hh": "cons_hh_only", "cons_priv": "cons_hh"}
_BIS = {"xr_usd": "fx_usd", "xr_usd_eop": "fx_usd_eop"}
NAMES = {
    "y_wdi": {"pop": "population", "gdp_usd_real": "gdp_real", "lf": "lf_model",
              "urate": "urate_model", "urate_nat": "urate", "epop": "epop_model", "epop_nat": "epop",
              "lfpr": "prate_model", "lfpr_nat": "prate", "lfpr_1564": "prate_1564_model",
              "va_ind": "va_ind_constr"},
    "y_oecd_ana": {"pop": "population", "k_net_gov": "k_gov_net", "discrepancy_exp": "stat_disc",
                   "inv_corp": "inv_nfc", "inv_fin": "inv_fc"},
    "y_eurostat_na": _ESTAT,
    "y_imf_nea": _IMF_NA,
    "y_imf_icsd": {"k_gov": "k_gov_pim", "k_priv": "k_priv_pim", "k_pubpriv": "k_pubpriv_pim",
                   "gdp_ppp": "gdp_ppp2017", "inv_gov_ppp": "inv_gov_ppp2017",
                   "inv_priv_ppp": "inv_priv_ppp2017", "k_gov_ppp": "k_gov_pim_ppp2017",
                   "k_priv_ppp": "k_priv_pim_ppp2017", "k_gov_gdp": "k_gov_pim_gdp",
                   "k_priv_gdp": "k_priv_pim_gdp"},
    "y_ilo": {**_ILO, "emp_model": "emp_lfs_model", "emp_self_model": "emp_self_lfs_model",
              "hours_model": "hours_week_lfs_model"},
    "y_maddison": {"gdppc": "gdp_pc_maddison", "pop": "population_maddison"},
    "q_oecd_pop": {"pop": "population"},
    "q_eurostat_na": _ESTAT,
    "q_eurostat_vac": {"jvr": "vrate"},
    "q_ilo": {**_ILO, "une": "unemp_nsa"},     # quarterly ILO counts are unadjusted: the name says so
    "q_imf_nea": _IMF_NA,
    "q_bis": _BIS,
    "m_oecd_stes": {"emp": "emp_lfs", "rate_10y": "yield_10y", "reer_cpi": "reer"},
    "m_eurostat": {"cpi": "hicp", "cpi_food": "hicp_food", "cpi_energy": "hicp_energy",
                   "cpi_core": "hicp_core", "cpi_xenergy": "hicp_xenergy"},
    "m_bis": _BIS,
    "m_imf": {"ip_sa": "ip", "emp": "emp_lfs", "mm_rate": "rate_mm", "tbill_rate": "rate_tbill",
              "bond_yield": "yield_gov", "discount_rate": "rate_discount",
              "deposit_rate": "rate_deposit", "lending_rate": "rate_lending"},
}
# Provider codes puremacro keeps as published; the registry uses the World Bank's.
CODE_FIX = {"KOS": "XKX", "CHA": "CHI", "RKS": "XKX"}
NSA_WORDS = ("NSA", "none", "False")
SA_WORDS = ("SA", "SCA", "oecd", "puremacro", "mixed", "True")
# Blocks whose meta carries no per-series flag; the call fixes the adjustment.
BLOCK_SA = {"q_oecd_qna": "SA", "q_eurostat_vac": "SA"}

PANEL_BLOCKS = ["y_wdi", "y_oecd_ana", "y_eurostat_na", "y_imf_nea", "y_imf_icsd", "y_ilo", "y_maddison",
                "q_oecd_qna", "q_oecd_gfcf_sector", "q_oecd_pop", "q_oecd_lfs", "q_oecd_vac",
                "q_eurostat_na", "q_eurostat_vac", "q_ilo", "q_imf_nea", "q_bis",
                "m_oecd_stes", "m_oecd_lfs", "m_oecd_vac", "m_eurostat", "m_bis", "m_imf",
                "m_rates", "m_stocks", "m_commodities"]

# What B and C already read (T01_A cell 8), and what T01_B-new needs.
CONTRACT = {
    "Y": {"gdp_real": "C", "population": "C", "gdp_pc_ppp": "C"},
    "Q": {**{v: "B,C" for c in ["gdp", "cons_hh", "inv", "capform"] for v in (c, c + "_defl")},
          **{v: "B" for c in ["cons_gov", "exports", "imports"] for v in (c, c + "_defl")},
          "hours_factor": "B", "hours": "C", "urate": "C", "comp_emp": "C", "va_total": "C",
          "emp": "C", "emp_employees": "C", "inv_equip_defl": "C", "inv_struct_defl": "C"},
    "M": {"ip": "B", "urate": "B"},
}
T01B_NEW = {"cons_dur", "cons_semidur", "cons_nondur", "cons_serv", "inv_gov", "inv_priv", "k_net",
            "k_gov_net", "k_gov_pim", "k_priv_pim", "comp_emp", "mixed_income", "surplus_mixed",
            "emp_selfemp", "emp_self_lfs", "informal_rate", "cons_dur_defl", "inv_gov_gdp"}
RULE = {"flow": "sum", "stock": "last"}
FILES = {"Y": "t01_annual.csv.gz", "Q": "t01_quarterly.csv.gz", "M": "t01_monthly.csv.gz"}

# Rows no block carries: hours_factor comes from qna_meta, the rest are computed after the splice.
EXTRA_ROWS = [
    {"freq": "Q", "variable": "hours_factor", "concept": "qna_meta hours_scale",
     "units": "multiplicative correction to raw hours", "kind": "ratio", "sa": "—", "family": "labour_accounts",
     "desc_en": "Factor puremacro applied to the published hours (1 = none; CHL, CRI publish another time base)",
     "desc_es": "Factor que puremacro aplicó a las horas publicadas (1 = ninguno; CHL y CRI publican en otra base temporal)"},
    {"freq": "Q", "variable": "hours_week", "concept": "hours*1e6/(emp*1e3)/13",
     "units": "hours per worker per week", "kind": "derived", "sa": "SA", "family": "labour_accounts",
     "desc_en": "Average weekly hours per person employed, hours / emp / 13 (same source)",
     "desc_es": "Horas semanales por ocupado, horas / ocupados / 13 (misma fuente)"},
    {"freq": "Q", "variable": "self_emp_share", "concept": "emp_selfemp/emp",
     "units": "fraction of employment", "kind": "derived", "sa": "SA", "family": "labour_accounts",
     "desc_en": "Self-employed as a fraction of total employment, national accounts (same source)",
     "desc_es": "Cuenta propia como fracción del empleo total, cuentas nacionales (misma fuente)"},
    {"freq": "Q", "variable": "theta", "concept": "vrate/urate",
     "units": "vacancy-rate / unemployment-rate ratio", "kind": "derived", "sa": "SA", "family": "labour_survey",
     "desc_en": "Labour-market tightness, vacancy rate over unemployment rate",
     "desc_es": "Estrechez del mercado laboral: tasa de vacantes entre tasa de paro"},
]


# ---------------------------------------------------------------------------
# The same three steps load_block applies (T01_A §1.2)
# ---------------------------------------------------------------------------
def course_name(v: str, names: dict) -> str:
    if v in names:
        return names[v]
    if v.endswith("_defl") and v[:-5] in names:
        return names[v[:-5]] + "_defl"
    return v


def nsa_name(v: str) -> str:
    """The unadjusted twin of a name: gdp -> gdp_nsa, gdp_defl -> gdp_nsa_defl."""
    return v[:-5] + "_nsa_defl" if v.endswith("_defl") else v + "_nsa"


def sa_flags(d: pd.DataFrame, attrs: dict, block: str) -> pd.Series:
    """'SA', 'NSA' or '' per row, from the block's per-series meta (fetcher names)."""
    by_pair, by_var = {}, {}
    for m in attrs.get("meta", ()) or ():
        if not isinstance(m, dict) or "sa" not in m:
            continue
        v = m.get("variable", m.get("concept"))
        word = str(m["sa"])
        flag = "NSA" if word in NSA_WORDS else "SA" if word in SA_WORDS else ""
        if v is None:
            continue
        if m.get("code") is None:
            by_var[v] = flag
        else:
            by_pair[(m["code"], v)] = flag
    # A deflator carries the adjustment of its flow.
    for (c, v), flag in list(by_pair.items()):
        by_pair.setdefault((c, v + "_defl"), flag)
    for v, flag in list(by_var.items()):
        by_var.setdefault(v + "_defl", flag)
    out = pd.Series(BLOCK_SA.get(block, ""), index=d.index, dtype=object)
    if by_var:
        hit = d.variable.map(by_var)
        out = hit.where(hit.notna(), out)
    if by_pair:
        keys = pd.Series(list(zip(d.code, d.variable)), index=d.index)
        hit = keys.map(by_pair)
        out = hit.where(hit.notna(), out)
    return out.fillna("")


def as_long(frame: pd.DataFrame) -> pd.DataFrame:
    from puremacro.fetch.longpanel import to_long
    if "variable" in frame.columns:
        return frame
    if "code" in frame.columns:
        frame = frame.set_index(["code", "date"])
    return to_long(frame)


def load_stage(stage: Path, block: str) -> tuple[pd.DataFrame, dict]:
    pkl, js = stage / f"{block}.pkl", stage / f"{block}.attrs.json"
    if pkl.is_file():
        frame = pd.read_pickle(pkl)
        attrs = json.loads(js.read_text()) if js.is_file() else {}
        return as_long(frame), attrs
    csv, side = stage / f"{block}.csv.gz", stage / f"{block}.meta.json"
    frame = pd.read_csv(csv, keep_default_na=False, na_values=[""], parse_dates=["date"])
    attrs = json.loads(side.read_text()) if side.is_file() else {}
    return frame, attrs


# ---------------------------------------------------------------------------
# Curation: units, kind, family, concept and the two descriptions
# ---------------------------------------------------------------------------
LCU = "millions of national currency, current prices"
DEFL = "index, reference year = 100 (per country, see provenance.ref_year)"
IDX = "index, reference period = 100 (per source, see provenance.ref_year)"
THS = "thousands of persons"

UNITS = [  # (regex on the course name, units); first match wins. Frequency-specific rows come first.
    (r"^hours_factor$", "multiplicative correction to raw hours"),
    (r"^(selfemp|vulnerable|employees|employers|family)_share$", "percent of total employment"),
    (r"^emp_share_", "percent of total employment"),
    (r"_defl$", DEFL),
    (r"^k_.*_(gdp)$", "percent of GDP, constant prices"),          # ICSD *_Q_POGDP_PT
    (r"^(inv_gov|inv_priv)_gdp$", "percent of GDP, constant prices"),
    (r"_ppp2017$", "millions of constant 2017 international $"),
    (r"^k_", "millions of national currency, current prices, end of year"),
    (r"^gdp_real$", "millions of constant 2015 US$"),
    (r"^cfc_usd$", "millions of current US$"),
    (r"^credit_usd$", "millions of US$"),
    (r"^credit$", "millions of national currency"),
    (r"^gdp_ppp$", "millions of constant 2021 international $"),
    (r"^gdp_pc_ppp$", "constant 2021 international $ per person"),
    (r"^gdp_pc_maddison$", "constant 2011 international $ per person"),
    (r"^(ppp|ppp_cons)$", "national currency per international $"),
    (r"^(fx|fx_alt|fx_usd|fx_usd_eop)(_nsa)?$", "national currency per US$"),
    (r"^hours(_employees|_selfemp)?(_agri|_public)?(_nsa)?$", "millions of hours"),
    (r"^hours_week_lfs", "hours per week per employed person"),
    (r"^vacancies", "thousands of vacant posts"),
    (r"^(population|population_maddison|pop_\d+|pop_65up|emp|emp_.*|unemp.*|lf.*|wap.*|vacancies.*|reg_unemp.*)$", THS),
    (r"^(urate|urate_.*)$", "percent of labour force"),
    (r"^(prate|epop)(_model|_nsa)?$", "percent of working-age population (15+)"),
    (r"^(prate|epop)_1564(_model|_nsa)?$", "percent of population aged 15-64"),
    (r"^vrate", "percent of occupied and vacant posts"),
    (r"^informal_rate", "percent of employment"),
    (r"^(selfemp|vulnerable|employees|employers|family)_share$", "percent of total employment"),
    (r"^emp_share_", "percent of total employment"),
    (r"^labour_share$", "percent of GDP"),
    (r"^(credit_gdp|credit_bank_gdp|credit_hh_gdp|credit_nfc_gdp|credit_gov_gdp|credit_trend|credit_priv|credit_priv_banks)$", "percent of GDP"),
    (r"^credit_gap$", "percentage points of GDP"),
    (r"^dsr", "percent of income"),
    (r"^cpi_infl$", "percent"),
    (r"^policy_rate$", "percent per annum, end of period"),            # BIS: last value of the period
    (r"^(rate_|yield_|policy_rate)", "percent per annum"),
    (r"^commodity_index_", "index, 2010 = 100"),
    (r"^commodity_", None),   # the Pink Sheet's own unit, e.g. $/bbl
    (r"^(stock_idx|stock_idx_avg)$", "index points (local index)"),
    (r"^(bci|cci|cli)$", "index, long-run average = 100"),
    (r"^(cpi|cpi_.*|hicp.*|ip|ip_.*|retail_vol.*|share_price|neer.*|reer.*|house_price.*|m1|m3)$", IDX),
    (r".*", LCU),
]

KIND_RULES = [  # (regex, kind); first match wins
    (r"^(hours_week|self_emp_share|theta)$", "derived"),
    (r"_share$|^emp_share_", "ratio"),
    (r"^hours_factor$", "ratio"),
    (r"_defl$", "deflator"),
    (r"^k_.*_gdp$", "ratio"),
    (r"^k_", "stock"),
    (r"^(credit|credit_usd)$", "stock"),
    (r"^(population|population_maddison|pop_\d+|pop_65up|emp|emp_.*|unemp.*|lf.*|wap.*|vacancies.*|reg_unemp.*)$", "count"),
    (r"^(urate|prate|epop|vrate|informal_rate|cpi_infl)", "rate"),
    (r"^(rate_|yield_|policy_rate)", "rate"),
    (r"^(gdp_pc_|hours_week_lfs|labour_share|.*_share$|credit_.*gdp$|credit_trend|credit_priv|credit_gap|dsr|inv_gov_gdp|inv_priv_gdp)", "ratio"),
    (r"^(ppp|ppp_cons|fx.*|commodity_.*|stock_idx.*|bci|cci|cli|cpi.*|hicp.*|ip.*|retail_vol.*|share_price|neer.*|reer.*|house_price.*|m1|m3)$", "index"),
    (r".*", "flow"),
]

FAMILY_RULES = [
    (r"^(hours_week|self_emp_share|hours_factor)$", "labour_accounts"),
    (r"_share$|^emp_share_", "labour_survey"),
    (r"^theta$", "labour_survey"),
    (r"^commodity_", "commodities"),
    (r"^(gdp_real|cfc_usd)$", "accounts_usd"),
    (r"(_ppp2017$|^gdp_ppp$|^gdp_pc_ppp$|^ppp|^gdp_pc_maddison$)", "ppp"),
    (r"^(population|population_maddison|pop_)", "population"),
    (r"^k_", "capital"),
    (r"^(emp|emp_employees|emp_selfemp|hours)(_agri|_public|_employees|_selfemp)*(_nc)?(_nsa)?$", "labour_accounts"),
    (r"^(emp_nc|emp_employees_nc|emp_selfemp_nc)(_nsa)?$", "labour_accounts"),
    (r"^(emp_lfs|emp_ees_lfs|emp_self_lfs|unemp|lf|wap|urate|prate|epop|vacancies|vrate|reg_unemp|hours_week_lfs|informal_rate|labour_share|.*_share)", "labour_survey"),
    (r"^(fx|neer|reer)", "fx"),
    (r"^(rate_|yield_|policy_rate)", "rates"),
    (r"^(credit|dsr|m1|m3)", "credit"),
    (r"^(cpi|hicp|house_price)", "prices"),
    (r"^(ip|retail_vol|bci|cci|cli)", "activity"),
    (r"^(share_price|stock_idx)", "markets"),
    (r".*", "accounts_lcu"),
]

CONCEPT = {  # SNA / survey code of the core names; the rest is read from the fetchers' meta
    "gdp": "B1GQ", "cons_hh": "P31_S14_S15", "cons_hh_only": "P3_S14", "cons_gov": "P3_S13", "cons": "P3",
    "inv": "P51G", "capform": "P5", "inventories": "P52", "exports": "P6", "imports": "P7",
    "stat_disc": "YA0", "discrepancy_inc": "YA2", "discrepancy_out": "YA1", "gdp_income": "B1GQ (income)",
    "gdp_output": "B1GQ (output)", "comp_emp": "D1", "surplus_mixed": "B2A3G", "surplus_gross": "B2G",
    "mixed_income": "B3G", "taxes_prod_imp": "D2", "subsidies": "D3", "taxes_prod_imp_net": "D2X3",
    "taxes_prod": "D21X31", "taxes_products": "D21", "subsidies_prod": "D31", "vat": "D211", "cfc": "P51C",
    "va_total": "B1G _T", "va_agri": "B1G A", "va_ind": "B1G BTE", "va_ind_constr": "B1G BTF", "va_mfg": "B1G C",
    "va_constr": "B1G F", "va_trade": "B1G GTI", "va_ict": "B1G J", "va_fin": "B1G K", "va_realest": "B1G L",
    "va_prof": "B1G M_N", "va_public": "B1G OTQ", "va_other": "B1G RTU", "va_services": "B1G GTU",
    "cons_dur": "P311_S14", "cons_semidur": "P312_S14", "cons_nondur": "P313_S14", "cons_serv": "P314_S14",
    "inv_dwell": "P51G N111G", "inv_struct": "P51G N112G", "inv_constr": "P51G N11KG", "inv_equip": "P51G N11MG",
    "inv_transp": "P51G N1131G", "inv_ict": "P51G N1132G", "inv_othmach": "P51G N11OG", "inv_bio": "P51G N115G",
    "inv_ipp": "P51G N117G", "inv_gov": "P51G S13", "inv_nfc": "P51G S11", "inv_fc": "P51G S12",
    "inv_hh": "P51G S14(_S15)", "inv_priv": "P51G S1 less S13", "k_net": "N11N", "k_gross": "N11G",
    "k_gov_net": "N11N S13", "k_dwell": "N111N", "k_struct": "N112N", "k_equip": "N11MN", "k_ipp": "N117N",
    "emp": "EMP (domestic, national accounts)", "emp_employees": "SAL (domestic)", "emp_selfemp": "SELF (domestic)",
    "hours": "EMP hours worked", "hours_employees": "SAL hours worked", "hours_selfemp": "SELF hours worked",
    "population": "POP", "urate": "UNE_LF_M / UR", "emp_lfs": "EMP (LFS)", "lf": "LF (LFS)",
    "gdp_pc_maddison": "gdppc (Maddison 2023)", "population_maddison": "pop (Maddison 2023)",
    "chainlink_disc": "B1GQ less the sum of its chained components", "vrate": "JVR (jvs_q_nace2, B-S)",
}

DESC = {  # course stem -> (English, Spanish)
    "gdp": ("Gross domestic product", "Producto interno bruto"),
    "cons_hh": ("Final consumption of households and NPISH", "Consumo final de los hogares y las ISFLSH"),
    "cons_hh_only": ("Final consumption of households only (no NPISH)", "Consumo final sólo de los hogares (sin ISFLSH)"),
    "cons_gov": ("General government final consumption", "Consumo final del gobierno general"),
    "cons": ("Final consumption expenditure, all sectors", "Gasto de consumo final, todos los sectores"),
    "inv": ("Gross fixed capital formation, whole economy (S1)", "Formación bruta de capital fijo, toda la economía (S1)"),
    "capform": ("Gross capital formation (GFCF + inventories + valuables)", "Formación bruta de capital (FBCF + existencias + objetos valiosos)"),
    "inventories": ("Changes in inventories", "Variación de existencias"),
    "exports": ("Exports of goods and services", "Exportaciones de bienes y servicios"),
    "imports": ("Imports of goods and services", "Importaciones de bienes y servicios"),
    "stat_disc": ("Statistical discrepancy, expenditure approach", "Discrepancia estadística, enfoque del gasto"),
    "discrepancy_inc": ("Statistical discrepancy, income approach", "Discrepancia estadística, enfoque del ingreso"),
    "discrepancy_out": ("Statistical discrepancy, output approach", "Discrepancia estadística, enfoque de la producción"),
    "chainlink_disc": ("Chain-linking discrepancy (GDP less the sum of its components)", "Discrepancia de encadenamiento (PIB menos la suma de sus componentes)"),
    "gdp_income": ("GDP as the income table publishes it", "PIB tal como lo publica el cuadro de ingresos"),
    "gdp_output": ("GDP as the output table publishes it", "PIB tal como lo publica el cuadro de producción"),
    "comp_emp": ("Compensation of employees", "Remuneración de los asalariados"),
    "surplus_mixed": ("Gross operating surplus and mixed income", "Excedente bruto de explotación e ingreso mixto"),
    "surplus_gross": ("Gross operating surplus", "Excedente bruto de explotación"),
    "mixed_income": ("Gross mixed income", "Ingreso mixto bruto"),
    "taxes_prod_imp": ("Taxes on production and imports", "Impuestos sobre la producción y las importaciones"),
    "subsidies": ("Subsidies (positive; they enter negatively)", "Subvenciones (en positivo; entran restando)"),
    "taxes_prod_imp_net": ("Taxes less subsidies on production and imports", "Impuestos menos subvenciones sobre la producción y las importaciones"),
    "taxes_prod": ("Taxes less subsidies on products", "Impuestos menos subvenciones sobre los productos"),
    "taxes_products": ("Taxes on products, gross of subsidies", "Impuestos sobre los productos, sin restar subvenciones"),
    "subsidies_prod": ("Subsidies on products", "Subvenciones a los productos"),
    "vat": ("Value added type taxes", "Impuestos del tipo valor agregado"),
    "cfc": ("Consumption of fixed capital", "Consumo de capital fijo"),
    "va_total": ("Gross value added, all activities", "Valor agregado bruto, todas las actividades"),
    "va_agri": ("Gross value added, agriculture, forestry and fishing", "Valor agregado bruto, agricultura, silvicultura y pesca"),
    "va_ind": ("Gross value added, industry except construction (B-E)", "Valor agregado bruto, industria sin construcción (B-E)"),
    "va_ind_constr": ("Gross value added, industry including construction (B-F)", "Valor agregado bruto, industria con construcción (B-F)"),
    "va_mfg": ("Gross value added, manufacturing (inside industry)", "Valor agregado bruto, manufacturas (dentro de la industria)"),
    "va_constr": ("Gross value added, construction", "Valor agregado bruto, construcción"),
    "va_trade": ("Gross value added, trade, transport, accommodation and food (G-I)", "Valor agregado bruto, comercio, transporte, alojamiento y comidas (G-I)"),
    "va_ict": ("Gross value added, information and communication", "Valor agregado bruto, información y comunicaciones"),
    "va_fin": ("Gross value added, financial and insurance activities", "Valor agregado bruto, actividades financieras y de seguros"),
    "va_realest": ("Gross value added, real estate activities", "Valor agregado bruto, actividades inmobiliarias"),
    "va_prof": ("Gross value added, professional, scientific and administrative (M-N)", "Valor agregado bruto, actividades profesionales, científicas y administrativas (M-N)"),
    "va_public": ("Gross value added, public administration, education and health (O-Q)", "Valor agregado bruto, administración pública, educación y salud (O-Q)"),
    "va_other": ("Gross value added, other services (R-U)", "Valor agregado bruto, otros servicios (R-U)"),
    "va_services": ("Gross value added, all services (G-U)", "Valor agregado bruto, todos los servicios (G-U)"),
    "cons_dur": ("Household consumption of durable goods", "Consumo de los hogares en bienes duraderos"),
    "cons_semidur": ("Household consumption of semi-durable goods", "Consumo de los hogares en bienes semiduraderos"),
    "cons_nondur": ("Household consumption of non-durable goods", "Consumo de los hogares en bienes no duraderos"),
    "cons_serv": ("Household consumption of services", "Consumo de los hogares en servicios"),
    "inv_dwell": ("GFCF in dwellings", "FBCF en vivienda"),
    "inv_struct": ("GFCF in other buildings and structures", "FBCF en otros edificios y estructuras"),
    "inv_constr": ("GFCF in construction (dwellings and other structures)", "FBCF en construcción (vivienda y otras estructuras)"),
    "inv_equip": ("GFCF in machinery and equipment and weapons systems", "FBCF en maquinaria, equipo y sistemas de armamento"),
    "inv_transp": ("GFCF in transport equipment (inside equipment)", "FBCF en equipo de transporte (dentro del equipo)"),
    "inv_ict": ("GFCF in ICT equipment (inside equipment)", "FBCF en equipo de TIC (dentro del equipo)"),
    "inv_othmach": ("GFCF in other machinery and equipment (inside equipment)", "FBCF en otra maquinaria y equipo (dentro del equipo)"),
    "inv_bio": ("GFCF in cultivated biological resources", "FBCF en recursos biológicos cultivados"),
    "inv_ipp": ("GFCF in intellectual property products", "FBCF en productos de propiedad intelectual"),
    "inv_gov": ("GFCF of general government (public investment)", "FBCF del gobierno general (inversión pública)"),
    "inv_priv": ("GFCF of the private sector (whole economy less general government)", "FBCF del sector privado (toda la economía menos el gobierno general)"),
    "inv_nfc": ("GFCF of non-financial corporations", "FBCF de las sociedades no financieras"),
    "inv_fc": ("GFCF of financial corporations", "FBCF de las sociedades financieras"),
    "inv_hh": ("GFCF of households (and NPISH where not separated)", "FBCF de los hogares (y las ISFLSH donde no se separan)"),
    "inv_gov_gdp": ("General government GFCF, percent of GDP (IMF ICSD)", "FBCF del gobierno general, porcentaje del PIB (FMI, ICSD)"),
    "inv_priv_gdp": ("Private GFCF, percent of GDP (IMF ICSD)", "FBCF privada, porcentaje del PIB (FMI, ICSD)"),
    "k_net": ("Net fixed capital stock, end of year", "Acervo neto de capital fijo, fin de año"),
    "k_gross": ("Gross fixed capital stock, end of year", "Acervo bruto de capital fijo, fin de año"),
    "k_gov_net": ("Net fixed capital stock of general government (national balance sheet)", "Acervo neto de capital fijo del gobierno general (balance nacional)"),
    "k_dwell": ("Net capital stock, dwellings", "Acervo neto de capital, vivienda"),
    "k_struct": ("Net capital stock, other buildings and structures", "Acervo neto de capital, otros edificios y estructuras"),
    "k_equip": ("Net capital stock, machinery and equipment", "Acervo neto de capital, maquinaria y equipo"),
    "k_ipp": ("Net capital stock, intellectual property products", "Acervo neto de capital, productos de propiedad intelectual"),
    "k_gov_pim": ("General government capital stock, perpetual inventory (IMF ICSD)", "Acervo de capital del gobierno general, inventario perpetuo (FMI, ICSD)"),
    "k_priv_pim": ("Private capital stock, perpetual inventory (IMF ICSD)", "Acervo de capital privado, inventario perpetuo (FMI, ICSD)"),
    "k_pubpriv_pim": ("Public-private partnership capital stock (IMF ICSD)", "Acervo de capital de asociaciones público-privadas (FMI, ICSD)"),
    "k_gov_pim_gdp": ("General government capital stock, percent of GDP (IMF ICSD)", "Acervo de capital del gobierno general, porcentaje del PIB (FMI, ICSD)"),
    "k_priv_pim_gdp": ("Private capital stock, percent of GDP (IMF ICSD)", "Acervo de capital privado, porcentaje del PIB (FMI, ICSD)"),
    "emp": ("Employment, persons (domestic concept, national accounts)", "Ocupados, personas (concepto interior, cuentas nacionales)"),
    "emp_employees": ("Employees, persons (national accounts)", "Asalariados, personas (cuentas nacionales)"),
    "emp_selfemp": ("Self-employed, persons (national accounts)", "Trabajadores por cuenta propia, personas (cuentas nacionales)"),
    "emp_nc": ("Employment, persons (national concept)", "Ocupados, personas (concepto nacional)"),
    "emp_employees_nc": ("Employees, persons (national concept)", "Asalariados, personas (concepto nacional)"),
    "emp_selfemp_nc": ("Self-employed, persons (national concept)", "Cuenta propia, personas (concepto nacional)"),
    "hours": ("Hours worked by all persons employed", "Horas trabajadas por todos los ocupados"),
    "hours_employees": ("Hours worked by employees", "Horas trabajadas por los asalariados"),
    "hours_selfemp": ("Hours worked by the self-employed", "Horas trabajadas por la cuenta propia"),
    "population": ("Population", "Población"),
    "population_maddison": ("Population (Maddison Project)", "Población (Maddison Project)"),
    "pop_0014": ("Population aged 0-14", "Población de 0 a 14 años"),
    "pop_1564": ("Population aged 15-64", "Población de 15 a 64 años"),
    "pop_65up": ("Population aged 65 and above", "Población de 65 años y más"),
    "emp_lfs": ("Employed persons, labour force survey", "Ocupados, encuesta de fuerza de trabajo"),
    "emp_ees_lfs": ("Employees, labour force survey", "Asalariados, encuesta de fuerza de trabajo"),
    "emp_self_lfs": ("Self-employed, labour force survey", "Cuenta propia, encuesta de fuerza de trabajo"),
    "unemp": ("Unemployed persons, labour force survey", "Desocupados, encuesta de fuerza de trabajo"),
    "lf": ("Labour force, labour force survey", "Fuerza de trabajo, encuesta de fuerza de trabajo"),
    "wap": ("Working-age population (15+), labour force survey", "Población en edad de trabajar (15+), encuesta de fuerza de trabajo"),
    "wap_1564": ("Population aged 15-64, labour force survey", "Población de 15 a 64 años, encuesta de fuerza de trabajo"),
    "urate": ("Unemployment rate (15+; Eurostat 15-74)", "Tasa de desocupación (15+; Eurostat 15-74)"),
    "urate_1564": ("Unemployment rate, ages 15-64", "Tasa de desocupación, 15 a 64 años"),
    "prate": ("Labour force participation rate, 15+", "Tasa de participación, 15+"),
    "epop": ("Employment-to-population ratio, 15+", "Tasa de ocupación (ocupados sobre población), 15+"),
    "prate_1564": ("Labour force participation rate, ages 15-64", "Tasa de participación, 15 a 64 años"),
    "epop_1564": ("Employment-to-population ratio, ages 15-64", "Tasa de ocupación, 15 a 64 años"),
    "hours_week_lfs": ("Mean weekly hours actually worked per employed person, survey", "Horas semanales efectivas por ocupado, encuesta"),
    "informal_rate": ("Informal employment, percent of employment", "Empleo informal, porcentaje del empleo"),
    "labour_share": ("Labour income share, percent of GDP (ILO modelled, SDG 10.4.1)", "Participación del ingreso laboral, porcentaje del PIB (modelada por la OIT, ODS 10.4.1)"),
    "selfemp_share": ("Self-employed, percent of total employment (ILO modelled)", "Cuenta propia, porcentaje del empleo total (modelada por la OIT)"),
    "vulnerable_share": ("Vulnerable employment, percent of total employment (ILO modelled)", "Empleo vulnerable, porcentaje del empleo total (modelado por la OIT)"),
    "employees_share": ("Wage and salaried workers, percent of total employment (ILO modelled)", "Asalariados, porcentaje del empleo total (modelado por la OIT)"),
    "employers_share": ("Employers, percent of total employment (ILO modelled)", "Empleadores, porcentaje del empleo total (modelado por la OIT)"),
    "family_share": ("Contributing family workers, percent of total employment (ILO modelled)", "Trabajadores familiares auxiliares, porcentaje del empleo total (modelado por la OIT)"),
    "emp_share_agri": ("Employment in agriculture, percent of total (ILO modelled)", "Empleo en agricultura, porcentaje del total (modelado por la OIT)"),
    "emp_share_ind": ("Employment in industry, percent of total (ILO modelled)", "Empleo en industria, porcentaje del total (modelado por la OIT)"),
    "emp_share_services": ("Employment in services, percent of total (ILO modelled)", "Empleo en servicios, porcentaje del total (modelado por la OIT)"),
    "vacancies": ("Unfilled job vacancies, stock", "Vacantes sin cubrir, acervo"),
    "vacancies_new": ("New job vacancies notified during the period", "Vacantes nuevas notificadas en el período"),
    "reg_unemp": ("Registered unemployed", "Desocupados registrados"),
    "vrate": ("Job vacancy rate, industry and services (B-S/T)", "Tasa de vacantes, industria y servicios (B-S/T)"),
    "gdp_real": ("GDP, constant 2015 US$ (World Bank)", "PIB en dólares constantes de 2015 (Banco Mundial)"),
    "gdp_ppp": ("GDP, PPP, constant 2021 international $", "PIB a PPA, dólares internacionales constantes de 2021"),
    "gdp_pc_ppp": ("GDP per capita, PPP, constant 2021 international $", "PIB per cápita a PPA, dólares internacionales constantes de 2021"),
    "gdp_pc_maddison": ("GDP per capita, 2011 international $ (Maddison Project 2023)", "PIB per cápita, dólares internacionales de 2011 (Maddison Project 2023)"),
    "gdp_ppp2017": ("GDP, constant 2017 PPP international $ (IMF ICSD)", "PIB a PPA, dólares internacionales constantes de 2017 (FMI, ICSD)"),
    "ppp": ("PPP conversion factor, GDP", "Factor de conversión de PPA, PIB"),
    "ppp_cons": ("PPP conversion factor, household consumption", "Factor de conversión de PPA, consumo de los hogares"),
    "fx": ("Official exchange rate, period average", "Tipo de cambio oficial, promedio del período"),
    "fx_alt": ("World Bank alternative conversion factor", "Factor de conversión alternativo del Banco Mundial"),
    "fx_usd": ("Exchange rate, national currency per US$, period average", "Tipo de cambio, moneda nacional por dólar, promedio del período"),
    "fx_usd_eop": ("Exchange rate, national currency per US$, end of period", "Tipo de cambio, moneda nacional por dólar, fin de período"),
    "gni": ("Gross national income", "Ingreso nacional bruto"),
    "nfi_abroad": ("Net primary income from abroad", "Ingreso primario neto del exterior"),
    "saving_dom": ("Gross domestic saving", "Ahorro interno bruto"),
    "cfc_usd": ("Consumption of fixed capital, current US$", "Consumo de capital fijo, dólares corrientes"),
    "cpi": ("Consumer price index, all items", "Índice de precios al consumidor, general"),
    "cpi_infl": ("Consumer price inflation, annual percent", "Inflación al consumidor, porcentaje anual"),
    "cpi_food": ("CPI, food and non-alcoholic beverages", "IPC, alimentos y bebidas no alcohólicas"),
    "cpi_energy": ("CPI, energy (household energy and motor fuels)", "IPC, energía (del hogar y combustibles)"),
    "cpi_core": ("CPI excluding food and energy", "IPC sin alimentos ni energía"),
    "cpi_housing": ("CPI, housing, water, electricity, gas and other fuels", "IPC, vivienda, agua, electricidad, gas y otros combustibles"),
    "cpi_transport": ("CPI, transport", "IPC, transporte"),
    "hicp": ("Harmonised index of consumer prices, all items", "Índice armonizado de precios al consumidor, general"),
    "hicp_food": ("HICP, food and non-alcoholic beverages", "IAPC, alimentos y bebidas no alcohólicas"),
    "hicp_energy": ("HICP, energy", "IAPC, energía"),
    "hicp_core": ("HICP excluding energy, food, alcohol and tobacco", "IAPC sin energía, alimentos, alcohol ni tabaco"),
    "hicp_xenergy": ("HICP excluding energy", "IAPC sin energía"),
    "credit_priv": ("Domestic credit to the private sector, percent of GDP", "Crédito interno al sector privado, porcentaje del PIB"),
    "credit_priv_banks": ("Domestic credit to the private sector by banks, percent of GDP", "Crédito bancario al sector privado, porcentaje del PIB"),
    "credit_gdp": ("Credit to the private non-financial sector, percent of GDP (BIS)", "Crédito al sector privado no financiero, porcentaje del PIB (BPI)"),
    "credit": ("Credit to the private non-financial sector (BIS)", "Crédito al sector privado no financiero (BPI)"),
    "credit_usd": ("Credit to the private non-financial sector, US$ (BIS)", "Crédito al sector privado no financiero, dólares (BPI)"),
    "credit_bank_gdp": ("Bank credit to the private non-financial sector, percent of GDP", "Crédito bancario al sector privado no financiero, porcentaje del PIB"),
    "credit_hh_gdp": ("Credit to households, percent of GDP", "Crédito a los hogares, porcentaje del PIB"),
    "credit_nfc_gdp": ("Credit to non-financial corporations, percent of GDP", "Crédito a las sociedades no financieras, porcentaje del PIB"),
    "credit_gov_gdp": ("Credit to general government, percent of GDP", "Crédito al gobierno general, porcentaje del PIB"),
    "credit_gap": ("Credit-to-GDP gap (BIS, one-sided HP trend)", "Brecha del crédito sobre PIB (BPI, tendencia HP unilateral)"),
    "credit_trend": ("Credit-to-GDP trend (BIS)", "Tendencia del crédito sobre PIB (BPI)"),
    "house_price": ("Residential property prices, nominal", "Precios de la vivienda, nominales"),
    "house_price_real": ("Residential property prices, deflated by CPI", "Precios de la vivienda, deflactados por el IPC"),
    "dsr": ("Debt service ratio, private non-financial sector", "Razón de servicio de la deuda, sector privado no financiero"),
    "dsr_hh": ("Debt service ratio, households", "Razón de servicio de la deuda, hogares"),
    "dsr_nfc": ("Debt service ratio, non-financial corporations", "Razón de servicio de la deuda, sociedades no financieras"),
    "neer": ("Nominal effective exchange rate (broad basket; up = appreciation)", "Tipo de cambio efectivo nominal (cesta amplia; sube = apreciación)"),
    "reer": ("Real effective exchange rate, CPI-based (broad basket; up = appreciation)", "Tipo de cambio efectivo real, con IPC (cesta amplia; sube = apreciación)"),
    "neer_narrow": ("Nominal effective exchange rate, narrow basket (BIS)", "Tipo de cambio efectivo nominal, cesta estrecha (BPI)"),
    "reer_narrow": ("Real effective exchange rate, narrow basket (BIS)", "Tipo de cambio efectivo real, cesta estrecha (BPI)"),
    "policy_rate": ("Central bank policy rate", "Tasa de política monetaria"),
    "rate_on": ("Overnight interbank rate", "Tasa interbancaria a un día"),
    "rate_1m": ("One-month interbank rate", "Tasa interbancaria a un mes"),
    "rate_3m": ("Three-month interbank rate", "Tasa interbancaria a tres meses"),
    "rate_mm": ("Money market rate", "Tasa del mercado de dinero"),
    "rate_tbill": ("Treasury bill rate", "Tasa de las letras del Tesoro"),
    "rate_discount": ("Central bank discount rate", "Tasa de descuento del banco central"),
    "rate_deposit": ("Deposit rate", "Tasa de depósito"),
    "rate_lending": ("Lending rate", "Tasa de préstamo"),
    "yield_10y": ("Ten-year government bond yield", "Rendimiento del bono de gobierno a diez años"),
    "yield_gov": ("Long-term government bond yield", "Rendimiento de largo plazo de los bonos de gobierno"),
    "yield_corp_aaa": ("Moody's seasoned Aaa corporate bond yield", "Rendimiento de bonos corporativos Aaa de Moody's"),
    "yield_corp_baa": ("Moody's seasoned Baa corporate bond yield", "Rendimiento de bonos corporativos Baa de Moody's"),
    "ip": ("Industrial production, industry excluding construction", "Producción industrial, industria sin construcción"),
    "ip_mfg": ("Industrial production, manufacturing", "Producción industrial, manufacturas"),
    "ip_constr": ("Production in construction", "Producción de la construcción"),
    "retail_vol": ("Retail trade volume", "Volumen del comercio minorista"),
    "share_price": ("Share price index", "Índice de precios de las acciones"),
    "stock_idx": ("Main stock market index, month-end close", "Índice bursátil principal, cierre de mes"),
    "stock_idx_avg": ("Main stock market index, monthly average", "Índice bursátil principal, promedio mensual"),
    "bci": ("Business confidence indicator", "Indicador de confianza empresarial"),
    "cci": ("Consumer confidence indicator", "Indicador de confianza del consumidor"),
    "cli": ("Composite leading indicator", "Indicador compuesto adelantado"),
    "m1": ("Narrow money (M1)", "Dinero en sentido estricto (M1)"),
    "m3": ("Broad money (M3)", "Dinero en sentido amplio (M3)"),
}
SUFFIX = [  # (suffix, English addition, Spanish addition), applied right to left
    ("_nsa", ", not seasonally adjusted", ", sin desestacionalizar"),
    ("_model", " (ILO modelled estimate)", " (estimación modelada de la OIT)"),
    ("_ppp2017", ", constant 2017 PPP international $ (IMF ICSD)", ", dólares internacionales de PPA constantes de 2017 (FMI, ICSD)"),
    ("_agri", ", agriculture (ISIC A)", ", agricultura (CIIU A)"),
    ("_public", ", public administration, education and health (ISIC O-Q)", ", administración pública, educación y salud (CIIU O-Q)"),
]
COMMODITY = {  # Pink Sheet item -> (English, Spanish)
    "oil_avg": ("crude oil, average of Brent, Dubai and WTI", "petróleo crudo, promedio de Brent, Dubái y WTI"),
    "brent": ("crude oil, Brent", "petróleo crudo, Brent"), "dubai": ("crude oil, Dubai", "petróleo crudo, Dubái"),
    "wti": ("crude oil, WTI", "petróleo crudo, WTI"), "coal_au": ("coal, Australia", "carbón, Australia"),
    "coal_za": ("coal, South Africa", "carbón, Sudáfrica"), "natgas_us": ("natural gas, US", "gas natural, EUA"),
    "natgas_eu": ("natural gas, Europe", "gas natural, Europa"), "lng_jp": ("liquefied natural gas, Japan", "gas natural licuado, Japón"),
    "copper": ("copper", "cobre"), "aluminum": ("aluminium", "aluminio"), "iron_ore": ("iron ore", "mineral de hierro"),
    "lead": ("lead", "plomo"), "tin": ("tin", "estaño"), "nickel": ("nickel", "níquel"), "zinc": ("zinc", "zinc"),
    "gold": ("gold", "oro"), "silver": ("silver", "plata"), "platinum": ("platinum", "platino"),
    "wheat": ("wheat, US HRW", "trigo, EUA HRW"), "wheat_srw": ("wheat, US SRW", "trigo, EUA SRW"),
    "maize": ("maize", "maíz"), "rice": ("rice, Thailand 5%", "arroz, Tailandia 5 %"), "soybeans": ("soybeans", "soya"),
    "soybean_oil": ("soybean oil", "aceite de soya"), "soybean_meal": ("soybean meal", "harina de soya"),
    "barley": ("barley", "cebada"), "phosphate_rock": ("phosphate rock", "roca fosfórica"),
    "dap": ("diammonium phosphate", "fosfato diamónico"), "tsp": ("triple superphosphate", "superfosfato triple"),
    "urea": ("urea", "urea"), "potassium_chloride": ("potassium chloride", "cloruro de potasio"),
    "index_total": ("price index, all commodities", "índice de precios, todas las materias primas"),
    "index_energy": ("price index, energy", "índice de precios, energía"),
    "index_non_energy": ("price index, non-energy", "índice de precios, no energéticas"),
    "index_agri": ("price index, agriculture", "índice de precios, agricultura"),
    "index_beverages": ("price index, beverages", "índice de precios, bebidas"),
    "index_food": ("price index, food", "índice de precios, alimentos"),
    "index_oils_meals": ("price index, oils and meals", "índice de precios, aceites y harinas"),
    "index_grains": ("price index, grains", "índice de precios, granos"),
    "index_other_food": ("price index, other food", "índice de precios, otros alimentos"),
    "index_raw_materials": ("price index, raw materials", "índice de precios, materias primas agrícolas"),
    "index_timber": ("price index, timber", "índice de precios, madera"),
    "index_other_raw_mat": ("price index, other raw materials", "índice de precios, otras materias primas"),
    "index_fert": ("price index, fertilizers", "índice de precios, fertilizantes"),
    "index_metals": ("price index, metals and minerals", "índice de precios, metales y minerales"),
    "index_base_metals": ("price index, base metals", "índice de precios, metales básicos"),
    "index_precious_metals": ("price index, precious metals", "índice de precios, metales preciosos"),
}


def _first(rules, v):
    for pat, out in rules:
        if re.search(pat, v):
            return out
    raise KeyError(v)


def _lower(text: str) -> str:
    """Lower-case the first letter unless it starts an acronym (GFCF, HICP, CPI)."""
    return text if text[1:2].isupper() else text[:1].lower() + text[1:]


def describe(v: str) -> tuple[str, str]:
    if v.startswith("commodity_"):
        en, es = COMMODITY[v[len("commodity_"):]]
        return f"World price: {en} (Pink Sheet)", f"Precio mundial: {es} (Pink Sheet)"
    if v.endswith("_defl"):
        en, es = describe(v[:-5])
        return f"Implicit deflator: {_lower(en)}", f"Deflactor implícito: {_lower(es)}"
    if v in DESC:
        return DESC[v]
    for suf, add_en, add_es in SUFFIX:
        if v.endswith(suf) and v != suf:
            en, es = describe(v[: -len(suf)])
            return en + add_en, es + add_es
    raise KeyError(f"no description for {v!r}")


def concept_of(v: str, metas: list[dict]) -> str:
    base = v.replace("_nsa", "")
    if base.endswith("_defl"):
        c = CONCEPT.get(base[:-5])
        if c:
            return f"{c} deflator"
    if base in CONCEPT:
        return CONCEPT[base]
    for suf, tag in (("_agri", " A"), ("_public", " OTQ"), ("_model", " (ILO model)"), ("_ppp2017", " (PPP 2017)")):
        if base.endswith(suf) and base[: -len(suf)] in CONCEPT:
            return CONCEPT[base[: -len(suf)]] + tag
    for m in metas:
        # Per-country keys embed the country code; the flow names the concept instead.
        keys = ("item", "source_key", "indicator", "measure", "series") + (("flow", "key") if "code" in m else ("key",))
        for key in keys:
            if m.get(key):
                return str(m[key])[:60]
    return ""


# ---------------------------------------------------------------------------
# Countries
# ---------------------------------------------------------------------------
EXTRA = [  # code, name, kind
    ("TWN", "Taiwan", "economy"),
    ("CSK", "Czechoslovakia", "historical"), ("SUN", "USSR", "historical"), ("YUG", "Yugoslavia", "historical"),
    ("ANT", "Netherlands Antilles", "historical"), ("DDR", "German Democratic Republic", "historical"),
    ("YAR", "Yemen Arab Republic (North Yemen)", "historical"), ("YMD", "Yemen, People's Democratic Republic (South Yemen)", "historical"),
    ("CWX", "Curaçao and Sint Maarten (joint IMF entity)", "historical"),
    ("AIA", "Anguilla", "territory"), ("MSR", "Montserrat", "territory"), ("COK", "Cook Islands", "territory"),
    ("ESH", "Western Sahara", "territory"), ("FLK", "Falkland Islands", "territory"), ("GGY", "Guernsey", "territory"),
    ("JEY", "Jersey", "territory"), ("GLP", "Guadeloupe", "territory"), ("GUF", "French Guiana", "territory"),
    ("MTQ", "Martinique", "territory"), ("REU", "Réunion", "territory"), ("NFK", "Norfolk Island", "territory"),
    ("NIU", "Niue", "territory"), ("SHN", "Saint Helena", "territory"), ("TKL", "Tokelau", "territory"),
    ("WLF", "Wallis and Futuna", "territory"), ("SPM", "Saint Pierre and Miquelon", "territory"),
]


def aggregate_names(codes):
    """Names of the World Bank aggregates from puremacro's warm cache; the code itself otherwise."""
    try:
        from puremacro.fetch import wdi as w
        _, rows, status = w._pages(f"{w._BASE}/country?format=json&per_page=400",
                                   timeout=w._TIMEOUT, pause=w._PAUSE, refresh=False)
        names = {str(r["id"]).upper(): str(r.get("name", "")).strip() for r in rows if isinstance(r, dict)}
    except Exception as exc:                         # noqa: BLE001 - names are cosmetic
        print("aggregate names unavailable:", type(exc).__name__)
        names = {}
    return {c: names.get(c) or c for c in codes}


def build_countries(stage: Path) -> pd.DataFrame:
    pkl = stage / "wdi_countries.pkl"
    if pkl.is_file():
        wb = pd.read_pickle(pkl).reset_index()
        aggs = json.loads((stage / "wdi_countries.attrs.json").read_text())["aggregates"]
    else:
        wb = pd.read_csv(stage / "wdi_countries.csv.gz", keep_default_na=False)
        aggs = json.loads((stage / "wdi_countries.meta.json").read_text())["aggregates"]
    wb = wb.assign(kind="economy")
    agg = pd.DataFrame({"code": sorted(aggs)})
    agg["name"] = agg.code.map(aggregate_names(agg.code))
    agg = agg.assign(iso2="", region="", income_group="", kind="aggregate")
    extra = pd.DataFrame(EXTRA, columns=["code", "name", "kind"]).assign(iso2="", region="", income_group="")
    extra.loc[extra.code == "TWN", "iso2"] = "TW"
    out = pd.concat([wb, agg, extra], ignore_index=True)
    out = out[["code", "name", "iso2", "region", "income_group", "kind"]].fillna("")
    out = out.assign(in_Y=False, in_Q=False, in_M=False).sort_values("code").reset_index(drop=True)
    assert out.code.is_unique, out.code[out.code.duplicated()].tolist()
    return out


# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", type=Path, default=DATA / "t01_blocks",
                    help="folder with <block>.pkl + <block>.attrs.json, or the frozen t01_blocks/")
    ap.add_argument("--out", type=Path, default=DATA, help="where to write the two files (default: data_curso/)")
    ap.add_argument("--dry-run", action="store_true", help="build and report, write nothing")
    a = ap.parse_args(argv)

    countries = build_countries(a.stage)
    known = set(countries.code)
    old = DATA / "t01_countries.csv"
    if old.is_file():
        lost = set(pd.read_csv(old, keep_default_na=False).code) - known
        assert not lost, f"the new registry drops codes of the old one: {sorted(lost)}"

    # Pass 1: course names, raw flags, coverage, per-variable metadata.
    pieces, metas = [], {}
    for block in PANEL_BLOCKS:
        raw, attrs = load_stage(a.stage, block)
        freq = block[0].upper()
        names = NAMES.get(block, {})
        keep = ~raw.variable.str.endswith("_real") | raw.variable.isin(list(names))
        flags = sa_flags(raw, attrs, block)[keep]
        d = raw.loc[keep, ["code", "variable"]].copy()
        d["fetcher"] = d.variable
        d["variable"] = d.variable.map({v: course_name(v, names) for v in d.variable.unique()})
        d["code"] = d.code.replace(CODE_FIX)
        d["flag"] = flags.to_numpy()
        d["block"] = block
        d["freq"] = freq
        g = d.groupby(["freq", "block", "variable", "fetcher", "flag"], observed=True).code.agg(["nunique", "size"])
        pieces.append(g.reset_index())
        unknown = sorted(set(d.code) - known)
        if unknown:
            print(f"!! {block}: codes outside the registry: {unknown}")
        for m in attrs.get("meta", ()) or ():
            if isinstance(m, dict):
                v = m.get("variable", m.get("concept"))
                if v is not None:
                    metas.setdefault((freq, course_name(v, names)), []).append(m)
        if isinstance(attrs.get("variables"), list):           # ana_panel: one dict per column
            for m in attrs["variables"]:
                metas.setdefault((freq, course_name(m["name"], names)), []).append(m)
    inv = pd.concat(pieces, ignore_index=True)

    # Pass 2: a name is SA at a frequency if any source publishes it adjusted;
    # unadjusted rows under such a name become <name>_nsa (rule 2 of OUTLINE §4).
    sa_names = set(map(tuple, inv.loc[(inv.freq != "Y") & (inv.flag == "SA"), ["freq", "variable"]].to_numpy()))
    is_nsa = (inv.flag == "NSA") & pd.Series([(f, v) in sa_names for f, v in zip(inv.freq, inv.variable)], index=inv.index)
    inv.loc[is_nsa, "variable"] = inv.loc[is_nsa, "variable"].map(nsa_name)

    rows = []
    for (freq, v), g in inv.groupby(["freq", "variable"], sort=False):
        base = v.replace("_nsa", "")
        units = _first(UNITS, base)
        if units is None:                                        # commodities: the Pink Sheet's unit
            units = metas[(freq, v)][0]["units"]
        if freq == "Q" and units == "millions of hours":
            units = "millions of hours per quarter"
        if freq == "Y" and units == "millions of hours":
            units = "millions of hours per year"
        kind = _first(KIND_RULES, base)
        flow = v[:-5] if v.endswith("_defl") else v              # a deflator has its flow's adjustment
        sa = "—" if freq == "Y" else ("SA" if {(freq, v), (freq, flow)} & sa_names else "NSA")
        en, es = describe(v)
        rows.append({"freq": freq, "variable": v, "concept": concept_of(v, metas.get((freq, base)) or metas.get((freq, v), [])),
                     "units": units, "kind": kind, "aggregation": RULE.get(kind, "mean"), "sa": sa,
                     "family": _first(FAMILY_RULES, base),
                     "needed_by": CONTRACT.get(freq, {}).get(v, "T01B-new" if (freq == "Y" and v in T01B_NEW) else ""),
                     "file": "t01_commodities.csv.gz" if v.startswith("commodity_") else FILES[freq],
                     "desc_en": en, "desc_es": es,
                     "_blocks": ",".join(sorted(set(g.block))), "_codes": int(g.groupby("block")["nunique"].sum().max())})
    for r in EXTRA_ROWS:
        rows.append({**r, "aggregation": RULE.get(r["kind"], "mean"), "needed_by": CONTRACT["Q"].get(r["variable"], ""),
                     "file": FILES[r["freq"]], "_blocks": "notebook", "_codes": 0})
    series = pd.DataFrame(rows)
    order = {"Y": 0, "Q": 1, "M": 2}
    series = series.sort_values(["freq", "variable"], key=lambda s: s.map(order) if s.name == "freq" else s)
    series = series.reset_index(drop=True)

    # Checks the notebook repeats (T01_A cell 8).
    assert not series.duplicated(["freq", "variable"]).any()
    assert (series.aggregation == series.kind.map(RULE).fillna("mean")).all()
    for f, names in CONTRACT.items():
        missing = sorted(set(names) - set(series.loc[series.freq == f, "variable"]))
        assert not missing, (f, missing)

    # Report: units each block declares, so a clash under one name is visible here.
    print(f"{len(series)} series: " + ", ".join(f"{f} {n}" for f, n in series.freq.value_counts().reindex(["Y", "Q", "M"]).items()))
    print(f"{len(countries)} registry rows: " + ", ".join(f"{k} {n}" for k, n in countries.kind.value_counts().items()))
    print(f"_nsa renames: {int(is_nsa.sum())} (block, variable, flag) groups")
    clash = []
    present = set(zip(series.freq, series.variable))
    for (freq, v), ms in metas.items():
        if (freq, v) not in present:
            continue
        us = {str(m.get("units", m.get("unit"))) for m in ms if m.get("units", m.get("unit")) is not None}
        if len(us) > 1:
            clash.append(f"  {freq} {v}: {' | '.join(sorted(us))}")
    if clash:
        print("Variables whose sources word the unit differently (check they are one unit):")
        print("\n".join(sorted(clash)))

    if a.dry_run:
        return 0
    cols = ["freq", "variable", "concept", "units", "kind", "aggregation", "sa", "family", "needed_by", "file",
            "desc_en", "desc_es"]
    a.out.mkdir(parents=True, exist_ok=True)
    series[cols].to_csv(a.out / "t01_series.csv", index=False)
    countries.to_csv(a.out / "t01_countries.csv", index=False)
    print("wrote", (a.out / "t01_series.csv").name, "and", (a.out / "t01_countries.csv").name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
