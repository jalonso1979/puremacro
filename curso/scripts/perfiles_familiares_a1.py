"""Perfiles familiares y mínimos reales. OCDE, Taxing Wages 2024 y DSD_EARNINGS@RMW.

Parámetros húngaros: https://www.oecd.org/en/publications/taxing-wages-2024_dbcbac85-en/full-report/component-25.html
Comparación internacional: cuadro 3.3 del mismo informe.
Mínimo por hora: IPC y PPA del consumo privado de 2025, importes a dos decimales.
"""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "notebooks/data_curso"
OUT = ROOT / (
    "reviews/2026-12-04-ocho-mazos/datos1"
    if (ROOT / "Slides01mav.tex").is_file()
    else "outputs/slides1"
)


def perfil_hungria():
    medio = 7_152_170
    niveles = np.arange(50, 251)
    sueldo = medio * niveles / 100
    base_familiar = 2 * 133_330 * 12
    efectivo = 2 * 13_300 * 12
    pit, cotizacion = 0.15, 0.185
    # In this range the family deduction fits entirely within the tax base.
    assert sueldo.min() > base_familiar
    con_hijos = (
        pit * (sueldo - base_familiar) + cotizacion * sueldo - efectivo
    ) / sueldo
    return pd.DataFrame(
        {
            "pct_salario_medio": niveles,
            "neto_soltero_sin_hijos": 100 * (pit + cotizacion),
            "neto_matrimonio_dos_hijos_un_perceptor": 100 * con_hijos,
        }
    )


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    df = perfil_hungria()
    df.round(6).to_csv(OUT / "hungria_escala_2023.csv", index=False)
    raw = pd.read_csv(DATA / "a1_ocde_dos_perceptores_2023.csv", index_col="pais")
    for f, col in [
        (100, "dos_hijos_100_0"),
        (167, "dos_hijos_100_67"),
        (200, "dos_hijos_100_100"),
    ]:
        # Same household tax for the same combined wage in Hungary.
        net = df.set_index("pct_salario_medio").loc[
            f, "neto_matrimonio_dos_hijos_un_perceptor"
        ]
        assert abs(net - raw.loc["Hungary", col]) < 0.051
    raw.to_csv(OUT / "ocde_dos_perceptores_2023.csv")
    minimo = pd.read_csv(DATA / "a1_ocde_salario_minimo_ppa_2025.csv", index_col="pais")
    assert minimo.shape == (7, 4) and list(minimo) == ["2009", "2014", "2019", "2024"]
    minimo.to_csv(OUT / "ocde_salario_minimo_ppa_2025.csv")
    print((100 * (minimo["2024"] / minimo["2019"] - 1)).round(1))
