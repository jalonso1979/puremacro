"""Componentes del ingreso laboral de México por edad en el panel rotatorio ENOE.

Replica la especificación agrupada de Pensions/scripts/build_enoe_risk_and_transitions.py
con los archivos públicos trimestrales SDEMT de INEGI. Cada fila válida aporta
pares a cuantos rezagos admita; no se requieren cinco entrevistas con ingresos.
Las siete edades son grupos distintos de personas. Interpretar sus diferencias
como acumulación requiere un proceso salarial común entre cohortes y ausencia
de cambios en la composición de quienes reportan ingreso.
Ejemplo desde MAV:
    python -m scripts.momentos_edad_enoe_a6 /ruta/ENOE --ventana 2016 --salida momentos.json
Usar --ventana 2023 para la actualización 2023T1–2026T1.
https://www.inegi.org.mx/programas/enoe/15ymas/#microdatos
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

ID = ["cd_a", "ent", "con", "v_sel", "n_hog", "h_mud", "n_ren"]
EDADES = np.arange(25, 60, 5)
RHO = np.r_[np.arange(400) / 400, 0.9999, 1.0]
CAMPOS = [
    "r_def",
    "c_res",
    "eda",
    "n_ent",
    "sex",
    "cs_p13_1",
    "imssissste",
    "clase1",
    "clase2",
    "ingocup",
    "hrsocup",
    "pos_ocu",
    "upm",
]


def panel(raiz, primer_anio, trimestres):
    archivos = {}
    for archivo in raiz.rglob("*.[dD][tT][aA]"):
        if "SDEMT" in archivo.stem.upper():
            tag = archivo.stem.upper().rsplit("SDEMT", 1)[1]
            archivos.setdefault(tag, []).append(archivo)
    extra = (
        ["n_pro_viv", "nac_anio", "nac_mes", "nac_dia"] if primer_anio >= 2023 else []
    )
    partes = []
    for t in range(trimestres):
        tag = f"{t % 4 + 1}{(primer_anio + t // 4) % 100:02d}"
        candidatos = archivos.get(tag, [])
        if len(candidatos) != 1:
            raise ValueError(
                f"Se requiere una tabla SDEMT{tag}, se encontraron {len(candidatos)}."
            )
        with pd.read_stata(
            candidatos[0], iterator=True, convert_categoricals=False
        ) as r:
            cols = r.variable_labels()
            ent = "ent" if "ent" in cols else "cve_ent"
            fac = "fac_tri" if "fac_tri" in cols else "fac"
            d = r.read(
                columns=[ent if s == "ent" else s for s in ID + CAMPOS + extra] + [fac]
            )
            d = d.rename(columns={ent: "ent", fac: "fac"}).apply(pd.to_numeric)
        d = d.loc[
            d.r_def.eq(0)
            & d.c_res.isin([1, 3])
            & d.eda.between(20, 84)
            & d.n_ent.between(1, 5)
        ].copy()
        if extra:
            d = d.loc[
                d.nac_anio.between(1900, 2010)
                & d.nac_mes.between(1, 12)
                & d.nac_dia.between(1, 31)
            ].copy()
        d["t"] = t
        d["cohorte"] = t - d.n_ent
        partes.append(d)
    d = pd.concat(partes, ignore_index=True)
    # En el rediseño reciente se repiten llaves antiguas dentro del mismo trimestre.
    llaves = ID + (["upm", "sex"] + extra if extra else []) + ["cohorte"]
    d["pid"] = d.groupby(llaves, sort=False).ngroup()
    persona = d.groupby("pid", sort=False)
    ok = (persona.sex.transform("nunique") == 1) & (
        persona.eda.transform("max") - persona.eda.transform("min") <= 2
    )
    d = d.loc[
        ok
        & d.clase1.eq(1)
        & d.clase2.eq(1)
        & d.ingocup.gt(0)
        & d.cs_p13_1.lt(99)
        & d.fac.gt(0)
    ].copy()
    if d.duplicated(["pid", "t"]).any():
        raise ValueError("Identificador persona-trimestre duplicado.")
    d["edu"] = np.select([d.cs_p13_1 <= 3, d.cs_p13_1 <= 6], [0, 1], default=2)
    d["b"] = (((d.eda - 20) // 5).clip(0, 12) * 5 + 20).astype(int)
    d["psu"] = d.groupby(["ent", "upm"], sort=False).ngroup()
    return d[
        [
            "pid",
            "psu",
            "t",
            "fac",
            "eda",
            "b",
            "sex",
            "edu",
            "imssissste",
            "hrsocup",
            "ingocup",
            "pos_ocu",
        ]
    ]


def residuales(d, tipo, subordinados, separar_salud_desconocida):
    if subordinados:
        d = d.loc[d.pos_ocu.eq(1)]
    if tipo == "hora":
        d = d.loc[d.hrsocup > 0]
    d = d.copy()
    # Conservamos la aritmética del proyecto al recortar: muchos salarios empatan
    # en los percentiles 1 y 99. Tras el recorte restauramos unidades mensuales.
    d["y"] = np.log(d.ingocup / (d.hrsocup * 13.0) if tipo == "hora" else d.ingocup)
    g = d.groupby(["t", "b"]).y
    d = d.loc[
        d.y.between(g.transform("quantile", q=0.01), g.transform("quantile", q=0.99))
    ].copy()
    if tipo == "hora":
        d["y"] += np.log(3.0)  # 13 / (52/12); el intercepto absorbe la constante.
    edad = d.eda.to_numpy(dtype=float)
    # El proyecto de pensiones agrupó el código 5 con acceso. INEGI
    # describe el 5 como "No especificado". La sensibilidad lo separa.
    if separar_salud_desconocida:
        salud = [d.imssissste.isin([1, 2, 3]), ~d.imssissste.isin([1, 2, 3, 4])]
    else:
        salud = [d.imssissste.isin([1, 2, 3, 5])]
    X = np.column_stack(
        [
            np.ones(len(d)),
            edad,
            edad**2,
            *salud,
            *(
                d.sex.eq(s) & d.edu.eq(e)
                for s in (1, 2)
                for e in range(3)
                if (s, e) != (1, 0)
            ),
            *(d.t.eq(t) for t in sorted(d.t.unique())[1:]),
        ]
    )
    sw = np.sqrt(d.fac.to_numpy())
    coef = np.linalg.lstsq(X * sw[:, None], sw * d.y.to_numpy(), rcond=None)[0]
    d["r"] = d.y - X @ coef
    return d


def pares(d):
    origen = d.loc[d.b.isin(EDADES), ["pid", "t", "b", "psu", "fac", "r"]]
    fin = d.set_index(["pid", "t"]).r
    unidad, ids = np.unique(d.psu, return_inverse=True)
    persona_edad = int(origen.pid.nunique())
    total = len(unidad)
    centro = np.column_stack(
        [np.bincount(ids, weights=d.fac), np.bincount(ids, weights=d.fac * d.r)]
    )
    suma = np.zeros((total, len(EDADES) * 5, 5))
    for lag in range(5):
        llave = pd.MultiIndex.from_arrays([origen.pid, origen.t + lag])
        destino = fin.reindex(llave).to_numpy()
        ok = np.isfinite(destino)
        o = origen.loc[ok]
        y1 = destino[ok]
        y0 = o.r.to_numpy()
        w = o.fac.to_numpy()
        col = ((o.b.to_numpy() - 25) // 5) * 5 + lag
        ix = np.searchsorted(unidad, o.psu) * 35 + col
        for j, pt in enumerate([np.ones(len(o)), w, w * y0, w * y1, w * y0 * y1]):
            suma[:, :, j] += np.bincount(ix, weights=pt, minlength=total * 35).reshape(
                total, 35
            )
    return centro, suma, persona_edad


def calcular_momentos(centro, suma):
    media = centro[1] / centro[0]
    n, w, x, y, xy = suma.T
    if np.min(n) < 300:
        raise ValueError("Alguna celda de edad y rezago tiene menos de 300 pares.")
    return n, xy / w - media * (x + y) / w + media**2


def diseno(r, edades=EDADES + 2, edad_inicial=25):
    edad = np.repeat(edades, 5)
    k = np.tile(np.arange(5), len(edades))
    periodos = 4 * (edad - edad_inicial)
    potencia = r ** (2 * periodos)
    geom = periodos if r == 1 else (1 - potencia) / (1 - r * r)
    return np.column_stack([np.ones(len(edad)), r**k * potencia, r**k * geom, k == 0])


def ajuste_rho(r, g, w, edades=EDADES + 2, edad_inicial=25):
    X = diseno(r, edades, edad_inicial)
    # En la raíz unitaria, las dos primeras columnas son idénticas; la
    # varianza inicial combinada sí se puede informar.
    if r == 1:
        coef, sse = nnls(X[:, 1:] * w[:, None], g * w)
        coef = np.r_[0, coef]
    else:
        coef, sse = nnls(X * w[:, None], g * w)
    return dict(
        rho_trimestral=r,
        rho_anual=r**4,
        sigma_anual=float(np.sqrt(coef[2] * np.sum(r ** (2 * np.arange(4))))),
        sd_inicial_total=float(np.sqrt(coef[0] + coef[1])),
        sigma_ruido=float(np.sqrt(coef[3])),
        var_tipo_fijo=coef[0] if r != 1 else None,
        **{f"var_estado_{edad_inicial}": coef[1] if r != 1 else None},
        sse=sse**2,
    )


def estimar(d, tipo, subordinados, replicas, separar_salud_desconocida=False):
    d = residuales(d, tipo, subordinados, separar_salud_desconocida)
    centro, suma, n_personas = pares(d)
    n, g = calcular_momentos(centro.sum(axis=0), suma.sum(axis=0))
    pond = np.sqrt(n / n.sum())
    perfil = [ajuste_rho(r, g, pond) for r in RHO]
    # Reproduce también la rejilla del proyecto original (excluye el paseo aleatorio).
    original = min(perfil[:-1], key=lambda f: f["sse"])
    libre = min(perfil, key=lambda f: f["sse"])
    fijo = ajuste_rho(0.995**0.25, g, pond)
    out = dict(
        resultado=tipo,
        solo_subordinados=subordinados,
        personas_20_84=int(d.pid.nunique()),
        personas_origen_25_59=n_personas,
        observaciones_20_84=len(d),
        pct_salud_desconocida_ponderado=100
        * np.average(~d.imssissste.isin([1, 2, 3, 4]), weights=d.fac),
        n_upm=len(centro),
        ajuste=libre,
        rejilla_pensiones=original,
        dado_rho_anual_995=fijo,
        sensibilidad_persistencia={
            str(r): ajuste_rho(r**0.25, g, pond) for r in [0.90, 0.96, 0.99, 1.0]
        },
        momentos=[
            dict(edad=int(b), rezago=int(k), n=int(m), autocov=cv)
            for b, k, m, cv in zip(np.repeat(EDADES, 5), np.tile(np.arange(5), 7), n, g)
        ],
    )
    if replicas:
        # Bootstrap de conglomerados: medias residuales y momentos se recalculan.
        # Se mantienen el recorte y los coeficientes de la regresión salarial.
        # Reestimamos todas las varianzas y la persistencia en la misma rejilla.
        rng = np.random.default_rng(20261126)
        boot = []
        boot_libre = []
        matrices = [diseno(r) for r in RHO]
        matrices[-1] = matrices[-1][:, 1:]
        for i in range(replicas):
            conteo = np.bincount(
                rng.integers(len(centro), size=len(centro)), minlength=len(centro)
            )
            nb, gb = calcular_momentos(
                conteo @ centro, (conteo @ suma.reshape(len(centro), -1)).reshape(35, 5)
            )
            wb = np.sqrt(nb / nb.sum())
            fit = ajuste_rho(0.995**0.25, gb, wb)
            boot.append([fit["sigma_anual"], fit["sigma_ruido"], gb[-5] - gb[0]])
            objetivo = gb * wb
            errores = [nnls(x * wb[:, None], objetivo)[1] for x in matrices]
            fit_libre = ajuste_rho(RHO[np.argmin(errores)], gb, wb)
            boot_libre.append(
                [
                    fit_libre["rho_anual"],
                    fit_libre["sigma_anual"],
                    fit_libre["sigma_ruido"],
                ]
            )
        par = ["sigma_anual", "sigma_ruido", "var_55_59_menos_25_29"]
        out["bootstrap_rho_fijo_995"] = {
            k: list(np.quantile(v, [0.025, 0.975]))
            for k, v in zip(par, np.array(boot).T)
        }
        out["bootstrap_rho_estimado"] = {
            k: list(np.quantile(v, [0.025, 0.975]))
            for k, v in zip(
                ["rho_anual", "sigma_anual", "sigma_ruido"], np.array(boot_libre).T
            )
        }
        out["replicas_raiz_unitaria"] = int(np.sum(np.array(boot_libre)[:, 0] == 1))
        out["replicas"] = replicas
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raiz", type=Path)
    p.add_argument("--salida", type=Path, required=True)
    p.add_argument("--replicas", type=int, default=299)
    p.add_argument("--ventana", choices=["2016", "2023"], required=True)
    args = p.parse_args()
    if args.replicas < 0:
        p.error("--replicas debe ser no negativo")
    d = panel(args.raiz, int(args.ventana), 12 if args.ventana == "2016" else 13)
    casos = [("hora", False), ("mensual", False), ("hora", True)]
    out = {
        "ventana": "2016T1–2018T4" if args.ventana == "2016" else "2023T1–2026T1",
        "fuente": "INEGI, SDEMT trimestral, https://www.inegi.org.mx/programas/enoe/15ymas/#microdatos",
        "metodo_original": "Pensions/scripts/build_enoe_risk_and_transitions.py, modelo agrupado. Datos de referencia históricos en Pensions/data/processed/enoe_risk_annual.json, SHA-256 0155bc9716c4b8b756eb595e2b94a9811bcaf9829b485458e8ed6a286a6bd54d.",
        "variables": "Ingreso laboral positivo mensual y su valor por hora (ingocup/(hrsocup*52/12)); incluye cuenta propia salvo en hora_subordinados (pos_ocu=1).",
        "control_salud": "La réplica conserva la codificación original del indicador IMSSISSSTE ∈ {1,2,3,5}. Según INEGI, 1–3 indican acceso, 4 sin acceso y 5 no especificado. La sensibilidad reestima el proceso con una categoría propia para no especificado. Diccionario INEGI, SDEMT, variable 102.",
        "estimacion": "Ecuación salarial ponderada a edades 20–84, recorte por trimestre y edad quinquenal (p1–p99). Autocovarianzas respecto de la media residual conjunta por edad de origen 25–59 y rezago 0–4. FAC del origen pondera los pares válidos; el número de pares pondera el ajuste de los 35 momentos.",
        "interpretacion": "Tipo individual fijo + AR(1) con varianza inicial a los 25 años + residuo i.i.d. (error de medición y movimientos genuinos de corta duración). Las cohortes entran como edades representativas en años cumplidos 27,32,…,57. En la raíz unitaria sólo se identifica la suma de las varianzas iniciales. El ingreso de quienes no trabajan o no responden se desconoce.",
        "inferencia": "Percentiles del remuestreo simple de UPM con repetición. Recorte y regresión salarial fijos; se reestiman los 35 momentos y sus ponderadores en cada réplica. No se ajusta por estratos ni por selección. Los percentiles en la frontera son diagnósticos descriptivos.",
        "especificaciones": {},
    }
    for tipo, sub in casos:
        caso = tipo + ("_subordinados" if sub else "_ocupados")
        out["especificaciones"][caso] = estimar(d, tipo, sub, args.replicas)
        out["especificaciones"][caso]["sensibilidad_salud_desconocida_separada"] = (
            estimar(d, tipo, sub, replicas=0, separar_salud_desconocida=True)["ajuste"]
        )
        print(caso, out["especificaciones"][caso]["ajuste"], flush=True)
    args.salida.write_text(
        json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
