"""Resuelve los momentos muestrales de trabajo y Euler con cuentas anuales de EE. UU."""

from pathlib import Path
import numpy as np
import pandas as pd
from scripts.calibracion_eua_a2 import calibrar


def estimar():
    q, _, _ = calibrar()
    sal = []
    for capitales in (1, 2):
        inversiones = (
            q.inversion_pib if capitales == 1 else q.inversion_s + q.inversion_e
        )
        for nombre, s in [
            ("hogares", q.consumo_hogar_pib),
            ("residual", 1 - inversiones),
        ]:
            dy = q.crece_y if capitales == 1 else q.dlog_y_dos
            m = np.exp(-dy - np.log(s).diff()).dropna()
            t = q.loc[m.index]
            alpha = 1 - t.cuota_laboral.mean()
            h = t.fraccion_tiempo
            # FOC in units of output: gamma*s_C = (1-alpha)*(1-h)/h.
            gamma = ((1 - alpha) * (1 - h) / h).mean() / s.loc[t.index].mean()
            if capitales == 1:
                bruto = m * (1 - t.delta + alpha / t.kappa)
                beta = 1 / bruto.mean()
                a_s = a_e = np.nan
                error = abs((beta * bruto - 1).mean())
            else:
                me = m * np.exp(-t.dlog_Q)
                bs, be = (m / t.kappa_s).mean(), (me / t.kappa_e).mean()
                ds, de = (m * (1 - t.delta_s)).mean(), (me * (1 - t.delta_e)).mean()
                a_s = (de + be * alpha - ds) / (bs + be)
                a_e = alpha - a_s
                beta = 1 / (ds + bs * a_s)
                euler_s = beta * m * (1 - t.delta_s + a_s / t.kappa_s) - 1
                euler_e = beta * me * (1 - t.delta_e + a_e / t.kappa_e) - 1
                error = max(abs(euler_s.mean()), abs(euler_e.mean()))
            assert len(t) == 23 and 0 < beta < 1 and error < 1e-12
            sal.append(
                (
                    capitales,
                    nombre,
                    len(t),
                    alpha,
                    a_s,
                    a_e,
                    beta,
                    gamma,
                    1 / (1 + gamma),
                    error,
                )
            )
    return pd.DataFrame(
        sal,
        columns=[
            "capitales",
            "consumo",
            "anios",
            "alpha",
            "alpha_s",
            "alpha_e",
            "beta",
            "gamma",
            "mu",
            "error_euler",
        ],
    )


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    dest = root / (
        "reviews/2026-12-04-ocho-mazos/datos2"
        if (root / "Slides02mav.tex").exists()
        else "outputs/slides2"
    )
    dest.mkdir(parents=True, exist_ok=True)
    d = estimar()
    d.to_csv(dest / "eua_eficiencia_muestral.csv", index=False)
    print(d.round(5).to_string(index=False))
