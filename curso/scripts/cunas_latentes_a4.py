"""Estimación conjunta de cuñas no observadas en el RBC del Mazo 4, con datos de España."""

from itertools import product

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logsumexp

from figuras_curso import LAMINA, S1, guardar, setup_style
from puremacro.dsge.klein import klein_solve
from scripts.ciclo_monetario_a4 import DATA, OUT

ESTADOS = ["capital", "eficiencia", "trabajo", "inversion", "gasto"]
OBS = ["PIB", "consumo", "inversion", "horas"]
Q = np.diag([0., 1., 2.**2, 4.**2, 4.**2])
R = np.diag(np.square([.20, .25, .50, .30]))
FORMA, ESCALA = 3., 2 * .006**2  # s² ~ IG(a,b), con E[s²] = .006².


def datos_espana(fin="2019-10-01"):
    def espana(nombre):
        d = pd.read_csv(DATA / nombre, parse_dates=["date"])
        return d.loc[d.code.eq("ESP")].set_index("date").sort_index()
    gasto = espana("qna_gasto.csv")
    horas = espana("qna_mercado_laboral.csv").hours
    demo = espana("t01_blocks/q_oecd_pop.csv.gz")
    poblacion = demo.loc[demo.variable.eq("pop"), "value"]
    cantidades = pd.DataFrame({v: gasto[k] / gasto[k + "_defl"] for v, k in
                              zip(OBS[:3], ["gdp", "cons_hh", "inv"])}).assign(horas=horas)
    fechas = pd.date_range("1995-01-01", fin, freq="QS")
    por_persona = cantidades.reindex(fechas).div(poblacion.reindex(fechas), axis=0)
    if por_persona.isna().any().any() or not (por_persona > 0).all().all():
        raise ValueError("Faltan cantidades españolas o población en la ventana solicitada.")
    crecimientos = np.log(por_persona).diff().iloc[1:]
    return crecimientos, por_persona.index


def resolver(rhos):
    """A E_t z_{t+1}=B z_t. Las cuñas favorables entran en trabajo y en el coste de invertir."""
    alpha, beta, delta, sigma, nu, l_ss, s_g = .33, .99, .025, 1., 1., 1/3, .15
    ky = alpha / (1/beta-1+delta)
    s_i, s_c = delta*ky, 1-delta*ky-s_g
    phi = 1-beta*(1-delta)
    k, a, w, v, g, c, l = range(7)
    A, B = np.zeros((7, 7)), np.zeros((7, 7))
    # Recursos y capital. El precio sombra 1+tau_x distorsiona la Euler;
    # una unidad de inversión física sigue instalando una unidad de capital.
    A[0,k] = ky
    B[0,[k,a,g,c,l]] = [(1-delta)*ky+alpha, 1, -s_g, -s_c, 1-alpha]
    for j, rho in zip([a,w,v,g], [*rhos,.80]):
        A[j,j], B[j,j] = 1., rho
    # v=-log(1+tau_x), w=log(1-tau_l).
    A[5,[c,a,k,l,v]] = [sigma, -phi, phi*(1-alpha), -phi*(1-alpha), beta*(1-delta)]
    B[5,[c,v]] = [sigma,1.]
    B[6,[c,l,k,a,w]] = [sigma, alpha+nu*l_ss/(1-l_ss), -alpha, -1., -1.]
    sol = klein_solve(A, B, n_pre=5)
    assert sol.eu == (1,1)
    T, (cons, horas) = sol.G, sol.F
    identidad = np.eye(5)
    y = identidad[a] + alpha*identidad[k] + (1-alpha)*horas
    inv = (T[k]-(1-delta)*identidad[k]) / delta
    H = np.stack([y, cons, inv, horas])
    np.testing.assert_allclose(y, s_c*cons+s_i*inv+s_g*identidad[g], atol=1e-10)
    reglas = np.vstack((identidad, sol.F))
    np.testing.assert_allclose(A @ reglas @ T, B @ reglas, atol=1e-9)
    return T, H


def modelos(n, limite):
    """En un sistema lineal con AR independientes, cada columna depende sólo de su propia rho."""
    # La muestra concentra masa en persistencias altas. Afinamos cerca del límite
    # conservando las ponderaciones del prior uniforme en rho.
    bordes = limite*(1-(1-np.linspace(0,1,n+1))**3)
    nodos = (bordes[1:]+bordes[:-1])/2
    t, h = map(np.stack, zip(*(resolver([r]*3) for r in nodos)))
    indices = np.array(list(product(range(n), repeat=3)))
    T = np.repeat(t[:1], len(indices), axis=0)
    H = np.repeat(h[:1], len(indices), axis=0)
    for j in range(3):
        T[:,:,j+1] = t[indices[:,j],:,j+1]
        H[:,:,j+1] = h[indices[:,j],:,j+1]
    prueba = n*n*(n//3)+n*(n//2)+n-1
    t_directa, h_directa = resolver(nodos[indices[prueba]])
    np.testing.assert_allclose(T[prueba], t_directa, atol=1e-10)
    np.testing.assert_allclose(H[prueba], h_directa, atol=1e-10)
    return nodos[indices], T, H, np.log(np.diff(bordes)[indices]).sum(axis=1), bordes


def tr(m):
    return m.swapaxes(-1,-2)


def simetrica(m):
    return (m+tr(m))/2


def estacionaria(T):
    """Suma de Lyapunov por duplicación en cada nodo de cuadratura."""
    p, potencia = np.broadcast_to(Q, T.shape).copy(), T.copy()
    for _ in range(14):
        p = p + potencia @ p @ tr(potencia)
        potencia = potencia @ potencia
        if abs(potencia).max() < 1e-13:
            break
    np.testing.assert_allclose(p, T @ p @ tr(T)+Q, atol=1e-9)
    return simetrica(p)


def filtrar(obs, T, H, ruido, guardar_pasos=False):
    """Kalman exacto para d_t=H(x_t-x_{t-1})+eta_t, con innovación compartida."""
    b = len(T)
    D = H @ (T - np.eye(5))
    ruido_comun = Q @ tr(H)
    var_directa = H @ ruido_comun + ruido
    m, p = np.zeros((b,5,1)), estacionaria(T)
    sse, logdet, pasos = np.zeros(b), np.zeros(b), []
    for dato in obs:
        error = dato[:,None] - D @ m
        cov_pasado = p @ tr(D)
        cov_actual = T @ cov_pasado + ruido_comun
        S = simetrica(D @ cov_pasado + var_directa)
        # Una factorización para el error y las dos ganancias.
        rhs = [error, tr(cov_actual)]
        if guardar_pasos:
            rhs.append(tr(cov_pasado))
        res = np.linalg.solve(S, np.concatenate(rhs, axis=2))
        sse += (tr(error) @ res[:,:,:1])[:,0,0]
        signo, ld = np.linalg.slogdet(S)
        assert (signo > 0).all()
        logdet += ld
        gan = tr(res[:,:,1:6])
        m_nueva = T @ m + gan @ error
        p_nueva = simetrica(T @ p @ tr(T) + Q - gan @ tr(cov_actual))
        if guardar_pasos:
            gan_previa = tr(res[:,:,6:])
            m_previa = m + gan_previa @ error
            p_previa = p - gan_previa @ tr(cov_pasado)
            cruzada = p @ tr(T) - gan_previa @ tr(cov_actual)
            J = tr(np.linalg.solve(p_nueva, tr(cruzada)))
            cond = simetrica(p_previa - J @ tr(cruzada))
            pasos.append((m_previa, J, m_nueva, cond))
        m, p = m_nueva, p_nueva
    return logdet, sse, m, p, pasos


def comprobar_filtro(obs):
    """Verosimilitud y primer estado suavizado frente al condicionamiento gaussiano directo."""
    t, h = resolver([.78, .57, .92])
    p = estacionaria(t[None])[0]
    n = len(obs)
    potencias = [np.linalg.matrix_power(t,j) for j in range(n+2)]
    gam = [h @ potencia @ p @ h.T for potencia in potencias]
    g0 = 2*gam[0]-gam[1]-gam[1].T+R
    g = [g0] + [2*gam[j]-gam[j-1]-gam[j+1] for j in range(1,n)]
    V = np.block([[g[i-j] if i>=j else g[j-i].T for j in range(n)] for i in range(n)])
    d = obs.ravel()
    ld, ss, m, var, pasos = filtrar(obs, t[None], h[None], R, True)
    np.testing.assert_allclose(ld, np.linalg.slogdet(V)[1], atol=1e-8)
    np.testing.assert_allclose(ss, d @ np.linalg.solve(V,d), atol=1e-10)
    for m0, J, m1, cond in reversed(pasos):
        m = m0 + J @ (m-m1)
        var = cond + J @ var @ tr(J)
    cruzada = np.hstack([p @ (potencias[j+1]-potencias[j]).T @ h.T for j in range(n)])
    np.testing.assert_allclose(m[0,:,0], cruzada @ np.linalg.solve(V,d), atol=1e-10)
    np.testing.assert_allclose(var[0], p-cruzada @ np.linalg.solve(V,cruzada.T), atol=1e-9)


def ajustar(obs, n, ruido, limite=.99):
    rhos, T, H, log_volumen, bordes = modelos(n, limite)
    a = FORMA + obs.size/2
    log_peso, bs = [], []
    for j in range(0, len(T), 256):
        ld, sse, *_ = filtrar(obs, T[j:j+256], H[j:j+256], ruido)
        b = ESCALA+sse/2
        bs.append(b)
        log_peso.append(-ld/2-a*np.log(b))
    log_peso = np.concatenate(log_peso) + log_volumen
    pesos = np.exp(log_peso-logsumexp(log_peso))
    assert abs(pesos.sum()-1) < 1e-10
    return rhos, T, H, a, np.concatenate(bs), pesos, bordes


def cuantiles_rho(modelos_ajustados):
    rhos, *_, pesos, bordes = modelos_ajustados
    nodos = np.unique(rhos[:,0])
    salida = []
    for j in range(3):
        masa = np.bincount(np.searchsorted(nodos,rhos[:,j]), weights=pesos)
        salida.append(np.interp([.05,.5,.95], np.r_[0,masa.cumsum()], bordes))
    return np.array(salida)


def raiz_cov(cov):
    valores, vectores = np.linalg.eigh(simetrica(cov))
    assert valores.min() > -1e-8
    return vectores * np.sqrt(np.maximum(valores,0))[:,None,:]


def trayectorias(obs, ajuste, fechas, n_draws=12000, periodo=("2007-10-01", "2009-04-01")):
    """Extracciones conjuntas hacia atrás; mantienen la covarianza entre dos fechas."""
    _, T, H, a, b, p, _ = ajuste
    rng = np.random.default_rng(200903)
    idx = np.sort(rng.choice(len(p), size=n_draws, p=p))
    escala = np.sqrt(b[idx]/rng.gamma(a, size=n_draws))
    muestras = np.empty((len(fechas), n_draws, 4), dtype=float)
    productos = np.empty((len(fechas), n_draws))
    unicos = np.unique(idx)
    for inicio in range(0, len(unicos), 32):
        u = unicos[inicio:inicio+32]
        ini, fin = np.searchsorted(idx,[u[0],u[-1]+1])
        sub = np.searchsorted(u, idx[ini:fin])
        def innov(cov):
            z = rng.normal(size=(fin-ini,5,1))
            return escala[ini:fin,None,None]*(raiz_cov(cov)[sub] @ z)
        *_, m, var, pasos = filtrar(obs,T[u],H[u],R,True)
        x = m[sub] + innov(var)
        hy = H[u][sub,0:1]
        for k in range(len(fechas)-1,-1,-1):
            muestras[k,ini:fin] = x[:,1:,0]
            productos[k,ini:fin] = (hy @ x)[:,0,0]
            if k:
                m0, J, m1, cond = pasos[k-1]
                x = m0[sub] + J[sub] @ (x-m1[sub]) + innov(cond)
    def tabla(draws, etiquetas, index):
        q = 100*np.quantile(draws,[.05,.50,.95],axis=1)
        return pd.DataFrame(q.transpose(1,2,0).reshape(len(index),-1), index=index,
                            columns=pd.MultiIndex.from_product([etiquetas,["p05","p50","p95"]]))
    estados = tabla(muestras, ESTADOS[1:], fechas)
    t0,t1 = fechas.get_indexer(pd.to_datetime(periodo))
    if not 0 <= t0 < t1:
        raise ValueError("El episodio debe estar dentro de la muestra y en orden.")
    etiqueta = " a ".join(str(fechas[j].to_period("Q")).replace("Q", "T") for j in (t0,t1))
    cambios = np.column_stack([muestras[t1]-muestras[t0], productos[t1]-productos[t0]])
    episodio = tabla(cambios[None], [*ESTADOS[1:],"PIB_ciclico"], [etiqueta]).stack(level=0)
    muestras -= muestras[t0].copy()
    relativos = tabla(muestras, ESTADOS[1:], fechas)
    np.testing.assert_allclose(relativos.iloc[t0], 0, atol=1e-12)
    np.testing.assert_allclose(relativos.loc[fechas[t1],"trabajo"].to_numpy(),
                               episodio.loc[(etiqueta,"trabajo")].to_numpy())
    return estados, relativos, episodio, 100*np.quantile(escala,[.05,.5,.95])


def graficar(estados):
    fig, axes = plt.subplots(1,3,figsize=LAMINA["ancha_baja"],sharex=True,sharey=True)
    fig.subplots_adjust(left=.115,right=.985,bottom=.19,top=.78,wspace=.15)
    sel = estados.loc["2006":"2010"]
    fin = pd.Timestamp("2009-04-01")
    for ax, variable, etiqueta in zip(axes, ESTADOS[1:4], ["Eficiencia","Factor laboral","Inverso del precio\nde invertir"]):
        s = sel[variable]
        ax.axvspan(pd.Timestamp("2007-10-01"), fin, color=".91")
        ax.fill_between(s.index,s.p05,s.p95,facecolor=".77",alpha=.75)
        ax.axhline(0,color=".4",ls=":",lw=.8)
        ax.plot(s.index,s.p50,**S1)
        v = s.loc[fin,"p50"]
        ax.plot(fin, v, "o", color=".12", ms=3.6)
        ax.annotate(f"{v:+.1f}".replace("-", "−"), (fin,v), xytext=(4,7),
                    textcoords="offset points", weight="bold",
                    bbox={"facecolor":"white","edgecolor":"none","pad":.7,"alpha":.9})
        ax.set_title(etiqueta)
        anios = (2006,2008,2010)
        ax.set_xticks(pd.to_datetime([f"{j}-01-01" for j in anios]),[str(j) for j in anios])
    axes[0].set_ylabel("Puntos log.")
    guardar(fig,"fig_a4_cunas_latentes_espana.pdf")


def main():
    setup_style()
    OUT.mkdir(parents=True, exist_ok=True)
    crecimiento, fechas = datos_espana()
    d = crecimiento - crecimiento.mean()
    obs = d.to_numpy()
    (100*crecimiento).to_csv(OUT/"crecimientos_espana.csv",index_label="fecha")
    comprobar_filtro(obs[:8])
    grueso = cuantiles_rho(ajustar(obs,19,R))
    ajuste = ajustar(obs,31,R)
    fino = cuantiles_rho(ajuste)
    doble_error = cuantiles_rho(ajustar(obs,19,4*R))
    otro_limite = cuantiles_rho(ajustar(obs,19,R,limite=.999))
    columnas = ["p05","p50","p95"]
    pd.concat({k:pd.DataFrame(v, index=ESTADOS[1:4],columns=columnas)
               for k,v in [("principal_31",fino),("control_19",grueso),("doble_error_19",doble_error),
                           ("limite_999_19",otro_limite)]},
              names=["especificacion","persistencia"]).to_csv(OUT/"persistencias_espana.csv")
    estados, relativos, episodio, escala = trayectorias(obs,ajuste,fechas)
    estados.to_csv(OUT/"estados_suavizados_espana.csv",index_label="fecha")
    relativos.to_csv(OUT/"cambios_desde_2007t4_espana.csv",index_label="fecha")
    ev = episodio.droplevel(0).rename_axis("variable")
    ev.to_csv(OUT/"episodio_espana.csv")
    real = (100*d.loc["2008-01-01":"2009-04-01"].sum()).rename("cambio_neto_de_deriva")
    bruto = (100*crecimiento.loc["2008-01-01":"2009-04-01"].sum()).rename("cambio_observado")
    pd.concat([bruto,real],axis=1).to_csv(OUT/"cantidades_episodio_espana.csv",index_label="variable")
    pd.DataFrame([escala],index=["100s"],columns=columnas).to_csv(OUT/"escala_espana.csv")
    graficar(relativos)
    print(pd.DataFrame(fino,index=ESTADOS[1:4],columns=columnas).round(3))
    print("Máximo cambio de cuantil al refinar la cuadratura:", abs(fino-grueso).max())
    print(ev.round(3), "\n", real.round(3), "\n", bruto.round(3))


if __name__ == "__main__":
    main()
