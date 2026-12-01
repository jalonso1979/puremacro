"""Comprobaciones de las cifras del mazo. Uso desde MAV en REVISION.md."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cholesky, solve_triangular

from scripts.ciclos_rbc_a4 import _solve_rbc_klein
from scripts.stvar_fiscal_a5 import covariances, design, estimate


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]


def puente():
    sol, ss = _solve_rbc_klein(nu=1, rho_a=.95)
    alpha = ss["alpha"]
    g = sol.G[:2, :2]
    h_l = sol.F[1, :2]
    h = np.stack(([alpha, 1] - alpha*h_l, h_l))
    a = h @ g @ np.linalg.inv(h)
    b = h[:, 1]
    rows = []
    for j in range(21):
        model = (h @ np.linalg.matrix_power(g,j))[:,1]
        vec = np.linalg.matrix_power(a,j) @ b
        np.testing.assert_allclose(model,vec,atol=3e-15)
        rows.append((j,*model,*vec))
    pd.DataFrame(rows,columns=["h","prod_hora_RBC","horas_RBC","prod_hora_VAR","horas_VAR"]
                 ).to_csv(OUT/"puente_rbc_var.csv",index=False,float_format="%.8f")
    assert np.linalg.matrix_rank(np.outer(b,b))==1


def crisis():
    qna = pd.read_csv(ROOT/"notebooks/data_curso/qna_gasto.csv")
    us = qna.loc[qna.code.eq("USA")].copy()
    us["year"] = pd.to_datetime(us.date).dt.year
    assert (us[us.year.isin([2008,2009,2019,2020])].groupby("year").size()==4).all()
    us["pib_real"] = 100*us.gdp/us.gdp_defl
    us["consumo_publico_real"] = 100*us.cons_gov/us.cons_gov_defl
    annual = us.groupby("year")[["pib_real","consumo_publico_real"]].mean()
    result = (100*annual.pct_change()).loc[[2009,2020]]
    np.testing.assert_array_equal(result.round(2),[[-2.58,4.25],[-2.08,3.03]])
    result.to_csv(OUT/"crisis_eeuu.csv",float_format="%.6f")


def fiscal():
    data = pd.read_csv(OUT/"datos_ag.csv")
    data["GDP_MA_atras"] = data.GDP_MA.shift(3)
    for indicator, slug in (("GDP_MA","centrado"),("GDP_MA_atras","retrospectivo")):
        y,x,w,share,dates = design(data,indicator)
        assert len(y)==238 and dates.iloc[0].tolist()==[1949,3]
        r,bq,params,_,_,_,grad = estimate(y,x,w)
        assert grad<.0001
        cov,_ = covariances(params)
        # Independent GLS: stack three equations per date after whitening.
        q = np.linalg.qr(x,mode="reduced")[0]
        zz,yy=[],[]
        for t in range(len(y)):
            factor=cholesky(w[t,0]*cov[0]+w[t,1]*cov[1],lower=True)
            zz.append(solve_triangular(factor, np.kron(q[t:t+1],np.eye(3)),lower=True))
            yy.append(solve_triangular(factor,y[t],lower=True))
        b = np.linalg.lstsq(np.vstack(zz),np.concatenate(yy),rcond=None)[0].reshape(bq.shape)
        np.testing.assert_allclose(b,bq,atol=1e-9,rtol=1e-11)
        b = solve_triangular(r,b)
        saved=pd.read_csv(OUT/f"stvar_{slug}.csv")
        for s,label in enumerate(("Expansión","Recesión")):
            # Check the published CSV independently with a 9-by-9 companion.
            f=np.vstack([b[s*9:(s+1)*9].T,np.eye(6,9)])
            shock=cholesky(cov[s],lower=True)[:,0]
            init=np.r_[shock/shock[0],np.zeros(6)]
            path=np.array([(np.linalg.matrix_power(f,h)@init)[:3] for h in range(20)])
            g,prod=path[:,0],share*path[:,2]
            row=saved[saved.estado.eq(label)].sort_values("h")
            np.testing.assert_allclose(row.gasto,g,atol=6e-7)
            np.testing.assert_allclose(row.producto,prod,atol=6e-7)
            np.testing.assert_allclose(row.multiplicador,prod.cumsum()/g.cumsum(),atol=6e-7)
            assert (row.gasto_acum_p05>0).all()


if __name__=="__main__":
    puente()
    crisis()
    fiscal()
    print("Verificados el puente RBC–VAR, las dos recesiones y los 80 multiplicadores.")
