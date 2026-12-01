"""Mismo RBC estocástico de T02_D, con y sin el piso de inversión bruta."""

from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import brentq
from scipy.sparse import coo_matrix


ROOT = Path(__file__).resolve().parents[1]
ALPHA, BETA, DELTA, NU, LABOR = .33, .99, .025, 1.5, .33
KBAR = LABOR * (ALPHA / (1/BETA - 1 + DELTA))**(1/(1-ALPHA))
YBAR = KBAR**ALPHA * LABOR**(1-ALPHA)
CBAR = YBAR - DELTA*KBAR
MU = (1-ALPHA)*YBAR/LABOR/CBAR * (1-LABOR)**NU
VBAR = np.log(.02)
FLOOR_LABOR = brentq(lambda l: MU*l - (1-ALPHA)*(1-l)**NU, .001, .999)


def transition(ag, vg, quadrature):
    """Integra las dos innovaciones normales e interpola entre nodos vecinos."""
    nodes, weights = np.polynomial.hermite.hermgauss(quadrature)
    a, v = (arr.ravel() for arr in np.meshgrid(ag,vg,indexing="ij"))
    rows, cols, probs = [], [], []
    for i, ea in enumerate(np.sqrt(2)*nodes):
        ap = .95*a - .5*np.exp(2*v) + np.exp(v)*ea
        ai = np.clip(np.searchsorted(ag,ap)-1, 0, len(ag)-2)
        wa = np.clip((ap-ag[ai])/(ag[1]-ag[0]), 0, 1)
        for j, ev in enumerate(np.sqrt(2)*nodes):
            vp = .2*VBAR + .8*v + .15*ev
            vi = np.clip(np.searchsorted(vg,vp)-1, 0, len(vg)-2)
            wv = np.clip((vp-vg[vi])/(vg[1]-vg[0]), 0, 1)
            for da in (0, 1):
                for dv in (0, 1):
                    rows.append(np.arange(len(a)))
                    cols.append((ai+da)*len(vg)+vi+dv)
                    probs.append(weights[i]*weights[j]/np.pi *
                                 (wa if da else 1-wa)*(wv if dv else 1-wv))
    return coo_matrix((np.concatenate(probs), (np.concatenate(rows),np.concatenate(cols))),
                      shape=(len(a),len(a))).tocsr()


@njit
def policy_step(kg, az, expect, labor, constrained):
    # Euler plus intratemporal condition, with an exact test of the lower bound.
    nk, nz = labor.shape
    value_k = np.empty_like(labor)
    for ik in range(nk):
        k = kg[ik]
        for iz in range(nz):
            scale = az[iz]*k**ALPHA
            lower = FLOOR_LABOR if constrained else .001
            upper = .999
            l = min(upper, max(lower,labor[ik,iz]))
            for _ in range(55):
                y = scale*l**(1-ALPHA)
                c = (1-ALPHA)*y/l*(1-l)**NU/MU
                kp = (1-DELTA)*k + y-c
                x = min(kg[-1],max(kg[0],kp))
                j = min(nk-2,max(0,np.searchsorted(kg,x)-1))
                slope = (expect[j+1,iz]-expect[j,iz])/(kg[j+1]-kg[j])
                rhs = expect[j,iz] + (x-kg[j])*slope
                gap = 1/c - rhs
                if abs(gap) < 1e-11 or (constrained and l == FLOOR_LABOR and gap >= 0):
                    break
                if gap > 0:
                    upper = l
                else:
                    lower = l
                dc = -c*(ALPHA/l + NU/(1-l))
                dy = (1-ALPHA)*y/l
                derivative = -dc/c**2 - (slope if x==kp else 0.)*(dy-dc)
                new_l = l - gap/derivative
                if constrained and new_l <= FLOOR_LABOR and lower == FLOOR_LABOR:
                    l = FLOOR_LABOR
                else:
                    l = new_l if lower < new_l < upper else (lower+upper)/2
            eta = max(0.,gap) if constrained and l==FLOOR_LABOR else 0.
            value_k[ik,iz] = (ALPHA*y/k+1-DELTA)/c - (1-DELTA)*eta
            labor[ik,iz] = l
    return value_k


def solve(mesh, constrained, initial=None):
    nk, na, nv, nq = mesh
    kg = KBAR*np.exp(np.linspace(-.8,.8,nk))
    ag, vg = np.linspace(-.6,.6,na), VBAR+np.linspace(-2,2,nv)*np.log(2)
    grids = (kg,ag,vg)
    trans = transition(ag,vg,nq)
    shape = (nk,na*nv)
    az = np.repeat(np.exp(ag),nv)
    labor = np.full(shape,LABOR)
    if initial is None:
        value_k = (1/CBAR/BETA)*(kg[:,None]/KBAR)**(-.6)*np.ones(shape)
    else:
        value_k = RegularGridInterpolator(initial[0],initial[1])(
            np.stack(np.meshgrid(*grids,indexing="ij"),axis=-1)).reshape(shape)
    for it in range(1200):
        expect = BETA*(trans @ value_k.T).T
        updated = policy_step(kg,az,expect,labor,constrained)
        tolerance = np.max(np.abs(updated/value_k-1))
        value_k = updated
        if tolerance < 1e-8:
            break
    else:
        raise RuntimeError("La iteración de Euler no convergió")
    h = RegularGridInterpolator(grids,labor.reshape(nk,na,nv))
    envelope = RegularGridInterpolator(grids,value_k.reshape(nk,na,nv))
    nodes, weights = np.polynomial.hermite.hermgauss(11)
    audit_errors = []
    for a0 in (0., -.25, -.40):
        for v0 in (VBAR, VBAR+np.log(2)):
            l0 = h([[KBAR,a0,v0]])[0]
            y0 = np.exp(a0)*KBAR**ALPHA*l0**(1-ALPHA)
            c0 = (1-ALPHA)*y0/l0*(1-l0)**NU/MU
            investment = y0-c0
            kp = (1-DELTA)*KBAR+investment
            ap = .95*a0-.5*np.exp(2*v0)+np.exp(v0)*np.sqrt(2)*nodes
            vp = .2*VBAR+.8*v0+.15*np.sqrt(2)*nodes
            states = np.stack(np.broadcast_arrays(kp,ap[:,None],vp[None,:]),axis=-1)
            rhs = BETA*(weights @ envelope(states) @ weights)/np.pi
            gap = 1-c0*rhs
            if constrained and investment < 1e-7:
                assert investment > -1e-9
                gap = min(0.,gap)
            audit_errors.append(abs(gap))
    rows = []
    for a0 in (0.,-.25):
        l = h([[KBAR,a0,VBAR],[KBAR,a0,VBAR+np.log(2)]])
        y = np.exp(a0)*KBAR**ALPHA*l**(1-ALPHA)
        c = (1-ALPHA)*y/l*(1-l)**NU/MU
        rows.append(dict(nk=nk,na=na,nv=nv,nq=nq,piso=constrained,a0=a0,
                         inversion_pp=float(100*np.diff(y-c)[0]/YBAR),
                         consumo_pct=float(100*np.diff(c)[0]/CBAR),
                         iteraciones=it+1,cambio_relativo=tolerance,
                         error_euler_kkt_11_nodos=max(audit_errors)))
    return (grids,value_k.reshape(nk,na,nv)), rows


def main():
    rows = []
    for constraint in (False,True):
        initial = None
        for mesh in ((61,49,9,5),(121,97,17,7),(161,145,25,9)):
            initial, values = solve(mesh,constraint,initial)
            rows.extend(values)
            print(values,flush=True)
    pd.DataFrame(rows).to_csv(ROOT/"reviews/2026-11-29-slides05-tarde/riesgo_rbc.csv",index=False)


if __name__ == "__main__":
    main()
