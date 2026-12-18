"""puremacro.dp -- declarative front end for dynamic programs.

Declare states, shocks, choices, a reward, constraints and (optionally) an
equilibrium condition as symbolic equations. ``Model.solve`` dispatches to
the corresponding solver. Equations use Dynare expression syntax and are
parsed by the ``.mod`` parser, so the model stays symbolic.

Targets: discrete VFI (infinite and finite horizon), the endogenous grid
method with an optional discrete choice and taste shocks (``method="egm"``),
the continuous-time HJB upwind scheme for models declared with ``drift``
(``method="hjb"``), and scalar-price stationary general equilibrium for each.
Use ``load_ha`` for Aiyagari and Huggett transitions. With ``load_economy``,
specify your own named market equations and policy experiments.
Use ``Model.categorical`` for action-dependent probabilities and optionally
``Model.continuous`` for a bounded scalar decision. ``differentiate_mod``
reports local sensitivities of supported stationary problems. For pension
reforms with endogenous retirement, see ``load_olg`` and ``solve_olg``.
"""
from __future__ import annotations

from puremacro.dp._expr import ModelSpecError, crra
from puremacro.dp._panel import Panel
from puremacro.dp._results import DPSolution
from puremacro.dp.model import Model
from puremacro.dp.equilibria import EquilibriumSet, StationaryEquilibrium, enumerate_equilibria
from puremacro.dp.processes import AR1, Jump, Markov
from puremacro.dp.modfile import explain_mod, load_mod, solve_mod
from puremacro.dp.refinement import refine_decision
from puremacro.dp.olg import OLGModel, OLGSteadyState, OLGTransition, load_olg, solve_olg
from puremacro.dp.sensitivity import DPSensitivity, differentiate_mod
from puremacro.dp.estimation import DPEstimate, DPSimulation, estimate_mod
from puremacro.dp.portfolio import PortfolioRefinement, audit_portfolio, refine_portfolio
from puremacro.dp.economy import Economy, EconomySteadyState, EconomyTransition, load_economy, solve_economy
from puremacro.dp.ha import HAModel, HASteadyState, HATransition, load_ha, solve_ha

__all__ = ["AR1", "DPSolution", "Jump", "Markov", "Model", "ModelSpecError", "Panel", "crra",
           "OLGModel", "OLGSteadyState", "OLGTransition", "load_olg", "solve_olg",
           "DPSensitivity", "differentiate_mod",
           "DPEstimate", "DPSimulation", "estimate_mod",
           "PortfolioRefinement", "audit_portfolio", "refine_portfolio",
           "Economy", "EconomySteadyState", "EconomyTransition", "load_economy", "solve_economy",
           "HAModel", "HASteadyState", "HATransition", "load_ha", "solve_ha",
           "EquilibriumSet", "StationaryEquilibrium", "enumerate_equilibria", "refine_decision", "explain_mod", "load_mod", "solve_mod"]
