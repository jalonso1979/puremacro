"""MAV Universal Dual-Background Plot Styling System.

Provides high visual contrast, aesthetic appeal, and WCAG 2 accessibility
across both pitch-black backdrops (#000000, e.g. Juno dark mode) and pure-white
backdrops (#FFFFFF, e.g. light mode / print publication) without requiring
runtime mode toggling.

Key Mathematical Properties:
- Relative luminance window: 0.10 <= L <= 0.30 for all data colors.
  - WCAG 2 contrast ratio against #000000: CR = (L + 0.05) / 0.05 = 20L + 1 >= 3.0:1.
  - WCAG 2 contrast ratio against #FFFFFF: CR = 1.05 / (L + 0.05) >= 3.0:1.
  - Minimax optimal point: L* ~= 0.1791 yielding CR ~= 4.58:1 on both backgrounds.
- Universal 6-color palette (Okabe Blue, Rust/Terra Cotta, Sea Green, Gold/Ochre,
  Berry/Magenta, Dark Cyan/Teal) verified colorblind-safe under deuteranopia and protanopia.
- Semantic neutral elements: text and spines in #767676 (CR >= 4.5:1 on black and white).
- Alpha-blended recession shading (#808080 at alpha 0.20) and confidence bands (alpha 0.22).
- Redundant encoding: linestyles and markers paired with colors for monochrome/print clarity.
"""
from __future__ import annotations

import sys
from typing import Any, Dict, List, Sequence, Tuple, Union

from cycler import cycler
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# 1. Primary 6-Color Universal Dual-Background Palette
# ---------------------------------------------------------------------------
# Every color strictly satisfies 0.10 <= L <= 0.30, achieving CR >= 3.0:1
# against both #000000 and #FFFFFF.
UNIVERSAL_COLORS: List[str] = [
    "#0072B2",  # S1: Okabe Blue (L=0.1525, CR black 4.05:1, white 5.19:1)
    "#BA4800",  # S2: Rust / Terra Cotta (L=0.1507, CR black 4.01:1, white 5.23:1)
    "#2E8B57",  # S3: Sea Green (L=0.1973, CR black 4.95:1, white 4.25:1)
    "#B58900",  # S4: Gold / Ochre (L=0.2772, CR black 6.54:1, white 3.21:1)
    "#B83D7C",  # S5: Berry / Magenta (L=0.1498, CR black 4.00:1, white 5.25:1)
    "#00838F",  # S6: Dark Cyan / Teal (L=0.1822, CR black 4.64:1, white 4.52:1)
]

COLOR_NAMES: List[str] = [
    "Okabe Blue",
    "Rust / Terra Cotta",
    "Sea Green",
    "Gold / Ochre",
    "Berry / Magenta",
    "Dark Cyan / Teal",
]

# Distinct linestyles paired with series for redundant print/monochrome legibility
LINESTYLES: List[Any] = [
    "-",                    # S1: solid
    (0, (6, 3)),            # S2: dashed
    (0, (5, 2, 1, 2)),      # S3: dash-dot
    (0, (1.5, 2.5)),        # S4: dotted
    (0, (4, 4)),            # S5: loosely dashed
    (0, (3, 1, 1, 1)),      # S6: densely dash-dotted
]

# Distinct markers paired with series
MARKERS: List[str] = ["o", "s", "^", "D", "h", "P"]

# ---------------------------------------------------------------------------
# 2. Semantic Support Elements
# ---------------------------------------------------------------------------
# Neutral gray #767676 (L=0.1812) achieves CR=4.62:1 on black and CR=4.54:1 on white,
# exceeding the WCAG AA normal-text threshold (4.5:1) simultaneously on both.
SEMANTIC_COLORS: Dict[str, Any] = {
    "text": "#767676",
    "spine": "#767676",
    "note": "#888888",
    "grid": "#888888",
    "grid_alpha": 0.25,
    "grid_lw": 0.5,
    "grid_linestyle": ":",
    "recession": "#808080",
    "recession_alpha": 0.20,
    "recession_edge": "#767676",
    "band": "#808080",
    "band_alpha": 0.22,
    "band_edge": "#767676",
    "arrow": "#767676",
}

# Explicit aliases for drop-in compatibility with figuras_curso.py
TINTA = SEMANTIC_COLORS["text"]
NOTA = SEMANTIC_COLORS["note"]
REJILLA = SEMANTIC_COLORS["grid"]
SPINE = SEMANTIC_COLORS["spine"]
RECESION_HEX = SEMANTIC_COLORS["recession"]
RECESION_ALPHA = SEMANTIC_COLORS["recession_alpha"]
RECESION = (128 / 255, 128 / 255, 128 / 255, RECESION_ALPHA)
BANDA_HEX = SEMANTIC_COLORS["band"]
BANDA_ALPHA = SEMANTIC_COLORS["band_alpha"]
BANDA = (128 / 255, 128 / 255, 128 / 255, BANDA_ALPHA)
BANDA_BORDE = SEMANTIC_COLORS["band_edge"]
FLECHA = dict(arrowstyle="->", color=SEMANTIC_COLORS["arrow"], lw=1.0)

# Categorical and bar groupings
BARRA_COLORES: Tuple[str, ...] = (UNIVERSAL_COLORS[0], UNIVERSAL_COLORS[1], UNIVERSAL_COLORS[2])
BARRA_GRIS: Tuple[str, ...] = BARRA_COLORES
BARRA_HATCH: Tuple[str, ...] = ("//", "..", "")

# Scatter episodes (e.g. Beveridge curves)
EPISODIO_MARCA: Tuple[str, ...] = ("o", "s", "^", "D")
EPISODIO_COLORES: Tuple[str, ...] = (
    UNIVERSAL_COLORS[0],
    UNIVERSAL_COLORS[1],
    UNIVERSAL_COLORS[2],
    UNIVERSAL_COLORS[3],
)
EPISODIO_GRIS: Tuple[str, ...] = EPISODIO_COLORES

# ---------------------------------------------------------------------------
# 3. Fixed Series Dictionaries (Escalera)
# ---------------------------------------------------------------------------
S1: Dict[str, Any] = dict(color=UNIVERSAL_COLORS[0], linestyle=LINESTYLES[0], linewidth=2.2)
S2: Dict[str, Any] = dict(color=UNIVERSAL_COLORS[1], linestyle=LINESTYLES[1], linewidth=2.2)
S3: Dict[str, Any] = dict(color=UNIVERSAL_COLORS[2], linestyle=LINESTYLES[2], linewidth=2.4)
S4: Dict[str, Any] = dict(color=UNIVERSAL_COLORS[3], linestyle=LINESTYLES[3], linewidth=2.2)
S5: Dict[str, Any] = dict(color=UNIVERSAL_COLORS[4], linestyle=LINESTYLES[4], linewidth=2.2)
S6: Dict[str, Any] = dict(color=UNIVERSAL_COLORS[5], linestyle=LINESTYLES[5], linewidth=2.2)
ESCALERA: Tuple[Dict[str, Any], ...] = (S1, S2, S3, S4, S5, S6)

# Cycler combining color, linestyle, and marker
UNIVERSAL_CYCLER = cycler(color=UNIVERSAL_COLORS) + cycler(linestyle=LINESTYLES) + cycler(marker=MARKERS)
COLOR_CYCLER = cycler(color=UNIVERSAL_COLORS)


# ---------------------------------------------------------------------------
# 4. Pure Python/NumPy Color Mathematics & WCAG 2 Formulas
# ---------------------------------------------------------------------------
def srgb_to_linear(rgb: Union[Sequence[float], np.ndarray]) -> np.ndarray:
    """Converts sRGB components in [0, 1] to linear RGB."""
    c = np.asarray(rgb, dtype=float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(linear: Union[Sequence[float], np.ndarray]) -> np.ndarray:
    """Converts linear RGB components in [0, 1] to sRGB."""
    c = np.clip(np.asarray(linear, dtype=float), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * (c ** (1.0 / 2.4)) - 0.055)


def hex_to_rgb(hex_code: str) -> np.ndarray:
    """Converts a hex color string (e.g. '#0072B2' or '0072B2') to RGB array in [0, 1]."""
    h = hex_code.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=float)


def rgb_to_hex(rgb: Union[Sequence[float], np.ndarray]) -> str:
    """Converts RGB array in [0, 1] to uppercase hex string (e.g. '#0072B2')."""
    arr = np.clip(np.round(np.asarray(rgb, dtype=float) * 255.0), 0, 255).astype(int)
    return f"#{arr[0]:02X}{arr[1]:02X}{arr[2]:02X}"


def relative_luminance(color: Union[str, Sequence[float], np.ndarray, float]) -> float:
    """Computes WCAG 2 relative luminance L in [0.0, 1.0].
    
    Accepts hex string, RGB tuple/array (normalized in [0, 1] or byte in [0, 255]),
    or float luminance directly.
    """
    if isinstance(color, (int, float)) and not isinstance(color, bool):
        return float(color)
    if isinstance(color, str):
        rgb = hex_to_rgb(color)
    else:
        arr = np.asarray(color, dtype=float)
        if np.any(arr > 1.0):
            arr = arr / 255.0
        rgb = arr[:3]
    lin = srgb_to_linear(rgb)
    return float(0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2])


def contrast_ratio(
    c1: Union[str, Sequence[float], np.ndarray, float],
    c2: Union[str, Sequence[float], np.ndarray, float]
) -> float:
    """Computes the WCAG 2 contrast ratio between two colors or relative luminances.
    
    CR(L1, L2) = (max(L1, L2) + 0.05) / (min(L1, L2) + 0.05)
    Always returns a float >= 1.0.
    """
    l1 = relative_luminance(c1)
    l2 = relative_luminance(c2)
    hi, lo = max(l1, l2), min(l1, l2)
    return float((hi + 0.05) / (lo + 0.05))


def is_dual_compliant(
    color: Union[str, Sequence[float], np.ndarray, float],
    min_cr: float = 3.0
) -> bool:
    """Returns True if the color achieves contrast ratio >= min_cr against both
    pitch black (#000000, L=0.0) and pure white (#FFFFFF, L=1.0).
    """
    cr_black = contrast_ratio(color, "#000000")
    cr_white = contrast_ratio(color, "#FFFFFF")
    return bool(cr_black >= min_cr and cr_white >= min_cr)


# ---------------------------------------------------------------------------
# 5. Color Vision Deficiency (CVD) Simulation in Pure NumPy
# ---------------------------------------------------------------------------
class CVDSimulator:
    """Color Vision Deficiency simulation in pure NumPy.
    
    Implements:
    1. Machado, Oliveira, and Fernandes (2009) physiologically-based spectral shift model.
    2. Viénot, Brettel, and Mollon (1999) projection model.
    3. CIELAB Delta E*ab (CIE 1976) color difference calculations.
    """

    # Machado et al. (2009) matrices for complete dichromacy (severity alpha=1.0)
    MACHADO_MATRICES: Dict[str, np.ndarray] = {
        "protanopia": np.array([
            [0.152286, 1.052583, -0.204868],
            [0.114503, 0.786281,  0.099216],
            [-0.003882, -0.048116, 1.051998]
        ]),
        "deuteranopia": np.array([
            [0.367322, 0.860646, -0.227968],
            [0.280085, 0.672501,  0.047413],
            [-0.011820, 0.042940,  0.968881]
        ]),
        "tritanopia": np.array([
            [1.255528, -0.076749, -0.178779],
            [-0.078411, 0.930809,  0.147602],
            [0.004733,  0.691367,  0.303900]
        ]),
    }

    # Viénot et al. (1999) linear RGB projection matrices
    VIENOT_MATRICES: Dict[str, np.ndarray] = {
        "protanopia": np.array([
            [0.56667, 0.43333, 0.00000],
            [0.55833, 0.44167, 0.00000],
            [0.00000, 0.24167, 0.75833]
        ]),
        "deuteranopia": np.array([
            [0.625, 0.375, 0.000],
            [0.700, 0.300, 0.000],
            [0.000, 0.300, 0.700]
        ]),
        "tritanopia": np.array([
            [0.950, 0.050, 0.000],
            [0.000, 0.43333, 0.56667],
            [0.000, 0.47500, 0.52500]
        ]),
    }

    @classmethod
    def simulate_rgb(
        cls,
        rgb: Union[Sequence[float], np.ndarray],
        deficiency: str = "deuteranopia",
        model: str = "machado"
    ) -> np.ndarray:
        """Simulates color perception under a given dichromacy."""
        d = deficiency.lower()
        matrices = cls.MACHADO_MATRICES if model.lower() == "machado" else cls.VIENOT_MATRICES
        if d not in matrices:
            raise ValueError(f"Unknown deficiency '{deficiency}'. Choose protanopia, deuteranopia, or tritanopia.")
        
        matrix = matrices[d]
        lin = srgb_to_linear(rgb)
        sim_lin = lin @ matrix.T
        return linear_to_srgb(sim_lin)

    @classmethod
    def simulate_hex(
        cls,
        hex_code: str,
        deficiency: str = "deuteranopia",
        model: str = "machado"
    ) -> str:
        """Simulates perception of a hex string under dichromacy."""
        rgb = hex_to_rgb(hex_code)
        sim_rgb = cls.simulate_rgb(rgb, deficiency=deficiency, model=model)
        return rgb_to_hex(sim_rgb)

    @staticmethod
    def rgb_to_cielab(rgb: Union[Sequence[float], np.ndarray]) -> np.ndarray:
        """Converts sRGB in [0, 1] to CIE 1976 L*a*b* under standard D65 illuminant."""
        lin = srgb_to_linear(rgb)
        # sRGB to XYZ matrix (D65)
        M = np.array([
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041]
        ])
        xyz = lin @ M.T
        # Normalize by D65 reference white
        xyz_n = np.array([0.95047, 1.00000, 1.08883])
        xyz = xyz / xyz_n
        
        delta = 6.0 / 29.0
        delta_cubed = delta ** 3
        factor = 1.0 / (3.0 * delta ** 2)
        offset = 4.0 / 29.0
        
        # Piecewise transfer function f(t)
        def f(t: np.ndarray) -> np.ndarray:
            return np.where(t > delta_cubed, np.cbrt(np.maximum(t, 0.0)), factor * t + offset)
        
        fx = f(xyz[..., 0])
        fy = f(xyz[..., 1])
        fz = f(xyz[..., 2])
        
        L = 116.0 * fy - 16.0
        a = 500.0 * (fx - fy)
        b = 200.0 * (fy - fz)
        return np.stack([L, a, b], axis=-1)

    @classmethod
    def delta_e(
        cls,
        c1: Union[str, Sequence[float], np.ndarray],
        c2: Union[str, Sequence[float], np.ndarray]
    ) -> float:
        """Computes CIE 1976 Euclidean color difference Delta E*ab between two colors."""
        rgb1 = hex_to_rgb(c1) if isinstance(c1, str) else np.asarray(c1, dtype=float)[:3]
        rgb2 = hex_to_rgb(c2) if isinstance(c2, str) else np.asarray(c2, dtype=float)[:3]
        lab1 = cls.rgb_to_cielab(rgb1)
        lab2 = cls.rgb_to_cielab(rgb2)
        return float(np.linalg.norm(lab1 - lab2))


# ---------------------------------------------------------------------------
# 6. Styling Helpers & Matplotlib rcParams Configurator
# ---------------------------------------------------------------------------
def get_color_cycle() -> List[str]:
    """Returns a copy of the active universal 6-color palette."""
    return list(UNIVERSAL_COLORS)


def get_series_cycler(with_markers: bool = False) -> cycler:
    """Returns a matplotlib property cycler.
    
    If with_markers is True, pairs color, linestyle, and marker.
    Otherwise pairs color and linestyle.
    """
    if with_markers:
        return UNIVERSAL_CYCLER
    return cycler(color=UNIVERSAL_COLORS) + cycler(linestyle=LINESTYLES)


def palette(n: int) -> List[str]:
    """Returns n colors from the universal palette (cycling if n > 6)."""
    if n <= 0:
        return []
    if n <= len(UNIVERSAL_COLORS):
        return UNIVERSAL_COLORS[:n]
    return (UNIVERSAL_COLORS * (n // len(UNIVERSAL_COLORS) + 1))[:n]


def styles(n: int) -> List[Any]:
    """Returns n linestyles from the universal style sequence (cycling if needed)."""
    if n <= 0:
        return []
    if n <= len(LINESTYLES):
        return LINESTYLES[:n]
    return (LINESTYLES * (n // len(LINESTYLES) + 1))[:n]


def apply_course_style(transparent: bool = False) -> None:
    """Configures matplotlib rcParams for universal dual-background legibility.
    
    When transparent is False, sets clean white backgrounds for print/PDF publication.
    When transparent is True, sets transparent figure and axes backgrounds for
    Juno / dark notebook containers.
    In both modes, text, spines, and ticks use #767676 (CR >= 4.5:1 on black and white),
    and data lines use the universal color cycle.
    """
    try:
        from _nbstyle import repair_ft2font_enums
        repair_ft2font_enums()
    except Exception:
        pass

    facecolor = "none" if transparent else "white"

    rc: Dict[str, Any] = {
        "font.size": 13,
        "axes.titlesize": 14,
        "axes.labelsize": 13,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "savefig.format": "pdf",
        "figure.facecolor": facecolor,
        "axes.facecolor": facecolor,
        "savefig.facecolor": facecolor,
        "text.color": SEMANTIC_COLORS["text"],
        "axes.labelcolor": SEMANTIC_COLORS["text"],
        "axes.edgecolor": SEMANTIC_COLORS["spine"],
        "xtick.color": SEMANTIC_COLORS["spine"],
        "ytick.color": SEMANTIC_COLORS["spine"],
        "axes.grid": True,
        "grid.color": SEMANTIC_COLORS["grid"],
        "grid.linewidth": SEMANTIC_COLORS["grid_lw"],
        "grid.linestyle": SEMANTIC_COLORS["grid_linestyle"],
        "grid.alpha": SEMANTIC_COLORS["grid_alpha"],
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "lines.linewidth": 2.0,
        "hatch.linewidth": 0.7,
        "axes.prop_cycle": cycler(color=UNIVERSAL_COLORS),
    }
    rc["savefig.transparent"] = bool(transparent)

    plt.rcParams.update(rc)


def sombrear_recesion(
    ax: plt.Axes,
    x0: Any,
    x1: Any,
    *,
    facecolor: Any = RECESION_HEX,
    alpha: float = RECESION_ALPHA,
    edgecolor: Any = SPINE,
    lw: float = 0.6,
    linestyle: str = ":",
    zorder: int = 0
) -> Any:
    """Helper to draw an alpha-blended recession span with subtle boundary edge."""
    return ax.axvspan(
        x0,
        x1,
        facecolor=facecolor,
        alpha=alpha,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=linestyle,
        zorder=zorder,
    )
