"""Yarn configuration models and stockinette gauge normalization (SPEC.md Section 4)."""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

_HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")

# Geometric lower bound of the stockinette loop-length ratio (L_loop / d) as w_hat -> 0:
# lambda(w_hat, h_hat) = 2 * sqrt(h_hat^2 + 1) + (pi / 2) * w_hat + (pi / 2)
MIN_LOOP_LENGTH_RATIO: float = 2.0 + math.pi / 2.0

# Standard Japanese hand-knit stockinette density calibration (effective lofted yarn diameter):
# - Standard (`plump=False`): d/w = 0.52 (w_hat = 1.923), aspect = 0.74 -> lambda ~= 8.07
# - Plump / bulky (`plump=True`): d/w = 0.58 (w_hat = 1.724), aspect = 0.74 -> lambda ~= 7.52
# Matches Japanese commercial yarn labels:
#   中細 2.0mm -> ~26x35 | 合太 2.3mm -> ~22.6x30.5 | 並太 2.7mm -> ~19.3x26
#   アラン 3.2mm -> ~16.3x22 | 極太 3.9mm -> ~13.3x18
STANDARD_DIAMETER_TO_WIDTH_RATIO: float = 0.52
PLUMP_DIAMETER_TO_WIDTH_RATIO: float = 0.58
STANDARD_ASPECT_RATIO: float = 0.74
STANDARD_LOOP_LENGTH_RATIO: float = 8.07
PLUMP_LOOP_LENGTH_RATIO: float = 7.52

# Default continuous physics baselines (preserve Phase 2-2 behavior when omitted)
DEFAULT_STANDARD_COMPRESSIBILITY: float = 0.35
DEFAULT_PLUMP_COMPRESSIBILITY: float = 0.82
DEFAULT_ELASTICITY: float = 0.72

FiberType = Literal[
    "wool",
    "acrylic",
    "cotton",
    "alpaca",
    "mohair",
    "linen",
    "silk",
    "nylon",
]
SpinningStyle = Literal["crisp", "standard", "bulky"]

# Deterministic feel-style presets shared 1:1 between Python (`yarn.py`) and Studio UI (`app.js`)
# for the Simple Gauge (`かんたんゲージ`) mode — verified buckling-safe ranges.
SIMPLE_STYLE_SPECS: dict[SpinningStyle, dict[str, float | bool]] = {
    "crisp": {
        "fill_ratio": 0.48,
        "compressibility": 0.18,
        "elasticity": 0.45,
        "plump": False,
    },
    "standard": {
        "fill_ratio": 0.52,
        "compressibility": 0.38,
        "elasticity": 0.72,
        "plump": False,
    },
    "bulky": {
        "fill_ratio": 0.58,
        "compressibility": 0.82,
        "elasticity": 0.80,
        "plump": True,
    },
}


def compute_simple_gauge_spec(
    stitches_per_10cm: float,
    style: SpinningStyle = "standard",
) -> dict[str, float | bool]:
    """Deterministically derive effective diameter & continuous mechanics for Simple Gauge mode."""
    if stitches_per_10cm <= 0.0:
        raise ValueError("stitches_per_10cm must be strictly positive.")
    spec = SIMPLE_STYLE_SPECS[style]
    fill_ratio = float(spec["fill_ratio"])
    stitch_width_mm = 100.0 / stitches_per_10cm
    diameter_mm = round(max(0.5, min(12.0, stitch_width_mm * fill_ratio)), 2)
    return {
        "diameter_mm": diameter_mm,
        "fill_ratio": fill_ratio,
        "compressibility": float(spec["compressibility"]),
        "elasticity": float(spec["elasticity"]),
        "plump": bool(spec["plump"]),
    }


# Standard dry solid fiber densities (g/cm^3) used to invert air porosity from label weight/length.
FIBER_DENSITY_G_CM3: dict[FiberType, float] = {
    "cotton": 1.54,
    "linen": 1.50,
    "silk": 1.34,
    "wool": 1.31,
    "alpaca": 1.31,
    "mohair": 1.31,
    "acrylic": 1.17,
    "nylon": 1.14,
}

# Per-fiber intrinsic mechanical & visual surface priors:
# (compressibility, elasticity, fuzz_density, fuzz_length_mm, roughness, sheen, twist_definition)
_FIBER_PRIORS: dict[FiberType, tuple[float, float, float, float, float, float, float]] = {
    "wool": (0.45, 0.84, 0.13, 0.95, 0.78, 0.52, 0.70),
    "acrylic": (0.62, 0.74, 0.14, 1.00, 0.76, 0.58, 0.62),
    "cotton": (0.16, 0.20, 0.03, 0.35, 0.70, 0.38, 0.88),
    "alpaca": (0.58, 0.42, 0.42, 2.10, 0.74, 0.76, 0.48),
    "mohair": (0.72, 0.55, 0.86, 3.50, 0.82, 0.90, 0.32),
    "linen": (0.12, 0.12, 0.04, 0.40, 0.64, 0.58, 0.86),
    "silk": (0.22, 0.32, 0.02, 0.25, 0.34, 0.88, 0.82),
    "nylon": (0.30, 0.72, 0.04, 0.35, 0.54, 0.72, 0.78),
}


def recommended_diameter_for_gauge(
    stitches_per_10cm: float,
    *,
    plump: bool = False,
    compressibility: float | None = None,
) -> float:
    """Return the recommended effective lofted yarn diameter (mm) for a 10cm stitch gauge."""
    if stitches_per_10cm <= 0.0:
        raise ValueError("stitches_per_10cm must be strictly positive.")
    stitch_width_mm = 100.0 / stitches_per_10cm
    if compressibility is not None:
        t = max(0.0, min(1.0, (compressibility - 0.15) / 0.70))
        ratio = 0.48 + 0.11 * t
    else:
        ratio = PLUMP_DIAMETER_TO_WIDTH_RATIO if plump else STANDARD_DIAMETER_TO_WIDTH_RATIO
    return round(stitch_width_mm * ratio, 2)


class FiberBlendItem(BaseModel):
    """One fiber component and its percentage weight on a commercial yarn label."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fiber: FiberType
    percent: float = Field(gt=0.0, le=100.0)


class LabelSpecConfig(BaseModel):
    """Commercial yarn band specification (weight, length, fiber blend, spinning style)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ball_weight_g: float = Field(gt=0.0, le=2000.0)
    ball_length_m: float = Field(gt=0.0, le=10000.0)
    fibers: tuple[FiberBlendItem, ...] = Field(min_length=1, max_length=6)
    spinning_style: SpinningStyle = "standard"

    @model_validator(mode="before")
    @classmethod
    def _coerce_fibers_dict(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        fibers_raw = data.get("fibers")
        if isinstance(fibers_raw, dict):
            converted = [
                {"fiber": k, "percent": float(v)}
                for k, v in fibers_raw.items()
                if v is not None and float(v) > 0.0
            ]
            return {**data, "fibers": converted}
        return data

    @property
    def normalized_fibers(self) -> dict[FiberType, float]:
        """Return mass fractions summing to 1.0 (combining duplicate fiber entries if any)."""
        totals: dict[FiberType, float] = {}
        for item in self.fibers:
            totals[item.fiber] = totals.get(item.fiber, 0.0) + float(item.percent)
        grand = sum(totals.values())
        return {k: v / grand for k, v in totals.items()}


class LabelPhysicsEstimate(BaseModel):
    """Inverted yarn fiber physics and recommended visual/mechanical parameters from a label."""

    model_config = ConfigDict(frozen=True)

    # Inverted physical diagnostics
    tex: float
    meters_per_gram: float
    avg_fiber_density_g_cm3: float
    core_diameter_mm: float
    recommended_diameter_mm: float
    estimated_diameter_mm: float
    air_fraction: float
    air_category: Literal["dense", "standard", "bulky"]
    fill_ratio: float

    # Recommended continuous physics & surface parameters
    plump: bool
    compressibility: float
    elasticity: float
    fuzz_density: float
    fuzz_length_mm: float
    roughness: float
    sheen: float
    twist_definition: float
    recommended_stitches_per_10cm: float
    recommended_rows_per_10cm: float


def compute_label_physics(
    label: LabelSpecConfig,
    *,
    stitches_per_10cm: float | None = None,
    rows_per_10cm: float | None = None,
    diameter_mm: float | None = None,
) -> LabelPhysicsEstimate:
    """Invert linear density, pure solid core diameter, air porosity, and surface priors.

    - `tex = (ball_weight_g / ball_length_m) * 1000`
    - `avg_rho = 1 / sum(w_i / rho_i)` (exact volume-conserving blend fiber density)
    - `d_core = 2 * sqrt(tex / (1000 * pi * avg_rho))` (mm, zero-air fiber core)
    - `phi = clip(1 - (d_core / d_eff)^2, 0.0, 0.99)` (air porosity / loft fraction)
    """
    tex = (label.ball_weight_g / label.ball_length_m) * 1000.0
    m_per_g = label.ball_length_m / label.ball_weight_g

    blend = label.normalized_fibers
    # Exact solid volume conservation: V_total = sum(m_i / rho_i) -> rho_avg = 1 / sum(w_i / rho_i)
    inv_rho = sum(w / FIBER_DENSITY_G_CM3[f] for f, w in blend.items())
    avg_rho = 1.0 / max(inv_rho, 1e-6)
    d_core = 2.0 * math.sqrt(tex / (1000.0 * math.pi * avg_rho))

    # Weighted intrinsic fiber priors
    f_comp = sum(w * _FIBER_PRIORS[f][0] for f, w in blend.items())
    f_elas = sum(w * _FIBER_PRIORS[f][1] for f, w in blend.items())
    f_fuzz_d = sum(w * _FIBER_PRIORS[f][2] for f, w in blend.items())
    f_fuzz_l = sum(w * _FIBER_PRIORS[f][3] for f, w in blend.items())
    f_rough = sum(w * _FIBER_PRIORS[f][4] for f, w in blend.items())
    f_sheen = sum(w * _FIBER_PRIORS[f][5] for f, w in blend.items())
    f_twist = sum(w * _FIBER_PRIORS[f][6] for f, w in blend.items())

    style = label.spinning_style
    # Target stitch fill ratio d_eff / stitch_width and loft caps by spinning style
    style_fill = {"crisp": 0.48, "standard": 0.52, "bulky": 0.58}[style]
    style_default_loft = {"crisp": 3.50, "standard": 3.85, "bulky": 4.95}[style]
    style_max_loft = {"crisp": 4.20, "standard": 4.80, "bulky": 6.00}[style]
    min_phys_diam = max(0.5, 1.35 * d_core)

    # Always compute pure recommended diameter from label + gauge + spinning style first
    # so passing a manually fine-tuned `diameter_mm` never overwrites `recommended_diameter_mm`.
    if stitches_per_10cm is not None and stitches_per_10cm > 0.0:
        w_mm = 100.0 / stitches_per_10cm
        raw_d = w_mm * style_fill
        # Protect against non-physical solid collapse (< 1.35*d_core) or turning lace into rope.
        rec_d_eff = max(min_phys_diam, min(raw_d, style_max_loft * d_core))
    else:
        # Estimate diameter directly from d_core * style loft factor when gauge is not supplied.
        rec_d_eff = max(min_phys_diam, d_core * style_default_loft)
        w_mm = rec_d_eff / style_fill

    rec_d_eff = round(max(0.5, min(12.0, rec_d_eff)), 2)

    if diameter_mm is not None and diameter_mm > 0.0:
        d_eff = round(max(0.5, min(12.0, max(min_phys_diam, float(diameter_mm)))), 2)
        if stitches_per_10cm is None or stitches_per_10cm <= 0.0:
            w_mm = d_eff / style_fill
    else:
        d_eff = rec_d_eff

    fill_ratio = d_eff / max(w_mm, 1e-6)
    air_fraction = max(0.0, min(0.99, 1.0 - (d_core / max(d_eff, 1e-6)) ** 2))

    # Map air porosity + fiber prior + spinning style -> continuous compressibility & elasticity.
    porosity_signal = max(0.0, min(1.0, (air_fraction - 0.90) / 0.075))
    style_comp_bias = {"crisp": -0.18, "standard": 0.0, "bulky": 0.24}[style]
    compressibility = max(
        0.05,
        min(0.98, 0.55 * f_comp + 0.45 * porosity_signal + style_comp_bias),
    )

    style_elas_bias = {"crisp": -0.05, "standard": 0.0, "bulky": 0.05}[style]
    elasticity = max(0.05, min(0.98, f_elas + style_elas_bias))

    # Surface texture adjustments from spinning style
    style_fuzz_mul = {"crisp": 0.65, "standard": 1.0, "bulky": 1.15}[style]
    style_twist_bias = {"crisp": 0.08, "standard": 0.0, "bulky": -0.14}[style]
    style_rough_bias = {"crisp": -0.04, "standard": 0.0, "bulky": 0.04}[style]

    fuzz_density = max(0.0, min(1.0, f_fuzz_d * style_fuzz_mul))
    fuzz_length_mm = max(0.0, min(8.0, f_fuzz_l * style_fuzz_mul))
    roughness = max(0.15, min(0.98, f_rough + style_rough_bias))
    sheen = max(0.0, min(1.0, f_sheen))
    twist_definition = max(0.10, min(1.0, f_twist + style_twist_bias))

    plump = style == "bulky" or compressibility >= 0.65
    if air_fraction >= 0.945 or style == "bulky":
        air_category: Literal["dense", "standard", "bulky"] = "bulky"
    elif air_fraction <= 0.920 or style == "crisp":
        air_category = "dense"
    else:
        air_category = "standard"

    rec_sts = (
        round(stitches_per_10cm, 1)
        if stitches_per_10cm is not None and stitches_per_10cm > 0.0
        else round(100.0 / w_mm, 1)
    )
    rec_rows = (
        round(rows_per_10cm, 1)
        if rows_per_10cm is not None and rows_per_10cm > 0.0
        else round(rec_sts / STANDARD_ASPECT_RATIO, 1)
    )

    return LabelPhysicsEstimate(
        tex=round(tex, 1),
        meters_per_gram=round(m_per_g, 2),
        avg_fiber_density_g_cm3=round(avg_rho, 3),
        core_diameter_mm=round(d_core, 3),
        recommended_diameter_mm=rec_d_eff,
        estimated_diameter_mm=d_eff,
        air_fraction=round(air_fraction, 4),
        air_category=air_category,
        fill_ratio=round(fill_ratio, 3),
        plump=plump,
        compressibility=round(compressibility, 3),
        elasticity=round(elasticity, 3),
        fuzz_density=round(fuzz_density, 3),
        fuzz_length_mm=round(fuzz_length_mm, 2),
        roughness=round(roughness, 2),
        sheen=round(sheen, 2),
        twist_definition=round(twist_definition, 2),
        recommended_stitches_per_10cm=rec_sts,
        recommended_rows_per_10cm=rec_rows,
    )


estimate_yarn_from_label = compute_label_physics


def _validate_hex_color(value: str) -> str:
    if not _HEX_COLOR_RE.match(value):
        raise ValueError(f"Invalid hex color '{value}'. Expected '#RRGGBB'.")
    return value.upper()


HexColor = Annotated[str, AfterValidator(_validate_hex_color)]


def _validate_positive_weights(
    weights: tuple[float, ...] | None,
    expected_len: int,
    field_name: str,
) -> tuple[float, ...] | None:
    if weights is None:
        return None
    if len(weights) != expected_len:
        raise ValueError(
            f"'{field_name}' length ({len(weights)}) must match color count ({expected_len})."
        )
    if any(w <= 0.0 for w in weights):
        raise ValueError(f"All values in '{field_name}' must be strictly positive.")
    return weights


def _normalize_weights(weights: tuple[float, ...] | None, count: int) -> tuple[float, ...]:
    if weights is None:
        uniform = 1.0 / count
        return tuple(uniform for _ in range(count))
    total = sum(weights)
    return tuple(w / total for w in weights)


class SolidColorConfig(BaseModel):
    """Single solid color with subtle natural-fiber brightness micro-variation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pattern: Literal["solid"] = "solid"
    base_color: HexColor
    variation: float = Field(default=0.05, ge=0.0, le=0.5)


class MelangeColorConfig(BaseModel):
    """Heathered / melange / marled multi-color yarn (2-4 colors)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pattern: Literal["melange"] = "melange"
    colors: tuple[HexColor, ...] = Field(min_length=2, max_length=4)
    weights: tuple[float, ...] | None = None
    # 0.0 = fine frosted/heathered blend, 1.0 = coarse marled / held-together strands
    granularity: float = Field(default=0.5, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_weights(self) -> MelangeColorConfig:
        _validate_positive_weights(self.weights, len(self.colors), "weights")
        return self

    @property
    def normalized_weights(self) -> tuple[float, ...]:
        return _normalize_weights(self.weights, len(self.colors))


class TweedColorConfig(BaseModel):
    """Tweed yarn with base color and flecked neps (base + 1-3 nep colors = 2-4 total)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pattern: Literal["tweed"] = "tweed"
    base_color: HexColor
    base_variation: float = Field(default=0.04, ge=0.0, le=0.5)
    nep_colors: tuple[HexColor, ...] = Field(min_length=1, max_length=3)
    nep_weights: tuple[float, ...] | None = None
    nep_size_mm: float = Field(default=1.5, gt=0.0, le=15.0)
    nep_frequency: float = Field(default=0.25, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_nep_weights(self) -> TweedColorConfig:
        _validate_positive_weights(self.nep_weights, len(self.nep_colors), "nep_weights")
        return self

    @property
    def normalized_nep_weights(self) -> tuple[float, ...]:
        return _normalize_weights(self.nep_weights, len(self.nep_colors))


GradientRepeatMode = Literal["cycle", "ping_pong", "clamp"]


class GradientStop(BaseModel):
    """Single color stop and physical segment length (meters) for variegated/gradient yarns."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    color: HexColor
    length_m: float = Field(ge=0.01, le=2000.0)


class GradientColorConfig(BaseModel):
    """Long- or short-pitch variegated / self-striping / gradient cake yarn (2-10 stops)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pattern: Literal["gradient"] = "gradient"
    stops: tuple[GradientStop, ...] = Field(min_length=2, max_length=10)
    # 0.0 = crisp step change, 0.5 = center 50% pure solid + smooth transitions, 1.0 = full blend
    transition: float = Field(default=0.45, ge=0.0, le=1.0)
    repeat_mode: GradientRepeatMode = "cycle"
    # Phase offset into the effective cycle [0.0, 1.0)
    start_offset: float = Field(default=0.0, ge=0.0, lt=1.0)
    # Subtle natural fiber tonal variation within solid segments
    variation: float = Field(default=0.04, ge=0.0, le=0.5)

    @property
    def effective_stops(self) -> tuple[GradientStop, ...]:
        """Return stops expanded for one effective cycle (ping_pong avoids doubling end stops)."""
        if self.repeat_mode == "ping_pong" and len(self.stops) >= 3:
            return (*self.stops, *self.stops[-2:0:-1])
        return self.stops

    @property
    def raw_total_length_m(self) -> float:
        """Sum of user-entered stop lengths in meters."""
        return float(sum(s.length_m for s in self.stops))

    @property
    def effective_cycle_length_m(self) -> float:
        """Total yarn length (meters) for one complete effective cycle."""
        return float(sum(s.length_m for s in self.effective_stops))

    @property
    def effective_cycle_length_mm(self) -> float:
        """Total yarn length (millimeters) for one complete effective cycle."""
        return self.effective_cycle_length_m * 1000.0


ColorConfig = Annotated[
    SolidColorConfig | MelangeColorConfig | TweedColorConfig | GradientColorConfig,
    Field(discriminator="pattern"),
]


class SlubConfig(BaseModel):
    """Longitudinal yarn thickness variation (slub yarn parameters)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # Relative radius modulation amplitude (e.g. 0.35 -> +/-35% radius variation)
    amplitude: float = Field(default=0.0, ge=0.0, lt=0.9)
    pitch_mm: float = Field(default=30.0, gt=0.0, le=500.0)
    irregularity: float = Field(default=0.3, ge=0.0, le=1.0)
    affect_physics: bool = False

    @property
    def is_enabled(self) -> bool:
        return self.amplitude > 0.0


class ThicknessConfig(BaseModel):
    """Base yarn thickness (radius or diameter) and optional slub modulation.

    Accepts either `radius_mm` or `diameter_mm` (mutually exclusive) and stores
    `radius_mm` canonically.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    radius_mm: float = Field(gt=0.0, le=20.0)
    plump: bool = False
    compressibility: float | None = Field(default=None, ge=0.0, le=1.0)
    elasticity: float | None = Field(default=None, ge=0.0, le=1.0)
    slub: SlubConfig = Field(default_factory=SlubConfig)

    @model_validator(mode="before")
    @classmethod
    def _resolve_diameter_or_radius(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        has_radius = "radius_mm" in data and data["radius_mm"] is not None
        has_diameter = "diameter_mm" in data and data["diameter_mm"] is not None
        if has_radius and has_diameter:
            raise ValueError("Specify either 'radius_mm' or 'diameter_mm', not both.")
        if has_diameter:
            diameter = data["diameter_mm"]
            if not isinstance(diameter, (int, float)) or isinstance(diameter, bool):
                raise ValueError("'diameter_mm' must be a positive number.")
            if diameter <= 0:
                raise ValueError("'diameter_mm' must be greater than 0.")
            converted = {k: v for k, v in data.items() if k != "diameter_mm"}
            converted["radius_mm"] = float(diameter) / 2.0
            return converted
        return data

    @property
    def diameter_mm(self) -> float:
        return self.radius_mm * 2.0

    @property
    def effective_compressibility(self) -> float:
        """Continuous cross-section squashability in [0, 1] (falls back cleanly to `plump`)."""
        if self.compressibility is not None:
            return float(self.compressibility)
        return DEFAULT_PLUMP_COMPRESSIBILITY if self.plump else DEFAULT_STANDARD_COMPRESSIBILITY

    @property
    def effective_elasticity(self) -> float:
        """Continuous fiber crimp elasticity in [0, 1] (defaults to classic wool baseline)."""
        if self.elasticity is not None:
            return float(self.elasticity)
        return DEFAULT_ELASTICITY


class AbsoluteGaugeConfig(BaseModel):
    """Standard stockinette gauge given in physical stitches & rows per 10 cm."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: Literal["absolute"] = "absolute"
    stitches_per_10cm: float = Field(gt=0.0, le=200.0)
    rows_per_10cm: float = Field(gt=0.0, le=300.0)


class RelativeGaugeConfig(BaseModel):
    """Standard stockinette gauge given as dimensionless loop tightness & aspect ratio."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: Literal["relative"] = "relative"
    # L_loop / d (must exceed geometric minimum 2 + pi/2 ~= 3.571)
    loop_length_ratio: float = Field(gt=3.6, le=40.0)
    # stitch_height / stitch_width (typically ~0.65 - 0.85 for hand-knit stockinette)
    aspect_ratio: float = Field(default=0.75, gt=0.2, le=3.0)


GaugeConfig = Annotated[
    AbsoluteGaugeConfig | RelativeGaugeConfig,
    Field(discriminator="mode"),
]


class NormalizedGauge(BaseModel):
    """Canonical internal gauge representation shared by topology and physics stages."""

    model_config = ConfigDict(frozen=True)

    # Dimensionless ratios (normalized by yarn diameter d = 2 * radius_mm)
    loop_length_ratio: float = Field(gt=MIN_LOOP_LENGTH_RATIO)
    aspect_ratio: float = Field(gt=0.0)
    stitch_width_ratio: float = Field(gt=0.0)
    stitch_height_ratio: float = Field(gt=0.0)

    # Physical equivalents derived from diameter_mm
    stitch_width_mm: float = Field(gt=0.0)
    stitch_height_mm: float = Field(gt=0.0)
    loop_length_mm: float = Field(gt=0.0)
    stitches_per_10cm: float = Field(gt=0.0)
    rows_per_10cm: float = Field(gt=0.0)


def normalize_gauge(gauge: GaugeConfig, diameter_mm: float) -> NormalizedGauge:
    """Convert either absolute or relative gauge into identical dimensionless & physical values.

    Uses the bijective 3D stockinette loop-length relation:
        lambda = 2 * sqrt(h_hat^2 + 1) + (pi / 2) * w_hat + (pi / 2)
    where w_hat = w / d, h_hat = h / d = alpha * w_hat, and lambda = L_loop / d.

    Inversion for relative mode uses the cancellation-free Citardauq quadratic root:
        w_hat = 2 * (C^2 - 4) / (pi * C + sqrt(16 * alpha^2 * (C^2 - 4) + 4 * pi^2))
    where C = lambda - pi / 2 > 2.
    """
    if diameter_mm <= 0.0:
        raise ValueError("diameter_mm must be strictly positive.")

    if isinstance(gauge, AbsoluteGaugeConfig):
        w_mm = 100.0 / gauge.stitches_per_10cm
        h_mm = 100.0 / gauge.rows_per_10cm
        w_hat = w_mm / diameter_mm
        h_hat = h_mm / diameter_mm
        alpha = h_mm / w_mm
        lam = 2.0 * math.hypot(h_hat, 1.0) + (math.pi / 2.0) * w_hat + (math.pi / 2.0)
        loop_length_mm = lam * diameter_mm
        return NormalizedGauge(
            loop_length_ratio=lam,
            aspect_ratio=alpha,
            stitch_width_ratio=w_hat,
            stitch_height_ratio=h_hat,
            stitch_width_mm=w_mm,
            stitch_height_mm=h_mm,
            loop_length_mm=loop_length_mm,
            stitches_per_10cm=gauge.stitches_per_10cm,
            rows_per_10cm=gauge.rows_per_10cm,
        )

    lam = gauge.loop_length_ratio
    alpha = gauge.aspect_ratio
    c = lam - math.pi / 2.0
    if c <= 2.0:
        raise ValueError(
            f"loop_length_ratio ({lam}) must exceed geometric minimum "
            f"({MIN_LOOP_LENGTH_RATIO:.4f})."
        )
    d_term = c * c - 4.0
    discriminant = 16.0 * alpha * alpha * d_term + 4.0 * math.pi * math.pi
    w_hat = (2.0 * d_term) / (math.pi * c + math.sqrt(discriminant))
    h_hat = alpha * w_hat
    w_mm = w_hat * diameter_mm
    h_mm = h_hat * diameter_mm
    loop_length_mm = lam * diameter_mm
    return NormalizedGauge(
        loop_length_ratio=lam,
        aspect_ratio=alpha,
        stitch_width_ratio=w_hat,
        stitch_height_ratio=h_hat,
        stitch_width_mm=w_mm,
        stitch_height_mm=h_mm,
        loop_length_mm=loop_length_mm,
        stitches_per_10cm=100.0 / w_mm,
        rows_per_10cm=100.0 / h_mm,
    )


class FuzzConfig(BaseModel):
    """Surface stray-fiber halo parameters (post-relaxation visual tuning)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    density: float = Field(default=0.12, ge=0.0, le=1.0)
    length_mm: float = Field(default=0.9, ge=0.0, le=15.0)


class LusterConfig(BaseModel):
    """PBR surface reflectance parameters (Roughness / Sheen)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    roughness: float = Field(default=0.75, ge=0.0, le=1.0)
    sheen: float = Field(default=0.6, ge=0.0, le=1.0)


class TwistConfig(BaseModel):
    """Yarn ply twist geometry & normal-map crispness parameters."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    plies: int = Field(default=4, ge=1, le=12)
    pitch_mm: float = Field(default=8.0, gt=0.0, le=100.0)
    direction: Literal["S", "Z"] = "S"
    definition: float = Field(default=0.6, ge=0.0, le=1.0)


class SurfaceTextureConfig(BaseModel):
    """Visual surface parameters adjustable without re-running physics relaxation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fuzz: FuzzConfig = Field(default_factory=FuzzConfig)
    luster: LusterConfig = Field(default_factory=LusterConfig)
    twist: TwistConfig = Field(default_factory=TwistConfig)


class YarnConfig(BaseModel):
    """Complete yarn specification loaded from YAML/JSON (SPEC.md Section 4)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = 1
    name: str = Field(min_length=1)
    id: str | None = None
    description: str = ""
    color: ColorConfig
    thickness: ThicknessConfig
    gauge: GaugeConfig
    surface: SurfaceTextureConfig = Field(default_factory=SurfaceTextureConfig)
    label_spec: LabelSpecConfig | None = None

    @property
    def normalized_gauge(self) -> NormalizedGauge:
        """Return gauge converted to unified dimensionless ratios and physical dimensions."""
        return normalize_gauge(self.gauge, self.thickness.diameter_mm)

    def physics_cache_key(self) -> str:
        """Deterministic hash of physics-affecting yarn properties (SPEC.md 4.2).

        Yarns sharing thickness, normalized gauge, and physics-active slub settings
        yield the same key so relaxed 3D centerlines can be reused when only color
        or surface parameters change.
        """
        ng = self.normalized_gauge
        slub = self.thickness.slub
        slub_payload = (
            {
                "amplitude": round(slub.amplitude, 6),
                "pitch_mm": round(slub.pitch_mm, 6),
                "irregularity": round(slub.irregularity, 6),
            }
            if slub.affect_physics and slub.is_enabled
            else None
        )
        payload = {
            "radius_mm": round(self.thickness.radius_mm, 6),
            "compressibility": round(self.thickness.effective_compressibility, 3),
            "elasticity": round(self.thickness.effective_elasticity, 3),
            "loop_length_ratio": round(ng.loop_length_ratio, 6),
            "aspect_ratio": round(ng.aspect_ratio, 6),
            "slub": slub_payload,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
