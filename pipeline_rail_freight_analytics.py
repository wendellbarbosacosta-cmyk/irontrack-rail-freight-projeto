"""IronTrack Analytics — Eficiência Ferroviária & Cargas Pesadas.

Auditoria analítica vetorizada (PEP 8) de 500 composições ferroviárias
(501,97 Bi TKU/ano) seguindo padrões regulatórios ANTT e benchmarks AAR
Class I Railroads, com gráficos Seaborn (300 DPI) e Plotly Dark via CDN.

Regras de Negócio:
    1. Velocidade Média Comercial (VMC): Elite >= 26,0 km/h | Crítico < 20,0
    2. Terminal Dwell Time (Pátio): Ágil <= 18,0 h | Retenção Crítica > 28,0 h
    3. Consumo Específico Diesel: Eficiente <= 4,20 L/kTKB | Severo > 5,20

Execução:
    python pipeline_rail_freight_analytics.py
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Dict, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import seaborn as sns  # noqa: E402

# Constantes regulatórias (ANTT / AAR Class I Railroads)
BASE_DIR: Path = Path(__file__).resolve().parent
OUTPUT_DIR: Path = BASE_DIR / "outputs_irontrack"
DATASET_PATH: Path = BASE_DIR / "dataset_ferrovia_cargas_irontrack.csv"

VMC_ELITE_TARGET_KMH: float = 26.0
VMC_CRITICAL_THRESHOLD_KMH: float = 20.0
DWELL_ELITE_TARGET_HOURS: float = 18.0
DWELL_CRITICAL_THRESHOLD_HOURS: float = 28.0
FUEL_ELITE_TARGET_L_KTKB: float = 4.20
FUEL_CRITICAL_THRESHOLD_L_KTKB: float = 5.20

TIER_VMC_ELITE = "Escoamento Elite (>= 26 km/h)"
TIER_VMC_WARN = "Gargalo Moderado (20–25,9 km/h)"
TIER_VMC_CRIT = "Congestionamento Crítico (< 20 km/h)"

TIER_DWELL_AGILE = "Pátio Ágil (<= 18h)"
TIER_DWELL_WARN = "Retenção Moderada (18,1h–28h)"
TIER_DWELL_CRIT = "Retenção Crítica (> 28h)"

TIER_FUEL_EFF = "Tração Eficiente (<= 4,2 L/kTKB)"
TIER_FUEL_WARN = "Desvio Moderado (4,21–5,2 L/kTKB)"
TIER_FUEL_CRIT = "Queima Severa (> 5,2 L/kTKB)"

TRUE_TOKENS = frozenset({"sim", "s", "true", "1", "yes"})
FALSE_TOKENS = frozenset({"nao", "não", "n", "false", "0", "no"})

REQUIRED_COLUMNS: Tuple[str, ...] = (
    "train_id",
    "month",
    "corridor",
    "cargo_type",
    "has_wayside_ptc",
    "monthly_tku_millions",
    "commercial_speed_kmh",
    "terminal_dwell_hours",
    "fuel_consumption_l_ktkb",
    "asset_reliability_pct",
    "wayside_alerts_count",
    "excess_fuel_cost_brl",
    "dwell_demurrage_cost_brl",
    "track_disruption_cost_brl",
    "total_annual_loss_brl",
    "avoidable_loss_brl",
    "velocity_tier",
    "dwell_tier",
    "fuel_efficiency_tier",
)


@dataclass(frozen=True)
class RailPlanConfig:
    """Parâmetros de investimento do Plano Ferrovia 4.0."""

    enable_wayside_ptc: bool = True
    enable_trip_optimizer: bool = True
    enable_yard_scheduling_ai: bool = True
    wayside_ptc_capex_brl: float = 68_000_000.0
    trip_optimizer_capex_brl: float = 38_000_000.0
    yard_scheduling_capex_brl: float = 34_000_000.0


@dataclass(frozen=True)
class CorridorSpec:
    """Parâmetros operacionais e de risco por corredor ferroviário."""

    name: str
    weight: float
    base_tku: float
    ptc_rate: float
    speed_pen: float
    dwell_pen: float
    fuel_pen: float
    loss_scale: float


@dataclass(frozen=True)
class CargoSpec:
    """Parâmetros de carga e severidade de custo por composição."""

    name: str
    weight: float
    ptc_bonus: float
    tku_factor: float
    cost_factor: float


CORRIDOR_SPECS: Tuple[CorridorSpec, ...] = (
    CorridorSpec(
        "Corredor Norte-Sul Grãos (MT → Santos)",
        0.25,
        96.0,
        0.26,
        1.8,
        3.6,
        0.34,
        1.38,
    ),
    CorridorSpec(
        "Corredor Sudeste Minério & Siderurgia (MG → RJ/SP)",
        0.22,
        108.0,
        0.32,
        1.3,
        2.6,
        0.26,
        1.25,
    ),
    CorridorSpec(
        "Corredor Centro-Leste Celulose & Açúcar (GO/MG → ES)",
        0.20,
        72.0,
        0.48,
        0.4,
        1.0,
        0.10,
        0.96,
    ),
    CorridorSpec(
        "Corredor Nordeste Industrial & Fertilizantes (BA/MA → Itaqui)",
        0.18,
        64.0,
        0.52,
        0.1,
        0.3,
        0.05,
        0.85,
    ),
    CorridorSpec(
        "Corredor Sul Intermodal & Contêineres (PR/SC → Paranaguá)",
        0.15,
        56.0,
        0.78,
        -1.1,
        -2.0,
        -0.18,
        0.68,
    ),
)

CARGO_SPECS: Tuple[CargoSpec, ...] = (
    CargoSpec(
        "Trens Unitários de Grãos (120 Vagões Hopper)",
        0.24,
        -0.10,
        1.22,
        1.32,
    ),
    CargoSpec(
        "Composições Pesadas de Minério & Aço (GDT)", 0.22, -0.06, 1.30, 1.24
    ),
    CargoSpec(
        "Trens de Açúcar, Celulose & Fertilizantes (HFT)",
        0.20,
        0.02,
        0.94,
        0.96,
    ),
    CargoSpec("Cargas Gerais & Derivados Químicos (Tanque)", 0.18, 0.05, 0.82, 0.86),
    CargoSpec(
        "Intermodal Double-Stack & Contêineres (Benchmark)",
        0.16,
        0.24,
        0.78,
        0.62,
    ),
)


def parse_bool_flag(series: pd.Series) -> np.ndarray:
    """Converte com segurança flags Sim/Não, 0/1 ou bool para ndarray bool."""
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.to_numpy(dtype=bool)
    if pd.api.types.is_numeric_dtype(series.dtype):
        return series.to_numpy(dtype=float) != 0

    normalized = series.astype(str).str.strip().str.lower()
    invalid = sorted(set(normalized.unique()) - TRUE_TOKENS - FALSE_TOKENS)
    if invalid:
        bad = ", ".join(invalid)
        raise ValueError(f"Valores booleanos inválidos em flag: {bad}")
    return normalized.isin(TRUE_TOKENS).to_numpy(dtype=bool)


def classify_velocity_tier(speed_kmh: float) -> str:
    """Regra 1: Classifica Velocidade Média Comercial (VMC)."""
    if speed_kmh >= VMC_ELITE_TARGET_KMH:
        return TIER_VMC_ELITE
    if speed_kmh >= VMC_CRITICAL_THRESHOLD_KMH:
        return TIER_VMC_WARN
    return TIER_VMC_CRIT


def classify_dwell_tier(dwell_hours: float) -> str:
    """Regra 2: Classifica Terminal Dwell Time (permanência em pátio)."""
    if dwell_hours <= DWELL_ELITE_TARGET_HOURS:
        return TIER_DWELL_AGILE
    if dwell_hours <= DWELL_CRITICAL_THRESHOLD_HOURS:
        return TIER_DWELL_WARN
    return TIER_DWELL_CRIT


def classify_fuel_tier(fuel_l_ktkb: float) -> str:
    """Regra 3: Classifica consumo específico de diesel de tração."""
    if fuel_l_ktkb <= FUEL_ELITE_TARGET_L_KTKB:
        return TIER_FUEL_EFF
    if fuel_l_ktkb <= FUEL_CRITICAL_THRESHOLD_L_KTKB:
        return TIER_FUEL_WARN
    return TIER_FUEL_CRIT


def classify_velocity_tiers(values: pd.Series | np.ndarray) -> np.ndarray:
    """Classificador vetorizado de Velocidade Média Comercial (ANTT)."""
    arr = np.asarray(values, dtype=float)
    return np.select(
        [arr >= VMC_ELITE_TARGET_KMH, arr >= VMC_CRITICAL_THRESHOLD_KMH],
        [TIER_VMC_ELITE, TIER_VMC_WARN],
        default=TIER_VMC_CRIT,
    )


def classify_dwell_tiers(values: pd.Series | np.ndarray) -> np.ndarray:
    """Classificador vetorizado de Terminal Dwell Time (AAR Class I)."""
    arr = np.asarray(values, dtype=float)
    return np.select(
        [arr <= DWELL_ELITE_TARGET_HOURS, arr <= DWELL_CRITICAL_THRESHOLD_HOURS],
        [TIER_DWELL_AGILE, TIER_DWELL_WARN],
        default=TIER_DWELL_CRIT,
    )


def classify_fuel_tiers(values: pd.Series | np.ndarray) -> np.ndarray:
    """Classificador vetorizado de consumo específico de diesel."""
    arr = np.asarray(values, dtype=float)
    return np.select(
        [arr <= FUEL_ELITE_TARGET_L_KTKB, arr <= FUEL_CRITICAL_THRESHOLD_L_KTKB],
        [TIER_FUEL_EFF, TIER_FUEL_WARN],
        default=TIER_FUEL_CRIT,
    )


def _validate_schema(df: pd.DataFrame) -> None:
    """Valida se todas as 19 colunas canônicas estão presentes."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        cols_str = ", ".join(missing)
        raise ValueError(f"Colunas obrigatórias ausentes: {cols_str}")


def generate_synthetic_rail_dataset(
    n_trains: int = 500, seed: int = 42
) -> pd.DataFrame:
    """Gera base determinística 100% vetorizada no schema de 19 colunas."""
    rng = np.random.default_rng(seed)

    c_names = np.array([c.name for c in CORRIDOR_SPECS], dtype=object)
    c_weights = np.array([c.weight for c in CORRIDOR_SPECS], dtype=float)
    c_tku = np.array([c.base_tku for c in CORRIDOR_SPECS], dtype=float)
    c_ptc = np.array([c.ptc_rate for c in CORRIDOR_SPECS], dtype=float)
    c_spd = np.array([c.speed_pen for c in CORRIDOR_SPECS], dtype=float)
    c_dwl = np.array([c.dwell_pen for c in CORRIDOR_SPECS], dtype=float)
    c_ful = np.array([c.fuel_pen for c in CORRIDOR_SPECS], dtype=float)
    c_scl = np.array([c.loss_scale for c in CORRIDOR_SPECS], dtype=float)

    k_names = np.array([k.name for k in CARGO_SPECS], dtype=object)
    k_weights = np.array([k.weight for k in CARGO_SPECS], dtype=float)
    k_ptc = np.array([k.ptc_bonus for k in CARGO_SPECS], dtype=float)
    k_tku = np.array([k.tku_factor for k in CARGO_SPECS], dtype=float)
    k_cst = np.array([k.cost_factor for k in CARGO_SPECS], dtype=float)

    ci = rng.choice(len(CORRIDOR_SPECS), size=n_trains, p=c_weights)
    ki = rng.choice(len(CARGO_SPECS), size=n_trains, p=k_weights)

    ptc_prob = np.clip(c_ptc[ci] + k_ptc[ki], 0.12, 0.92)
    has_ptc = rng.random(n_trains) < ptc_prob
    monthly_tku = np.round(
        c_tku[ci] * k_tku[ki] * rng.uniform(0.84, 1.18, size=n_trains), 1
    )

    speed = np.round(
        np.where(
            has_ptc,
            np.clip(
                26.8 + rng.uniform(0, 5.4, n_trains) - c_spd[ci] * 0.45,
                24.4,
                33.8,
            ),
            np.clip(
                20.4 - rng.uniform(0, 6.2, n_trains) - c_spd[ci] * 0.72,
                12.2,
                22.8,
            ),
        ),
        1,
    )
    dwell = np.round(
        np.where(
            has_ptc,
            np.clip(
                12.8 + rng.uniform(0, 6.0, n_trains) + c_dwl[ci] * 0.32,
                10.2,
                21.5,
            ),
            np.clip(
                28.6 + rng.uniform(0, 11.4, n_trains) + c_dwl[ci] * 0.85,
                23.5,
                44.5,
            ),
        ),
        1,
    )
    fuel = np.round(
        np.where(
            has_ptc,
            np.clip(
                3.64 + rng.uniform(0, 0.62, n_trains) + c_ful[ci] * 0.20,
                3.38,
                4.48,
            ),
            np.clip(
                5.28 + rng.uniform(0, 1.18, n_trains) + c_ful[ci] * 0.65,
                4.85,
                6.95,
            ),
        ),
        2,
    )
    reliability = np.round(
        np.where(
            has_ptc,
            np.minimum(99.4, 96.2 + rng.uniform(0, 2.8, n_trains)),
            np.maximum(81.5, 90.4 - rng.uniform(0, 7.4, n_trains)),
        ),
        1,
    )
    alerts = np.where(
        has_ptc,
        rng.integers(0, 3, size=n_trains),
        rng.integers(4, 15, size=n_trains),
    ).astype(np.int64)

    scale = c_scl[ci] * k_cst[ki] * (monthly_tku / 82.0)
    excess_fuel = np.maximum(0.0, fuel - 4.0)
    excess_dwell = np.maximum(0.0, dwell - 17.0)
    speed_deficit = np.maximum(0.0, 26.0 - speed)

    fuel_cost = np.round(
        np.where(
            has_ptc,
            (135_000 + excess_fuel * 180_000) * scale,
            (310_000 + excess_fuel * 270_000)
            * scale
            * rng.uniform(0.90, 1.12, n_trains),
        )
    )
    dwell_cost = np.round(
        np.where(
            has_ptc,
            (145_000 + excess_dwell * 22_000) * scale,
            (290_000 + excess_dwell * 26_000 + speed_deficit * 32_000)
            * scale
            * rng.uniform(0.90, 1.12, n_trains),
        )
    )
    disruption_cost = np.round(
        np.where(
            has_ptc,
            (95_000 + alerts * 24_000) * scale,
            (220_000 + alerts * 42_000)
            * scale
            * rng.uniform(0.88, 1.12, n_trains),
        )
    )

    total_loss = fuel_cost + dwell_cost + disruption_cost
    avoidable_loss = np.round(total_loss * np.where(has_ptc, 0.22, 0.84))

    train_ids = [f"IRN-{9501 + i}" for i in range(n_trains)]
    months = [f"2025-{(i % 12) + 1:02d}" for i in range(n_trains)]
    return pd.DataFrame(
        {
            "train_id": train_ids,
            "month": months,
            "corridor": c_names[ci],
            "cargo_type": k_names[ki],
            "has_wayside_ptc": np.where(has_ptc, "Sim", "Nao"),
            "monthly_tku_millions": monthly_tku,
            "commercial_speed_kmh": speed,
            "terminal_dwell_hours": dwell,
            "fuel_consumption_l_ktkb": fuel,
            "asset_reliability_pct": reliability,
            "wayside_alerts_count": alerts,
            "excess_fuel_cost_brl": fuel_cost,
            "dwell_demurrage_cost_brl": dwell_cost,
            "track_disruption_cost_brl": disruption_cost,
            "total_annual_loss_brl": total_loss,
            "avoidable_loss_brl": avoidable_loss,
            "velocity_tier": classify_velocity_tiers(speed),
            "dwell_tier": classify_dwell_tiers(dwell),
            "fuel_efficiency_tier": classify_fuel_tiers(fuel),
        }
    )


def load_or_generate_dataset(
    csv_path: Path = DATASET_PATH, n_trains: int = 500, seed: int = 42
) -> pd.DataFrame:
    """Carrega CSV calibrado sem sobrescrevê-lo, ou gera base sintética."""
    path = Path(csv_path)
    if path.exists():
        df = pd.read_csv(path)
        _validate_schema(df)
        return df
    return generate_synthetic_rail_dataset(n_trains=n_trains, seed=seed)


def apply_business_rules(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica de forma vetorizada as 3 regras ANTT / AAR Class I."""
    enriched = df.copy()
    enriched["velocity_tier"] = classify_velocity_tiers(
        enriched["commercial_speed_kmh"]
    )
    enriched["dwell_tier"] = classify_dwell_tiers(
        enriched["terminal_dwell_hours"]
    )
    enriched["fuel_efficiency_tier"] = classify_fuel_tiers(
        enriched["fuel_consumption_l_ktkb"]
    )
    return enriched


def compute_executive_kpis(df: pd.DataFrame) -> Dict[str, Any]:
    """Calcula os KPIs executivos consolidados da malha ferroviária."""
    _validate_schema(df)
    ptc_bool = parse_bool_flag(df["has_wayside_ptc"])
    total_loss = float(df["total_annual_loss_brl"].sum())
    avoidable_loss = float(df["avoidable_loss_brl"].sum())

    return {
        "n_trains": int(len(df)),
        "annual_tku_billions": round(
            float(df["monthly_tku_millions"].sum() * 12.0 / 1000.0), 2
        ),
        "total_annual_loss_brl": round(total_loss),
        "avoidable_loss_brl": round(avoidable_loss),
        "avoidable_pct": round((avoidable_loss / total_loss) * 100.0, 1)
        if total_loss
        else 0.0,
        "dwell_demurrage_cost_brl": round(
            float(df["dwell_demurrage_cost_brl"].sum())
        ),
        "excess_fuel_cost_brl": round(float(df["excess_fuel_cost_brl"].sum())),
        "track_disruption_cost_brl": round(
            float(df["track_disruption_cost_brl"].sum())
        ),
        "mean_vmc_kmh": round(float(df["commercial_speed_kmh"].mean()), 1),
        "vmc_critical_count": int(
            (df["commercial_speed_kmh"] < VMC_CRITICAL_THRESHOLD_KMH).sum()
        ),
        "mean_dwell_hours": round(float(df["terminal_dwell_hours"].mean()), 1),
        "dwell_critical_count": int(
            (df["terminal_dwell_hours"] > DWELL_CRITICAL_THRESHOLD_HOURS).sum()
        ),
        "mean_fuel_l_ktkb": round(
            float(df["fuel_consumption_l_ktkb"].mean()), 2
        ),
        "fuel_critical_count": int(
            (df["fuel_consumption_l_ktkb"] > FUEL_CRITICAL_THRESHOLD_L_KTKB).sum()
        ),
        "mean_reliability_pct": round(
            float(df["asset_reliability_pct"].mean()), 1
        ),
        "ptc_trains": int(ptc_bool.sum()),
        "ptc_coverage_pct": round(float(ptc_bool.mean() * 100.0), 1),
    }


def _aggregate_losses(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Agrega perdas evitáveis e participação Pareto por dimensão."""
    total_avoidable = float(df["avoidable_loss_brl"].sum())
    tmp = df.copy()
    tmp["_ptc"] = parse_bool_flag(tmp["has_wayside_ptc"]).astype(float)
    agg = (
        tmp.groupby(group_col, as_index=False)
        .agg(
            trains=("train_id", "count"),
            avoidable_loss_brl=("avoidable_loss_brl", "sum"),
            vmc_medio_kmh=("commercial_speed_kmh", "mean"),
            dwell_medio_h=("terminal_dwell_hours", "mean"),
            ptc_pct=("_ptc", lambda s: float(s.mean() * 100.0)),
        )
        .sort_values("avoidable_loss_brl", ascending=False)
        .reset_index(drop=True)
    )
    agg["share_pct"] = (
        (agg["avoidable_loss_brl"] / total_avoidable) * 100.0
        if total_avoidable
        else 0.0
    )
    return agg


def responder_pergunta_1(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Q1: Concentração Pareto por corredor e tipo de composição."""
    _validate_schema(df)
    return {
        "by_corridor": _aggregate_losses(df, "corridor"),
        "by_cargo": _aggregate_losses(df, "cargo_type"),
    }


def responder_pergunta_2(df: pd.DataFrame) -> Dict[str, float]:
    """Q2: Impacto causal de Wayside IoT + PTC vs Despacho Legado."""
    _validate_schema(df)
    ptc_bool = parse_bool_flag(df["has_wayside_ptc"])
    ptc_df = df[ptc_bool]
    leg_df = df[~ptc_bool]

    crit_v = df[df["commercial_speed_kmh"] < VMC_CRITICAL_THRESHOLD_KMH]
    elite_v = df[df["commercial_speed_kmh"] >= VMC_ELITE_TARGET_KMH]

    ptc_loss = float(ptc_df["total_annual_loss_brl"].mean())
    leg_loss = float(leg_df["total_annual_loss_brl"].mean())
    crit_loss = float(crit_v["total_annual_loss_brl"].mean())
    elite_loss = float(elite_v["total_annual_loss_brl"].mean())

    return {
        "ptc_trains": int(len(ptc_df)),
        "legacy_trains": int(len(leg_df)),
        "ptc_vmc_kmh": round(float(ptc_df["commercial_speed_kmh"].mean()), 1),
        "legacy_vmc_kmh": round(
            float(leg_df["commercial_speed_kmh"].mean()), 1
        ),
        "ptc_dwell_h": round(float(ptc_df["terminal_dwell_hours"].mean()), 1),
        "legacy_dwell_h": round(
            float(leg_df["terminal_dwell_hours"].mean()), 1
        ),
        "ptc_fuel_l_ktkb": round(
            float(ptc_df["fuel_consumption_l_ktkb"].mean()), 2
        ),
        "legacy_fuel_l_ktkb": round(
            float(leg_df["fuel_consumption_l_ktkb"].mean()), 2
        ),
        "ptc_avg_loss_brl": round(ptc_loss),
        "legacy_avg_loss_brl": round(leg_loss),
        "legacy_loss_multiplier": round(leg_loss / ptc_loss, 1),
        "critical_vmc_loss_multiplier": round(crit_loss / elite_loss, 1),
    }


def simulate_ferrovia_4_0(
    df: pd.DataFrame,
    config: RailPlanConfig = RailPlanConfig(),
) -> Dict[str, Any]:
    """Q3: Simulação vetorizada do Plano Ferrovia 4.0."""
    _validate_schema(df)

    speed = df["commercial_speed_kmh"].to_numpy(dtype=float).copy()
    dwell = df["terminal_dwell_hours"].to_numpy(dtype=float).copy()
    fuel = df["fuel_consumption_l_ktkb"].to_numpy(dtype=float).copy()
    has_ptc = parse_bool_flag(df["has_wayside_ptc"])
    f_cost = df["excess_fuel_cost_brl"].to_numpy(dtype=float)
    d_cost = df["dwell_demurrage_cost_brl"].to_numpy(dtype=float)
    t_cost = df["track_disruption_cost_brl"].to_numpy(dtype=float)

    n_rows = len(df)
    f_cut = np.zeros(n_rows, dtype=float)
    d_cut = np.zeros(n_rows, dtype=float)
    t_cut = np.zeros(n_rows, dtype=float)
    m1 = np.zeros(n_rows, dtype=bool)
    m2 = np.zeros(n_rows, dtype=bool)
    m3 = np.zeros(n_rows, dtype=bool)

    if config.enable_wayside_ptc:
        m1 = (~has_ptc) | (speed < VMC_ELITE_TARGET_KMH)
        speed = np.where(
            m1,
            speed
            + np.maximum(0.0, 27.6 - speed) * np.where(~has_ptc, 0.68, 0.32),
            speed,
        )
        t_cut += np.where(m1, np.where(~has_ptc, 0.72, 0.35), 0.0)
        d_cut += np.where(m1, np.where(~has_ptc, 0.18, 0.08), 0.0)

    if config.enable_trip_optimizer:
        m2 = (fuel > FUEL_ELITE_TARGET_L_KTKB) | (~has_ptc)
        fuel = np.where(
            m2,
            fuel
            - np.maximum(0.0, fuel - 3.78) * np.where(~has_ptc, 0.78, 0.45),
            fuel,
        )
        speed = np.where(m2, speed + np.where(~has_ptc, 1.8, 0.7), speed)
        f_cut += np.where(m2, np.where(~has_ptc, 0.78, 0.42), 0.0)
        t_cut += np.where(m2, 0.10, 0.0)

    if config.enable_yard_scheduling_ai:
        m3 = (dwell > DWELL_ELITE_TARGET_HOURS) | (
            speed < VMC_ELITE_TARGET_KMH
        )
        dwell = np.where(
            m3,
            dwell
            - np.maximum(0.0, dwell - 13.6) * np.where(~has_ptc, 0.76, 0.46),
            dwell,
        )
        speed = np.where(
            m3, speed + np.maximum(0.0, 29.5 - speed) * 0.38, speed
        )
        d_cut += np.where(m3, np.where(~has_ptc, 0.64, 0.34), 0.0)
        f_cut += np.where(m3, 0.08, 0.0)

    proj_speed = np.minimum(34.5, speed)
    proj_dwell = np.maximum(9.5, dwell)
    proj_fuel = np.maximum(3.35, fuel)

    fuel_sav = float((f_cost * np.minimum(0.86, f_cut)).sum())
    dwell_sav = float((d_cost * np.minimum(0.84, d_cut)).sum())
    disrupt_sav = float((t_cost * np.minimum(0.85, t_cut)).sum())
    total_savings = fuel_sav + dwell_sav + disrupt_sav

    total_capex = (
        (config.wayside_ptc_capex_brl if config.enable_wayside_ptc else 0.0)
        + (
            config.trip_optimizer_capex_brl
            if config.enable_trip_optimizer
            else 0.0
        )
        + (
            config.yard_scheduling_capex_brl
            if config.enable_yard_scheduling_ai
            else 0.0
        )
    )

    return {
        "impacted_trains": int((m1 | m2 | m3).sum()),
        "projected_speed_kmh": round(float(proj_speed.mean()), 1),
        "projected_dwell_hours": round(float(proj_dwell.mean()), 1),
        "projected_fuel_l_ktkb": round(float(proj_fuel.mean()), 2),
        "critical_trains_after": int(
            (proj_speed < VMC_CRITICAL_THRESHOLD_KMH).sum()
        ),
        "total_annual_savings_brl": round(total_savings),
        "total_capex_brl": round(total_capex),
        "net_year1_gain_brl": round(total_savings - total_capex),
        "roi_multiple": round(
            total_savings / total_capex if total_capex > 0 else 0.0, 2
        ),
        "payback_months": round(
            (total_capex / total_savings) * 12.0 if total_savings > 0 else 0.0,
            1,
        ),
    }


def generate_visualizations(
    df: pd.DataFrame, output_dir: Path = OUTPUT_DIR
) -> Tuple[Path, Path]:
    """Gera gráfico Pareto Seaborn (300 DPI) e matriz Plotly Dark CDN."""
    _validate_schema(df)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    corridor_agg = responder_pergunta_1(df)["by_corridor"].copy()
    corridor_agg["loss_millions"] = corridor_agg["avoidable_loss_brl"] / 1e6
    top2_share = float(corridor_agg["share_pct"].iloc[:2].sum())
    top2_m = float(corridor_agg["loss_millions"].iloc[:2].sum())

    q1_path = out / "01_pareto_corredores_irontrack.png"
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(
        data=corridor_agg,
        y="corridor",
        x="loss_millions",
        hue="corridor",
        palette="Blues_r",
        legend=False,
        ax=ax,
    )
    max_val = float(corridor_agg["loss_millions"].max())
    ax.set_xlim(0, max_val * 1.28)
    for idx, row in corridor_agg.iterrows():
        ax.text(
            row["loss_millions"] + max_val * 0.015,
            idx,
            f"R$ {row['loss_millions']:.1f}M ({row['share_pct']:.1f}%)",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
            color="#0F172A",
        )
    ax.set_title(
        "IronTrack (Q1) — Perdas Evitáveis por Corredor Ferroviário (R$ Mi)",
        fontsize=13,
        fontweight="bold",
        pad=24,
    )
    ax.text(
        0.5,
        1.02,
        f"Pareto: Top 2 corredores concentram {top2_share:.1f}% "
        f"(R$ {top2_m:.1f}M) das perdas evitáveis anuais",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=10,
        color="#475569",
    )
    ax.set_xlabel("Perdas Evitáveis Anuais (R$ Milhões)", fontsize=11)
    ax.set_ylabel("")
    ax.tick_params(axis="y", labelsize=9.5)
    sns.despine(ax=ax, top=True, right=True)
    fig.tight_layout()
    fig.savefig(q1_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    df_plot = df.copy()
    df_plot["operacao"] = np.where(
        parse_bool_flag(df_plot["has_wayside_ptc"]),
        "Wayside IoT + PTC Digital",
        "Despacho Legado (Rádio-Voz)",
    )
    q2_path = out / "02_matriz_vmc_dwell_interativa.html"
    scatter = px.scatter(
        df_plot,
        x="commercial_speed_kmh",
        y="terminal_dwell_hours",
        color="operacao",
        size="total_annual_loss_brl",
        hover_name="train_id",
        hover_data={
            "corridor": True,
            "cargo_type": True,
            "fuel_consumption_l_ktkb": ":.2f",
            "total_annual_loss_brl": ":,.0f",
        },
        color_discrete_map={
            "Wayside IoT + PTC Digital": "#38bdf8",
            "Despacho Legado (Rádio-Voz)": "#f43f5e",
        },
        title="IronTrack (Q2) — Matriz VMC (km/h) × Terminal Dwell Time (h)",
        labels={
            "commercial_speed_kmh": "Velocidade Média Comercial (km/h)",
            "terminal_dwell_hours": "Terminal Dwell Time (h)",
            "operacao": "Regime Operacional",
            "total_annual_loss_brl": "Perda Anual (R$)",
        },
        template="plotly_dark",
    )
    scatter.add_vline(
        x=VMC_ELITE_TARGET_KMH,
        line_dash="dash",
        line_color="#38bdf8",
        annotation_text="Meta VMC >= 26 km/h",
        annotation_position="top right",
    )
    scatter.add_hline(
        y=DWELL_ELITE_TARGET_HOURS,
        line_dash="dash",
        line_color="#fbbf24",
        annotation_text="Meta Dwell <= 18h",
        annotation_position="bottom right",
    )
    scatter.update_layout(
        margin={"l": 60, "r": 40, "t": 70, "b": 60},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "x": 0.0},
    )
    scatter.write_html(str(q2_path), include_plotlyjs="cdn")

    return q1_path, q2_path


def _configure_stdout_utf8() -> None:
    """Garante saída UTF-8 segura em consoles Windows."""
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8", errors="replace")


def run_pipeline(
    csv_path: Path = DATASET_PATH,
    output_dir: Path = OUTPUT_DIR,
) -> Dict[str, Any]:
    """Orquestra carga, auditoria ANTT/AAR, Storytelling Q1–Q3 e gráficos."""
    _configure_stdout_utf8()

    raw_df = load_or_generate_dataset(csv_path=csv_path)
    df = apply_business_rules(raw_df)
    kpis = compute_executive_kpis(df)
    q1 = responder_pergunta_1(df)
    q2 = responder_pergunta_2(df)
    sim = simulate_ferrovia_4_0(df, RailPlanConfig())
    artifacts = generate_visualizations(df, output_dir=output_dir)

    by_corr = q1["by_corridor"]
    by_cargo = q1["by_cargo"]

    print("=" * 80)
    print(
        "IRONTRACK ANALYTICS — LOGÍSTICA FERROVIÁRIA & CARGAS PESADAS"
    )
    print("=" * 80)
    print(
        f"Composições:          {kpis['n_trains']} | "
        f"TKU Anual: {kpis['annual_tku_billions']:.2f} Bi | "
        f"PTC/Wayside: {kpis['ptc_trains']}/{kpis['n_trains']} "
        f"({kpis['ptc_coverage_pct']:.1f}%)"
    )
    print(
        f"Baseline Operacional: VMC {kpis['mean_vmc_kmh']:.1f} km/h | "
        f"Dwell {kpis['mean_dwell_hours']:.1f} h | "
        f"Diesel {kpis['mean_fuel_l_ktkb']:.2f} L/kTKB | "
        f"Conf. {kpis['mean_reliability_pct']:.1f}%"
    )
    print(
        f"Perda Total / Evit.:  R$ {kpis['total_annual_loss_brl'] / 1e6:,.2f}M"
        f" / R$ {kpis['avoidable_loss_brl'] / 1e6:,.2f}M "
        f"({kpis['avoidable_pct']:.1f}%)"
    )
    print("-" * 80)
    print(
        f"Q1 Top 2 Corredores:  {by_corr['share_pct'].iloc[:2].sum():.1f}% "
        f"(R$ {by_corr['avoidable_loss_brl'].iloc[:2].sum() / 1e6:.2f}M)"
    )
    print(
        f"Q1 Top 2 Cargas:      {by_cargo['share_pct'].iloc[:2].sum():.1f}% "
        f"(R$ {by_cargo['avoidable_loss_brl'].iloc[:2].sum() / 1e6:.2f}M)"
    )
    print(
        f"Q2 PTC vs Legado:     VMC {q2['ptc_vmc_kmh']:.1f} vs "
        f"{q2['legacy_vmc_kmh']:.1f} km/h | "
        f"Dwell {q2['ptc_dwell_h']:.1f} vs {q2['legacy_dwell_h']:.1f}h | "
        f"Custo {q2['legacy_loss_multiplier']:.1f}x maior no legado"
    )
    print(
        f"Q2 Ruptura < 20 km/h: Custo "
        f"{q2['critical_vmc_loss_multiplier']:.1f}x maior vs Elite >= 26 km/h"
    )
    print("-" * 80)
    print(
        f"Q3 Ferrovia 4.0 ({sim['impacted_trains']} trens | "
        f"CAPEX R$ {sim['total_capex_brl'] / 1e6:.2f}M):"
    )
    print(
        f"   VMC {sim['projected_speed_kmh']:.1f} km/h | "
        f"Dwell {sim['projected_dwell_hours']:.1f} h | "
        f"Diesel {sim['projected_fuel_l_ktkb']:.2f} L/kTKB | "
        f"Críticos: {sim['critical_trains_after']}"
    )
    print(
        f"   Economia R$ {sim['total_annual_savings_brl'] / 1e6:,.2f}M | "
        f"Líquido R$ {sim['net_year1_gain_brl'] / 1e6:,.2f}M | "
        f"ROI {sim['roi_multiple']:.2f}x | Payback {sim['payback_months']:.1f}m"
    )
    print("-" * 80)
    print("Artefatos: " + " | ".join(path.name for path in artifacts))
    print("=" * 80)

    return {
        "kpis": kpis,
        "q1": q1,
        "q2": q2,
        "sim": sim,
        "artifacts": artifacts,
    }


if __name__ == "__main__":
    run_pipeline()
