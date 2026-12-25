"""Testes unitários e de integridade analítica do IronTrack Analytics."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline_rail_freight_analytics import (
    DATASET_PATH,
    REQUIRED_COLUMNS,
    RailPlanConfig,
    classify_dwell_tiers,
    classify_fuel_tiers,
    classify_velocity_tiers,
    compute_executive_kpis,
    generate_synthetic_rail_dataset,
    generate_visualizations,
    load_or_generate_dataset,
    parse_bool_flag,
    responder_pergunta_1,
    responder_pergunta_2,
    simulate_ferrovia_4_0,
)


@pytest.fixture(scope="module")
def calibrated_df() -> pd.DataFrame:
    """Carrega uma única vez a base calibrada de 500 composições."""
    return load_or_generate_dataset(DATASET_PATH)


def test_load_calibrated_csv_schema_and_integrity(
    calibrated_df: pd.DataFrame,
) -> None:
    """Valida contagem, 19 colunas canônicas, nulos e chave única."""
    assert len(calibrated_df) == 500
    assert tuple(calibrated_df.columns) == REQUIRED_COLUMNS
    assert int(calibrated_df.isna().sum().sum()) == 0
    assert calibrated_df["train_id"].nunique() == 500


def test_parse_bool_flag_handles_sim_nao_int_and_bool() -> None:
    """Valida conversão segura de Sim/Não, 0/1, bool e erro em inválido."""
    assert parse_bool_flag(pd.Series(["Sim", "Nao", "Não"])).tolist() == [
        True,
        False,
        False,
    ]
    assert parse_bool_flag(pd.Series([1, 0, 1])).tolist() == [
        True,
        False,
        True,
    ]
    assert parse_bool_flag(pd.Series([True, False])).tolist() == [True, False]
    with pytest.raises(ValueError, match="inválidos"):
        parse_bool_flag(pd.Series(["talvez"]))


def test_mathematical_loss_identity(calibrated_df: pd.DataFrame) -> None:
    """Garante identidade exata entre perda total e soma dos 3 vetores."""
    components = (
        calibrated_df["excess_fuel_cost_brl"]
        + calibrated_df["dwell_demurrage_cost_brl"]
        + calibrated_df["track_disruption_cost_brl"]
    )
    assert float(
        (calibrated_df["total_annual_loss_brl"] - components).abs().max()
    ) == 0.0


def test_tier_classifications_match_csv(calibrated_df: pd.DataFrame) -> None:
    """Valida 100% de aderência dos classificadores vetorizados ao CSV."""
    v_ok = (
        calibrated_df["velocity_tier"].to_numpy()
        == classify_velocity_tiers(calibrated_df["commercial_speed_kmh"])
    )
    d_ok = (
        calibrated_df["dwell_tier"].to_numpy()
        == classify_dwell_tiers(calibrated_df["terminal_dwell_hours"])
    )
    f_ok = (
        calibrated_df["fuel_efficiency_tier"].to_numpy()
        == classify_fuel_tiers(calibrated_df["fuel_consumption_l_ktkb"])
    )
    assert bool(v_ok.all())
    assert bool(d_ok.all())
    assert bool(f_ok.all())


def test_executive_kpis_baseline_accuracy(calibrated_df: pd.DataFrame) -> None:
    """Confirma KPIs executivos do baseline auditado."""
    kpis = compute_executive_kpis(calibrated_df)
    assert kpis["annual_tku_billions"] == pytest.approx(501.97, abs=0.05)
    assert kpis["total_annual_loss_brl"] / 1e6 == pytest.approx(
        1123.78, abs=0.1
    )
    assert kpis["avoidable_loss_brl"] / 1e6 == pytest.approx(888.11, abs=0.1)
    assert kpis["avoidable_pct"] == pytest.approx(79.0, abs=0.1)
    assert kpis["mean_vmc_kmh"] == pytest.approx(22.5, abs=0.1)
    assert kpis["mean_dwell_hours"] == pytest.approx(26.9, abs=0.1)
    assert kpis["mean_fuel_l_ktkb"] == pytest.approx(5.07, abs=0.01)
    assert kpis["mean_reliability_pct"] == pytest.approx(91.7, abs=0.1)
    assert kpis["ptc_coverage_pct"] == pytest.approx(46.0, abs=0.1)


def test_q1_pareto_concentration_corridor_and_cargo(
    calibrated_df: pd.DataFrame,
) -> None:
    """Valida concentração Pareto nos Top 2 corredores e Top 2 cargas."""
    q1 = responder_pergunta_1(calibrated_df)
    by_corr = q1["by_corridor"]
    by_cargo = q1["by_cargo"]

    assert by_corr["share_pct"].iloc[:2].sum() == pytest.approx(70.7, abs=0.2)
    assert "Norte-Sul Grãos" in str(by_corr["corridor"].iloc[0])
    assert "Sudeste Minério" in str(by_corr["corridor"].iloc[1])

    assert by_cargo["share_pct"].iloc[:2].sum() == pytest.approx(72.7, abs=0.2)
    assert "Grãos" in str(by_cargo["cargo_type"].iloc[0])
    assert "Minério" in str(by_cargo["cargo_type"].iloc[1])


def test_q2_causal_wayside_ptc_and_vmc_breakpoint(
    calibrated_df: pd.DataFrame,
) -> None:
    """Valida efeito causal Wayside/PTC e ruptura abaixo de 20 km/h."""
    q2 = responder_pergunta_2(calibrated_df)
    assert q2["ptc_vmc_kmh"] == pytest.approx(29.3, abs=0.1)
    assert q2["legacy_vmc_kmh"] == pytest.approx(16.7, abs=0.1)
    assert q2["ptc_dwell_h"] == pytest.approx(16.0, abs=0.1)
    assert q2["legacy_dwell_h"] == pytest.approx(36.1, abs=0.1)
    assert q2["ptc_fuel_l_ktkb"] == pytest.approx(3.98, abs=0.02)
    assert q2["legacy_fuel_l_ktkb"] == pytest.approx(5.99, abs=0.02)
    assert q2["legacy_loss_multiplier"] == pytest.approx(9.8, abs=0.1)
    assert q2["critical_vmc_loss_multiplier"] == pytest.approx(10.0, abs=0.1)


def test_q3_vectorized_ferrovia_4_0_targets_and_roi(
    calibrated_df: pd.DataFrame,
) -> None:
    """Valida metas ANTT/AAR, CAPEX e retorno do Plano Ferrovia 4.0."""
    sim = simulate_ferrovia_4_0(calibrated_df, RailPlanConfig())
    assert sim["impacted_trains"] == 331
    assert sim["total_capex_brl"] == 140_000_000
    assert sim["projected_speed_kmh"] >= 26.0
    assert sim["projected_speed_kmh"] == pytest.approx(28.3, abs=0.1)
    assert sim["projected_dwell_hours"] <= 18.0
    assert sim["projected_dwell_hours"] == pytest.approx(17.4, abs=0.1)
    assert sim["projected_fuel_l_ktkb"] <= 4.20
    assert sim["projected_fuel_l_ktkb"] == pytest.approx(4.12, abs=0.02)
    assert sim["critical_trains_after"] == 0
    assert sim["total_annual_savings_brl"] / 1e6 == pytest.approx(
        867.95, abs=0.5
    )
    assert sim["roi_multiple"] == pytest.approx(6.20, abs=0.05)
    assert sim["payback_months"] == pytest.approx(1.9, abs=0.1)


def test_vectorized_generator_and_bool_flag_parity(
    calibrated_df: pd.DataFrame,
) -> None:
    """Verifica determinismo do gerador e paridade Sim/Nao, bool e int64."""
    df_a = generate_synthetic_rail_dataset(n_trains=120, seed=7)
    df_b = generate_synthetic_rail_dataset(n_trains=120, seed=7)
    assert tuple(df_a.columns) == REQUIRED_COLUMNS
    assert int(df_a.isna().sum().sum()) == 0
    assert set(df_a["has_wayside_ptc"].unique()).issubset({"Sim", "Nao"})
    pd.testing.assert_frame_equal(df_a, df_b)

    ptc_bool = parse_bool_flag(calibrated_df["has_wayside_ptc"])
    df_bool = calibrated_df.copy()
    df_int = calibrated_df.copy()
    df_bool["has_wayside_ptc"] = ptc_bool
    df_int["has_wayside_ptc"] = ptc_bool.astype(np.int64)
    cfg = RailPlanConfig()
    res_str = simulate_ferrovia_4_0(calibrated_df, cfg)
    assert res_str == simulate_ferrovia_4_0(df_bool, cfg)
    assert res_str == simulate_ferrovia_4_0(df_int, cfg)


def test_generate_visualizations_creates_png_and_cdn_html(
    calibrated_df: pd.DataFrame, tmp_path: Path
) -> None:
    """Confirma geração do PNG 300 DPI e HTML Plotly CDN em tmp_path."""
    q1_path, q2_path = generate_visualizations(
        calibrated_df, output_dir=tmp_path
    )
    assert q1_path.exists() and q1_path.stat().st_size > 1_000
    assert q2_path.exists() and q2_path.stat().st_size > 1_000
    assert q2_path.stat().st_size < 300_000
    assert "cdn.plot.ly" in q2_path.read_text(encoding="utf-8")
