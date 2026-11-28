"""Pipeline de Mineração de Dados — Caça aos Gêmeos da Terra (Missão Kepler + LLM).

Autor: João Gabriel Barros Guimarães (6º DSM — FATEC São José dos Campos)
Regra de ouro: todo o pré-processamento, cálculo matemático, padronização,
detecção de outliers (IQR e Isolation Forest) e cálculo de Distância Euclidiana
são executados em Python. A LLM recebe apenas o resumo estruturado ao final.
"""

from __future__ import annotations

import json
import os
import re
import ssl
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
from dotenv import load_dotenv
from scipy.spatial.distance import pdist, squareform
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

NASA_TAP_URL = (
    "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?"
    "query=select+kepid,kepoi_name,kepler_name,koi_disposition,"
    "koi_period,koi_prad,koi_teq,koi_insol,koi_steff,koi_srad"
    "+from+cumulative&format=csv"
)

FEATURE_COLS = ["tamanho_terras", "temp_celsius", "duracao_ano_dias"]

FEATURE_LABELS: dict[str, str] = {
    "tamanho_terras": "Tamanho (x Terra)",
    "temp_celsius": "Temperatura (°C)",
    "duracao_ano_dias": "Duração do Ano (dias)",
}

FEATURE_UNITS: dict[str, str] = {
    "tamanho_terras": "x Terra",
    "temp_celsius": "°C",
    "duracao_ano_dias": "dias",
}

EARTH_REFERENCE: dict[str, Any] = {
    "kepid": 0,
    "kepoi_name": "TERRA-REF",
    "kepler_name": "Terra (Referência)",
    "nome_planeta": "Terra (Referência)",
    "tamanho_terras": 1.0,
    "temp_celsius": 15.0,
    "duracao_ano_dias": 365.25,
    "is_referencia": True,
}


def load_or_download_dataset(data_dir: str | Path = "data") -> tuple[pd.DataFrame, Path, str]:
    """Carrega o catálogo KOI local (data/kepler_koi.csv ou cumulative.csv) ou baixa via NASA TAP API."""
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    kepler_file = data_path / "kepler_koi.csv"
    cumulative_file = data_path / "cumulative.csv"

    if kepler_file.exists():
        df = pd.read_csv(kepler_file, comment="#", low_memory=False)
        return df, kepler_file, "Arquivo local existente (data/kepler_koi.csv)"

    if cumulative_file.exists():
        df = pd.read_csv(cumulative_file, comment="#", low_memory=False)
        return df, cumulative_file, "Arquivo local existente (data/cumulative.csv)"

    response = requests.get(NASA_TAP_URL, timeout=60)
    response.raise_for_status()
    kepler_file.write_bytes(response.content)

    df = pd.read_csv(kepler_file, comment="#", low_memory=False)
    return df, kepler_file, "Download direto da NASA Exoplanet Archive (TAP API)"


def filter_confirmed_exoplanets(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audita a base bruta e filtra apenas exoplanetas confirmados (koi_disposition == 'CONFIRMED')."""
    disposition_counts = (
        df["koi_disposition"]
        .fillna("MISSING")
        .value_counts()
        .to_dict()
    )
    df_confirmed = df[df["koi_disposition"] == "CONFIRMED"].copy()

    info = {
        "total_bruto": int(len(df)),
        "colunas_brutas": int(df.shape[1]),
        "distribuicao_disposition": {str(k): int(v) for k, v in disposition_counts.items()},
        "total_confirmados_bruto": int(len(df_confirmed)),
    }
    return df_confirmed, info


def prepare_human_scale_data(
    df_confirmed: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Converte atributos para escala humana, aplica limpeza e cria tabela com linha da Terra."""
    n_before = int(len(df_confirmed))

    work = df_confirmed.copy()
    kepler_str = work["kepler_name"].fillna("").astype(str).str.strip()
    kepoi_str = work["kepoi_name"].fillna("").astype(str).str.strip()
    work["nome_planeta"] = np.where(kepler_str != "", kepler_str, kepoi_str)

    # Conversão direta para escala humana
    work["tamanho_terras"] = pd.to_numeric(work["koi_prad"], errors="coerce")
    work["temp_celsius"] = pd.to_numeric(work["koi_teq"], errors="coerce") - 273.15
    work["duracao_ano_dias"] = pd.to_numeric(work["koi_period"], errors="coerce")

    dup_kepoi = int(work["kepoi_name"].duplicated().sum())
    dup_rows = int(work.duplicated().sum())
    missing_counts = {col: int(work[col].isna().sum()) for col in FEATURE_COLS}
    rows_with_nan = int(work[FEATURE_COLS].isna().any(axis=1).sum())

    invalid_size = int((work["tamanho_terras"] <= 0).sum())
    invalid_period = int((work["duracao_ano_dias"] <= 0).sum())
    invalid_temp = int((work["temp_celsius"] < -273.15).sum())
    invalid_mask = (
        (work["tamanho_terras"] <= 0)
        | (work["duracao_ano_dias"] <= 0)
        | (work["temp_celsius"] < -273.15)
    )
    rows_invalid = int(invalid_mask.sum())

    # Remove duplicidades por objeto único (kepoi_name), NaNs e valores fisicamente inválidos
    df_exo = work.drop_duplicates(subset=["kepoi_name"], keep="first").copy()
    valid_mask = (
        df_exo[FEATURE_COLS].notna().all(axis=1)
        & (df_exo["tamanho_terras"] > 0)
        & (df_exo["duracao_ano_dias"] > 0)
        & (df_exo["temp_celsius"] >= -273.15)
    )
    df_exo = df_exo[valid_mask].copy().reset_index(drop=True)
    df_exo["is_referencia"] = False

    keep_cols = [
        "kepid",
        "kepoi_name",
        "kepler_name",
        "nome_planeta",
        "tamanho_terras",
        "temp_celsius",
        "duracao_ano_dias",
        "is_referencia",
    ]
    df_exo = df_exo[keep_cols].copy()

    earth_row = pd.DataFrame([EARTH_REFERENCE])[keep_cols]
    df_with_earth = pd.concat([df_exo, earth_row], ignore_index=True)

    n_after = int(len(df_exo))
    audit_info = {
        "registros_antes_limpeza": n_before,
        "registros_apos_limpeza": n_after,
        "registros_removidos": n_before - n_after,
        "percentual_mantido": round((n_after / n_before) * 100.0, 2) if n_before else 0.0,
        "duplicidades_linha_inteira": dup_rows,
        "duplicidades_kepoi_name": dup_kepoi,
        "nulos_por_feature": missing_counts,
        "linhas_com_nan": rows_with_nan,
        "invalidos_tamanho_le_0": invalid_size,
        "invalidos_duracao_le_0": invalid_period,
        "invalidos_temp_abaixo_zero_absoluto": invalid_temp,
        "linhas_fisicamente_invalidas": rows_invalid,
    }
    return df_exo, df_with_earth, audit_info


def compute_descriptive_stats(df_exo: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Calcula estatísticas descritivas das 3 métricas humanas apenas sobre exoplanetas confirmados."""
    stats: dict[str, dict[str, float]] = {}
    for col in FEATURE_COLS:
        s = df_exo[col]
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        stats[col] = {
            "media": round(float(s.mean()), 2),
            "desvio_padrao": round(float(s.std(ddof=1)), 2),
            "minimo": round(float(s.min()), 2),
            "q1": round(q1, 2),
            "mediana": round(float(s.median()), 2),
            "q3": round(q3, 2),
            "iqr": round(q3 - q1, 2),
            "maximo": round(float(s.max()), 2),
        }
    return stats


def scale_features(
    df_exo: pd.DataFrame,
    df_with_earth: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler, dict[str, Any]]:
    """Ajusta StandardScaler apenas nos exoplanetas confirmados e transforma também a Terra."""
    scaler = StandardScaler()
    exo_scaled_arr = scaler.fit_transform(df_exo[FEATURE_COLS])
    df_exo_scaled = pd.DataFrame(exo_scaled_arr, columns=FEATURE_COLS, index=df_exo.index)

    earth_mask = df_with_earth["is_referencia"]
    earth_scaled_arr = scaler.transform(df_with_earth.loc[earth_mask, FEATURE_COLS])
    df_earth_scaled = pd.DataFrame(earth_scaled_arr, columns=FEATURE_COLS)

    scale_info = {
        "metodo": "StandardScaler (fit exclusivo nos exoplanetas confirmados)",
        "medias_fit_exoplanetas": {
            col: round(float(m), 4) for col, m in zip(FEATURE_COLS, scaler.mean_)
        },
        "desvios_fit_exoplanetas": {
            col: round(float(s), 4) for col, s in zip(FEATURE_COLS, scaler.scale_)
        },
        "terra_padronizada": {
            col: round(float(df_earth_scaled.iloc[0][col]), 4) for col in FEATURE_COLS
        },
    }
    return df_exo_scaled, df_earth_scaled, scaler, scale_info


def _record_dict(row: pd.Series) -> dict[str, Any]:
    """Formata identificadores e métricas humanas de um planeta."""
    kepler_val = None if pd.isna(row["kepler_name"]) else str(row["kepler_name"]).strip()
    return {
        "nome_planeta": str(row["nome_planeta"]).strip(),
        "kepoi_name": str(row["kepoi_name"]).strip(),
        "kepler_name": kepler_val,
        "tamanho_terras": round(float(row["tamanho_terras"]), 2),
        "temp_celsius": round(float(row["temp_celsius"]), 2),
        "duracao_ano_dias": round(float(row["duracao_ano_dias"]), 2),
    }


def detect_outliers(
    df_exo: pd.DataFrame,
    df_exo_scaled: pd.DataFrame,
    contamination: float = 0.05,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Detecta mundos extremos via IQR (univariado) e Isolation Forest (multivariado)."""
    df_out = df_exo.copy()

    iqr_limits: dict[str, dict[str, Any]] = {}
    iqr_flags = pd.DataFrame(index=df_exo.index)

    for col in FEATURE_COLS:
        q1 = float(df_exo[col].quantile(0.25))
        q3 = float(df_exo[col].quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        mask = (df_exo[col] < lower) | (df_exo[col] > upper)
        iqr_flags[col] = mask
        iqr_limits[col] = {
            "q1": round(q1, 2),
            "q3": round(q3, 2),
            "iqr": round(iqr, 2),
            "limite_inferior": round(lower, 2),
            "limite_superior": round(upper, 2),
            "qtd_outliers_iqr": int(mask.sum()),
            "pct_outliers_iqr": round(float(mask.mean() * 100.0), 2),
        }

    df_out["iqr_count"] = iqr_flags.sum(axis=1).astype(int)
    df_out["iqr_any"] = df_out["iqr_count"] >= 1
    df_out["iqr_vars"] = iqr_flags.apply(
        lambda r: [col for col in FEATURE_COLS if r[col]],
        axis=1,
    )

    iso_model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=random_state,
    )
    df_out["iso_label"] = iso_model.fit_predict(df_exo_scaled[FEATURE_COLS])
    df_out["iso_score"] = iso_model.decision_function(df_exo_scaled[FEATURE_COLS])
    df_out["iso_outlier"] = df_out["iso_label"] == -1

    n_iqr_any = int(df_out["iqr_any"].sum())
    n_iqr_2plus = int((df_out["iqr_count"] >= 2).sum())
    n_iso = int(df_out["iso_outlier"].sum())
    n_both = int((df_out["iqr_any"] & df_out["iso_outlier"]).sum())

    outlier_info = {
        "parametros_isolation_forest": {
            "n_estimators": 200,
            "contamination": contamination,
            "random_state": random_state,
        },
        "iqr_por_variavel": iqr_limits,
        "comparacao": {
            "total_exoplanetas": int(len(df_out)),
            "iqr_ao_menos_1_variavel": n_iqr_any,
            "iqr_ao_menos_2_variaveis": n_iqr_2plus,
            "isolation_forest_outliers": n_iso,
            "intersecao_ambos_metodos": n_both,
            "taxa_concordancia_iso_em_iqr_pct": round((n_both / n_iso) * 100.0, 2) if n_iso else 0.0,
        },
    }
    return df_out, outlier_info


def analyze_earth_similarity_and_pairs(
    df_enriched: pd.DataFrame,
    df_exo_scaled: pd.DataFrame,
    df_earth_scaled: pd.DataFrame,
    top_earth: int = 10,
    top_extreme: int = 3,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Calcula distância à Terra, par mais semelhante entre si e extremos do centróide."""
    df_res = df_enriched.copy()
    x_exo = df_exo_scaled[FEATURE_COLS].to_numpy(dtype=float)
    x_earth = df_earth_scaled[FEATURE_COLS].to_numpy(dtype=float)[0]

    # 1. Distância Euclidiana de cada exoplaneta até "Terra (Referência)"
    dist_earth = np.linalg.norm(x_exo - x_earth, axis=1)
    df_res["dist_terra"] = dist_earth

    top_twins_df = df_res.sort_values("dist_terra", ascending=True).head(top_earth)
    top_twins: list[dict[str, Any]] = []
    for rank, (_, row) in enumerate(top_twins_df.iterrows(), start=1):
        rec = _record_dict(row)
        rec.update(
            {
                "rank": rank,
                "distancia_terra": round(float(row["dist_terra"]), 4),
            }
        )
        top_twins.append(rec)

    # 2. Par de exoplanetas mais semelhante entre si (menor distância euclidiana > 0)
    n = len(x_exo)
    condensed = pdist(x_exo, metric="euclidean")
    dist_mat = squareform(condensed)
    iu, ju = np.triu_indices(n, k=1)
    pair_dists = dist_mat[iu, ju]

    pos_idx = np.where(pair_dists > 0.0)[0]
    best_flat = pos_idx[int(np.argmin(pair_dists[pos_idx]))]
    idx_a = int(iu[best_flat])
    idx_b = int(ju[best_flat])
    best_pair = {
        "distancia_euclidiana": round(float(pair_dists[best_flat]), 6),
        "planeta_a": _record_dict(df_res.iloc[idx_a]),
        "planeta_b": _record_dict(df_res.iloc[idx_b]),
    }

    # 3. Distância ao centróide geral dos exoplanetas
    centroid = x_exo.mean(axis=0)
    dist_centroid = np.linalg.norm(x_exo - centroid, axis=1)
    df_res["dist_centroide"] = dist_centroid

    top_far_df = df_res.sort_values("dist_centroide", ascending=False).head(top_extreme)
    top_farthest: list[dict[str, Any]] = []
    for rank, (_, row) in enumerate(top_far_df.iterrows(), start=1):
        rec = _record_dict(row)
        rec.update(
            {
                "rank": rank,
                "distancia_centroide": round(float(row["dist_centroide"]), 4),
                "iso_outlier": bool(row["iso_outlier"]),
            }
        )
        top_farthest.append(rec)

    sim_info = {
        "total_pares_avaliados": int(len(pair_dists)),
        "top5_gemeos_da_terra": top_twins[:5],
        "top10_gemeos_da_terra": top_twins,
        "par_mais_semelhante_entre_si": best_pair,
        "top3_extremos_centroide": top_farthest,
        "distancia_terra_estatisticas": {
            "minima": round(float(dist_earth.min()), 4),
            "mediana": round(float(np.median(dist_earth)), 4),
            "media": round(float(dist_earth.mean()), 4),
            "maxima": round(float(dist_earth.max()), 4),
        },
    }
    return df_res, sim_info


def generate_figures(
    df_enriched: pd.DataFrame,
    similarity_info: dict[str, Any],
    outlier_info: dict[str, Any],
    fig_dir: str | Path = "outputs/figuras",
) -> list[Path]:
    """Substitui gráficos antigos e gera as 3 figuras em português com métricas humanas."""
    out_dir = Path(fig_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Remove gráficos antigos que não fazem parte da nova visualização
    expected_names = {
        "fig1_mapa_gemeos_terra.png",
        "fig2_distribuicoes_iqr.png",
        "fig3_ranking_similaridade_terra.png",
    }
    for old_png in out_dir.glob("*.png"):
        if old_png.name not in expected_names:
            old_png.unlink()

    sns.set_theme(style="whitegrid", context="notebook")
    saved_paths: list[Path] = []

    top5_twins = similarity_info["top5_gemeos_da_terra"]
    top5_names = {item["nome_planeta"] for item in top5_twins}
    top3_ext = similarity_info["top3_extremos_centroide"]

    # --- FIGURA 1: Panorama completo + Zoom nos Gêmeos da Terra ---
    fig1_path = out_dir / "fig1_mapa_gemeos_terra.png"
    fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(15.5, 6.5), dpi=150)

    inliers = df_enriched[(~df_enriched["iso_outlier"]) & (~df_enriched["nome_planeta"].isin(top5_names))]
    outliers = df_enriched[df_enriched["iso_outlier"] & (~df_enriched["nome_planeta"].isin(top5_names))]
    twins_df = df_enriched[df_enriched["nome_planeta"].isin(top5_names)]

    # Painel Esquerdo: Panorama Completo
    ax_full.scatter(
        inliers["temp_celsius"],
        inliers["tamanho_terras"],
        s=18,
        alpha=0.40,
        color="#3b82f6",
        label=f"Exoplanetas normais ({len(inliers)})",
        edgecolors="none",
    )
    ax_full.scatter(
        outliers["temp_celsius"],
        outliers["tamanho_terras"],
        s=42,
        alpha=0.82,
        color="#ea580c",
        marker="D",
        label=f"Mundos extremos / Outliers ({len(outliers)})",
        edgecolors="white",
        linewidth=0.5,
    )
    ax_full.scatter(
        [EARTH_REFERENCE["temp_celsius"]],
        [EARTH_REFERENCE["tamanho_terras"]],
        s=260,
        color="#16a34a",
        marker="*",
        edgecolors="#052e16",
        linewidth=0.9,
        zorder=7,
        label="Terra (Referência: 15 °C | 1,0× Terra)",
    )

    ext_offsets = [(26, -24), (28, -20), (28, 20)]
    for idx, item in enumerate(top3_ext):
        dx, dy = ext_offsets[idx % len(ext_offsets)]
        ax_full.annotate(
            f"{item['nome_planeta']}\n({item['temp_celsius']:.0f} °C | {item['tamanho_terras']:.1f}×)",
            xy=(item["temp_celsius"], item["tamanho_terras"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold",
            color="#7c2d12",
            arrowprops={"arrowstyle": "->", "color": "#9a3412", "lw": 0.9},
            bbox={"boxstyle": "round,pad=0.25", "fc": "#fff7ed", "ec": "#fdba74", "alpha": 0.92},
        )

    ax_full.set_yscale("log")
    ax_full.set_ylim(0.18, 160)
    ax_full.axvline(15.0, color="#16a34a", linestyle=":", alpha=0.5, linewidth=1.0)
    ax_full.axhline(1.0, color="#16a34a", linestyle=":", alpha=0.5, linewidth=1.0)
    ax_full.set_title("Panorama Completo do Catálogo Kepler Confirmado", fontsize=11.5, fontweight="bold")
    ax_full.set_xlabel("Temperatura Média Estimada (°C)", fontsize=10)
    ax_full.set_ylabel("Tamanho (× Terra, escala log)", fontsize=10)
    ax_full.legend(loc="upper left", fontsize=8.3, frameon=True)

    # Painel Direito: Zoom na Região Próxima à Terra
    twin_temps = [t["temp_celsius"] for t in top5_twins] + [15.0]
    twin_sizes = [t["tamanho_terras"] for t in top5_twins] + [1.0]
    x_min = min(-130.0, min(twin_temps) - 65.0)
    x_max = max(240.0, max(twin_temps) + 85.0)
    y_min = max(0.35, min(twin_sizes) - 0.35)
    y_max = max(2.2, max(twin_sizes) + 0.55)

    zoom_bg = df_enriched[
        (df_enriched["temp_celsius"].between(x_min, x_max))
        & (df_enriched["tamanho_terras"].between(y_min, y_max))
        & (~df_enriched["nome_planeta"].isin(top5_names))
    ]
    ax_zoom.scatter(
        zoom_bg["temp_celsius"],
        zoom_bg["tamanho_terras"],
        s=32,
        alpha=0.45,
        color="#94a3b8",
        label="Outros exoplanetas na vizinhança",
    )
    ax_zoom.scatter(
        [EARTH_REFERENCE["temp_celsius"]],
        [EARTH_REFERENCE["tamanho_terras"]],
        s=320,
        color="#16a34a",
        marker="*",
        edgecolors="#052e16",
        linewidth=1.0,
        zorder=8,
        label="Terra (Referência)",
    )
    ax_zoom.scatter(
        twins_df["temp_celsius"],
        twins_df["tamanho_terras"],
        s=115,
        color="#7c3aed",
        edgecolors="white",
        linewidth=1.0,
        zorder=7,
        label="Top 5 Gêmeos da Terra",
    )

    ax_zoom.annotate(
        "Terra (Ref.)\n15 °C | 1,0× | 365 d",
        xy=(15.0, 1.0),
        xytext=(16, -24),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color="#14532d",
        arrowprops={"arrowstyle": "->", "color": "#15803d", "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.25", "fc": "#f0fdf4", "ec": "#86efac", "alpha": 0.95},
    )

    twin_offsets = [(-15, 22), (-18, -38), (-12, 26), (18, -32), (16, -8)]
    for idx, item in enumerate(top5_twins):
        dx, dy = twin_offsets[idx % len(twin_offsets)]
        ax_zoom.plot(
            [15.0, item["temp_celsius"]],
            [1.0, item["tamanho_terras"]],
            color="#a78bfa",
            linestyle="--",
            linewidth=1.0,
            alpha=0.75,
            zorder=4,
        )
        ax_zoom.annotate(
            f"#{item['rank']} {item['nome_planeta']}\n({item['temp_celsius']:.0f} °C | {item['tamanho_terras']:.2f}× | {item['duracao_ano_dias']:.0f} d)",
            xy=(item["temp_celsius"], item["tamanho_terras"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold",
            color="#4c1d95",
            arrowprops={"arrowstyle": "->", "color": "#6d28d9", "lw": 0.85},
            bbox={"boxstyle": "round,pad=0.22", "fc": "#f5f3ff", "ec": "#c4b5fd", "alpha": 0.93},
        )

    ax_zoom.set_xlim(x_min, x_max)
    ax_zoom.set_ylim(y_min, y_max)
    ax_zoom.axvline(15.0, color="#16a34a", linestyle=":", alpha=0.5, linewidth=1.0)
    ax_zoom.axhline(1.0, color="#16a34a", linestyle=":", alpha=0.5, linewidth=1.0)
    ax_zoom.set_title("Zoom: Caça aos Top 5 Gêmeos da Terra", fontsize=11.5, fontweight="bold")
    ax_zoom.set_xlabel("Temperatura Média Estimada (°C)", fontsize=10)
    ax_zoom.set_ylabel("Tamanho (× Terra)", fontsize=10)
    ax_zoom.legend(loc="upper left", fontsize=8.3, frameon=True)

    fig.suptitle(
        "Mapa Físico dos Exoplanetas Kepler: Da Terra de Referência aos Mundos Extremos",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout()
    fig.savefig(fig1_path, dpi=150)
    plt.close(fig)
    saved_paths.append(fig1_path)

    # --- FIGURA 2: Boxplots das 3 variáveis em escala humana (IQR) ---
    fig2_path = out_dir / "fig2_distribuicoes_iqr.png"
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), dpi=150)

    earth_vals = {
        "tamanho_terras": EARTH_REFERENCE["tamanho_terras"],
        "temp_celsius": EARTH_REFERENCE["temp_celsius"],
        "duracao_ano_dias": EARTH_REFERENCE["duracao_ano_dias"],
    }

    for idx, col in enumerate(FEATURE_COLS):
        ax = axes[idx]
        sns.boxplot(
            x=df_enriched[col],
            ax=ax,
            color="#3b82f6" if col != "temp_celsius" else "#f59e0b",
            fliersize=3.2,
            linewidth=1.2,
        )
        if col in ("tamanho_terras", "duracao_ano_dias"):
            ax.set_xscale("log")
            scale_txt = " (escala log)"
        else:
            scale_txt = ""

        e_val = earth_vals[col]
        ax.axvline(
            e_val,
            color="#16a34a",
            linestyle="--",
            linewidth=1.8,
            label=f"Terra: {e_val:g} {FEATURE_UNITS[col]}",
        )
        n_iqr = outlier_info["iqr_por_variavel"][col]["qtd_outliers_iqr"]
        ax.set_title(f"{FEATURE_LABELS[col]}{scale_txt}\nOutliers IQR: {n_iqr}", fontsize=10.5, fontweight="bold")
        ax.set_xlabel(FEATURE_UNITS[col], fontsize=9.5)
        ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    fig.suptitle(
        f"Distribuição em Escala Humana e Faixa Normal (IQR) — {len(df_enriched)} Exoplanetas Confirmados",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(fig2_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(fig2_path)

    # --- FIGURA 3: Ranking Top 10 Gêmeos da Terra ---
    fig3_path = out_dir / "fig3_ranking_similaridade_terra.png"
    top10 = similarity_info["top10_gemeos_da_terra"]
    top10_rev = list(reversed(top10))

    fig, ax = plt.subplots(figsize=(12.8, 6.4), dpi=150)
    names = [f"#{item['rank']} {item['nome_planeta']}" for item in top10_rev]
    dists = [item["distancia_terra"] for item in top10_rev]
    colors = plt.cm.viridis(np.linspace(0.75, 0.20, len(top10_rev)))

    bars = ax.barh(names, dists, color=colors, edgecolor="#1e293b", linewidth=0.6, height=0.65)
    max_d = max(dists)
    ax.set_xlim(0, max_d * 1.95)

    for bar, item in zip(bars, top10_rev):
        label_txt = (
            f" d = {item['distancia_terra']:.4f}  |  "
            f"{item['tamanho_terras']:.2f}× Terra  |  "
            f"{item['temp_celsius']:.1f} °C  |  "
            f"{item['duracao_ano_dias']:.1f} dias"
        )
        ax.text(
            bar.get_width() + max_d * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            label_txt,
            va="center",
            ha="left",
            fontsize=8.8,
            color="#0f172a",
            fontweight="normal",
        )

    ax.set_title(
        "Top 10 Exoplanetas Mais Semelhantes à Terra (Menor Distância Euclidiana Padronizada)",
        fontsize=12.2,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Distância Euclidiana até Terra (Referência: 1,0× Terra | 15 °C | 365,25 dias)", fontsize=10)
    ax.grid(axis="y", visible=False)
    plt.tight_layout()
    fig.savefig(fig3_path, dpi=150)
    plt.close(fig)
    saved_paths.append(fig3_path)

    return saved_paths


def build_summary_text(summary_data: dict[str, Any]) -> str:
    """Formata o resumo numérico consolidado em texto limpo para apresentação e envio à LLM."""
    audit = summary_data["auditoria_dados"]
    stats = summary_data["estatisticas_descritivas"]
    sim = summary_data["similaridade"]
    out = summary_data["deteccao_outliers"]
    comp = out["comparacao"]

    lines = [
        "=== RESUMO CONSOLIDADO — CAÇA AOS GÊMEOS DA TERRA (KEPLER / NASA) ===",
        "",
        "1. ESCOPO E LIMPEZA",
        f"- Total bruto no catálogo KOI: {audit['total_bruto']} registros",
        f"- Exoplanetas CONFIRMED antes da limpeza: {audit['registros_antes_limpeza']}",
        f"- Exoplanetas CONFIRMED analisados após limpeza: {audit['registros_apos_limpeza']} ({audit['percentual_mantido']}%)",
        f"- Referência da Terra (não entra nas estatísticas/fit): tamanho=1.0 x Terra, temperatura=15.0 °C, ano=365.25 dias",
        "",
        "2. ESTATÍSTICAS DOS EXOPLANETAS CONFIRMADOS (ESCALA HUMANA)",
    ]
    for col, st in stats.items():
        lines.append(
            f"- {FEATURE_LABELS[col]}: média={st['media']}, mediana={st['mediana']}, "
            f"Q1={st['q1']}, Q3={st['q3']}, min={st['minimo']}, max={st['maximo']}"
        )

    lines.extend(["", "3. TOP 5 GÊMEOS DA TERRA (MENOR DISTÂNCIA EUCLIDIANA ATÉ A TERRA)"])
    for item in sim["top5_gemeos_da_terra"]:
        lines.append(
            f"- #{item['rank']} {item['nome_planeta']} (KOI: {item['kepoi_name']}): "
            f"distancia={item['distancia_terra']}, tamanho={item['tamanho_terras']} x Terra, "
            f"temperatura={item['temp_celsius']} °C, ano={item['duracao_ano_dias']} dias"
        )

    pair = sim["par_mais_semelhante_entre_si"]
    pa, pb = pair["planeta_a"], pair["planeta_b"]
    lines.extend(
        [
            "",
            "4. PAR DE EXOPLANETAS MAIS SEMELHANTE ENTRE SI",
            f"- {pa['nome_planeta']} ({pa['kepoi_name']}) vs. {pb['nome_planeta']} ({pb['kepoi_name']}) | "
            f"distancia={pair['distancia_euclidiana']}",
            f"  • {pa['nome_planeta']}: tamanho={pa['tamanho_terras']} x Terra, temp={pa['temp_celsius']} °C, ano={pa['duracao_ano_dias']} dias",
            f"  • {pb['nome_planeta']}: tamanho={pb['tamanho_terras']} x Terra, temp={pb['temp_celsius']} °C, ano={pb['duracao_ano_dias']} dias",
            "",
            "5. OUTLIERS / MUNDOS EXTREMOS (IQR vs. ISOLATION FOREST)",
            f"- Outliers IQR (ao menos 1 variável): {comp['iqr_ao_menos_1_variavel']} / {comp['total_exoplanetas']} "
            f"(tamanho={out['iqr_por_variavel']['tamanho_terras']['qtd_outliers_iqr']}, "
            f"temperatura={out['iqr_por_variavel']['temp_celsius']['qtd_outliers_iqr']}, "
            f"ano={out['iqr_por_variavel']['duracao_ano_dias']['qtd_outliers_iqr']})",
            f"- Outliers Isolation Forest (5%): {comp['isolation_forest_outliers']}",
            f"- Interseção (marcados por ambos): {comp['intersecao_ambos_metodos']} ({comp['taxa_concordancia_iso_em_iqr_pct']}% dos outliers do Isolation Forest)",
            "",
            "6. TOP 3 MUNDOS EXTREMOS MAIS DISTANTES DO CENTRÓIDE GERAL",
        ]
    )
    for item in sim["top3_extremos_centroide"]:
        lines.append(
            f"- #{item['rank']} {item['nome_planeta']} (KOI: {item['kepoi_name']}): "
            f"distancia_centroide={item['distancia_centroide']}, tamanho={item['tamanho_terras']} x Terra, "
            f"temperatura={item['temp_celsius']} °C, ano={item['duracao_ano_dias']} dias"
        )

    return "\n".join(lines)


def save_mining_summary(
    summary_data: dict[str, Any],
    outputs_dir: str | Path = "outputs",
) -> tuple[Path, Path, str]:
    """Salva resumo_mineracao.json e resumo_mineracao.txt."""
    out_dir = Path(outputs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "resumo_mineracao.json"
    txt_path = out_dir / "resumo_mineracao.txt"

    json_path.write_text(
        json.dumps(summary_data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    summary_text = build_summary_text(summary_data)
    txt_path.write_text(summary_text, encoding="utf-8")
    return json_path, txt_path, summary_text


def build_llm_prompt(summary_text: str) -> str:
    """Monta prompt conciso e rigoroso (250 a 350 palavras) apenas com o resumo estruturado."""
    return f"""Você é um comunicador científico e cientista de dados explicando os resultados de uma análise chamada "Caça aos Gêmeos da Terra" para uma banca de graduação em Tecnologia da Informação (TI).

### REGRAS OBRIGATÓRIAS
1. Use EXCLUSIVAMENTE os números, nomes de planetas e estatísticas presentes no resumo abaixo.
2. NÃO invente nenhum número, distância, temperatura, massa ou planeta que não esteja explicitamente no resumo.
3. Escreva em português do Brasil, em linguagem clara, engajadora e acessível para alunos e professores de TI.
4. Extensão obrigatória: produza uma resposta objetiva e bem estruturada entre **250 e 350 palavras** (para facilitar a leitura e conferência durante a apresentação).

### ESTRUTURA ESPERADA
- **1. Os Gêmeos da Terra:** destaque o campeão e os Top 5 encontrados comparando tamanho (× Terra), temperatura (°C) e duração do ano (dias) com a nossa Terra (1,0× Terra, 15 °C, 365,25 dias), mencionando também o par mais parecido entre si.
- **2. Mundos Extremos (Outliers):** contraste a maioria dos exoplanetas com os 3 mundos mais distantes do centróide e o total capturado pelo IQR e Isolation Forest.
- **3. Insight Rápido para a Apresentação:** conclua em 2 frases explicando o que esses números revelam sobre o catálogo Kepler (incluindo o viés de detecção de planetas próximos de suas estrelas).

### RESUMO ESTRUTURADO GERADO PELO PYTHON
```text
{summary_text}
```
"""


def _extract_gemini_text(response: Any) -> str:
    """Extrai o texto final da resposta do SDK google-genai."""
    if hasattr(response, "text") and response.text:
        return str(response.text).strip()
    if hasattr(response, "output_text") and response.output_text:
        return str(response.output_text).strip()
    steps = getattr(response, "steps", None)
    if steps:
        for step in reversed(steps):
            if getattr(step, "type", "") == "model_output":
                parts = getattr(step, "content", []) or []
                texts = [getattr(p, "text", "") for p in parts if getattr(p, "text", "")]
                if texts:
                    return "\n".join(texts).strip()
    raise ValueError("Não foi possível extrair texto da resposta da API Gemini.")


def call_gemini_api(
    prompt: str,
    outputs_dir: str | Path = "outputs",
    env_path: str | Path = ".env",
) -> tuple[str, str]:
    """Salva prompt_llm.txt, consulta a API Gemini via .env e salva resposta_llm.md.

    Inclui retries para falhas transitórias de rede/SSL no Windows (ex.:
    ``[SSL: UNEXPECTED_EOF_WHILE_READING]``) e fallback seguro para o cache
    em ``outputs/resposta_llm.md`` caso a conexão externa esteja bloqueada.
    """
    from google import genai
    from google.genai import types

    out_dir = Path(outputs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prompt_path = out_dir / "prompt_llm.txt"
    prompt_path.write_text(prompt, encoding="utf-8")
    answer_path = out_dir / "resposta_llm.md"

    load_dotenv(dotenv_path=env_path, override=True)
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("API_KEY")
    if not api_key or "coloque_sua_chave" in api_key:
        if answer_path.exists() and answer_path.read_text(encoding="utf-8").strip():
            return _load_cached_response(answer_path, "Chave GEMINI_API_KEY ausente")
        raise RuntimeError(
            "Chave GEMINI_API_KEY não encontrada no arquivo .env. "
            "Configure GEMINI_API_KEY antes de executar a etapa da LLM."
        )

    candidate_models = [
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-flash-latest",
    ]

    retry_opts = getattr(types, "HttpRetryOptions", None)
    http_kwargs: dict[str, Any] = {"api_version": "v1beta", "timeout": 20000}
    if retry_opts is not None:
        http_kwargs["retry_options"] = retry_opts(attempts=1)

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(**http_kwargs),
    )
    last_error: Exception | None = None

    for model_name in candidate_models:
        for attempt in range(1, 4):
            try:
                if hasattr(client, "models") and hasattr(client.models, "generate_content"):
                    response = client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                    )
                else:
                    response = client.interactions.create(
                        model=model_name,
                        input=prompt,
                    )

                text = _extract_gemini_text(response)
                header_comment = f"<!-- Modelo utilizado: {model_name} -->"
                answer_path.write_text(f"{header_comment}\n\n{text}\n", encoding="utf-8")
                return text, model_name
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt < 3 and _is_transient_network_or_ssl_error(exc):
                    time.sleep(2)
                    continue
                break

    if answer_path.exists():
        try:
            return _load_cached_response(
                answer_path,
                f"Falha na conexão com a API Gemini ({last_error})",
            )
        except RuntimeError:
            pass

    raise RuntimeError(
        f"Falha ao consultar a API Gemini após tentar os modelos {candidate_models} "
        f"e nenhum cache válido encontrado em {answer_path}. Último erro: {last_error}"
    )


def _is_transient_network_or_ssl_error(exc: Exception) -> bool:
    """Identifica ssl.SSLError ou erros transitórios de rede/API para retry."""
    cur: BaseException | None = exc
    while cur is not None:
        if isinstance(cur, (ssl.SSLError, TimeoutError, ConnectionError, OSError)):
            return True
        cur = cur.__cause__ or cur.__context__

    msg = str(exc).lower()
    transient_tokens = (
        "unexpected_eof_while_reading",
        "ssl",
        "eof occurred in violation of protocol",
        "connection",
        "timed out",
        "timeout",
        "503",
        "504",
        "429",
        "unavailable",
        "deadline_exceeded",
        "resource_exhausted",
        "overloaded",
    )
    return any(tok in msg for tok in transient_tokens)


def _load_cached_response(answer_path: Path, reason: str) -> tuple[str, str]:
    """Carrega resposta em cache em disco exibindo aviso explícito."""
    raw = answer_path.read_text(encoding="utf-8").strip()
    clean = re.sub(r"^<!--.*?-->\s*", "", raw, flags=re.DOTALL).strip()
    if not clean:
        raise RuntimeError(f"{reason} e o arquivo {answer_path} está vazio.")
    aviso = (
        f"[AVISO] {reason}. Utilizando a resposta em cache salva na execução anterior ({answer_path})."
    )
    warnings.warn(aviso, RuntimeWarning, stacklevel=2)
    print(aviso)
    return clean, "cache local (outputs/resposta_llm.md)"


def run_full_pipeline(
    data_dir: str | Path = "data",
    outputs_dir: str | Path = "outputs",
    env_path: str | Path = ".env",
) -> dict[str, Any]:
    """Executa todas as etapas do pipeline e retorna os artefatos produzidos."""
    df_raw, dataset_path, source_desc = load_or_download_dataset(data_dir=data_dir)
    df_confirmed, scope_info = filter_confirmed_exoplanets(df_raw)
    df_exo, df_with_earth, audit_info = prepare_human_scale_data(df_confirmed)
    desc_stats = compute_descriptive_stats(df_exo)

    df_exo_scaled, df_earth_scaled, _, scale_info = scale_features(df_exo, df_with_earth)
    df_out, outlier_info = detect_outliers(df_exo, df_exo_scaled, contamination=0.05, random_state=42)
    df_enriched, sim_info = analyze_earth_similarity_and_pairs(
        df_out,
        df_exo_scaled,
        df_earth_scaled,
        top_earth=10,
        top_extreme=3,
    )

    fig_dir = Path(outputs_dir) / "figuras"
    fig_paths = generate_figures(df_enriched, sim_info, outlier_info, fig_dir=fig_dir)

    summary_payload = {
        "metadados": {
            "projeto": "Caça aos Gêmeos da Terra — Mineração de Dados Kepler com Apoio de LLM",
            "aluno": "João Gabriel Barros Guimarães",
            "curso": "6º DSM — FATEC São José dos Campos",
            "fonte_dados": source_desc,
            "arquivo_dados": str(dataset_path),
            "dados_publicos_sem_pii": True,
        },
        "auditoria_dados": {**scope_info, **audit_info},
        "referencia_terra": EARTH_REFERENCE,
        "atributos_escala_humana": FEATURE_LABELS,
        "estatisticas_descritivas": desc_stats,
        "padronizacao": scale_info,
        "deteccao_outliers": outlier_info,
        "similaridade": {
            "total_pares_avaliados": sim_info["total_pares_avaliados"],
            "distancia_terra_estatisticas": sim_info["distancia_terra_estatisticas"],
            "top5_gemeos_da_terra": sim_info["top5_gemeos_da_terra"],
            "par_mais_semelhante_entre_si": sim_info["par_mais_semelhante_entre_si"],
            "top3_extremos_centroide": sim_info["top3_extremos_centroide"],
        },
    }

    json_path, txt_path, summary_text = save_mining_summary(summary_payload, outputs_dir=outputs_dir)
    prompt = build_llm_prompt(summary_text)
    answer_text, model_used = call_gemini_api(prompt, outputs_dir=outputs_dir, env_path=env_path)

    return {
        "df_raw": df_raw,
        "df_exo": df_exo,
        "df_with_earth": df_with_earth,
        "df_enriched": df_enriched,
        "summary_payload": summary_payload,
        "summary_text": summary_text,
        "fig_paths": fig_paths,
        "json_path": json_path,
        "txt_path": txt_path,
        "answer_text": answer_text,
        "model_used": model_used,
    }


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    res = run_full_pipeline()
    print(f"Exoplanetas confirmados analisados: {res['summary_payload']['auditoria_dados']['registros_apos_limpeza']}")
    print(f"Top 1 Gêmeo da Terra: {res['summary_payload']['similaridade']['top5_gemeos_da_terra'][0]}")
    print(f"Resumo salvo em: {res['json_path']} e {res['txt_path']}")
    print("Figuras geradas:", [str(p) for p in res["fig_paths"]])
    print(f"LLM executada com modelo: {res['model_used']} ({len(res['answer_text'].split())} palavras)")
