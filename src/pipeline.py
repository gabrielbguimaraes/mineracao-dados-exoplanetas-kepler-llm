"""Pipeline de Mineração de Dados e Análise de Similaridade e Outliers
em Perfis Físicos de Exoplanetas da Missão Kepler com Apoio de LLM.

Autor: João Gabriel Barros Guimarães (6º DSM — FATEC São José dos Campos)
Regra de ouro: toda a mineração (limpeza, padronização, IQR, Isolation Forest,
distâncias euclidianas) ocorre exclusivamente em Python. A LLM recebe apenas o
resumo numérico estruturado ao final para interpretação astrofísica.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
from dotenv import load_dotenv
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

NASA_TAP_URL = (
    "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?"
    "query=select+kepid,kepoi_name,kepler_name,koi_disposition,"
    "koi_period,koi_prad,koi_teq,koi_insol,koi_steff,koi_srad"
    "+from+cumulative&format=csv"
)

ID_COLS = ["kepid", "kepoi_name", "kepler_name"]
FEATURE_COLS = ["koi_period", "koi_prad", "koi_teq", "koi_insol", "koi_steff"]
LOG_COLS = ["koi_period", "koi_prad", "koi_insol"]

FEATURE_LABELS: dict[str, str] = {
    "koi_period": "Período Orbital (dias)",
    "koi_prad": "Raio Planetário (R⊕)",
    "koi_teq": "Temperatura de Equilíbrio (K)",
    "koi_insol": "Fluxo de Insolação (S⊕)",
    "koi_steff": "Temperatura Efetiva Estelar (K)",
}

FEATURE_UNITS: dict[str, str] = {
    "koi_period": "dias",
    "koi_prad": "R⊕",
    "koi_teq": "K",
    "koi_insol": "S⊕",
    "koi_steff": "K",
}


def load_or_download_dataset(data_dir: str | Path = "data") -> tuple[pd.DataFrame, Path, str]:
    """Carrega o catálogo cumulativo KOI da NASA ou realiza download via TAP API."""
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    cumulative_file = data_path / "cumulative.csv"
    kepler_file = data_path / "kepler_koi.csv"

    if cumulative_file.exists():
        df = pd.read_csv(cumulative_file, comment="#", low_memory=False)
        return df, cumulative_file, "Arquivo local existente (data/cumulative.csv)"

    if kepler_file.exists():
        df = pd.read_csv(kepler_file, comment="#", low_memory=False)
        return df, kepler_file, "Arquivo local existente (data/kepler_koi.csv)"

    response = requests.get(NASA_TAP_URL, timeout=60)
    response.raise_for_status()
    kepler_file.write_bytes(response.content)

    df = pd.read_csv(kepler_file, comment="#", low_memory=False)
    return df, kepler_file, "Download direto da NASA Exoplanet Archive (TAP API)"


def filter_confirmed_exoplanets(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audita a base bruta e filtra exclusivamente exoplanetas confirmados."""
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


def clean_and_prepare_data(df_confirmed: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Verifica duplicidades, nulos e inconsistências físicas e aplica limpeza."""
    n_before = int(len(df_confirmed))

    dup_full_rows = int(df_confirmed.duplicated().sum())
    dup_kepoi = int(df_confirmed["kepoi_name"].duplicated().sum())
    dup_kepid = int(df_confirmed["kepid"].duplicated().sum())

    missing_features = {col: int(df_confirmed[col].isna().sum()) for col in FEATURE_COLS}
    missing_ids = {col: int(df_confirmed[col].isna().sum()) for col in ID_COLS}
    rows_with_any_nan_features = int(df_confirmed[FEATURE_COLS].isna().any(axis=1).sum())

    non_positive_counts = {
        col: int((df_confirmed[col] <= 0).sum())
        for col in FEATURE_COLS
    }
    rows_with_non_positive = int((df_confirmed[FEATURE_COLS] <= 0).any(axis=1).sum())

    # Remove duplicidade de objeto KOI único (não de kepid, pois há sistemas multiplanetários)
    df_clean = df_confirmed.drop_duplicates(subset=["kepoi_name"], keep="first").copy()
    # Remove linhas com NaN ou valores <= 0 nas 5 features físicas centrais
    valid_mask = df_clean[FEATURE_COLS].notna().all(axis=1) & (df_clean[FEATURE_COLS] > 0).all(axis=1)
    df_clean = df_clean[valid_mask].copy().reset_index(drop=True)

    # Rótulo amigável: kepler_name quando disponível, fallback para kepoi_name
    kepler_str = df_clean["kepler_name"].fillna("").astype(str).str.strip()
    kepoi_str = df_clean["kepoi_name"].fillna("").astype(str).str.strip()
    df_clean["planet_label"] = np.where(kepler_str != "", kepler_str, kepoi_str)

    n_after = int(len(df_clean))
    audit_info = {
        "registros_antes_limpeza": n_before,
        "registros_apos_limpeza": n_after,
        "registros_removidos": n_before - n_after,
        "percentual_mantido": round((n_after / n_before) * 100.0, 2) if n_before else 0.0,
        "duplicidades_linha_inteira": dup_full_rows,
        "duplicidades_kepoi_name": dup_kepoi,
        "kepid_compartilhados_multiplanetarios": dup_kepid,
        "nulos_por_feature": missing_features,
        "nulos_por_identificador": missing_ids,
        "linhas_com_nan_em_features": rows_with_any_nan_features,
        "valores_nao_positivos_por_feature": non_positive_counts,
        "linhas_com_valor_nao_positivo": rows_with_non_positive,
    }
    return df_clean, audit_info


def compute_descriptive_stats(df_clean: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Calcula estatísticas descritivas completas das 5 variáveis físicas originais."""
    stats: dict[str, dict[str, float]] = {}
    for col in FEATURE_COLS:
        s = df_clean[col]
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        stats[col] = {
            "media": round(float(s.mean()), 4),
            "desvio_padrao": round(float(s.std(ddof=1)), 4),
            "minimo": round(float(s.min()), 4),
            "q1": round(q1, 4),
            "mediana": round(float(s.median()), 4),
            "q3": round(q3, 4),
            "iqr": round(q3 - q1, 4),
            "maximo": round(float(s.max()), 4),
            "assimetria_skewness": round(float(s.skew()), 4),
        }
    return stats


def transform_and_scale(
    df_clean: pd.DataFrame,
) -> tuple[pd.DataFrame, StandardScaler, dict[str, Any]]:
    """Aplica log10 nas variáveis com cauda longa e StandardScaler em todas as features."""
    df_work = df_clean[FEATURE_COLS].copy()
    skew_before = {col: round(float(df_work[col].skew()), 4) for col in FEATURE_COLS}

    for col in LOG_COLS:
        df_work[col] = np.log10(df_work[col])

    skew_after_log = {col: round(float(df_work[col].skew()), 4) for col in FEATURE_COLS}

    scaler = StandardScaler()
    scaled_array = scaler.fit_transform(df_work[FEATURE_COLS])
    df_scaled = pd.DataFrame(scaled_array, columns=FEATURE_COLS, index=df_clean.index)

    transform_info = {
        "colunas_log10": LOG_COLS,
        "colunas_lineares": [c for c in FEATURE_COLS if c not in LOG_COLS],
        "skewness_antes_log10": skew_before,
        "skewness_apos_log10": skew_after_log,
        "media_pos_scaler": {col: round(float(df_scaled[col].mean()), 6) for col in FEATURE_COLS},
        "desvio_pos_scaler": {col: round(float(df_scaled[col].std(ddof=0)), 6) for col in FEATURE_COLS},
    }
    return df_scaled, scaler, transform_info


def _extract_planet_record(row: pd.Series) -> dict[str, Any]:
    """Extrai identificadores e valores físicos originais de uma linha."""
    kepler_val = None if pd.isna(row["kepler_name"]) else str(row["kepler_name"]).strip()
    return {
        "kepid": int(row["kepid"]) if pd.notna(row["kepid"]) else None,
        "kepoi_name": str(row["kepoi_name"]).strip(),
        "kepler_name": kepler_val,
        "planet_label": str(row["planet_label"]).strip(),
        "koi_period": round(float(row["koi_period"]), 4),
        "koi_prad": round(float(row["koi_prad"]), 4),
        "koi_teq": round(float(row["koi_teq"]), 2),
        "koi_insol": round(float(row["koi_insol"]), 4),
        "koi_steff": round(float(row["koi_steff"]), 2),
    }


def detect_outliers(
    df_clean: pd.DataFrame,
    df_scaled: pd.DataFrame,
    contamination: float = 0.05,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compara detecção de outliers via IQR (univariado) e Isolation Forest (multivariado)."""
    df_out = df_clean.copy()

    iqr_limits: dict[str, dict[str, Any]] = {}
    iqr_flags = pd.DataFrame(index=df_clean.index)

    for col in FEATURE_COLS:
        q1 = float(df_clean[col].quantile(0.25))
        q3 = float(df_clean[col].quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        mask = (df_clean[col] < lower) | (df_clean[col] > upper)
        iqr_flags[col] = mask
        iqr_limits[col] = {
            "q1": round(q1, 4),
            "q3": round(q3, 4),
            "iqr": round(iqr, 4),
            "limite_inferior": round(lower, 4),
            "limite_superior": round(upper, 4),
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
    df_out["iso_label"] = iso_model.fit_predict(df_scaled[FEATURE_COLS])
    df_out["iso_score"] = iso_model.decision_function(df_scaled[FEATURE_COLS])
    df_out["iso_outlier"] = df_out["iso_label"] == -1

    n_iqr_any = int(df_out["iqr_any"].sum())
    n_iqr_2plus = int((df_out["iqr_count"] >= 2).sum())
    n_iqr_3plus = int((df_out["iqr_count"] >= 3).sum())
    n_iso = int(df_out["iso_outlier"].sum())
    n_both = int((df_out["iqr_any"] & df_out["iso_outlier"]).sum())
    n_only_iqr = int((df_out["iqr_any"] & ~df_out["iso_outlier"]).sum())
    n_only_iso = int((~df_out["iqr_any"] & df_out["iso_outlier"]).sum())

    top5_df = df_out.sort_values("iso_score", ascending=True).head(5)
    top5_outliers: list[dict[str, Any]] = []
    for rank, (_, row) in enumerate(top5_df.iterrows(), start=1):
        rec = _extract_planet_record(row)
        rec.update(
            {
                "rank": rank,
                "iso_score": round(float(row["iso_score"]), 6),
                "iqr_variaveis_marcadas": list(row["iqr_vars"]),
                "iqr_qtd_variaveis": int(row["iqr_count"]),
            }
        )
        top5_outliers.append(rec)

    outlier_info = {
        "parametros_isolation_forest": {
            "n_estimators": 200,
            "contamination": contamination,
            "random_state": random_state,
        },
        "iqr_por_variavel": iqr_limits,
        "comparacao": {
            "total_registros": int(len(df_out)),
            "iqr_ao_menos_1_variavel": n_iqr_any,
            "iqr_ao_menos_2_variaveis": n_iqr_2plus,
            "iqr_ao_menos_3_variaveis": n_iqr_3plus,
            "isolation_forest_outliers": n_iso,
            "intersecao_ambos_metodos": n_both,
            "exclusivos_iqr": n_only_iqr,
            "exclusivos_isolation_forest": n_only_iso,
            "taxa_concordancia_iso_em_iqr_pct": round((n_both / n_iso) * 100.0, 2) if n_iso else 0.0,
        },
        "top5_outliers_isolation_forest": top5_outliers,
    }
    return df_out, outlier_info


def analyze_similarity_and_centroid(
    df_enriched: pd.DataFrame,
    df_scaled: pd.DataFrame,
    top_n: int = 5,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Calcula matriz de Distância Euclidiana, Top 5 pares mais semelhantes e Top 5 ao centróide."""
    df_res = df_enriched.copy()
    x_scaled = df_scaled[FEATURE_COLS].to_numpy(dtype=float)
    n = len(x_scaled)

    # Matriz de distâncias euclidianas no espaço padronizado
    condensed_dists = pdist(x_scaled, metric="euclidean")
    dist_matrix = squareform(condensed_dists)

    iu, ju = np.triu_indices(n, k=1)
    pair_dists = dist_matrix[iu, ju]

    zero_pairs = int(np.sum(pair_dists == 0.0))
    positive_mask = pair_dists > 0.0
    pos_indices = np.where(positive_mask)[0]
    sorted_pos = pos_indices[np.argsort(pair_dists[pos_indices])[:top_n]]

    top_pairs: list[dict[str, Any]] = []
    for rank, flat_idx in enumerate(sorted_pos, start=1):
        i = int(iu[flat_idx])
        j = int(ju[flat_idx])
        d = float(pair_dists[flat_idx])
        row_a = df_res.iloc[i]
        row_b = df_res.iloc[j]
        top_pairs.append(
            {
                "rank": rank,
                "distancia_euclidiana": round(d, 6),
                "indice_a": i,
                "indice_b": j,
                "planeta_a": _extract_planet_record(row_a),
                "planeta_b": _extract_planet_record(row_b),
            }
        )

    # Distância ao centróide geral no espaço padronizado (média = vetor nulo)
    centroid = x_scaled.mean(axis=0)
    dist_centroid = np.linalg.norm(x_scaled - centroid, axis=1)
    df_res["dist_centroid"] = dist_centroid

    top_far_df = df_res.sort_values("dist_centroid", ascending=False).head(top_n)
    top_farthest: list[dict[str, Any]] = []
    for rank, (_, row) in enumerate(top_far_df.iterrows(), start=1):
        rec = _extract_planet_record(row)
        rec.update(
            {
                "rank": rank,
                "distancia_ao_centroide": round(float(row["dist_centroid"]), 6),
                "iso_score": round(float(row["iso_score"]), 6) if "iso_score" in row else None,
                "iso_outlier": bool(row["iso_outlier"]) if "iso_outlier" in row else None,
            }
        )
        top_farthest.append(rec)

    similarity_info = {
        "total_pares_avaliados": int(len(pair_dists)),
        "pares_distancia_zero": zero_pairs,
        "distancia_pares_estatisticas": {
            "min_positiva": round(float(pair_dists[positive_mask].min()), 6),
            "mediana": round(float(np.median(pair_dists)), 6),
            "media": round(float(np.mean(pair_dists)), 6),
            "maxima": round(float(pair_dists.max()), 6),
        },
        "distancia_centroide_estatisticas": {
            "minima": round(float(dist_centroid.min()), 6),
            "mediana": round(float(np.median(dist_centroid)), 6),
            "media": round(float(dist_centroid.mean()), 6),
            "q3": round(float(np.quantile(dist_centroid, 0.75)), 6),
            "maxima": round(float(dist_centroid.max()), 6),
        },
        "top5_pares_mais_semelhantes": top_pairs,
        "top5_mais_afastados_centroide": top_farthest,
    }
    return df_res, similarity_info


def generate_figures(
    df_enriched: pd.DataFrame,
    df_scaled: pd.DataFrame,
    similarity_info: dict[str, Any],
    outlier_info: dict[str, Any],
    fig_dir: str | Path = "outputs/figuras",
) -> list[Path]:
    """Gera e salva os 3 gráficos principais do pipeline em outputs/figuras/."""
    out_dir = Path(fig_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    saved_paths: list[Path] = []

    # --- Figura 1: Dispersão Temperatura x Raio destacando Isolation Forest ---
    fig1_path = out_dir / "fig1_raio_temperatura_outliers.png"
    fig, ax = plt.subplots(figsize=(10.5, 6.5), dpi=150)

    inliers = df_enriched[~df_enriched["iso_outlier"]]
    outliers = df_enriched[df_enriched["iso_outlier"]]

    ax.scatter(
        inliers["koi_teq"],
        inliers["koi_prad"],
        s=18,
        alpha=0.45,
        color="#2b6cb0",
        label=f"Inliers ({len(inliers)})",
        edgecolors="none",
    )
    ax.scatter(
        outliers["koi_teq"],
        outliers["koi_prad"],
        s=48,
        alpha=0.85,
        color="#d95f02",
        marker="D",
        label=f"Outliers Isolation Forest ({len(outliers)})",
        edgecolors="white",
        linewidth=0.5,
    )

    top5_out = outlier_info["top5_outliers_isolation_forest"]
    offsets = [(14, 10), (14, -18), (16, 12), (14, 18), (16, -12)]
    for idx, item in enumerate(top5_out):
        dx, dy = offsets[idx % len(offsets)]
        ax.scatter(
            [item["koi_teq"]],
            [item["koi_prad"]],
            s=95,
            color="#9b1c1c",
            marker="*",
            zorder=5,
        )
        ax.annotate(
            f"#{item['rank']} {item['planet_label']}",
            xy=(item["koi_teq"], item["koi_prad"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color="#7f1d1d",
            arrowprops={"arrowstyle": "->", "color": "#7f1d1d", "lw": 0.8},
            bbox={"boxstyle": "round,pad=0.2", "fc": "#fff5f5", "ec": "#feb2b2", "alpha": 0.9},
        )

    ax.set_yscale("log")
    ax.set_title(
        "Exoplanetas Confirmados Kepler: Raio Planetário vs. Temperatura de Equilíbrio",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Temperatura de Equilíbrio — koi_teq (K)", fontsize=10.5)
    ax.set_ylabel(r"Raio Planetário — koi_prad ($R_{\oplus}$, escala log)", fontsize=10.5)
    ax.legend(loc="upper left", frameon=True)
    plt.tight_layout()
    fig.savefig(fig1_path, dpi=150)
    plt.close(fig)
    saved_paths.append(fig1_path)

    # --- Figura 2: Boxplots das 5 Variáveis Físicas (IQR) ---
    fig2_path = out_dir / "fig2_distribuicoes_iqr.png"
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.5), dpi=150)
    axes_flat = axes.flatten()

    plot_labels = {
        "koi_period": "Período Orbital (dias)",
        "koi_prad": r"Raio Planetário ($R_{\oplus}$)",
        "koi_teq": "Temperatura de Equilíbrio (K)",
        "koi_insol": r"Fluxo de Insolação ($S_{\oplus}$)",
        "koi_steff": "Temperatura Efetiva Estelar (K)",
    }
    plot_units = {
        "koi_period": "dias",
        "koi_prad": r"$R_{\oplus}$",
        "koi_teq": "K",
        "koi_insol": r"$S_{\oplus}$",
        "koi_steff": "K",
    }

    for idx, col in enumerate(FEATURE_COLS):
        ax = axes_flat[idx]
        sns.boxplot(
            x=df_enriched[col],
            ax=ax,
            color="#4c9f70" if col not in LOG_COLS else "#3b82f6",
            fliersize=3,
            linewidth=1.1,
        )
        if col in LOG_COLS:
            ax.set_xscale("log")
            scale_note = " (escala log)"
        else:
            scale_note = ""
        n_iqr_col = outlier_info["iqr_por_variavel"][col]["qtd_outliers_iqr"]
        ax.set_title(f"{plot_labels[col]}{scale_note}\nOutliers IQR: {n_iqr_col}", fontsize=10)
        ax.set_xlabel(plot_units[col], fontsize=9)

    axes_flat[-1].axis("off")
    axes_flat[-1].text(
        0.05,
        0.55,
        (
            f"Resumo Outliers (IQR):\n"
            f"• Total analisado: {len(df_enriched)} exoplanetas\n"
            f"• Marcados em ≥1 variável: {outlier_info['comparacao']['iqr_ao_menos_1_variavel']}\n"
            f"• Marcados em ≥2 variáveis: {outlier_info['comparacao']['iqr_ao_menos_2_variaveis']}\n"
            f"• Isolation Forest (5%): {outlier_info['comparacao']['isolation_forest_outliers']}\n"
            f"• Interseção (ambos): {outlier_info['comparacao']['intersecao_ambos_metodos']}"
        ),
        fontsize=10,
        va="center",
        bbox={"boxstyle": "round,pad=0.6", "fc": "#f8fafc", "ec": "#cbd5e1"},
    )

    fig.suptitle(
        "Distribuição dos 5 Atributos Físicos Selecionados e Outliers Univariados (IQR)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout()
    fig.savefig(fig2_path, dpi=150)
    plt.close(fig)
    saved_paths.append(fig2_path)

    # --- Figura 3: Pares Mais Semelhantes (PCA 2D) e Distância ao Centróide ---
    fig3_path = out_dir / "fig3_similaridade_pares_e_centroide.png"
    pca = PCA(n_components=2, random_state=42)
    coords_2d = pca.fit_transform(df_scaled[FEATURE_COLS].to_numpy(dtype=float))
    centroid_2d = coords_2d.mean(axis=0)
    var_exp = pca.explained_variance_ratio_ * 100.0

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14, 6), dpi=150)

    ax_left.scatter(
        coords_2d[:, 0],
        coords_2d[:, 1],
        s=14,
        alpha=0.28,
        color="#64748b",
        label="Exoplanetas confirmados",
    )
    ax_left.scatter(
        [centroid_2d[0]],
        [centroid_2d[1]],
        s=140,
        marker="X",
        color="#111827",
        zorder=6,
        label="Centróide geral",
    )

    pair_colors = ["#e11d48", "#d97706", "#059669", "#7c3aed", "#0284c7"]
    for idx, pair in enumerate(similarity_info["top5_pares_mais_semelhantes"]):
        ia, ib = pair["indice_a"], pair["indice_b"]
        c = pair_colors[idx % len(pair_colors)]
        label_txt = (
            f"Par #{pair['rank']}: {pair['planeta_a']['planet_label']} ↔ "
            f"{pair['planeta_b']['planet_label']} (d={pair['distancia_euclidiana']:.4f})"
        )
        ax_left.plot(
            [coords_2d[ia, 0], coords_2d[ib, 0]],
            [coords_2d[ia, 1], coords_2d[ib, 1]],
            color=c,
            lw=2.0,
            zorder=5,
        )
        ax_left.scatter(
            [coords_2d[ia, 0], coords_2d[ib, 0]],
            [coords_2d[ia, 1], coords_2d[ib, 1]],
            s=75,
            color=c,
            edgecolors="white",
            linewidth=0.8,
            zorder=6,
            label=label_txt,
        )

    ax_left.set_title(
        f"Projeção PCA 2D ({var_exp[0]:.1f}% + {var_exp[1]:.1f}% var.) — Top 5 Pares Semelhantes",
        fontsize=11,
        fontweight="bold",
    )
    ax_left.set_xlabel(f"PC1 ({var_exp[0]:.1f}% da variância)")
    ax_left.set_ylabel(f"PC2 ({var_exp[1]:.1f}% da variância)")
    ax_left.legend(loc="best", fontsize=7.8, frameon=True)

    sns.histplot(
        df_enriched["dist_centroid"],
        bins=45,
        kde=True,
        color="#2563eb",
        alpha=0.55,
        ax=ax_right,
    )
    top5_far = similarity_info["top5_mais_afastados_centroide"]
    far_colors = ["#991b1b", "#b45309", "#1d4ed8", "#6d28d9", "#047857"]
    ymax = ax_right.get_ylim()[1]
    for idx, item in enumerate(top5_far):
        d_val = item["distancia_ao_centroide"]
        c_far = far_colors[idx % len(far_colors)]
        ax_right.axvline(
            d_val,
            color=c_far,
            linestyle="--",
            linewidth=1.4,
            alpha=0.9,
            label=f"#{item['rank']} {item['planet_label']} (d={d_val:.2f})",
        )
        ax_right.scatter([d_val], [ymax * 0.04], color=c_far, s=45, zorder=5)
    ax_right.legend(
        title="Top 5 mais afastados",
        loc="upper right",
        fontsize=8.2,
        title_fontsize=8.5,
        frameon=True,
    )

    ax_right.set_title(
        "Distribuição da Distância Euclidiana ao Centróide Geral",
        fontsize=11,
        fontweight="bold",
    )
    ax_right.set_xlabel("Distância Euclidiana ao Centróide (espaço padronizado)")
    ax_right.set_ylabel("Quantidade de Exoplanetas")

    plt.tight_layout()
    fig.savefig(fig3_path, dpi=150)
    plt.close(fig)
    saved_paths.append(fig3_path)

    return saved_paths


def build_summary_text(summary_data: dict[str, Any]) -> str:
    """Formata o resumo numérico estruturado em texto limpo para leitura humana e envio à LLM."""
    audit = summary_data["auditoria_dados"]
    stats = summary_data["estatisticas_descritivas"]
    outliers = summary_data["deteccao_outliers"]
    sim = summary_data["similaridade_e_centroide"]

    lines: list[str] = [
        "=== RESUMO ESTRUTURADO DA MINERAÇÃO DE DADOS — EXOPLANETAS KEPLER (KOI) ===",
        "",
        "1. ESCOPO E LIMPEZA DOS DADOS",
        f"- Fonte: {summary_data['metadados']['fonte_dados']}",
        f"- Total bruto no catálogo KOI: {audit['total_bruto']} registros",
        f"- Distribuição koi_disposition: {audit['distribuicao_disposition']}",
        f"- Exoplanetas CONFIRMED antes da limpeza: {audit['registros_antes_limpeza']}",
        f"- Registros após limpeza (sem duplicidades de kepoi_name, NaNs ou valores <= 0): {audit['registros_apos_limpeza']}",
        f"- Registros removidos na limpeza: {audit['registros_removidos']} ({100.0 - audit['percentual_mantido']:.2f}%)",
        "",
        "2. ESTATÍSTICAS DESCRITIVAS DOS 5 ATRIBUTOS FÍSICOS (VALORES ORIGINAIS)",
    ]

    for col, st in stats.items():
        lines.append(
            f"- {col} ({FEATURE_LABELS[col]}): média={st['media']}, mediana={st['mediana']}, "
            f"Q1={st['q1']}, Q3={st['q3']}, min={st['minimo']}, max={st['maximo']}, "
            f"skewness={st['assimetria_skewness']}"
        )

    comp = outliers["comparacao"]
    lines.extend(
        [
            "",
            "3. DETECÇÃO DE OUTLIERS (IQR vs. ISOLATION FOREST)",
            f"- Transformação antes do escalonamento: log10 em {summary_data['transformacao']['colunas_log10']}, seguido de StandardScaler nas 5 features.",
            f"- Outliers IQR (ao menos 1 variável): {comp['iqr_ao_menos_1_variavel']} / {comp['total_registros']}",
            f"- Outliers IQR (ao menos 2 variáveis): {comp['iqr_ao_menos_2_variaveis']}",
            f"- Outliers IQR (ao menos 3 variáveis): {comp['iqr_ao_menos_3_variaveis']}",
            "- Contagem IQR por variável: "
            + ", ".join(
                f"{col}={outliers['iqr_por_variavel'][col]['qtd_outliers_iqr']}"
                for col in FEATURE_COLS
            ),
            f"- Outliers Isolation Forest (contamination={outliers['parametros_isolation_forest']['contamination']}, random_state={outliers['parametros_isolation_forest']['random_state']}): {comp['isolation_forest_outliers']}",
            f"- Interseção (marcados por ambos IQR e Isolation Forest): {comp['intersecao_ambos_metodos']} ({comp['taxa_concordancia_iso_em_iqr_pct']}% dos outliers do Isolation Forest)",
            "",
            "4. TOP 5 OUTLIERS MAIS EXTREMOS (MENOR SCORE NO ISOLATION FOREST)",
        ]
    )

    for item in outliers["top5_outliers_isolation_forest"]:
        lines.append(
            f"- #{item['rank']} {item['planet_label']} (KOI: {item['kepoi_name']} | iso_score={item['iso_score']} | IQR={item['iqr_variaveis_marcadas']}): "
            f"período={item['koi_period']} d, raio={item['koi_prad']} R⊕, teq={item['koi_teq']} K, "
            f"insol={item['koi_insol']} S⊕, steff={item['koi_steff']} K"
        )

    lines.extend(
        [
            "",
            "5. TOP 5 PARES DE EXOPLANETAS MAIS SEMELHANTES (DISTÂNCIA EUCLIDIANA > 0 NO ESPAÇO PADRONIZADO)",
        ]
    )
    for pair in sim["top5_pares_mais_semelhantes"]:
        a = pair["planeta_a"]
        b = pair["planeta_b"]
        lines.append(
            f"- Par #{pair['rank']} (dist={pair['distancia_euclidiana']}): "
            f"{a['planet_label']} ({a['kepoi_name']}) [P={a['koi_period']}d, R={a['koi_prad']}R⊕, Teq={a['koi_teq']}K, Insol={a['koi_insol']}S⊕, Teff*={a['koi_steff']}K] "
            f"VS "
            f"{b['planet_label']} ({b['kepoi_name']}) [P={b['koi_period']}d, R={b['koi_prad']}R⊕, Teq={b['koi_teq']}K, Insol={b['koi_insol']}S⊕, Teff*={b['koi_steff']}K]"
        )

    dist_c = sim["distancia_centroide_estatisticas"]
    lines.extend(
        [
            "",
            "6. DISTÂNCIA AO CENTRÓIDE GERAL E TOP 5 EXOPLANETAS MAIS AFASTADOS",
            f"- Distância ao centróide: média={dist_c['media']}, mediana={dist_c['mediana']}, Q3={dist_c['q3']}, máxima={dist_c['maxima']}",
        ]
    )
    for item in sim["top5_mais_afastados_centroide"]:
        lines.append(
            f"- #{item['rank']} {item['planet_label']} (KOI: {item['kepoi_name']} | dist_centroide={item['distancia_ao_centroide']}): "
            f"período={item['koi_period']} d, raio={item['koi_prad']} R⊕, teq={item['koi_teq']} K, "
            f"insol={item['koi_insol']} S⊕, steff={item['koi_steff']} K"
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
    """Constrói o prompt rigoroso (Contexto, Limites, Saída Esperada) sem CSV bruto."""
    return f"""Você é um astrofísico e cientista de dados colaborando na interpretação final de um projeto acadêmico de Mineração de Dados.

### CONTEXTO
Os dados abaixo não são registros brutos em CSV: eles são exclusivamente o resumo numérico estruturado produzido por um pipeline Python (limpeza, transformação logarítmica, padronização com StandardScaler, detecção de outliers com IQR e Isolation Forest, e análise de similaridade via Distância Euclidiana) sobre exoplanetas confirmados do catálogo cumulativo KOI da missão Kepler (NASA).

### LIMITES OBRIGATÓRIOS (SIGA À RISCA)
1. Interprete SOMENTE os números, nomes de exoplanetas e estatísticas fornecidos no resumo abaixo.
2. NUNCA invente medições, massas, composições químicas confirmadas, descobertas externas ou exoplanetas que não estejam explicitamente listados no resumo.
3. Quando levantar explicações astrofísicas (como regimes de Júpiteres quentes, super-Terras, sub-Netunos, planetas de período ultracurto ou estrelas hospedeiras frias/quentes), deixe explícito que são hipóteses interpretativas compatíveis com os 5 parâmetros observados (período, raio, temperatura de equilíbrio, insolação e temperatura estelar).
4. Responda em português do Brasil, de forma técnica, clara e bem estruturada em Markdown.

### SAÍDA ESPERADA
Organize sua resposta exatamente nas seguintes seções:
1. **Síntese dos Padrões Gerais do Catálogo Filtrado**: interprete as tendências centrais (média vs. mediana, assimetria) e o significado da discrepância entre IQR e Isolation Forest.
2. **Interpretação Astrofísica dos Top 5 Pares Mais Semelhantes**: explique por que esses pares ficaram próximos no espaço físico padronizado (quais regimes planetários e estelares compartilham).
3. **Interpretação Astrofísica dos Outliers Extremos e Mais Afastados do Centróide**: analise os perfis extremos encontrados pelo Isolation Forest e pela distância ao centróide (por exemplo, gigantes quentes, corpos frios de longo período, planetas ultra-irradiados ou raios atípicos).
4. **Limitações Metodológicas e Viés Observacional**: discuta brevemente como a seleção de features e o método de trânsito da missão Kepler influenciam esses padrões.
5. **Perguntas Futuras para Investigação**: proponha 4 perguntas objetivas para próximos estudos com este catálogo.

### RESUMO NUMÉRICO GERADO PELO PYTHON
```text
{summary_text}
```
"""


def _extract_gemini_text(response: Any) -> str:
    """Extrai texto da resposta do SDK google-genai independentemente da interface."""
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
    """Salva o prompt, consulta a API Gemini usando .env e salva a resposta em Markdown."""
    from google import genai
    from google.genai import types

    out_dir = Path(outputs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prompt_path = out_dir / "prompt_llm.txt"
    prompt_path.write_text(prompt, encoding="utf-8")

    load_dotenv(dotenv_path=env_path, override=True)
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("API_KEY")
    if not api_key or "coloque_sua_chave" in api_key:
        raise RuntimeError(
            "Chave GEMINI_API_KEY não encontrada no arquivo .env ou ambiente. "
            "Configure GEMINI_API_KEY no .env antes de executar esta etapa."
        )

    primary_model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip()
    candidate_models = list(
        dict.fromkeys(
            [
                primary_model,
                "gemini-3.8-flash",
                "gemini-3.5-flash-lite",
                "gemini-flash-latest",
            ]
        )
    )

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(api_version="v1beta", timeout=35000),
    )
    last_error: Exception | None = None

    for model_name in candidate_models:
        for attempt, wait_s in enumerate((2, 3), start=1):
            try:
                response = None
                if hasattr(client, "interactions") and hasattr(client.interactions, "create"):
                    try:
                        response = client.interactions.create(
                            model=model_name,
                            input=prompt,
                        )
                    except Exception as inter_exc:  # noqa: BLE001
                        inter_msg = str(inter_exc).lower()
                        if hasattr(client, "models") and hasattr(client.models, "generate_content") and any(
                            tok in inter_msg for tok in ("400", "404", "not found", "unsupported", "invalid")
                        ):
                            response = client.models.generate_content(
                                model=model_name,
                                contents=prompt,
                            )
                        else:
                            raise
                else:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                    )
                text = _extract_gemini_text(response)
                answer_path = out_dir / "resposta_llm.md"
                if model_name == primary_model:
                    header_comment = f"<!-- Modelo utilizado: {model_name} -->"
                else:
                    header_comment = (
                        f"<!-- Modelo configurado: {primary_model} | "
                        f"Modelo efetivo (fallback apos erro transitorio): {model_name} -->"
                    )
                answer_content = f"{header_comment}\n\n{text}\n"
                answer_path.write_text(answer_content, encoding="utf-8")
                return text, model_name
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                msg = str(exc).lower()
                transient = any(
                    tok in msg
                    for tok in (
                        "503",
                        "504",
                        "429",
                        "unavailable",
                        "deadline_exceeded",
                        "timeout",
                        "timed out",
                        "resource_exhausted",
                        "overloaded",
                    )
                )
                if transient and attempt < 2:
                    time.sleep(wait_s)
                    continue
                break

    raise RuntimeError(
        f"Falha ao consultar a API Gemini após tentar os modelos {candidate_models}. "
        f"Último erro: {last_error}"
    )
