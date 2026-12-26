"""
splits_plots.py
----------------
Funciones de visualización de la asignación train/test por caso y fold.
Llamadas automáticamente desde splits.py al final de
generate_and_save_splits() — no es necesario ejecutar este módulo a mano.

Salida: <output_dir>/figures/caseN_fold_assignment.png

Si necesitas regenerar solo las figuras sin volver a generar los splits,
puedes importar y llamar a generate_split_figures(df, output_dir) directamente.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Estética — paleta Okabe-Ito por nivel de N-back, consistente con el resto
# del proyecto
# ---------------------------------------------------------------------------
LEVEL_COLORS = {1: "#009E73", 2: "#D55E00", 3: "#0072B2"}   # 1/2/3-back
LEVEL_LABELS = {1: "1-back", 2: "2-back", 3: "3-back"}
TRAIN_ALPHA  = 0.30
TEST_ALPHA   = 0.95
DPI          = 300
FIG_W        = 7.48   # pulgadas, ~190mm doble columna


def apply_style():
    plt.rcParams.update({
        "font.family":        "DejaVu Sans",
        "font.size":          7,
        "axes.titlesize":     8,
        "axes.labelsize":     7,
        "xtick.labelsize":    6,
        "ytick.labelsize":    6,
        "legend.fontsize":    6.5,
        "legend.frameon":     False,
        "axes.spines.top":    False,
        "axes.spines.right":  False,
        "axes.spines.left":   False,
        "axes.linewidth":     0.6,
        "figure.dpi":         DPI,
        "savefig.dpi":        DPI,
        "savefig.bbox":       "tight",
    })


def build_block_table(df: pd.DataFrame) -> pd.DataFrame:
    """Una fila por (sub, ses, block_idx[, sub_block_idx]) con su block_level.

    Si existe la columna 'sub_block_idx' (sub-bloqueo activado), se respeta;
    si no, se asume sub_block_idx=0 para todos (comportamiento N=1).
    """
    has_subblocks = "sub_block_idx" in df.columns
    group_cols = ["sub", "ses", "block_idx"] + (["sub_block_idx"] if has_subblocks else [])

    blocks = (
        df[group_cols + ["block_level", "window_start"]]
        .groupby(group_cols, as_index=False)
        .agg(block_level=("block_level", "first"),
             t_start=("window_start", "min"))
    )
    if not has_subblocks:
        blocks["sub_block_idx"] = 0

    return blocks


def assign_train_test(blocks: pd.DataFrame, df: pd.DataFrame,
                       train_idx, test_idx) -> pd.DataFrame:
    """Marca cada (sub, ses, block_idx, sub_block_idx) como train/test/none
    según si sus ventanas (window rows) caen en train_idx o test_idx.
    """
    train_set = set(train_idx)
    test_set  = set(test_idx)

    has_subblocks = "sub_block_idx" in df.columns
    group_cols = ["sub", "ses", "block_idx"] + (["sub_block_idx"] if has_subblocks else [])

    df_local = df.copy()
    if not has_subblocks:
        df_local["sub_block_idx"] = 0

    df_local["_role"] = "none"
    df_local.loc[df_local.index.isin(train_set), "_role"] = "train"
    df_local.loc[df_local.index.isin(test_set),  "_role"] = "test"

    role_per_block = (
        df_local[df_local["_role"] != "none"]
        .groupby(group_cols)["_role"]
        .agg(lambda s: s.mode().iat[0])   # rol dominante (debería ser único)
        .reset_index()
    )

    out = blocks.merge(role_per_block, on=group_cols, how="left")
    out["_role"] = out["_role"].fillna("none")
    return out


# ---------------------------------------------------------------------------
# Figura por caso
# ---------------------------------------------------------------------------
def plot_case1(split_def, df, out_dir):
    """Case 1 — within-subject within-session. Una fila por (sub, ses),
    folds en columnas, cada celda muestra los (sub-)bloques coloreados
    por nivel, con borde grueso si son TEST en ese fold."""
    folds = split_def["folds"]
    if not folds:
        return

    # Elegimos un sujeto representativo por sesión para no saturar la figura
    # (todas las sesiones siguen la misma lógica de fold, así que mostramos
    #  unos pocos sujetos de ejemplo + un resumen agregado)
    fold_keys = sorted(set((f["sub"], f["ses"]) for f in folds))
    example_subs = sorted(set(k[0] for k in fold_keys))[:4]   # 4 sujetos de muestra

    n_folds_per_subses = max(f["fold_k"] for f in folds) + 1

    fig, axes = plt.subplots(
        len(example_subs), n_folds_per_subses,
        figsize=(FIG_W, 1.05 * len(example_subs) + 0.6),
        squeeze=False, constrained_layout=True,
    )

    blocks_all = build_block_table(df)

    for row_i, sub in enumerate(example_subs):
        # Elegimos la sesión con más folds disponibles para ese sujeto
        # (normalmente "neutral", que es la que tiene la estructura de
        # bloques fija de 9/nivel — "ecologico" puede no tener Case 1
        # folds en absoluto, o tener una estructura distinta)
        ses_options = sorted(set(s for (s_, s) in fold_keys if s_ == sub))
        if "neutral" in ses_options:
            ses = "neutral"
        else:
            ses = max(ses_options,
                      key=lambda s: sum(1 for f in folds if f["sub"] == sub and f["ses"] == s))

        sub_blocks = blocks_all[(blocks_all["sub"] == sub) & (blocks_all["ses"] == ses)] \
            .sort_values(["block_idx", "sub_block_idx"]).reset_index(drop=True)

        relevant_folds = [f for f in folds if f["sub"] == sub and f["ses"] == ses]

        if len(sub_blocks) == 0 or not relevant_folds:
            for col_i in range(n_folds_per_subses):
                ax = axes[row_i][col_i]
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.text(0.5, 0.5, "(sin datos)", ha="center", va="center",
                        transform=ax.transAxes, fontsize=5.5, color="gray")
                if col_i == 0:
                    ax.set_ylabel(f"sub-{sub}", fontsize=5.5, rotation=0,
                                 ha="right", va="center", labelpad=4)
            continue

        for col_i in range(n_folds_per_subses):
            ax = axes[row_i][col_i]
            fold = next((f for f in relevant_folds if f["fold_k"] == col_i), None)
            ax.set_xlim(0, len(sub_blocks))
            ax.set_ylim(0, 1)
            ax.set_xticks([])
            ax.set_yticks([])

            if fold is None:
                ax.text(0.5, 0.5, "—", ha="center", va="center", transform=ax.transAxes)
                continue

            role_table = assign_train_test(sub_blocks, df, fold["train_idx"], fold["test_idx"])

            for i, r in role_table.iterrows():
                color = LEVEL_COLORS.get(int(r["block_level"]), "#999999")
                is_test = r["_role"] == "test"
                ax.add_patch(mpatches.Rectangle(
                    (i, 0), 0.92, 1,
                    facecolor=color,
                    alpha=TEST_ALPHA if is_test else TRAIN_ALPHA,
                    edgecolor="black" if is_test else "none",
                    linewidth=1.1 if is_test else 0,
                ))

            if row_i == 0:
                ax.set_title(f"Fold {col_i}", fontsize=6.5, pad=3)
            if col_i == 0:
                ax.set_ylabel(f"sub-{sub}\n({ses})", fontsize=5.5, rotation=0,
                             ha="right", va="center", labelpad=4)

    active_levels = sorted(blocks_all["block_level"].unique())
    legend_handles = [mpatches.Patch(color=LEVEL_COLORS[l], alpha=TEST_ALPHA,
                                     label=f"{LEVEL_LABELS[l]} (test)")
                      for l in active_levels if l in LEVEL_COLORS]
    legend_handles += [mpatches.Patch(color="#999999", alpha=TRAIN_ALPHA, label="train (cualquier nivel)")]
    fig.legend(handles=legend_handles, loc="upper center",
              ncol=len(legend_handles),
              bbox_to_anchor=(0.5, 1.08), fontsize=6)

    n_sub = blocks_all.groupby(["sub", "ses", "block_idx"])["sub_block_idx"].nunique().max()
    subtitle = "1 unidad = 1 bloque" if n_sub <= 1 else f"1 unidad = 1 sub-bloque ({n_sub} por bloque)"
    fig.suptitle(f"Case 1 — within-subject within-session  ·  {subtitle}",
                 fontsize=7.5, y=1.14)

    path = out_dir / "case1_fold_assignment.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓  {path.name}")


def _plot_case2_direction(ax, sub, blocks_all, train_ses, test_ses):
    """Draw one direction panel for a single subject in Case 2."""
    train_blocks = blocks_all[(blocks_all["sub"] == sub) & (blocks_all["ses"] == train_ses)] \
        .sort_values(["block_idx", "sub_block_idx"]).reset_index(drop=True)
    test_blocks = blocks_all[(blocks_all["sub"] == sub) & (blocks_all["ses"] == test_ses)] \
        .sort_values(["block_idx", "sub_block_idx"]).reset_index(drop=True)

    ax.set_xlim(0, max(len(train_blocks), len(test_blocks)) + 1)
    ax.set_ylim(0, 2.4)
    ax.set_xticks([])
    ax.set_yticks([0.5, 1.9])
    ax.set_yticklabels([f"test\n({test_ses})", f"train\n({train_ses})"], fontsize=5.5)

    for i, r in train_blocks.iterrows():
        color = LEVEL_COLORS.get(int(r["block_level"]), "#999999")
        ax.add_patch(mpatches.Rectangle((i, 1.5), 0.92, 0.8,
                    facecolor=color, alpha=TRAIN_ALPHA))
    for i, r in test_blocks.iterrows():
        color = LEVEL_COLORS.get(int(r["block_level"]), "#999999")
        ax.add_patch(mpatches.Rectangle((i, 0.1), 0.92, 0.8,
                    facecolor=color, alpha=TEST_ALPHA, edgecolor="black", linewidth=0.8))


def plot_case2(split_def, df, out_dir):
    """Case 2 — within-subject cross-session (bidirectional).

    Two panels side by side: left = neutral→ecológico, right = ecológico→neutral.
    Each panel shows one row per subject with train blocks (top) and test blocks
    (bottom), coloured by N-back level.
    """
    folds = split_def["folds"]
    if not folds:
        return

    example_subs = sorted(set(f["sub"] for f in folds))[:6]
    blocks_all = build_block_table(df)
    active_levels = sorted(blocks_all["block_level"].unique())

    directions = [
        ("neutral", "ecologico", "neutral → ecológico"),
        ("ecologico", "neutral", "ecológico → neutral"),
    ]

    fig, axes = plt.subplots(len(example_subs), len(directions),
                             figsize=(FIG_W, 0.55 * len(example_subs) + 0.8),
                             squeeze=False, constrained_layout=True)

    for col_i, (train_ses, test_ses, dir_label) in enumerate(directions):
        for row_i, sub in enumerate(example_subs):
            ax = axes[row_i][col_i]
            _plot_case2_direction(ax, sub, blocks_all, train_ses, test_ses)
            if col_i == 0:
                ax.set_ylabel(f"sub-{sub}", fontsize=6, rotation=0,
                              ha="right", va="center", labelpad=4)
        axes[0][col_i].set_title(dir_label, fontsize=7, pad=4)

    legend_handles = [mpatches.Patch(color=LEVEL_COLORS[l], alpha=TEST_ALPHA,
                                     label=LEVEL_LABELS[l])
                      for l in active_levels if l in LEVEL_COLORS]
    fig.legend(handles=legend_handles, loc="upper center",
              ncol=len(legend_handles),
              bbox_to_anchor=(0.5, 1.06), fontsize=6.5)
    fig.suptitle("Case 2 — within-subject cross-session (bidirectional)",
                 fontsize=7.5, y=1.1)

    path = out_dir / "case2_fold_assignment.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓  {path.name}")


def plot_loso_case(split_def, df, out_dir, case_num, title):
    """Cases 3/4/5 — LOSO.  Two bars per left-out subject:
      - top bar (faded, no border): TRAIN — class distribution of all
        other subjects combined.
      - bottom bar (full opacity, black border): TEST — class distribution
        of the left-out subject.
    Block counts (n=…) annotated on the right so the size imbalance is
    visible.
    """
    folds = split_def["folds"]
    if not folds:
        return

    blocks_all = build_block_table(df)
    active_levels = sorted(blocks_all["block_level"].unique())
    left_out_subs = sorted(set(f["left_out_sub"] for f in folds))

    bar_h = 0.30
    gap   = 0.04            # vertical gap between the two bars
    row_h = 2 * bar_h + gap # total height used per subject

    fig, ax = plt.subplots(
        figsize=(FIG_W, 0.55 * len(left_out_subs) + 1.4),
        constrained_layout=True,
    )

    y_positions = np.arange(len(left_out_subs))

    for yi, sub in enumerate(left_out_subs):
        # ---- TEST: blocks from the left-out subject ----
        test_blocks = blocks_all[blocks_all["sub"] == sub]
        test_counts = test_blocks.groupby("block_level").size()
        test_total  = max(test_counts.sum(), 1)

        y_test = yi - bar_h - gap / 2
        x = 0.0
        for level in active_levels:
            frac = test_counts.get(level, 0) / test_total
            ax.add_patch(mpatches.Rectangle(
                (x, y_test), frac, bar_h,
                facecolor=LEVEL_COLORS[level], alpha=TEST_ALPHA,
                edgecolor="black", linewidth=0.8,
            ))
            x += frac
        ax.text(1.01, y_test + bar_h / 2, f"n={int(test_total)}",
                va="center", ha="left", fontsize=5, color="#333333")

        # ---- TRAIN: blocks from all other subjects ----
        train_blocks = blocks_all[blocks_all["sub"] != sub]
        train_counts = train_blocks.groupby("block_level").size()
        train_total  = max(train_counts.sum(), 1)

        y_train = yi + gap / 2
        x = 0.0
        for level in active_levels:
            frac = train_counts.get(level, 0) / train_total
            ax.add_patch(mpatches.Rectangle(
                (x, y_train), frac, bar_h,
                facecolor=LEVEL_COLORS[level], alpha=TRAIN_ALPHA,
            ))
            x += frac
        ax.text(1.01, y_train + bar_h / 2, f"n={int(train_total)}",
                va="center", ha="left", fontsize=5, color="#999999")

    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, len(left_out_subs) - 0.4)
    ax.set_yticks(y_positions)
    ax.set_yticklabels([f"sub-{s}" for s in left_out_subs], fontsize=5.5)
    ax.set_xlabel("Proporción de niveles N-back", fontsize=6.5)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=6)

    # Legend: class colors + train/test role
    legend_handles = []
    for l in active_levels:
        if l in LEVEL_COLORS:
            legend_handles.append(mpatches.Patch(
                facecolor=LEVEL_COLORS[l], alpha=TEST_ALPHA,
                edgecolor="black", linewidth=0.8,
                label=f"{LEVEL_LABELS[l]} (test)",
            ))
    legend_handles.append(mpatches.Patch(
        facecolor="#888888", alpha=TRAIN_ALPHA,
        label="train",
    ))
    ax.legend(handles=legend_handles, loc="upper center",
              ncol=len(legend_handles),
              bbox_to_anchor=(0.5, 1.12), fontsize=6.5)
    ax.set_title(
        f"{title}\n(por sujeto: arriba = train, abajo = test)",
        fontsize=7.5, pad=18,
    )

    path = out_dir / f"case{case_num}_fold_assignment.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓  {path.name}")


# ---------------------------------------------------------------------------
# Punto de entrada — llamado automáticamente desde splits.py
# ---------------------------------------------------------------------------
def generate_split_figures(df: pd.DataFrame, split_defs: dict, output_dir: Path):
    """Genera las figuras de asignación train/test para todos los casos
    presentes en split_defs.

    Parameters
    ----------
    df : DataFrame
        El DataFrame de features ya cargado (mismo que se usó para generar
        los splits), filtrado a window_type == "block".
    split_defs : dict[int, dict]
        Mapeo case_num -> split_def (el mismo dict que se acaba de generar
        y guardar como JSON — no es necesario releerlo de disco).
    output_dir : Path
        Carpeta donde guardar las figuras (se crea figures/ dentro si
        output_dir no termina ya en 'figures').
    """
    figures_dir = Path(output_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    apply_style()

    # NOTA: df debe llegar aquí con 'sub'/'ses' ya normalizados exactamente
    # igual que cuando se generaron los folds (mismo dtype/zero-padding).
    # No se reaplica zfill aquí porque eso desincronizaría los valores de
    # 'sub' en los folds (generados antes) con los del DataFrame.
    df_local = df

    print(f"  Generando figuras de splits en {figures_dir}/ ...")

    if 0 in split_defs and split_defs[0]["folds"]:
        plot_case1(split_defs[0], df_local, figures_dir)
    if 1 in split_defs and split_defs[1]["folds"]:
        plot_case1(split_defs[1], df_local, figures_dir)
    if 2 in split_defs and split_defs[2]["folds"]:
        plot_case2(split_defs[2], df_local, figures_dir)
    if 3 in split_defs and split_defs[3]["folds"]:
        plot_loso_case(split_defs[3], df_local, figures_dir, 3,
                       "Case 3 — cross-subject within-session (LOSO)")
    if 4 in split_defs and split_defs[4]["folds"]:
        plot_loso_case(split_defs[4], df_local, figures_dir, 4,
                       "Case 4 — cross-subject cross-session (LOSO)")
    if 5 in split_defs and split_defs[5]["folds"]:
        plot_loso_case(split_defs[5], df_local, figures_dir, 5,
                       "Case 5 — cross-subject combined (LOSO)")