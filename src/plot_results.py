"""
Gera gráficos comparativos dos experimentos de Aprendizado por Reforço
(Sem Médias Móveis vs. Com Médias Móveis) para o relatório da Unidade 3.

Uso:
  python src/plot_results.py
  python src/plot_results.py --sem_ma results_sem_ma --com_ma results_com_ma --out_dir figures
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ALGO_ORDER = ["DoubleDQN", "A2C", "REINFORCE"]
COLORS = {
    "Sem MA": "#1f77b4",
    "Com MA": "#d62728",
}


def configurar_estilo() -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.framealpha": 0.9,
    })


def carregar_dados(dir_sem_ma: Path, dir_com_ma: Path) -> dict[str, pd.DataFrame]:
    def _ler(pasta: Path, arquivo: str, label: str) -> pd.DataFrame:
        df = pd.read_csv(pasta / arquivo)
        df["experimento"] = label
        return df

    val = pd.concat(
        [
            _ler(dir_sem_ma, "validation_curves.csv", "Sem MA"),
            _ler(dir_com_ma, "validation_curves.csv", "Com MA"),
        ],
        ignore_index=True,
    )
    per_seed = pd.concat(
        [
            _ler(dir_sem_ma, "per_seed_test_metrics.csv", "Sem MA"),
            _ler(dir_com_ma, "per_seed_test_metrics.csv", "Com MA"),
        ],
        ignore_index=True,
    )
    train = pd.concat(
        [
            _ler(dir_sem_ma, "training_curves.csv", "Sem MA"),
            _ler(dir_com_ma, "training_curves.csv", "Com MA"),
        ],
        ignore_index=True,
    )
    baselines = pd.read_csv(dir_sem_ma / "baselines_test_metrics.csv")
    return {
        "val": val,
        "per_seed": per_seed,
        "train": train,
        "baselines": baselines,
    }


def legenda_externa(fig, axes, ncol=4) -> None:
    itens = {}
    for ax in np.asarray(axes).flat:
        handles, labels = ax.get_legend_handles_labels()
        for handle, label in zip(handles, labels):
            itens.setdefault(label, handle)
    if itens:
        fig.legend(
            list(itens.values()), list(itens), loc="upper center",
            bbox_to_anchor=(0.5, -0.01), ncol=ncol, fontsize=9,
        )


def plot_seed_curves(ax, dados: pd.DataFrame, coluna: str) -> None:
    """Mostra as seeds e resume apenas o trecho coberto por todas elas."""
    if coluna not in dados:
        return

    for variante, cor in COLORS.items():
        sub = dados.loc[dados["experimento"] == variante].dropna(subset=[coluna])
        if sub.empty:
            continue

        curvas = []
        for seed, linhas in sub.groupby("seed"):
            curva = linhas.set_index("step")[coluna].sort_index()
            if curva.index.has_duplicates:
                raise ValueError(f"Passos duplicados para {variante}, seed {seed}.")
            curvas.append(curva.rename(seed))
            ax.plot(curva.index / 1000, curva, color=cor, linewidth=0.8, alpha=0.3)

        alinhadas = pd.concat(curvas, axis=1).sort_index()
        alinhadas = alinhadas.interpolate(method="index", limit_area="inside").dropna()
        if alinhadas.empty:
            ax.plot([], [], color=cor, label=variante)
            continue

        x = alinhadas.index.to_numpy(dtype=float) / 1000
        media = alinhadas.mean(axis=1).to_numpy()
        ax.plot(x, media, color=cor, linewidth=1.8, marker=".", markersize=3,
                label=variante)
        if len(curvas) > 1:
            dp = alinhadas.std(axis=1).to_numpy()
            ax.fill_between(x, media - dp, media + dp, color=cor, alpha=0.14)



def plot_validation_curves(df_val: pd.DataFrame, out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True, layout="constrained")
    for ax, algo in zip(axes, ALGO_ORDER):
        plot_seed_curves(ax, df_val[df_val["algo"] == algo], "real_return_brl_pct")
        ax.axhline(0, color="black", linewidth=0.9, linestyle=":")
        ax.set(title=algo, xlabel="Passos de treino (milhares)")
    axes[0].set_ylabel("Retorno real na validação — BRL (%)")
    fig.suptitle("Evolução na validação — seeds individuais e média ± 1 DP")

    legenda_externa(fig, axes)
    destino = out_dir / "fig1_validation_curves.png"
    fig.savefig(destino, bbox_inches="tight")
    plt.close(fig)
    return destino


def plot_test_vs_baselines(df_per_seed: pd.DataFrame, df_baselines: pd.DataFrame, out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    metrics = [
        ("real_return_brl_pct", "Retorno real no teste — BRL (%)"),
        ("real_return_usd_pct", "Retorno real no teste — USD (%)"),
    ]
    grupos = [
        ("Sem MA", "best", "#1f77b4", 1.0),
        ("Com MA", "best", "#d62728", 1.0),
    ]
    baseline_styles = {
        "BuyHold_rf_brl": ("CDI (Buy & Hold)", "#2ca02c", "--"),
        "BuyHold_equal_4": ("Equiponderada 4 ativos", "#9467bd", "-."),
        "BuyHold_rv_brl": ("Ibovespa (Buy & Hold)", "#8c564b", ":"),
        "BuyHold_rf_usd": ("SHY / RF EUA (Buy & Hold)", "#7f7f7f", ":"),
    }

    x = np.arange(len(ALGO_ORDER))
    width = 0.32

    for ax, (col, ylabel) in zip(axes, metrics):
        for i, (exp_label, ckpt, cor, alpha) in enumerate(grupos):
            means, stds = [], []
            for algo in ALGO_ORDER:
                sub = df_per_seed[
                    (df_per_seed["algo"] == algo)
                    & (df_per_seed["experimento"] == exp_label)
                    & (df_per_seed["checkpoint"] == ckpt)
                ][col]
                means.append(sub.mean())
                stds.append(sub.std(ddof=1))
            offset = (i - (len(grupos) - 1) / 2) * width
            ax.bar(
                x + offset,
                means,
                width=width,
                label=exp_label,
                color=cor,
                alpha=alpha,
                edgecolor="white",
                linewidth=0.6,
            )
            validos = np.isfinite(stds)
            if validos.any():
                ax.errorbar(
                    (x + offset)[validos], np.asarray(means)[validos],
                    yerr=np.asarray(stds)[validos], fmt="none", ecolor="#303030",
                    capsize=3, linewidth=0.9,
                )

        for _, row in df_baselines.iterrows():
            b_name = row["algo"]
            if b_name in baseline_styles:
                b_label, b_cor, b_ls = baseline_styles[b_name]
                ax.axhline(row[col], color=b_cor, linestyle=b_ls, linewidth=1.4, label=b_label)

        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(ALGO_ORDER)
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=4,
        fontsize=9,
    )
    fig.suptitle("Retorno real no teste — checkpoint best (média ± 1 DP)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    destino = out_dir / "fig2_test_vs_baselines.png"
    fig.savefig(destino, bbox_inches="tight")
    plt.close(fig)
    return destino


def plot_risk_and_costs(df_per_seed: pd.DataFrame, out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    specs = [
        ("max_drawdown_brl_pct", "Max Drawdown BRL (%)", "Queda máxima (menor em módulo = melhor)"),
        ("trades_count", "Número de operações (trades)", "Operações realizadas no teste"),
        ("total_fees_brl", "Taxas totais pagas (R$)", "Custo operacional acumulado (capital inicial R$ 10k)"),
    ]
    grupos = [
        ("Sem MA", "best", "#1f77b4"),
        ("Com MA", "best", "#d62728"),
    ]
    x = np.arange(len(ALGO_ORDER))
    width = 0.32

    for ax, (col, ylabel, title) in zip(axes, specs):
        for i, (exp_label, ckpt, cor) in enumerate(grupos):
            means, stds = [], []
            for algo in ALGO_ORDER:
                sub = df_per_seed[
                    (df_per_seed["algo"] == algo)
                    & (df_per_seed["experimento"] == exp_label)
                    & (df_per_seed["checkpoint"] == ckpt)
                ][col]
                means.append(sub.mean())
                stds.append(sub.std(ddof=1))
            offset = (i - (len(grupos) - 1) / 2) * width
            ax.bar(
                x + offset,
                means,
                width=width,
                label=exp_label,
                color=cor,
                edgecolor="white",
                linewidth=0.6,
            )
            validos = np.isfinite(stds)
            if validos.any():
                ax.errorbar(
                    (x + offset)[validos], np.asarray(means)[validos],
                    yerr=np.asarray(stds)[validos], fmt="none", ecolor="#303030",
                    capsize=3, linewidth=0.9,
                )
        ax.set_xticks(x)
        ax.set_xticklabels(ALGO_ORDER)
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=4, fontsize=9)
    fig.suptitle("Risco e custos no teste — checkpoint best (média ± 1 DP)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    destino = out_dir / "fig3_risk_and_costs.png"
    fig.savefig(destino, bbox_inches="tight")
    plt.close(fig)
    return destino


def plot_training_diagnostics(df_train: pd.DataFrame, out_dir: Path) -> Path:
    paineis = [
        ("loss_mean", "Perda média"),
        ("grad_norm_mean", "Norma média do gradiente antes do clipping"),
        ("reward_mean", "Recompensa média por passo"),
        ("entropy_mean", "Entropia média da política"),
    ]
    fig, axes = plt.subplots(4, 3, figsize=(15, 11), sharex=True, layout="constrained")
    for row, (coluna, titulo) in enumerate(paineis):
        for col, algo in enumerate(ALGO_ORDER):
            ax = axes[row, col]
            if algo == "DoubleDQN" and coluna == "entropy_mean":
                ax.set_visible(False)
                continue
            plot_seed_curves(ax, df_train[df_train["algo"] == algo], coluna)
            ax.set_title(f"{algo} — {titulo}", fontsize=9)
            ax.set_xlabel("Passos de treino (milhares)")
    fig.suptitle("Diagnóstico de treino — seeds individuais e média ± 1 DP")

    legenda_externa(fig, axes)
    destino = out_dir / "fig4_training_diagnostics.png"
    fig.savefig(destino, bbox_inches="tight")
    plt.close(fig)
    return destino


def plot_paired_test(df_per_seed: pd.DataFrame, out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), layout="constrained")
    grupos = [(algo, "best") for algo in ALGO_ORDER]
    for ax, moeda in zip(axes, ("brl", "usd")):
        col = f"real_return_{moeda}_pct"
        pares = df_per_seed.pivot(
            index=["algo", "checkpoint", "seed"], columns="experimento", values=col
        ).reindex(columns=list(COLORS)).dropna()
        deltas = pares["Com MA"] - pares["Sem MA"]
        rotulos = []
        legenda_pendente = True
        for i, (algo, ckpt) in enumerate(grupos):
            grupo = deltas.loc[
                (deltas.index.get_level_values("algo") == algo)
                & (deltas.index.get_level_values("checkpoint") == ckpt)
            ].sort_index()
            rotulos.append(f"{algo} (n={len(grupo)})")
            if grupo.empty:
                continue
            cor = "#375a7f"
            deslocamentos = np.linspace(-0.17, 0.17, len(grupo)) if len(grupo) > 1 else [0]
            ax.scatter(grupo, i + np.asarray(deslocamentos), color=cor, alpha=0.55,
                       edgecolors="none", label="Seed" if legenda_pendente else "_nolegend_")
            ax.scatter(grupo.mean(), i, color=cor, marker="D", edgecolors="black",
                       label="Média dos pares" if legenda_pendente else "_nolegend_")
            legenda_pendente = False
        ax.axvline(0, color="black", linewidth=0.9, linestyle=":")
        ax.set_yticks(range(len(grupos)), rotulos)
        ax.invert_yaxis()
        ax.set(title=f"Retorno real no teste — {moeda.upper()}",
               xlabel="Com MA − Sem MA (pontos percentuais)")
    fig.suptitle("Efeito das médias móveis no teste — checkpoint best")
    legenda_externa(fig, axes)

    destino = out_dir / "fig5_paired_test.png"
    fig.savefig(destino, bbox_inches="tight")
    plt.close(fig)
    return destino


def plot_numerical_stability(df_train: pd.DataFrame, out_dir: Path) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True, layout="constrained")
    contagens = df_train.filter(regex=r"_nonfinite_count$").sum(axis=1, min_count=1)
    dados = df_train.assign(nonfinite_total=contagens)
    for col, algo in enumerate(ALGO_ORDER):
        sub = dados[dados["algo"] == algo]
        for row, (metrica, titulo) in enumerate((
            ("grad_norm_max", "Pico da norma do gradiente"),
            ("nonfinite_total", "Valores não finitos por janela"),
        )):
            ax = axes[row, col]
            ax.set_title(f"{algo} — {titulo}", fontsize=9)
            if metrica not in sub or sub[metrica].dropna().empty:
                ax.text(0.5, 0.5, "Métrica indisponível", transform=ax.transAxes, ha="center")
                continue
            for variante, cor in COLORS.items():
                grupo = sub[sub["experimento"] == variante].dropna(subset=[metrica])
                maximos = grupo.groupby("step")[metrica].max()
                if maximos.empty:
                    continue
                if row == 0:
                    ax.plot(maximos.index / 1000, maximos, color=cor, linewidth=1,
                            marker=".", markersize=2, label=variante)
                else:
                    eventos = grupo[grupo[metrica] > 0]
                    ax.scatter(eventos["step"] / 1000, eventos[metrica], color=cor,
                               alpha=0.7, s=18, label=variante)
            if row == 1:
                ax.set_xlabel("Passos de treino (milhares)")
                ax.set_ylim(bottom=0)
                if not (sub[metrica] > 0).any():
                    ax.text(0.5, 0.5, "Nenhum valor não finito registrado",
                            transform=ax.transAxes, ha="center", fontsize=8)
    fig.suptitle("Estabilidade numérica — picos observados e ocorrências por seed")

    legenda_externa(fig, axes)
    destino = out_dir / "fig6_numerical_stability.png"
    fig.savefig(destino, bbox_inches="tight")
    plt.close(fig)
    return destino


def plot_best_steps(df_per_seed: pd.DataFrame, out_dir: Path) -> Path:
    melhores = df_per_seed.loc[df_per_seed["checkpoint"] == "best"].dropna(subset=["best_step"])
    seeds = sorted(melhores["seed"].unique())
    x = np.arange(len(seeds))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True, layout="constrained")

    for ax, algo in zip(axes, ALGO_ORDER):
        sub = melhores[melhores["algo"] == algo]
        for i, (variante, cor) in enumerate(COLORS.items()):
            passos = sub.loc[sub["experimento"] == variante].set_index("seed")["best_step"]
            passos = passos.reindex(seeds).to_numpy(dtype=float) / 1000
            if np.isfinite(passos).any():
                media = np.nanmean(passos)
                ax.scatter(x + (i - 0.5) * 0.22, passos, color=cor, label=variante)
                ax.axhline(media, color=cor, linestyle="--", linewidth=1.2)
                ax.text(
                    1.02, 0.97 - i * 0.09, f"Média: {media:.1f} mil",
                    transform=ax.transAxes, ha="left", va="top", color=cor, fontsize=8,
                )
        ax.set(title=algo, xlabel="Seed")
        ax.set_xticks(x, seeds)
    axes[0].set_ylabel("Passo do best (milhares)")
    fig.suptitle("Passo da melhor validação por seed — linhas tracejadas indicam a média")
    legenda_externa(fig, axes)
    destino = out_dir / "fig7_best_steps.png"
    fig.savefig(destino, bbox_inches="tight")
    plt.close(fig)
    return destino


def plot_checkpoint_change(df_val: pd.DataFrame, df_test: pd.DataFrame, out_dir: Path) -> Path:
    chaves = ["algo", "experimento", "seed"]
    retorno_brl = "real_return_brl_pct"
    melhores = df_test.loc[df_test["checkpoint"] == "best", chaves + ["best_step"]]
    validacao = df_val.sort_values("step")
    ultimo = validacao.groupby(chaves, sort=False).tail(1).set_index(chaves)[retorno_brl]
    melhor = validacao.merge(
        melhores, left_on=chaves + ["step"], right_on=chaves + ["best_step"],
        validate="one_to_one",
    ).set_index(chaves)[retorno_brl]
    paineis = [("Validação — BRL", ultimo - melhor)]
    for moeda in ("brl", "usd"):
        pares = df_test.pivot(index=chaves, columns="checkpoint",
                              values=f"real_return_{moeda}_pct").reindex(columns=["best", "last"])
        paineis.append((f"Teste — {moeda.upper()}", pares["last"] - pares["best"]))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
    for ax, (titulo, deltas) in zip(axes, paineis):
        dados = deltas.dropna().rename("delta").reset_index()
        for i, algo in enumerate(ALGO_ORDER):
            for j, (variante, cor) in enumerate(COLORS.items()):
                valores = dados.loc[
                    (dados["algo"] == algo) & (dados["experimento"] == variante), "delta"
                ].to_numpy()
                if not valores.size:
                    continue
                centro = i + (j - 0.5) * 0.3
                deslocamento = np.linspace(-0.07, 0.07, len(valores)) if len(valores) > 1 else 0
                rotulo = variante if variante not in ax.get_legend_handles_labels()[1] else "_nolegend_"
                ax.scatter(centro + deslocamento, valores, color=cor, alpha=0.5, label=rotulo)
                ax.scatter(centro, valores.mean(), color=cor, edgecolors="black", marker="D")
        ax.axhline(0, color="black", linewidth=0.9, linestyle=":")
        ax.set_xticks(range(len(ALGO_ORDER)), ALGO_ORDER)
        ax.set(title=titulo, ylabel="Last − best (pontos percentuais)")
    fig.suptitle("Mudança no retorno real do best ao last — losangos indicam a média")
    legenda_externa(fig, axes)
    destino = out_dir / "fig8_checkpoint_change.png"
    fig.savefig(destino, bbox_inches="tight")
    plt.close(fig)
    return destino


def main() -> None:
    parser = argparse.ArgumentParser(description="Gera gráficos comparativos Sem MA vs Com MA.")
    parser.add_argument("--sem_ma", type=str, default="results_sem_ma", help="Pasta do experimento sem médias móveis")
    parser.add_argument("--com_ma", type=str, default="results_com_ma", help="Pasta do experimento com médias móveis")
    parser.add_argument("--out_dir", type=str, default="figures", help="Diretório de saída das figuras")
    args = parser.parse_args()

    dir_sem_ma = Path(args.sem_ma)
    dir_com_ma = Path(args.com_ma)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    configurar_estilo()
    dados = carregar_dados(dir_sem_ma, dir_com_ma)

    arquivos = [
        plot_validation_curves(dados["val"], out_dir),
        plot_test_vs_baselines(dados["per_seed"], dados["baselines"], out_dir),
        plot_risk_and_costs(dados["per_seed"], out_dir),
        plot_training_diagnostics(dados["train"], out_dir),
        plot_paired_test(dados["per_seed"], out_dir),
        plot_numerical_stability(dados["train"], out_dir),
        plot_best_steps(dados["per_seed"], out_dir),
        plot_checkpoint_change(dados["val"], dados["per_seed"], out_dir),
    ]

    print("Figuras geradas com sucesso:")
    for arq in arquivos:
        print(f"  - {arq}")


if __name__ == "__main__":
    main()
