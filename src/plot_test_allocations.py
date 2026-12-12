"""Reexecuta o teste dos checkpoints salvos e exporta os pesos da carteira."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from multi_currency_portfolio_env import MultiCurrencyPortfolioEnv
from train_compare_agents import PolicyValueNetwork, QNetwork, split_chronological


# A ordem corresponde aos seis últimos elementos da observação do ambiente.
POSICOES = {
    "cash_usd": ("Caixa USD", "#a6cee3"),
    "rv_usd": ("Renda variável EUA", "#1f78b4"),
    "rf_usd": ("Renda fixa EUA", "#33a02c"),
    "cash_brl": ("Caixa BRL", "#e4d8b4"),
    "rv_brl": ("Renda variável BR", "#ff7f00"),
    "rf_brl": ("Renda fixa BR", "#6a3d9a"),
}
PREFIXOS = {"DoubleDQN": "ddqn", "A2C": "a2c", "REINFORCE": "reinforce"}


@torch.inference_mode()
def reexecutar_teste(
    df_test: pd.DataFrame, arquivo: Path, algo: str, seed: int, com_ma: bool,
    ref_currency: str, device: torch.device,
) -> pd.DataFrame:
    # Mesmos parâmetros usados por train_compare_agents.py para avaliar o teste.
    env = MultiCurrencyPortfolioEnv(
        df_test, bars_count=10, trade_fraction=0.25,
        asset_fee=0.001, fx_fee=0.011, initial_cash_brl=10_000.0,
        initial_cash_usd=0.0, ref_currency=ref_currency,
        random_ofs_on_reset=False, episode_steps=None, use_ma_features=com_ma,
    )
    try:
        classe = QNetwork if algo == "DoubleDQN" else PolicyValueNetwork
        modelo = classe(env.observation_space.shape[0], env.action_space.n).to(device)
        modelo.load_state_dict(torch.load(arquivo, map_location=device, weights_only=True))
        modelo.eval()
        obs, info = env.reset(seed=seed)
        posicoes = []
        datas = pd.to_datetime(df_test["Date"], errors="raise")
        terminou = truncou = False
        while True:
            pesos = obs[-len(POSICOES):].astype(float)
            if not np.isfinite(pesos).all() or not np.isclose(pesos.sum(), 1, atol=1e-5):
                raise ValueError(f"Pesos inválidos no passo {info['step_idx']} de {arquivo.name}.")
            posicoes.append({
                "Date": datas.iloc[info["step_idx"]],
                "value_brl": info["value_brl"],
                "value_usd": info["value_usd"],
                **dict(zip(POSICOES, pesos * 100)),
            })

            if terminou or truncou:
                break

            entrada = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            saida = modelo(entrada)
            scores = saida if algo == "DoubleDQN" else saida[0]
            acao = int(scores.argmax(dim=1).item())
            obs, _, terminou, truncou, info = env.step(acao)
        return pd.DataFrame(posicoes)
    finally:
        env.close()


def plotar(pesos: pd.DataFrame, titulo: str, caminho: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 4.4), layout="constrained")
    rotulos, cores = zip(*POSICOES.values())
    ax.stackplot(pesos["Date"], pesos[list(POSICOES)].to_numpy().T, labels=rotulos, colors=cores)
    ax.set(title=titulo, xlabel="Data no teste", ylabel="Percentual do patrimônio",
           ylim=(0, 100), xlim=(pesos["Date"].iloc[0], pesos["Date"].iloc[-1]))
    ax.yaxis.set_major_formatter("{x:.0f}%")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False)
    fig.savefig(caminho, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_csv", type=Path, default=Path("data/portfolio_dataset_aligned.csv"))
    parser.add_argument("--sem_ma", type=Path, default=Path("results_sem_ma"))
    parser.add_argument("--com_ma", type=Path, default=Path("results_com_ma"))
    parser.add_argument("--out_dir", type=Path, default=Path("figures/test_allocations"))
    parser.add_argument("--checkpoint", choices=["best", "last", "both"], default="best")
    parser.add_argument("--ref_currency", choices=["BRL", "USD"], default="BRL")
    parser.add_argument("--device", default="auto", help="Ex.: cpu, mps ou auto (padrão).")
    args = parser.parse_args()

    device = args.device
    if device == "auto":
        device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
    device = torch.device(device)
    _, _, df_test = split_chronological(pd.read_csv(args.data_csv))
    checkpoints = ("best", "last") if args.checkpoint == "both" else (args.checkpoint,)
    execucoes = []
    for pasta, variante, com_ma in ((args.sem_ma, "sem_ma", False), (args.com_ma, "com_ma", True)):
        resultados = pd.read_csv(pasta / "per_seed_test_metrics.csv")
        for algo, seed, checkpoint in resultados.loc[
            resultados["checkpoint"].isin(checkpoints), ["algo", "seed", "checkpoint"]
        ].itertuples(index=False, name=None):
            arquivo = pasta / "checkpoints" / f"{PREFIXOS[algo]}_seed{seed}_{checkpoint}.pt"
            execucoes.append((arquivo, variante, com_ma, algo, int(seed), checkpoint))

    if not execucoes:
        parser.error("Nenhuma execução corresponde aos checkpoints selecionados.")
    ausentes = [str(arquivo) for arquivo, *_ in execucoes if not arquivo.is_file()]
    if ausentes:
        parser.error("Checkpoints ausentes:\n" + "\n".join(ausentes))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tabelas = []
    for arquivo, variante, com_ma, algo, seed, checkpoint in execucoes:
        nome = f"{variante}_{arquivo.stem}"
        pesos = reexecutar_teste(df_test, arquivo, algo, seed, com_ma, args.ref_currency, device)
        rotulo_ma = "com MA" if com_ma else "sem MA"
        plotar(pesos, f"{algo} · seed {seed} · {rotulo_ma} · {checkpoint}", args.out_dir / f"{nome}.png")
        tabelas.append(pesos.assign(algo=algo, seed=seed, variante=variante, checkpoint=checkpoint))
        print(f"{nome}: {len(pesos)} datas")
    destino = args.out_dir / "test_allocations.csv"
    pd.concat(tabelas, ignore_index=True).to_csv(destino, index=False, date_format="%Y-%m-%d")
    print(f"{len(tabelas)} gráficos e {destino}")


if __name__ == "__main__":
    main()
