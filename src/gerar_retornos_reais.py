from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
OUTPUT_DIR = DATA_DIR / "retornos_reais"
MES_BASE = pd.Period("2002-12", freq="M")
ULTIMO_MES = pd.Period("2025-12", freq="M")


def ler_serie(codigo: str, coluna: str) -> pd.Series:
    caminho = DATA_DIR / f"{codigo}.csv"
    if not caminho.is_file():
        raise FileNotFoundError(f"Arquivo ausente: {caminho}")
    dados = pd.read_csv(caminho, usecols=["Date", coluna], na_values=["."])
    datas = pd.to_datetime(dados["Date"], errors="raise")
    if datas.isna().any():
        raise ValueError(f"Datas ausentes em {caminho.name}.")
    valores = pd.to_numeric(dados[coluna], errors="raise")
    return pd.Series(valores.to_numpy(), index=datas, name=codigo).sort_index()


def mensal(serie: pd.Series) -> pd.Series:
    return serie.dropna().groupby(serie.dropna().index.to_period("M")).last()


def inflacao_mensal(codigo: str) -> pd.Series:
    serie = ler_serie(codigo, codigo)
    grupos = serie.groupby(serie.index.to_period("M"))
    conflitos = grupos.nunique().gt(1)
    if conflitos.any():
        meses = ", ".join(map(str, conflitos[conflitos].index))
        raise ValueError(f"{codigo}: valores conflitantes em {meses}.")
    return grupos.first()


def main() -> None:
    meses = pd.period_range(MES_BASE, ULTIMO_MES, freq="M", name="MesReferencia")
    ipca = inflacao_mensal("IPCA").reindex(meses)
    cpi = inflacao_mensal("CPIAUCNS").reindex(meses)
    ipca_indice = (1 + ipca / 100).cumprod(skipna=False)
    cambio = mensal(ler_serie("PTAX", "PTAX")).reindex(meses)
    cdi_diario = ler_serie("CDI", "CDI").dropna()
    fator_cdi = (1 + cdi_diario / 100).groupby(cdi_diario.index.to_period("M")).prod()
    cdi_indice = fator_cdi.reindex(meses).cumprod(skipna=False)

    deflatores = pd.DataFrame({"brl": ipca_indice, "usd": cpi}, index=meses)
    ativos_brl = pd.DataFrame({
        # "petr4": mensal(ler_serie("PETR4.SA", "Adj Close")),
        "bvsp": mensal(ler_serie("^BVSP", "Adj Close")),
        "cdi_bruto": cdi_indice,
        "caixa_brl": 1.0,
        "caixa_usd": cambio,
        "spy": mensal(ler_serie("SPY", "Adj Close")) * cambio,
        "shy": mensal(ler_serie("SHY", "Adj Close")) * cambio,
    }, index=meses)

    if deflatores.iloc[0].isna().any() or ativos_brl.iloc[0].isna().any():
        raise ValueError(f"Dados insuficientes no mês-base {MES_BASE}.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    inflacao = deflatores.div(deflatores.iloc[0]).mul(100).add_suffix("_base_100")
    inflacao["ipca_pct_mes"] = ipca
    inflacao["cpi_pct_mes"] = cpi.pct_change(fill_method=None).mul(100)
    inflacao.to_csv(OUTPUT_DIR / "inflacao_mensal.csv", na_rep="")

    for moeda, precos in (("brl", ativos_brl), ("usd", ativos_brl.div(cambio, axis=0))):
        precos_reais = precos.div(deflatores[moeda], axis=0)
        base_100 = precos_reais.div(precos_reais.iloc[0]).mul(100)
        ganho_real = precos_reais.pct_change(fill_method=None).mul(100)
        tabela = base_100.add_suffix("_real_base_100").join(
            ganho_real.add_suffix("_retorno_real_pct_mes")
        )
        tabela.to_csv(OUTPUT_DIR / f"retornos_reais_{moeda}.csv", na_rep="")

    print(f"Três CSVs gerados em {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
