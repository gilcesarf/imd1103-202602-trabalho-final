import argparse
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd
import yfinance as yf

START_DATE = "2002-10-01"
END_DATE = "2026-01-01"  # Exclusiva
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "data"

FRED_SERIES = ("VIXCLS", "T10Y2Y", "BAA10Y", "CPIAUCNS")
BCB_SERIES = {"PTAX": 1, "CDI": 12, "IPCA": 433}
DEFAULT_CODES = ("SPY", "SHY", *FRED_SERIES)


def baixar_yahoo(codigo: str) -> pd.DataFrame:
    dados = yf.download(
        codigo,
        start=START_DATE,
        end=END_DATE,
        interval="1d",
        auto_adjust=False,
        actions=True,
        multi_level_index=False,
    )
    if dados is None or dados.empty or "Adj Close" not in dados.columns:
        raise RuntimeError(f"Histórico indisponível ou incompleto para {codigo}")

    return dados.rename_axis("Date")


def baixar_fred(codigo: str) -> pd.DataFrame:
    ultima_data = date.fromisoformat(END_DATE) - timedelta(days=1)
    parametros = urlencode({
        "id": codigo,
        "cosd": START_DATE,
        "coed": ultima_data.isoformat(),
    })
    dados = pd.read_csv(
        f"https://fred.stlouisfed.org/graph/fredgraph.csv?{parametros}",
        index_col=0,
        na_values=["."],
    )
    if codigo not in dados.columns or not dados[codigo].notna().any():
        raise RuntimeError(f"Histórico indisponível ou incompleto para {codigo}")

    return dados.rename_axis("Date")


def baixar_bcb(codigo: str) -> pd.DataFrame:
    serie_sgs = BCB_SERIES[codigo]
    url = f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.{serie_sgs}/dados"
    inicio = date.fromisoformat(START_DATE)
    fim = date.fromisoformat(END_DATE)
    partes = []

    # Consulta o histórico em blocos inferiores a dez anos.
    while inicio < fim:
        proximo_inicio = min(inicio + timedelta(days=365 * 9), fim)
        ultimo_dia = proximo_inicio - timedelta(days=1)
        parametros = urlencode({
            "formato": "json",
            "dataInicial": inicio.strftime("%d/%m/%Y"),
            "dataFinal": ultimo_dia.strftime("%d/%m/%Y"),
        })
        partes.append(pd.read_json(f"{url}?{parametros}"))
        inicio = proximo_inicio

    dados = pd.concat(partes, ignore_index=True)
    if dados.empty or not {"data", "valor"}.issubset(dados.columns):
        raise RuntimeError(f"Histórico indisponível ou incompleto para {codigo}")

    datas = pd.to_datetime(dados["data"], format="%d/%m/%Y")
    valores = pd.to_numeric(dados["valor"])
    return pd.DataFrame(
        {codigo: valores.to_numpy()},
        index=pd.DatetimeIndex(datas, name="Date"),
    ).sort_index()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Baixa séries diárias do Yahoo Finance, FRED e Banco Central."
    )
    parser.add_argument(
        "codigos",
        nargs="*",
        metavar="CODIGO",
        help=f"Use tickers, códigos FRED, PTAX ou CDI. Padrão: {' '.join(DEFAULT_CODES)}.",
    )
    args = parser.parse_args()

    codigos = dict.fromkeys(
        codigo.strip().upper() for codigo in (args.codigos or DEFAULT_CODES)
    )
    OUTPUT_DIR.mkdir(exist_ok=True)

    for codigo in codigos:
        if codigo in BCB_SERIES:
            dados = baixar_bcb(codigo)
            fonte = "Banco Central"
        elif codigo in FRED_SERIES:
            dados = baixar_fred(codigo)
            fonte = "FRED"
        else:
            dados = baixar_yahoo(codigo)
            fonte = "Yahoo Finance"

        caminho = OUTPUT_DIR / f"{codigo}.csv"
        dados.to_csv(caminho)
        print(f"data/{caminho.name}: {len(dados)} linhas ({fonte})")


if __name__ == "__main__":
    main()