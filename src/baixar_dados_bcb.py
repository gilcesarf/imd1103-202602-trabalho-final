import argparse
import io
import json
import math
import re
import time
from datetime import date, timedelta
from ftplib import FTP, all_errors
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd
import yfinance as yf

START_DATE = "2002-10-01"
END_DATE = "2026-01-01"  # Exclusiva
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "data"

DEFAULT_CODES = ("SPY", "SHY", "^BVSP", "PTAX", "CDI", "IPCA", "CPIAUCNS")
FRED_SERIES = ("VIXCLS", "T10Y2Y", "BAA10Y", "CPIAUCNS")
BCB_SERIES = {"PTAX": 1, "CDI": 12}
B3_FTP_HOST = "ftp.cetip.com.br"
B3_FTP_DIR = "/MediaCDI"
SIDRA_IPCA_URL = "https://api.sidra.ibge.gov.br/values/t/1737/n1/1/v/63/p"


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
    if dados is None or dados.empty or not dados["Adj Close"].notna().any():
        raise RuntimeError(f"Histórico indisponível para {codigo}.")
    return dados.rename_axis("Date")


def baixar_fred(codigo: str) -> pd.DataFrame:
    ultimo_dia = date.fromisoformat(END_DATE) - timedelta(days=1)
    parametros = urlencode({
        "id": codigo,
        "cosd": START_DATE,
        "coed": ultimo_dia.isoformat(),
    })
    dados = pd.read_csv(
        f"https://fred.stlouisfed.org/graph/fredgraph.csv?{parametros}",
        index_col=0,
        na_values=["."],
    )
    if codigo not in dados or not dados[codigo].notna().any():
        raise RuntimeError(f"Histórico indisponível para {codigo}.")
    return dados.rename_axis("Date")


def baixar_bcb(codigo: str) -> pd.DataFrame:
    url = f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.{BCB_SERIES[codigo]}/dados"
    inicio = date.fromisoformat(START_DATE)
    fim = date.fromisoformat(END_DATE)
    partes = []

    while inicio < fim:
        # Janelas menores (2 anos) reduzem o risco de timeout no servidor do BCB
        proximo_inicio = min(inicio + timedelta(days=365 * 2), fim)
        ultimo_dia = proximo_inicio - timedelta(days=1)
        parametros = urlencode({
            "formato": "csv",
            "dataInicial": inicio.strftime("%d/%m/%Y"),
            "dataFinal": ultimo_dia.strftime("%d/%m/%Y"),
        })
        req = Request(
            f"{url}?{parametros}",
            headers={
                "User-Agent": "Mozilla/5.0",
                "Accept": "text/csv, */*",
                "Connection": "close",
            },
        )

        print(f"  {codigo}: baixando {inicio.isoformat()} a {ultimo_dia.isoformat()}...", flush=True)
        for tentativa in range(5):
            try:
                with urlopen(req, timeout=60) as resp:
                    conteudo = resp.read().decode("utf-8-sig")
                df_parte = pd.read_csv(io.StringIO(conteudo), sep=";", decimal=",")
                if not {"data", "valor"}.issubset(df_parte.columns) or df_parte.empty:
                    raise ValueError("Resposta sem dados no formato CSV do Banco Central.")
                partes.append(df_parte)
                break
            except (OSError, ValueError) as exc:
                if tentativa == 4:
                    raise RuntimeError(
                        f"Falha ao baixar {codigo} ({inicio} a {ultimo_dia}) após 5 tentativas: {exc}"
                    ) from exc
                espera = 2.0 * (tentativa + 1)
                print(
                    f"    tentativa {tentativa + 1}/5 falhou ({exc}); aguardando {espera:.0f}s...",
                    flush=True,
                )
                time.sleep(espera)

        time.sleep(0.5)
        inicio = proximo_inicio

    if not partes:
        raise RuntimeError(f"Histórico indisponível para {codigo}.")

    dados = pd.concat(partes, ignore_index=True)
    if dados.empty or not {"data", "valor"}.issubset(dados.columns):
        raise RuntimeError(f"Histórico indisponível para {codigo}.")

    datas = pd.to_datetime(dados["data"], format="%d/%m/%Y")
    valores = pd.to_numeric(dados["valor"])
    return pd.DataFrame(
        {codigo: valores.to_numpy()},
        index=pd.DatetimeIndex(datas, name="Date"),
    ).sort_index()


def baixar_ipca() -> pd.DataFrame:
    inicio = pd.Period(START_DATE, freq="M")
    ultimo_dia = date.fromisoformat(END_DATE) - timedelta(days=1)
    fim = pd.Period(ultimo_dia, freq="M")
    periodo = inicio.strftime("%Y%m")
    if inicio != fim:
        periodo += "-" + fim.strftime("%Y%m")

    try:
        with urlopen(f"{SIDRA_IPCA_URL}/{periodo}", timeout=60) as resposta:
            registros = json.load(resposta)
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Falha ao baixar IPCA do SIDRA: {exc}") from exc

    if not isinstance(registros, list) or len(registros) < 2:
        raise RuntimeError("SIDRA não retornou observações do IPCA.")
    cabecalho, *linhas = registros
    campo_mes = next(
        (campo for campo, rotulo in cabecalho.items()
         if rotulo == "Mês (Código)"),
        None,
    )
    if campo_mes is None:
        raise RuntimeError("A resposta do SIDRA não contém o código do mês.")

    datas = pd.to_datetime([linha[campo_mes] for linha in linhas], format="%Y%m")
    valores = pd.to_numeric([linha["V"] for linha in linhas], errors="raise")
    dados = pd.DataFrame({"IPCA": valores}, index=pd.DatetimeIndex(datas, name="Date"))
    dados = dados.sort_index()
    esperados = pd.period_range(inicio, fim, freq="M")
    if not dados.index.to_period("M").equals(esperados):
        raise RuntimeError("O SIDRA retornou meses ausentes, duplicados ou fora do intervalo.")
    return dados


def baixar_cdi() -> pd.DataFrame:
    inicio = date.fromisoformat(START_DATE)
    fim = date.fromisoformat(END_DATE)
    cotacoes = []
    print("  CDI: consultando o histórico da B3 via FTP...", flush=True)

    try:
        with FTP(B3_FTP_HOST, timeout=45) as ftp:
            ftp.login()
            ftp.cwd(B3_FTP_DIR)
            arquivos = {}
            for entrada in ftp.nlst():
                nome = entrada.rsplit("/", 1)[-1]
                if re.fullmatch(r"[0-9]{8}\.txt", nome, flags=re.IGNORECASE):
                    dia = date(int(nome[:4]), int(nome[4:6]), int(nome[6:8]))
                    if inicio <= dia < fim:
                        arquivos[dia] = nome

            meses_esperados = pd.period_range(inicio, fim - timedelta(days=1), freq="M")
            meses_disponiveis = pd.DatetimeIndex(sorted(arquivos)).to_period("M").unique()
            meses_ausentes = meses_esperados.difference(meses_disponiveis)
            if len(meses_ausentes):
                raise RuntimeError(
                    "O FTP da B3 não cobre todos os meses solicitados. "
                    f"Primeiro mês ausente: {meses_ausentes[0]}."
                )

            for dia, nome in sorted(arquivos.items()):
                conteudo = bytearray()
                ftp.retrbinary(f"RETR {nome}", conteudo.extend)
                taxa = conteudo.strip()
                if not re.fullmatch(rb"[0-9]+", taxa):
                    raise RuntimeError(f"Formato inesperado no arquivo da B3: {nome}.")
                # O arquivo guarda a taxa anual em centésimos de ponto percentual.
                taxa_anual_fracao = int(taxa) / 10_000
                taxa_diaria_pct = math.expm1(math.log1p(taxa_anual_fracao) / 252) * 100
                cotacoes.append((dia, taxa_diaria_pct))
    except all_errors as exc:
        raise RuntimeError(f"Falha ao acessar o FTP da B3 ({B3_FTP_HOST}): {exc}") from exc

    dados = pd.DataFrame(cotacoes, columns=["Date", "CDI"])
    dados["Date"] = pd.to_datetime(dados["Date"])
    return dados.set_index("Date")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Baixa séries do Yahoo Finance, FRED, Banco Central, B3 e IBGE/SIDRA."
    )
    parser.add_argument(
        "codigos",
        nargs="*",
        metavar="CODIGO",
        help=f"Padrão: {' '.join(DEFAULT_CODES)}.",
    )
    args = parser.parse_args()

    codigos = dict.fromkeys(
        codigo.strip().upper() for codigo in (args.codigos or DEFAULT_CODES)
    )
    OUTPUT_DIR.mkdir(exist_ok=True)

    for codigo in codigos:
        if codigo == "CDI":
            try:
                dados, fonte = baixar_cdi(), "B3"
            except RuntimeError as exc:
                print(f"  CDI: {exc}", flush=True)
                print("  CDI: baixando o período completo pelo SGS 12.", flush=True)
                dados, fonte = baixar_bcb(codigo), "Banco Central/SGS 12"
        elif codigo == "IPCA":
            dados, fonte = baixar_ipca(), "IBGE/SIDRA"
        elif codigo in BCB_SERIES:
            dados, fonte = baixar_bcb(codigo), "Banco Central"
        elif codigo in FRED_SERIES:
            dados, fonte = baixar_fred(codigo), "FRED"
        else:
            dados, fonte = baixar_yahoo(codigo), "Yahoo Finance"

        caminho = OUTPUT_DIR / f"{codigo}.csv"
        dados.to_csv(caminho)
        print(f"data/{caminho.name}: {len(dados)} linhas ({fonte})")


if __name__ == "__main__":
    main()
