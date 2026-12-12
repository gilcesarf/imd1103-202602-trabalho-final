from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COLUNAS_DATA = ("date", "data", "observation_date", "mesreferencia")


def carregar_csv(caminho: Path) -> pd.DataFrame:
    dados = pd.read_csv(caminho, na_values=["."])
    colunas = {coluna.strip().lower(): coluna for coluna in dados.columns}
    coluna_data = next((colunas[nome] for nome in COLUNAS_DATA if nome in colunas), None)
    if coluna_data is None:
        raise ValueError("Coluna de data ausente.")

    datas = pd.DatetimeIndex(pd.to_datetime(dados.pop(coluna_data), errors="raise"))
    if datas.hasnans:
        raise ValueError("Datas ausentes.")
    if datas.has_duplicates and caminho.stem.upper() != "IPCA":
        raise ValueError("Datas duplicadas.")

    dados.index = datas
    return dados.sort_index()


def selecionar_series(dados: pd.DataFrame) -> pd.DataFrame:
    if "Adj Close" in dados:
        dados = dados[["Adj Close"]]
    elif {"Open", "High", "Low", "Close"}.issubset(dados.columns):
        dados = dados[["Close"]]

    series = {}
    for coluna in dados:
        valores = pd.to_numeric(dados[coluna], errors="coerce")
        if valores.notna().any() and valores.notna().equals(dados[coluna].notna()):
            if valores.isin([float("inf"), -float("inf")]).any():
                raise ValueError(f"Valores infinitos na coluna {coluna}.")
            series[coluna] = valores

    if not series:
        raise ValueError("Nenhuma série numérica encontrada.")
    return pd.DataFrame(series)


def calcular_medias(dados: pd.DataFrame, codigo: str) -> tuple[pd.DataFrame, str]:
    datas = dados.dropna(how="all").index
    intervalo = datas.to_series().diff().median()
    if codigo.upper() == "IPCA" or pd.Timedelta(days=27) <= intervalo <= pd.Timedelta(days=32):
        meses = dados.index.to_period("M")
        if meses.has_duplicates:
            raise ValueError("Mais de uma observação no mesmo mês.")
        dados = dados.set_axis(meses)
        if meses.has_duplicates:
            grupos = dados.groupby(level=0)
            conflitos = grupos.nunique().gt(1).any(axis=1)
            if conflitos.any():
                meses_conflitantes = ", ".join(map(str, conflitos[conflitos].index))
                raise ValueError(f"Valores conflitantes nos meses: {meses_conflitantes}.")
            dados = grupos.first()
        dados = dados.reindex(pd.period_range(meses.min(), meses.max(), freq="M"))
        janela, indice, unidade = 3, "MesReferencia", "meses"
    elif pd.Timedelta(days=6) <= intervalo <= pd.Timedelta(days=8):
        janela, indice, unidade = 13, "Date", "semanas"
    else:
        janela, indice, unidade = 63, "Date", "observacoes"

    resultado = {}
    for coluna, serie in dados.items():
        observacoes = serie.dropna() if indice == "Date" else serie
        media = observacoes.rolling(janela, min_periods=janela).mean()
        prefixo = f"{coluna}_mm_{janela}_{unidade}"
        resultado[prefixo] = media.reindex(dados.index)

        if coluna in ("Adj Close", "Close") or codigo.upper() == "PTAX":
            desvio = (observacoes.div(media.where(media != 0)) - 1) * 100
            sufixo = "pct"
        else:
            desvio = observacoes - media
            sufixo = "unidade_original"
        resultado[f"{prefixo}_desvio_{sufixo}"] = desvio.reindex(dados.index)

    return pd.DataFrame(resultado, index=dados.index), indice


def main() -> None:
    arquivos = sorted(
        caminho for caminho in DATA_DIR.iterdir()
        if caminho.is_file() and caminho.suffix.lower() == ".csv"
    )
    if not arquivos:
        raise SystemExit(f"Nenhum CSV encontrado em {DATA_DIR}.")

    saida = DATA_DIR / "medias_moveis"
    saida.mkdir(exist_ok=True)
    erros = []
    for caminho in arquivos:
        try:
            dados = selecionar_series(carregar_csv(caminho))
            medias, indice = calcular_medias(dados, caminho.stem)
            destino = saida / f"{caminho.stem}_medias_moveis.csv"
            medias.to_csv(destino, index_label=indice)
            print(f"{destino.relative_to(DATA_DIR.parent)}: {len(medias)} linhas")
        except (OSError, ValueError) as erro:
            erros.append(f"{caminho.name}: {erro}")

    if erros:
        raise SystemExit("Arquivos com erro:\n" + "\n".join(erros))


if __name__ == "__main__":
    main()
