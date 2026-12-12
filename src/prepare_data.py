import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def load_yahoo_series(path: Path, col_name: str = "Adj Close") -> pd.Series:
    """Lê um CSV baixado do Yahoo Finance e retorna a série de preços ordenada."""
    df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    target = col_name if col_name in df.columns else "Close"
    s = pd.to_numeric(df[target], errors="coerce").dropna()
    return s


def load_bcb_series(path: Path, col_name: str) -> pd.Series:
    """Lê um CSV baixado do Banco Central (PTAX, CDI ou IPCA)."""
    df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    s = pd.to_numeric(df[col_name], errors="coerce").dropna()
    return s


def load_fred_series(path: Path, col_name: str) -> pd.Series:
    """Lê um CSV baixado do FRED (ex.: CPIAUCNS)."""
    df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    s = pd.to_numeric(df[col_name], errors="coerce").dropna()
    return s


def monthly_rate_to_daily(
    monthly_rates: pd.Series,
    target_dates: pd.DatetimeIndex,
    lag_months: int = 1,
) -> pd.Series:
    """
    Converte uma série de taxas mensais (em decimal, ex.: 0.005 para 0,5% no mês)
    em taxas diárias equivalentes distribuídas pelos dias úteis de cada mês
    em `target_dates`:
        r_diaria = (1 + r_mensal) ** (1 / n_dias_no_mes) - 1

    Quando `lag_months > 0` (padrão = 1), aplica atraso de publicação de
    `lag_months` meses antes de mapear para os dias úteis, evitando vazamento
    de informação futura (look-ahead bias) dentro do mês corrente.
    """
    monthly_by_period = monthly_rates.copy()
    monthly_by_period.index = monthly_by_period.index.to_period("M")
    monthly_by_period = monthly_by_period[~monthly_by_period.index.duplicated(keep="last")]
    monthly_by_period = monthly_by_period.sort_index()

    if lag_months > 0:
        monthly_by_period = monthly_by_period.shift(lag_months)

    target_periods = target_dates.to_period("M")
    counts_per_period = pd.Series(target_periods).value_counts()

    m_rate = target_periods.map(monthly_by_period).to_numpy(dtype=np.float64)
    n_days = target_periods.map(counts_per_period).to_numpy(dtype=np.float64)

    m_rate = np.nan_to_num(m_rate, nan=0.0)
    daily_rate = np.power(1.0 + m_rate, 1.0 / np.maximum(n_days, 1.0)) - 1.0
    return pd.Series(daily_rate, index=target_dates, dtype=np.float32)


def load_ma_deviation_series(
    ma_dir: Path,
    code: str,
    target_dates: pd.DatetimeIndex,
    is_pct_deviation: bool,
    lag_months: int = 0,
) -> pd.Series:
    """
    Lê a coluna de desvio de média móvel gerada por `gerar_medias_moveis.py`
    em `ma_dir/{code}_medias_moveis.csv` e alinha com `target_dates`.

    - Se `is_pct_deviation=True`: busca coluna terminada em `_desvio_pct` e divide por 100
      para manter a mesma escala decimal dos retornos do ambiente.
    - Se `is_pct_deviation=False`: busca coluna terminada em `_desvio_unidade_original`.
    - Se o arquivo for mensal (coluna `MesReferencia`), aplica `lag_months` (quando > 0)
      para evitar look-ahead bias na divulgação da inflação.
    """
    file_path = ma_dir / f"{code}_medias_moveis.csv"
    if not file_path.is_file():
        raise FileNotFoundError(
            f"Arquivo de média móvel não encontrado: {file_path}. "
            "Execute gerar_medias_moveis.py antes ou remova --include_ma."
        )

    df_ma = pd.read_csv(file_path)
    suffix = "_desvio_pct" if is_pct_deviation else "_desvio_unidade_original"
    dev_cols = [c for c in df_ma.columns if c.endswith(suffix)]
    if not dev_cols:
        raise ValueError(f"Coluna terminada em '{suffix}' não encontrada em {file_path}.")
    dev_col = dev_cols[0]

    values = pd.to_numeric(df_ma[dev_col], errors="coerce")
    if is_pct_deviation:
        values = values / 100.0

    if "Date" in df_ma.columns:
        idx = pd.to_datetime(df_ma["Date"])
        s = pd.Series(values.to_numpy(dtype=np.float32), index=idx).sort_index()
        s = s[~s.index.duplicated(keep="last")]
        return s.reindex(target_dates).ffill()

    if "MesReferencia" in df_ma.columns:
        periods = pd.PeriodIndex(df_ma["MesReferencia"], freq="M")
        s_monthly = pd.Series(values.to_numpy(dtype=np.float32), index=periods).sort_index()
        s_monthly = s_monthly[~s_monthly.index.duplicated(keep="last")]
        if lag_months > 0:
            s_monthly = s_monthly.shift(lag_months)
        mapped = target_dates.to_period("M").map(s_monthly)
        return pd.Series(mapped.to_numpy(dtype=np.float32), index=target_dates)

    raise ValueError(f"Coluna de data ('Date' ou 'MesReferencia') ausente em {file_path}.")


def prepare_dataset(
    data_dir: Path,
    output_path: Path,
    rv_usd_code: str = "SPY",
    rf_usd_code: str = "SHY",
    rv_brl_code: str = "^BVSP",
    start_date: str | None = None,
    end_date: str | None = None,
    include_ma: bool = False,
    ma_dir: Path | None = None,
    inflation_lag_months: int = 1,
) -> pd.DataFrame:
    """Consolida e alinha os CSVs brutos no formato esperado pelo MultiCurrencyPortfolioEnv."""
    spy = load_yahoo_series(data_dir / f"{rv_usd_code}.csv", col_name="Adj Close")
    shy = load_yahoo_series(data_dir / f"{rf_usd_code}.csv", col_name="Adj Close")
    bvsp = load_yahoo_series(data_dir / f"{rv_brl_code}.csv", col_name="Adj Close")

    ptax = load_bcb_series(data_dir / "PTAX.csv", "PTAX")
    cdi_pct = load_bcb_series(data_dir / "CDI.csv", "CDI")
    ipca_pct = load_bcb_series(data_dir / "IPCA.csv", "IPCA")
    cpi_level = load_fred_series(data_dir / "CPIAUCNS.csv", "CPIAUCNS")

    # Converte CDI (% ao dia) em índice acumulado base 100
    cdi_index = 100.0 * (1.0 + cdi_pct / 100.0).cumprod()

    # Converte inflações mensais para decimal
    ipca_monthly_dec = ipca_pct / 100.0
    cpi_monthly_dec = cpi_level.pct_change().dropna()

    # Calendário comum: união dos dias com negociação em qualquer mercado (dias úteis)
    all_dates = (
        spy.index.union(shy.index)
        .union(bvsp.index)
        .union(ptax.index)
        .union(cdi_index.index)
        .sort_values()
    )

    df = pd.DataFrame(index=all_dates)
    df.index.name = "Date"
    df["rv_usd"] = spy.reindex(all_dates).ffill()
    df["rf_usd"] = shy.reindex(all_dates).ffill()
    df["rv_brl"] = bvsp.reindex(all_dates).ffill()
    df["rf_brl"] = cdi_index.reindex(all_dates).ffill()
    df["fx_usd_brl"] = ptax.reindex(all_dates).ffill()

    # Remove apenas o início onde alguma série ainda não começou
    df = df.dropna().copy()

    if start_date is not None:
        df = df[df.index >= pd.to_datetime(start_date)]
    if end_date is not None:
        df = df[df.index < pd.to_datetime(end_date)]

    # Converte inflação mensal para taxa diária equivalente com atraso de publicação
    df["inf_usd"] = monthly_rate_to_daily(
        cpi_monthly_dec, df.index, lag_months=inflation_lag_months
    )
    df["inf_brl"] = monthly_rate_to_daily(
        ipca_monthly_dec, df.index, lag_months=inflation_lag_months
    )

    # Integração opcional dos desvios de médias móveis gerados por gerar_medias_moveis.py
    if include_ma:
        resolved_ma_dir = ma_dir if ma_dir is not None else (data_dir / "medias_moveis")
        df["ma_dev_rv_usd"] = load_ma_deviation_series(
            resolved_ma_dir, rv_usd_code, df.index, is_pct_deviation=True
        )
        df["ma_dev_rf_usd"] = load_ma_deviation_series(
            resolved_ma_dir, rf_usd_code, df.index, is_pct_deviation=True
        )
        df["ma_dev_rv_brl"] = load_ma_deviation_series(
            resolved_ma_dir, rv_brl_code, df.index, is_pct_deviation=True
        )
        df["ma_dev_rf_brl"] = load_ma_deviation_series(
            resolved_ma_dir, "CDI", df.index, is_pct_deviation=False
        )
        df["ma_dev_fx"] = load_ma_deviation_series(
            resolved_ma_dir, "PTAX", df.index, is_pct_deviation=True
        )
        df["ma_dev_inf_usd"] = load_ma_deviation_series(
            resolved_ma_dir,
            "CPIAUCNS",
            df.index,
            is_pct_deviation=False,
            lag_months=inflation_lag_months,
        )
        df["ma_dev_inf_brl"] = load_ma_deviation_series(
            resolved_ma_dir,
            "IPCA",
            df.index,
            is_pct_deviation=False,
            lag_months=inflation_lag_months,
        )
        # Remove o período inicial de aquecimento (NaN das primeiras janelas de média móvel)
        df = df.dropna().copy()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path)
    return df


def main() -> None:
    default_data_dir = Path(__file__).resolve().parents[1] / "data"
    parser = argparse.ArgumentParser(
        description="Alinha CSVs brutos (Yahoo, FRED e BCB) para o MultiCurrencyPortfolioEnv."
    )
    parser.add_argument("--data_dir", type=Path, default=default_data_dir)
    parser.add_argument(
        "--output",
        type=Path,
        default=default_data_dir / "portfolio_dataset_aligned.csv",
    )
    parser.add_argument("--rv_usd", type=str, default="SPY")
    parser.add_argument("--rf_usd", type=str, default="SHY")
    parser.add_argument("--rv_brl", type=str, default="^BVSP")
    parser.add_argument("--start_date", type=str, default=None)
    parser.add_argument("--end_date", type=str, default=None)
    parser.add_argument(
        "--inflation_lag_months",
        type=int,
        default=1,
        help="Atraso em meses aplicado às séries de inflação para evitar look-ahead bias (padrão: 1).",
    )
    parser.add_argument(
        "--include_ma",
        action="store_true",
        help="Inclui os desvios de médias móveis de data/medias_moveis/ no dataset final.",
    )
    parser.add_argument("--ma_dir", type=Path, default=None)
    args = parser.parse_args()

    df = prepare_dataset(
        data_dir=args.data_dir,
        output_path=args.output,
        rv_usd_code=args.rv_usd,
        rf_usd_code=args.rf_usd,
        rv_brl_code=args.rv_brl,
        start_date=args.start_date,
        end_date=args.end_date,
        include_ma=args.include_ma,
        ma_dir=args.ma_dir,
        inflation_lag_months=args.inflation_lag_months,
    )

    print(f"Dataset salvo em: {args.output}")
    print(f"Total de pregões/dias úteis: {len(df)} ({df.index.min().date()} até {df.index.max().date()})")
    print(f"Atraso aplicado à inflação: {args.inflation_lag_months} mês(es)")
    print(f"Colunas ({len(df.columns)}): {list(df.columns)}")
    print("\nInflação acumulada no período completo:")
    cum_inf_usd = (np.prod(1.0 + df["inf_usd"].to_numpy()) - 1.0) * 100.0
    cum_inf_brl = (np.prod(1.0 + df["inf_brl"].to_numpy()) - 1.0) * 100.0
    print(f"  EUA (CPI): {cum_inf_usd:.2f}% | Brasil (IPCA): {cum_inf_brl:.2f}%")


if __name__ == "__main__":
    main()
