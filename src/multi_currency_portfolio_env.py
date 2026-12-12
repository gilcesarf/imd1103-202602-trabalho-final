import enum
import typing as tt
import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces


MA_FEATURE_COLS = [
    "ma_dev_rv_usd",
    "ma_dev_rf_usd",
    "ma_dev_rv_brl",
    "ma_dev_rf_brl",
    "ma_dev_fx",
    "ma_dev_inf_usd",
    "ma_dev_inf_brl",
]


class PortfolioActions(enum.IntEnum):
    """Espaço de 11 ações discretas e mutuamente exclusivas."""

    HOLD = 0
    BUY_RV_USD = 1
    BUY_RF_USD = 2
    SELL_RV_USD = 3
    SELL_RF_USD = 4
    BUY_RV_BRL = 5
    BUY_RF_BRL = 6
    SELL_RV_BRL = 7
    SELL_RF_BRL = 8
    FX_USD_TO_BRL = 9
    FX_BRL_TO_USD = 10


class MultiCurrencyPortfolioEnv(gym.Env):
    """
    Ambiente Gymnasium para gerenciamento de carteira multimoeda (EUA e Brasil).

    Espera um DataFrame `df` indexado cronologicamente com as colunas:
      - Preços/índices de fechamento: 'rv_usd', 'rf_usd', 'rv_brl', 'rf_brl'
      - Taxa de câmbio (BRL por 1 USD): 'fx_usd_brl'
      - Inflação periódica (em decimal, ex.: 0.004 para 0,4%): 'inf_usd', 'inf_brl'

    Opcionalmente, quando `use_ma_features=True` (para estudo de ablação), também
    inclui no estado os 7 desvios de médias móveis (`ma_dev_*`).
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        df: pd.DataFrame,
        bars_count: int = 10,
        trade_fraction: float = 0.25,
        asset_fee: float = 0.001,      # 0,1% por compra/venda de ativo
        fx_fee: float = 0.011,         # 1,1% por operação de câmbio
        initial_cash_brl: float = 10_000.0,
        initial_cash_usd: float = 0.0,
        ref_currency: str = "BRL",     # "BRL" ou "USD" para o cálculo de reward
        random_ofs_on_reset: bool = True,
        episode_steps: tt.Optional[int] = None,
        use_ma_features: bool = False,
    ):
        super().__init__()
        assert bars_count > 0, "bars_count deve ser positivo"
        assert ref_currency in ("BRL", "USD"), "ref_currency deve ser 'BRL' ou 'USD'"
        assert len(df) > bars_count + 1, "Série histórica insuficiente"

        required_cols = [
            "rv_usd",
            "rf_usd",
            "rv_brl",
            "rf_brl",
            "fx_usd_brl",
            "inf_usd",
            "inf_brl",
        ]
        if use_ma_features:
            required_cols = required_cols + MA_FEATURE_COLS

        missing = [c for c in required_cols if c not in df.columns]
        assert not missing, f"Colunas ausentes no DataFrame: {missing}"

        self.df = df.reset_index(drop=True)
        self.bars_count = bars_count
        self.trade_fraction = trade_fraction
        self.asset_fee = asset_fee
        self.fx_fee = fx_fee
        self.initial_cash_brl = float(initial_cash_brl)
        self.initial_cash_usd = float(initial_cash_usd)
        self.ref_currency = ref_currency
        self.random_ofs_on_reset = random_ofs_on_reset
        self.episode_steps = episode_steps
        self.use_ma_features = use_ma_features

        # Pré-cálculo das séries em NumPy para acelerar o treinamento
        self._prices = self.df[["rv_usd", "rf_usd", "rv_brl", "rf_brl"]].to_numpy(
            dtype=np.float32
        )
        self._fx = self.df["fx_usd_brl"].to_numpy(dtype=np.float32)
        self._inf = self.df[["inf_usd", "inf_brl"]].to_numpy(dtype=np.float32)

        # Matriz de variações relativas (7 features/barra: 4 ativos + FX + 2 inflações)
        price_ret = np.zeros_like(self._prices)
        price_ret[1:] = self._prices[1:] / self._prices[:-1] - 1.0

        fx_ret = np.zeros((len(self._fx), 1), dtype=np.float32)
        fx_ret[1:, 0] = self._fx[1:] / self._fx[:-1] - 1.0

        self._market_features = np.hstack([price_ret, fx_ret, self._inf]).astype(
            np.float32
        )

        if self.use_ma_features:
            self._ma_features = np.nan_to_num(
                self.df[MA_FEATURE_COLS].to_numpy(dtype=np.float32), nan=0.0
            )
            obs_dim = 7 * self.bars_count + 6 + len(MA_FEATURE_COLS)
        else:
            self._ma_features = None
            obs_dim = 7 * self.bars_count + 6

        # Espaços exigidos pela API do Gymnasium: 11 ações discretas e vetor contínuo 1D
        self.action_space = spaces.Discrete(len(PortfolioActions))
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        # Estado interno do episódio
        self._step_idx: int = 0
        self._end_idx: int = len(self.df) - 1
        self._cash_usd: float = 0.0
        self._cash_brl: float = 0.0
        self._qty = np.zeros(4, dtype=np.float64)  # [rv_usd, rf_usd, rv_brl, rf_brl]
        self._trades_count: int = 0
        self._total_fees_brl: float = 0.0

    def _portfolio_values(self, idx: int) -> tt.Tuple[float, float]:
        """Calcula o patrimônio total atualizado em USD e em BRL no índice `idx`."""
        p = self._prices[idx]
        fx = float(self._fx[idx])

        usd_part = (
            self._cash_usd
            + self._qty[0] * float(p[0])
            + self._qty[1] * float(p[1])
        )
        brl_part = (
            self._cash_brl
            + self._qty[2] * float(p[2])
            + self._qty[3] * float(p[3])
        )

        total_usd = usd_part + (brl_part / fx)
        total_brl = total_usd * fx
        return float(total_usd), float(total_brl)

    def _get_obs(self) -> np.ndarray:
        """Monta o vetor de observação: janela de mercado + [desvios MM] + pesos."""
        start = self._step_idx - self.bars_count + 1
        market_window = self._market_features[start : self._step_idx + 1].flatten()

        p = self._prices[self._step_idx]
        fx = float(self._fx[self._step_idx])
        total_usd, _ = self._portfolio_values(self._step_idx)

        if total_usd > 0:
            weights = np.array(
                [
                    self._cash_usd / total_usd,
                    (self._qty[0] * float(p[0])) / total_usd,
                    (self._qty[1] * float(p[1])) / total_usd,
                    (self._cash_brl / fx) / total_usd,
                    (self._qty[2] * float(p[2]) / fx) / total_usd,
                    (self._qty[3] * float(p[3]) / fx) / total_usd,
                ],
                dtype=np.float32,
            )
        else:
            weights = np.zeros(6, dtype=np.float32)

        if self._ma_features is not None:
            ma_vec = self._ma_features[self._step_idx]
            return np.concatenate([market_window, ma_vec, weights]).astype(np.float32)

        return np.concatenate([market_window, weights]).astype(np.float32)

    def _buy_asset(self, asset_idx: int, is_usd: bool) -> None:
        """Converte fração do caixa na moeda correspondente para cotas do ativo."""
        cash = self._cash_usd if is_usd else self._cash_brl
        if cash <= 1e-8:
            return
        amount = cash * self.trade_fraction
        fee = amount * self.asset_fee
        price = float(self._prices[self._step_idx, asset_idx])
        fx = float(self._fx[self._step_idx])

        if is_usd:
            self._cash_usd -= amount
            self._total_fees_brl += fee * fx
        else:
            self._cash_brl -= amount
            self._total_fees_brl += fee

        self._qty[asset_idx] += (amount - fee) / price
        self._trades_count += 1

    def _sell_asset(self, asset_idx: int, is_usd: bool) -> None:
        """Liquida fração do ativo para o caixa na moeda correspondente."""
        if self._qty[asset_idx] <= 1e-8:
            return
        qty_sell = self._qty[asset_idx] * self.trade_fraction
        price = float(self._prices[self._step_idx, asset_idx])
        fx = float(self._fx[self._step_idx])
        gross = qty_sell * price
        fee = gross * self.asset_fee

        self._qty[asset_idx] -= qty_sell
        if is_usd:
            self._cash_usd += gross - fee
            self._total_fees_brl += fee * fx
        else:
            self._cash_brl += gross - fee
            self._total_fees_brl += fee
        self._trades_count += 1

    def _execute_action(self, action: PortfolioActions) -> None:
        """Despacha a ação discreta para compra, venda, câmbio ou hold."""
        if action == PortfolioActions.HOLD:
            return

        buy_map = {
            PortfolioActions.BUY_RV_USD: (0, True),
            PortfolioActions.BUY_RF_USD: (1, True),
            PortfolioActions.BUY_RV_BRL: (2, False),
            PortfolioActions.BUY_RF_BRL: (3, False),
        }
        sell_map = {
            PortfolioActions.SELL_RV_USD: (0, True),
            PortfolioActions.SELL_RF_USD: (1, True),
            PortfolioActions.SELL_RV_BRL: (2, False),
            PortfolioActions.SELL_RF_BRL: (3, False),
        }

        if action in buy_map:
            self._buy_asset(*buy_map[action])
        elif action in sell_map:
            self._sell_asset(*sell_map[action])
        elif action == PortfolioActions.FX_USD_TO_BRL and self._cash_usd > 1e-8:
            fx = float(self._fx[self._step_idx])
            amount_usd = self._cash_usd * self.trade_fraction
            fee_usd = amount_usd * self.fx_fee
            self._cash_usd -= amount_usd
            self._cash_brl += (amount_usd - fee_usd) * fx
            self._trades_count += 1
            self._total_fees_brl += fee_usd * fx
        elif action == PortfolioActions.FX_BRL_TO_USD and self._cash_brl > 1e-8:
            fx = float(self._fx[self._step_idx])
            amount_brl = self._cash_brl * self.trade_fraction
            fee_brl = amount_brl * self.fx_fee
            self._cash_brl -= amount_brl
            self._cash_usd += (amount_brl - fee_brl) / fx
            self._trades_count += 1
            self._total_fees_brl += fee_brl

    def reset(
        self,
        *,
        seed: tt.Optional[int] = None,
        options: tt.Optional[dict[str, tt.Any]] = None,
    ) -> tt.Tuple[np.ndarray, dict]:
        super().reset(seed=seed, options=options)

        min_start = self.bars_count - 1
        max_end = len(self.df) - 1

        if self.random_ofs_on_reset and self.episode_steps is not None:
            max_start = max(min_start, max_end - self.episode_steps)
            self._step_idx = int(self.np_random.integers(min_start, max_start + 1))
            self._end_idx = min(max_end, self._step_idx + self.episode_steps)
        else:
            self._step_idx = min_start
            self._end_idx = max_end

        self._cash_brl = self.initial_cash_brl
        self._cash_usd = self.initial_cash_usd
        self._qty = np.zeros(4, dtype=np.float64)
        self._trades_count = 0
        self._total_fees_brl = 0.0

        val_usd, val_brl = self._portfolio_values(self._step_idx)
        info = {
            "step_idx": self._step_idx,
            "value_usd": val_usd,
            "value_brl": val_brl,
            "trades_count": 0,
            "total_fees_brl": 0.0,
        }
        return self._get_obs(), info

    def step(
        self, action_idx: int
    ) -> tt.Tuple[np.ndarray, float, bool, bool, dict]:
        prev_usd, prev_brl = self._portfolio_values(self._step_idx)
        prev_val = prev_brl if self.ref_currency == "BRL" else prev_usd

        # 1. Executa a ação no fechamento do passo atual
        self._execute_action(PortfolioActions(action_idx))

        # 2. Avança no tempo para observar os novos preços e câmbio
        self._step_idx += 1
        terminated = self._step_idx >= self._end_idx

        # 3. Calcula o novo patrimônio e a recompensa percentual líquida
        cur_usd, cur_brl = self._portfolio_values(self._step_idx)
        cur_val = cur_brl if self.ref_currency == "BRL" else cur_usd
        reward = 100.0 * (cur_val / prev_val - 1.0) if prev_val > 0 else 0.0

        info = {
            "step_idx": self._step_idx,
            "value_usd": cur_usd,
            "value_brl": cur_brl,
            "trades_count": self._trades_count,
            "total_fees_brl": self._total_fees_brl,
        }
        return self._get_obs(), float(reward), terminated, False, info


def compute_portfolio_metrics(
    values_brl: tt.Sequence[float],
    values_usd: tt.Sequence[float],
    inf_brl_series: tt.Sequence[float],
    inf_usd_series: tt.Sequence[float],
    trades_count: int,
    total_fees_brl: float,
) -> dict[str, float]:
    """
    Calcula métricas financeiras padronizadas para o relatório da 3ª unidade:
      - Retorno nominal acumulado (BRL e USD)
      - Retorno real acumulado (descontada a inflação composta no período)
      - Maximum Drawdown (BRL e USD)
      - Contagem de operações e total de taxas pagas (BRL)
    """
    v_brl = np.asarray(values_brl, dtype=np.float64)
    v_usd = np.asarray(values_usd, dtype=np.float64)

    nom_ret_brl = (v_brl[-1] / v_brl[0]) - 1.0
    nom_ret_usd = (v_usd[-1] / v_usd[0]) - 1.0

    cum_inf_brl = float(np.prod(1.0 + np.asarray(inf_brl_series, dtype=np.float64)) - 1.0)
    cum_inf_usd = float(np.prod(1.0 + np.asarray(inf_usd_series, dtype=np.float64)) - 1.0)

    real_ret_brl = ((1.0 + nom_ret_brl) / (1.0 + cum_inf_brl)) - 1.0
    real_ret_usd = ((1.0 + nom_ret_usd) / (1.0 + cum_inf_usd)) - 1.0

    def _max_drawdown(series: np.ndarray) -> float:
        running_max = np.maximum.accumulate(series)
        dd = (series / running_max) - 1.0
        return float(np.min(dd))

    return {
        "nominal_return_brl_pct": nom_ret_brl * 100.0,
        "real_return_brl_pct": real_ret_brl * 100.0,
        "nominal_return_usd_pct": nom_ret_usd * 100.0,
        "real_return_usd_pct": real_ret_usd * 100.0,
        "max_drawdown_brl_pct": _max_drawdown(v_brl) * 100.0,
        "max_drawdown_usd_pct": _max_drawdown(v_usd) * 100.0,
        "trades_count": float(trades_count),
        "total_fees_brl": float(total_fees_brl),
    }


if __name__ == "__main__":
    # Exemplo sintético rápido (Sanity Check) para validar o ambiente
    rng = np.random.default_rng(42)
    n_steps = 250
    df_demo = pd.DataFrame(
        {
            "rv_usd": 100.0 * np.cumprod(1.0 + rng.normal(0.0004, 0.012, n_steps)),
            "rf_usd": 100.0 * np.cumprod(1.0 + rng.normal(0.00015, 0.001, n_steps)),
            "rv_brl": 100.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.015, n_steps)),
            "rf_brl": 100.0 * np.cumprod(1.0 + rng.normal(0.0004, 0.0005, n_steps)),
            "fx_usd_brl": 5.0 * np.cumprod(1.0 + rng.normal(0.0001, 0.008, n_steps)),
            "inf_usd": np.full(n_steps, 0.0001, dtype=np.float32),
            "inf_brl": np.full(n_steps, 0.0002, dtype=np.float32),
            "ma_dev_rv_usd": rng.normal(0.0, 0.02, n_steps).astype(np.float32),
            "ma_dev_rf_usd": rng.normal(0.0, 0.005, n_steps).astype(np.float32),
            "ma_dev_rv_brl": rng.normal(0.0, 0.03, n_steps).astype(np.float32),
            "ma_dev_rf_brl": rng.normal(0.0, 0.002, n_steps).astype(np.float32),
            "ma_dev_fx": rng.normal(0.0, 0.02, n_steps).astype(np.float32),
            "ma_dev_inf_usd": rng.normal(0.0, 0.001, n_steps).astype(np.float32),
            "ma_dev_inf_brl": rng.normal(0.0, 0.001, n_steps).astype(np.float32),
        }
    )

    for use_ma in (False, True):
        env = MultiCurrencyPortfolioEnv(
            df_demo, random_ofs_on_reset=False, use_ma_features=use_ma
        )
        obs, info = env.reset(seed=42)
        terminated, truncated = False, False
        while not (terminated or truncated):
            obs, _, terminated, truncated, info = env.step(env.action_space.sample())
        print(f"Sanity check (use_ma_features={use_ma}, obs_dim={obs.shape[0]}) OK | BRL={info['value_brl']:.2f}")
