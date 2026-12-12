"""
Script de treinamento e comparação experimental para o Projeto Final (3ª Unidade).

Compara três algoritmos de Aprendizado por Reforço Profundo vistos em aula:
  1. Double DQN (baseado em valor, off-policy, com Replay Buffer e rede-alvo)
  2. REINFORCE com Baseline e Bônus de Entropia (gradiente de política Monte Carlo, on-policy)
  3. A2C — Advantage Actor-Critic (ator-crítico TD n-step, on-policy)

Suporta experimento de ablação com desvios de médias móveis via `--use_ma_features`.

Uso:
  python train_compare_agents.py
  python train_compare_agents.py --data_csv ../data/portfolio_dataset_aligned.csv --total_steps 100000 --seeds 42 43 44 45 46
  python train_compare_agents.py --data_csv ../data/portfolio_dataset_aligned.csv --use_ma_features --output_dir results_com_ma
"""

import argparse
import copy
import csv
import os
import random
import sys
import time
import typing as tt
from collections import deque
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from tqdm import tqdm

from multi_currency_portfolio_env import (
    MultiCurrencyPortfolioEnv,
    PortfolioActions,
    compute_portfolio_metrics,
)


# ---------------------------------------------------------------------------
# Utilitários de reprodutibilidade e dados
# ---------------------------------------------------------------------------

def timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def log(mensagem: str) -> None:
    for linha in mensagem.strip("\n").splitlines():
        tqdm.write(f"[{timestamp()}] {linha}", file=sys.stderr)
    sys.stderr.flush()


def barra_treino(algo: str, seed: int, total_steps: int, com_ma: bool) -> tqdm:
    variante = "com MA" if com_ma else "sem MA"
    return tqdm(
        total=total_steps,
        desc=f"{algo} | seed={seed} | {variante}",
        unit="passo",
        dynamic_ncols=True,
        mininterval=0.5,
        disable=None,
    )


def append_csv(path: str, row: dict[str, tt.Any]) -> None:
    with open(path, "a", encoding="utf-8", newline="") as arquivo:
        writer = csv.DictWriter(arquivo, fieldnames=list(row))
        if arquivo.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


class TrainingMetrics:
    FIELDS = ("loss", "grad_norm", "policy_loss", "value_loss", "entropy")

    def __init__(self, output_dir: str, every: int, algo: str, seed: int, com_ma: bool):
        self.output_dir = output_dir
        self.every = every
        self.context = {"algo": algo, "seed": seed, "use_ma_features": com_ma}
        self.start_step = 0
        self.rewards: list[float] = []
        self.updates: list[tuple[torch.Tensor, ...]] = []

    def update(self, *values: torch.Tensor) -> None:
        self.updates.append(tuple(value.detach() for value in values))

    def maybe_write(self, step: int, total: int, elapsed: float, epsilon: float | None = None) -> None:
        if step - self.start_step < self.every and step < total:
            return

        row = {
            **self.context,
            "step_start": self.start_step + 1,
            "step": step,
            "time_sec": elapsed,
            "timestamp": timestamp(),
            "n_steps": len(self.rewards),
            "n_updates": len(self.updates),
            "epsilon": epsilon,
        }
        for field in (*self.FIELDS, "reward"):
            for suffix in ("mean", "std", "max", "nonfinite_count"):
                row[f"{field}_{suffix}"] = None

        batches = {"reward": np.asarray(self.rewards)}
        if self.updates:
            columns = [torch.stack(column) for column in zip(*self.updates)]
            values = torch.stack(columns).cpu().numpy()
            batches.update(zip(self.FIELDS, values))

        for field, values in batches.items():
            finite = values[np.isfinite(values)]
            row[f"{field}_nonfinite_count"] = len(values) - len(finite)
            if finite.size:
                row[f"{field}_mean"] = float(finite.mean(dtype=np.float64))
                row[f"{field}_std"] = float(finite.std(dtype=np.float64))
                row[f"{field}_max"] = float(finite.max())

        append_csv(os.path.join(self.output_dir, "training_curves.csv"), row)
        self.start_step = step
        self.rewards.clear()
        self.updates.clear()

    def validation(self, row: dict[str, tt.Any]) -> None:
        append_csv(os.path.join(self.output_dir, "validation_curves.csv"), row)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def generate_synthetic_20y_data(n_steps: int = 5040, seed: int = 42) -> pd.DataFrame:
    """
    Gera uma série sintética diária (~20 anos = 5.040 pregões) para testes rápidos
    caso um CSV real ainda não seja fornecido via --data_csv.
    """
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "rv_usd": 100.0 * np.cumprod(1.0 + rng.normal(0.00035, 0.011, n_steps)),
            "rf_usd": 100.0 * np.cumprod(1.0 + rng.normal(0.00014, 0.0008, n_steps)),
            "rv_brl": 100.0 * np.cumprod(1.0 + rng.normal(0.00045, 0.014, n_steps)),
            "rf_brl": 100.0 * np.cumprod(1.0 + rng.normal(0.00040, 0.0004, n_steps)),
            "fx_usd_brl": 3.5 * np.cumprod(1.0 + rng.normal(0.00008, 0.007, n_steps)),
            "inf_usd": np.full(n_steps, 0.00010, dtype=np.float32),
            "inf_brl": np.full(n_steps, 0.00022, dtype=np.float32),
        }
    )
    # Desvios sintéticos de médias móveis de 63 pregões para testes com --use_ma_features
    for src_col, ma_col in [
        ("rv_usd", "ma_dev_rv_usd"),
        ("rf_usd", "ma_dev_rf_usd"),
        ("rv_brl", "ma_dev_rv_brl"),
        ("fx_usd_brl", "ma_dev_fx"),
    ]:
        mm = df[src_col].rolling(63, min_periods=1).mean()
        df[ma_col] = (df[src_col] / mm - 1.0).astype(np.float32)

    df["ma_dev_rf_brl"] = np.float32(0.0)
    df["ma_dev_inf_usd"] = np.float32(0.0)
    df["ma_dev_inf_brl"] = np.float32(0.0)
    return df


def split_chronological(
    df: pd.DataFrame,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
) -> tt.Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Divide a série cronologicamente em Treino, Validação e Teste (sem vazamento temporal)."""
    n = len(df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    df_train = df.iloc[:train_end].reset_index(drop=True)
    df_val = df.iloc[train_end:val_end].reset_index(drop=True)
    df_test = df.iloc[val_end:].reset_index(drop=True)
    return df_train, df_val, df_test


# ---------------------------------------------------------------------------
# Avaliação determinística / gulosa e baselines econômicos
# ---------------------------------------------------------------------------

def evaluate_policy(
    df_eval: pd.DataFrame,
    select_action_fn: tt.Callable[[np.ndarray], int],
    env_kwargs: dict,
    seed: int = 42,
) -> dict[str, float]:
    """Executa uma política do início ao fim da série de avaliação (sem ruído)."""
    eval_args = dict(env_kwargs)
    eval_args["random_ofs_on_reset"] = False
    eval_args["episode_steps"] = None

    env = MultiCurrencyPortfolioEnv(df_eval, **eval_args)
    obs, info = env.reset(seed=seed)

    history_brl = [info["value_brl"]]
    history_usd = [info["value_usd"]]
    step_indices = []

    terminated = False
    truncated = False
    while not (terminated or truncated):
        action = select_action_fn(obs)
        obs, _, terminated, truncated, info = env.step(action)
        history_brl.append(info["value_brl"])
        history_usd.append(info["value_usd"])
        step_indices.append(info["step_idx"])

    return compute_portfolio_metrics(
        values_brl=history_brl,
        values_usd=history_usd,
        inf_brl_series=df_eval["inf_brl"].iloc[step_indices].to_numpy(),
        inf_usd_series=df_eval["inf_usd"].iloc[step_indices].to_numpy(),
        trades_count=info["trades_count"],
        total_fees_brl=info["total_fees_brl"],
    )


def evaluate_buy_and_hold(
    df_eval: pd.DataFrame,
    env_kwargs: dict,
    strategy: str = "rf_brl",
) -> dict[str, float]:
    """
    Avalia estratégias passivas de referência (Buy-and-Hold) no mesmo ambiente:
      - 'rf_brl': aloca 100% do caixa BRL em Renda Fixa BR nos primeiros passos e mantém.
      - 'rv_brl': aloca 100% do caixa BRL em Renda Variável BR nos primeiros passos e mantém.
      - 'rf_usd': converte caixa BRL para USD e aloca em Renda Fixa EUA.
      - 'equal_4': distribui o caixa entre os 4 ativos (BR e EUA).
    """
    step_counter = {"t": 0}

    if strategy == "rf_brl":
        script = [PortfolioActions.BUY_RF_BRL] * 12
    elif strategy == "rv_brl":
        script = [PortfolioActions.BUY_RV_BRL] * 12
    elif strategy == "rf_usd":
        script = [PortfolioActions.FX_BRL_TO_USD] * 12 + [PortfolioActions.BUY_RF_USD] * 12
    elif strategy == "equal_4":
        script = (
            [PortfolioActions.FX_BRL_TO_USD] * 4
            + [PortfolioActions.BUY_RV_USD] * 8
            + [PortfolioActions.BUY_RF_USD] * 8
            + [PortfolioActions.BUY_RV_BRL] * 8
            + [PortfolioActions.BUY_RF_BRL] * 8
        )
    else:
        raise ValueError(f"Estratégia Buy-and-Hold desconhecida: {strategy}")

    def _policy(_obs: np.ndarray) -> int:
        idx = step_counter["t"]
        step_counter["t"] += 1
        if idx < len(script):
            return int(script[idx])
        return int(PortfolioActions.HOLD)

    return evaluate_policy(df_eval, _policy, env_kwargs)


# ---------------------------------------------------------------------------
# Arquiteturas de Redes Neurais (PyTorch)
# ---------------------------------------------------------------------------

class QNetwork(nn.Module):
    """Rede MLP para estimação de Q(s, a) no Double DQN."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, act_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PolicyValueNetwork(nn.Module):
    """
    Rede com tronco compartilhado e duas cabeças (Ator e Crítico/Baseline),
    utilizada tanto pelo REINFORCE com Baseline quanto pelo A2C.
    """

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.actor = nn.Linear(hidden_dim, act_dim)
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> tt.Tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        logits = self.actor(h)
        value = self.critic(h).squeeze(-1)
        return logits, value


# ---------------------------------------------------------------------------
# Replay Buffer para Double DQN
# ---------------------------------------------------------------------------

class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer: deque = deque(maxlen=capacity)

    def push(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        self.buffer.append((obs, action, reward, next_obs, done))

    def sample(self, batch_size: int, device: torch.device):
        batch = random.sample(self.buffer, batch_size)
        obs, acts, rews, next_obs, dones = zip(*batch)
        return (
            torch.as_tensor(np.array(obs), dtype=torch.float32, device=device),
            torch.as_tensor(acts, dtype=torch.int64, device=device),
            torch.as_tensor(rews, dtype=torch.float32, device=device),
            torch.as_tensor(np.array(next_obs), dtype=torch.float32, device=device),
            torch.as_tensor(dones, dtype=torch.float32, device=device),
        )

    def __len__(self) -> int:
        return len(self.buffer)


# ---------------------------------------------------------------------------
# 1. Treinamento: Double DQN
# ---------------------------------------------------------------------------

def train_double_dqn(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    env_kwargs: dict,
    seed: int,
    total_steps: int,
    eval_every: int,
    save_dir: str,
    device: torch.device,
    gamma: float = 0.99,
    lr: float = 3e-4,
    batch_size: int = 64,
    buffer_size: int = 50_000,
    warmup_steps: int = 1_000,
    target_sync_every: int = 1_000,
    eps_start: float = 1.0,
    eps_end: float = 0.05,
    metrics: TrainingMetrics | None = None,
) -> dict[str, tt.Any]:
    set_seed(seed)
    env = MultiCurrencyPortfolioEnv(df_train, **env_kwargs)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n

    online_net = QNetwork(obs_dim, act_dim).to(device)
    target_net = copy.deepcopy(online_net).to(device)
    target_net.eval()

    optimizer = torch.optim.Adam(online_net.parameters(), lr=lr)
    replay = ReplayBuffer(buffer_size)

    best_val_score = -np.inf
    best_step = 0
    best_time_sec = 0.0
    val_history = []

    best_path = os.path.join(save_dir, f"ddqn_seed{seed}_best.pt")
    last_path = os.path.join(save_dir, f"ddqn_seed{seed}_last.pt")

    obs, _ = env.reset(seed=seed)
    t0 = time.perf_counter()

    with barra_treino("DoubleDQN", seed, total_steps, env_kwargs["use_ma_features"]) as progresso:
        for step in range(1, total_steps + 1):
            frac = min(1.0, step / max(1, int(0.8 * total_steps)))
            eps = eps_start + frac * (eps_end - eps_start)

            if random.random() < eps:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                    action = int(online_net(obs_t).argmax(dim=1).item())

            next_obs, reward, terminated, truncated, _ = env.step(action)
            if metrics is not None:
                metrics.rewards.append(float(reward))
            done = terminated or truncated
            replay.push(obs, action, reward, next_obs, done)
            obs = next_obs

            if done:
                obs, _ = env.reset()

            if len(replay) >= warmup_steps:
                b_obs, b_acts, b_rews, b_next_obs, b_dones = replay.sample(batch_size, device)
                q_values = online_net(b_obs).gather(1, b_acts.unsqueeze(1)).squeeze(1)

                with torch.no_grad():
                    next_acts = online_net(b_next_obs).argmax(dim=1, keepdim=True)
                    next_q = target_net(b_next_obs).gather(1, next_acts).squeeze(1)
                    targets = b_rews + gamma * next_q * (1.0 - b_dones)

                loss = F.smooth_l1_loss(q_values, targets)
                optimizer.zero_grad()
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(online_net.parameters(), 1.0)
                optimizer.step()
                if metrics is not None:
                    metrics.update(loss, grad_norm)

            if step % target_sync_every == 0:
                target_net.load_state_dict(online_net.state_dict())

            progresso.update(1)
            if metrics is not None:
                metrics.maybe_write(step, total_steps, time.perf_counter() - t0, epsilon=eps)

            if step % eval_every == 0 or step == total_steps:
                online_net.eval()

                def _greedy(o: np.ndarray) -> int:
                    with torch.no_grad():
                        t_o = torch.as_tensor(o, dtype=torch.float32, device=device).unsqueeze(0)
                        return int(online_net(t_o).argmax(dim=1).item())

                log(f"DoubleDQN | seed={seed} | passo={step}/{total_steps} | validando")
                val_metrics = evaluate_policy(df_val, _greedy, env_kwargs, seed=seed)
                online_net.train()

                elapsed = time.perf_counter() - t0
                score = val_metrics["real_return_brl_pct"]
                log(f"DoubleDQN | seed={seed} | passo={step}/{total_steps} | retorno real BRL na validação={score:.2f}%")
                progresso.set_postfix_str(f"val BRL={score:.2f}%", refresh=False)
                val_history.append({
                    "algo": "DoubleDQN",
                    "seed": seed,
                    "use_ma_features": env_kwargs["use_ma_features"],
                    "step": step,
                    "time_sec": elapsed,
                    **val_metrics,
                    "timestamp": timestamp(),
                })
                if metrics is not None:
                    metrics.validation(val_history[-1])

                if score > best_val_score:
                    best_val_score = score
                    best_step = step
                    best_time_sec = elapsed
                    torch.save(online_net.state_dict(), best_path)

    total_time = time.perf_counter() - t0
    torch.save(online_net.state_dict(), last_path)

    return {
        "algo": "DoubleDQN",
        "seed": seed,
        "best_path": best_path,
        "last_path": last_path,
        "best_step": best_step,
        "time_to_best_sec": best_time_sec,
        "wall_clock_sec": total_time,
        "steps_per_sec": total_steps / max(total_time, 1e-6),
        "val_history": val_history,
    }


# ---------------------------------------------------------------------------
# 2. Treinamento: REINFORCE com Baseline + Bônus de Entropia
# ---------------------------------------------------------------------------

def train_reinforce_baseline(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    env_kwargs: dict,
    seed: int,
    total_steps: int,
    eval_every: int,
    save_dir: str,
    device: torch.device,
    gamma: float = 0.99,
    lr: float = 3e-4,
    value_coef: float = 0.5,
    entropy_coef: float = 0.01,
    metrics: TrainingMetrics | None = None,
) -> dict[str, tt.Any]:
    set_seed(seed)
    env = MultiCurrencyPortfolioEnv(df_train, **env_kwargs)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n

    net = PolicyValueNetwork(obs_dim, act_dim).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)

    best_val_score = -np.inf
    best_step = 0
    best_time_sec = 0.0
    val_history = []
    next_eval_step = eval_every

    best_path = os.path.join(save_dir, f"reinforce_seed{seed}_best.pt")
    last_path = os.path.join(save_dir, f"reinforce_seed{seed}_last.pt")

    steps_done = 0
    t0 = time.perf_counter()

    with barra_treino("REINFORCE", seed, total_steps, env_kwargs["use_ma_features"]) as progresso:
        while steps_done < total_steps:
            obs, _ = env.reset(seed=seed + steps_done)
            log_probs, values, rewards, entropies = [], [], [], []
            terminated, truncated = False, False

            while not (terminated or truncated) and steps_done < total_steps:
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                logits, val = net(obs_t)
                dist = Categorical(logits=logits)
                action = dist.sample()

                next_obs, reward, terminated, truncated, _ = env.step(int(action.item()))
                log_probs.append(dist.log_prob(action))
                entropies.append(dist.entropy())
                values.append(val.squeeze(0))
                rewards.append(reward)
                if metrics is not None:
                    metrics.rewards.append(float(reward))

                obs = next_obs
                steps_done += 1
                progresso.update(1)

            returns = []
            g = 0.0
            for r in reversed(rewards):
                g = r + gamma * g
                returns.insert(0, g)

            returns_t = torch.as_tensor(returns, dtype=torch.float32, device=device)
            values_t = torch.stack(values)
            log_probs_t = torch.stack(log_probs).squeeze(-1)
            entropies_t = torch.stack(entropies).squeeze(-1)

            advantages = returns_t - values_t.detach()
            if len(advantages) > 1:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            policy_loss = -(log_probs_t * advantages).mean()
            value_loss = F.mse_loss(values_t, returns_t)
            entropy_bonus = entropies_t.mean()

            loss = policy_loss + value_coef * value_loss - entropy_coef * entropy_bonus
            optimizer.zero_grad()
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            optimizer.step()
            if metrics is not None:
                metrics.update(loss, grad_norm, policy_loss, value_loss, entropy_bonus)
                metrics.maybe_write(steps_done, total_steps, time.perf_counter() - t0)

            if steps_done >= next_eval_step or steps_done == total_steps:
                net.eval()

                def _greedy(o: np.ndarray) -> int:
                    with torch.no_grad():
                        t_o = torch.as_tensor(o, dtype=torch.float32, device=device).unsqueeze(0)
                        lg, _ = net(t_o)
                        return int(lg.argmax(dim=1).item())

                log(f"REINFORCE | seed={seed} | passo={steps_done}/{total_steps} | validando")
                val_metrics = evaluate_policy(df_val, _greedy, env_kwargs, seed=seed)
                net.train()

                elapsed = time.perf_counter() - t0
                score = val_metrics["real_return_brl_pct"]
                log(f"REINFORCE | seed={seed} | passo={steps_done}/{total_steps} | retorno real BRL na validação={score:.2f}%")
                progresso.set_postfix_str(f"val BRL={score:.2f}%", refresh=False)
                val_history.append({
                    "algo": "REINFORCE",
                    "seed": seed,
                    "use_ma_features": env_kwargs["use_ma_features"],
                    "step": steps_done,
                    "time_sec": elapsed,
                    **val_metrics,
                    "timestamp": timestamp(),
                })
                if metrics is not None:
                    metrics.validation(val_history[-1])

                if score > best_val_score:
                    best_val_score = score
                    best_step = steps_done
                    best_time_sec = elapsed
                    torch.save(net.state_dict(), best_path)

                while next_eval_step <= steps_done:
                    next_eval_step += eval_every

    total_time = time.perf_counter() - t0
    torch.save(net.state_dict(), last_path)

    return {
        "algo": "REINFORCE",
        "seed": seed,
        "best_path": best_path,
        "last_path": last_path,
        "best_step": best_step,
        "time_to_best_sec": best_time_sec,
        "wall_clock_sec": total_time,
        "steps_per_sec": total_steps / max(total_time, 1e-6),
        "val_history": val_history,
    }


# ---------------------------------------------------------------------------
# 3. Treinamento: A2C (Advantage Actor-Critic, n-step TD)
# ---------------------------------------------------------------------------

def train_a2c(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    env_kwargs: dict,
    seed: int,
    total_steps: int,
    eval_every: int,
    save_dir: str,
    device: torch.device,
    gamma: float = 0.99,
    lr: float = 3e-4,
    n_steps: int = 16,
    value_coef: float = 0.5,
    entropy_coef: float = 0.01,
    metrics: TrainingMetrics | None = None,
) -> dict[str, tt.Any]:
    set_seed(seed)
    env = MultiCurrencyPortfolioEnv(df_train, **env_kwargs)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n

    net = PolicyValueNetwork(obs_dim, act_dim).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)

    best_val_score = -np.inf
    best_step = 0
    best_time_sec = 0.0
    val_history = []
    next_eval_step = eval_every

    best_path = os.path.join(save_dir, f"a2c_seed{seed}_best.pt")
    last_path = os.path.join(save_dir, f"a2c_seed{seed}_last.pt")

    obs, _ = env.reset(seed=seed)
    steps_done = 0
    t0 = time.perf_counter()

    with barra_treino("A2C", seed, total_steps, env_kwargs["use_ma_features"]) as progresso:
        while steps_done < total_steps:
            log_probs, values, rewards, dones, entropies = [], [], [], [], []

            for _ in range(n_steps):
                if steps_done >= total_steps:
                    break
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                logits, val = net(obs_t)
                dist = Categorical(logits=logits)
                action = dist.sample()

                next_obs, reward, terminated, truncated, _ = env.step(int(action.item()))
                done = terminated or truncated

                log_probs.append(dist.log_prob(action))
                entropies.append(dist.entropy())
                values.append(val.squeeze(0))
                rewards.append(reward)
                if metrics is not None:
                    metrics.rewards.append(float(reward))
                dones.append(done)

                obs = next_obs
                steps_done += 1
                progresso.update(1)
                if done:
                    obs, _ = env.reset()

            with torch.no_grad():
                if dones[-1]:
                    r_bootstrap = 0.0
                else:
                    next_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                    _, next_val = net(next_t)
                    r_bootstrap = float(next_val.item())

            returns = []
            g = r_bootstrap
            for r, d in zip(reversed(rewards), reversed(dones)):
                g = r + gamma * g * (0.0 if d else 1.0)
                returns.insert(0, g)

            returns_t = torch.as_tensor(returns, dtype=torch.float32, device=device)
            values_t = torch.stack(values)
            log_probs_t = torch.stack(log_probs).squeeze(-1)
            entropies_t = torch.stack(entropies).squeeze(-1)

            advantages = returns_t - values_t.detach()
            policy_loss = -(log_probs_t * advantages).mean()
            value_loss = F.mse_loss(values_t, returns_t)
            entropy_bonus = entropies_t.mean()

            loss = policy_loss + value_coef * value_loss - entropy_coef * entropy_bonus
            optimizer.zero_grad()
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            optimizer.step()
            if metrics is not None:
                metrics.update(loss, grad_norm, policy_loss, value_loss, entropy_bonus)
                metrics.maybe_write(steps_done, total_steps, time.perf_counter() - t0)

            if steps_done >= next_eval_step or steps_done == total_steps:
                net.eval()

                def _greedy(o: np.ndarray) -> int:
                    with torch.no_grad():
                        t_o = torch.as_tensor(o, dtype=torch.float32, device=device).unsqueeze(0)
                        lg, _ = net(t_o)
                        return int(lg.argmax(dim=1).item())

                log(f"A2C | seed={seed} | passo={steps_done}/{total_steps} | validando")
                val_metrics = evaluate_policy(df_val, _greedy, env_kwargs, seed=seed)
                net.train()

                elapsed = time.perf_counter() - t0
                score = val_metrics["real_return_brl_pct"]
                log(f"A2C | seed={seed} | passo={steps_done}/{total_steps} | retorno real BRL na validação={score:.2f}%")
                progresso.set_postfix_str(f"val BRL={score:.2f}%", refresh=False)
                val_history.append({
                    "algo": "A2C",
                    "seed": seed,
                    "use_ma_features": env_kwargs["use_ma_features"],
                    "step": steps_done,
                    "time_sec": elapsed,
                    **val_metrics,
                    "timestamp": timestamp(),
                })
                if metrics is not None:
                    metrics.validation(val_history[-1])

                if score > best_val_score:
                    best_val_score = score
                    best_step = steps_done
                    best_time_sec = elapsed
                    torch.save(net.state_dict(), best_path)

                while next_eval_step <= steps_done:
                    next_eval_step += eval_every

    total_time = time.perf_counter() - t0
    torch.save(net.state_dict(), last_path)

    return {
        "algo": "A2C",
        "seed": seed,
        "best_path": best_path,
        "last_path": last_path,
        "best_step": best_step,
        "time_to_best_sec": best_time_sec,
        "wall_clock_sec": total_time,
        "steps_per_sec": total_steps / max(total_time, 1e-6),
        "val_history": val_history,
    }


# ---------------------------------------------------------------------------
# Avaliação no conjunto de teste independente (out-of-sample)
# ---------------------------------------------------------------------------

def evaluate_saved_checkpoint(
    algo: str,
    ckpt_path: str,
    df_test: pd.DataFrame,
    env_kwargs: dict,
    seed: int,
    device: torch.device,
) -> dict[str, float]:
    dummy_env = MultiCurrencyPortfolioEnv(df_test, **env_kwargs)
    obs_dim = dummy_env.observation_space.shape[0]
    act_dim = dummy_env.action_space.n

    if algo == "DoubleDQN":
        model = QNetwork(obs_dim, act_dim).to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        model.eval()

        def _greedy(o: np.ndarray) -> int:
            with torch.no_grad():
                t_o = torch.as_tensor(o, dtype=torch.float32, device=device).unsqueeze(0)
                return int(model(t_o).argmax(dim=1).item())
    else:
        model = PolicyValueNetwork(obs_dim, act_dim).to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        model.eval()

        def _greedy(o: np.ndarray) -> int:
            with torch.no_grad():
                t_o = torch.as_tensor(o, dtype=torch.float32, device=device).unsqueeze(0)
                lg, _ = model(t_o)
                return int(lg.argmax(dim=1).item())

    return evaluate_policy(df_test, _greedy, env_kwargs, seed=seed)


# ---------------------------------------------------------------------------
# Pipeline principal
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Comparação experimental RL — Gestão de Ativos Multimoeda")
    parser.add_argument("--data_csv", type=str, default="", help="Caminho para CSV com 20 anos de dados históricos")
    parser.add_argument("--total_steps", type=int, default=60_000, help="Orçamento igualitário de passos de treino")
    parser.add_argument("--eval_every", type=int, default=5_000, help="Frequência de validação em passos")
    parser.add_argument("--metrics_every", type=int, default=1_000, help="Janela mínima de passos para gravar métricas do treino")
    parser.add_argument("--episode_steps", type=int, default=252, help="Passos por episódio de treino (ex.: 252 = 1 ano)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44], help="Lista de seeds independentes")
    parser.add_argument("--ref_currency", type=str, default="BRL", choices=["BRL", "USD"])
    parser.add_argument(
        "--use_ma_features",
        action="store_true",
        help="Inclui os 7 desvios de médias móveis (ma_dev_*) no espaço de observações.",
    )
    parser.add_argument("--output_dir", type=str, default="results_unidade3")
    args = parser.parse_args()
    if min(args.total_steps, args.eval_every, args.metrics_every) < 1:
        parser.error("--total_steps, --eval_every e --metrics_every devem ser positivos.")

    os.makedirs(args.output_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.output_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
    log(f"Dispositivo utilizado: {device} | use_ma_features={args.use_ma_features}")

    if args.data_csv:
        df_full = pd.read_csv(args.data_csv)
        log(f"Dados carregados de '{args.data_csv}' ({len(df_full)} registros).")
    else:
        df_full = generate_synthetic_20y_data(n_steps=5040, seed=42)
        log(f"Nenhum CSV informado; usando série sintética de 20 anos ({len(df_full)} registros).")

    df_train, df_val, df_test = split_chronological(df_full)
    log(f"Divisão cronológica -> Treino: {len(df_train)} | Validação: {len(df_val)} | Teste: {len(df_test)}")

    env_kwargs = {
        "bars_count": 10,
        "trade_fraction": 0.25,
        "asset_fee": 0.001,
        "fx_fee": 0.011,
        "initial_cash_brl": 10_000.0,
        "initial_cash_usd": 0.0,
        "ref_currency": args.ref_currency,
        "random_ofs_on_reset": True,
        "episode_steps": args.episode_steps,
        "use_ma_features": args.use_ma_features,
    }

    # 1. Baselines econômicos no Teste
    baseline_rows = []
    for bh_name in ["rf_brl", "rv_brl", "rf_usd", "equal_4"]:
        log(f"Avaliando benchmark {bh_name} no teste.")
        m = evaluate_buy_and_hold(df_test, env_kwargs, strategy=bh_name)
        baseline_rows.append({"algo": f"BuyHold_{bh_name}", "checkpoint": "static", **m})

    # 2. Treinamento dos 3 algoritmos RL por múltiplas seeds
    trainers = [
        ("DoubleDQN", train_double_dqn),
        ("REINFORCE", train_reinforce_baseline),
        ("A2C", train_a2c),
    ]

    for filename in ("training_curves.csv", "validation_curves.csv"):
        with open(os.path.join(args.output_dir, filename), "w", encoding="utf-8"):
            pass
    per_seed_test_rows = []

    for algo_name, trainer_fn in trainers:
        for seed in args.seeds:
            log(f"\n>>> Treinando {algo_name} | seed={seed} | budget={args.total_steps} passos | MA={args.use_ma_features}...")
            run_info = trainer_fn(
                df_train=df_train,
                df_val=df_val,
                env_kwargs=env_kwargs,
                seed=seed,
                total_steps=args.total_steps,
                eval_every=args.eval_every,
                save_dir=ckpt_dir,
                device=device,
                metrics=TrainingMetrics(
                    args.output_dir, args.metrics_every, algo_name, seed, args.use_ma_features
                ),
            )
            log(
                f"{algo_name} | seed={seed} | treino concluído em "
                f"{run_info['wall_clock_sec']:.1f}s | melhor passo={run_info['best_step']}"
            )

            for ckpt_kind, ckpt_key in [("best", "best_path"), ("last", "last_path")]:
                log(f"{algo_name} | seed={seed} | avaliando checkpoint {ckpt_kind} no teste.")
                test_m = evaluate_saved_checkpoint(
                    algo=algo_name,
                    ckpt_path=run_info[ckpt_key],
                    df_test=df_test,
                    env_kwargs=env_kwargs,
                    seed=seed,
                    device=device,
                )
                per_seed_test_rows.append(
                    {
                        "algo": algo_name,
                        "seed": seed,
                        "use_ma_features": args.use_ma_features,
                        "checkpoint": ckpt_kind,
                        "wall_clock_sec": run_info["wall_clock_sec"],
                        "steps_per_sec": run_info["steps_per_sec"],
                        "best_step": run_info["best_step"],
                        "time_to_best_sec": run_info["time_to_best_sec"],
                        **test_m,
                        "timestamp": timestamp(),
                    }
                )

    # 3. Consolidação de resultados e salvamento em CSV
    df_per_seed = pd.DataFrame(per_seed_test_rows)
    df_baselines = pd.DataFrame(baseline_rows)

    metric_cols = [
        "real_return_brl_pct",
        "nominal_return_brl_pct",
        "real_return_usd_pct",
        "nominal_return_usd_pct",
        "max_drawdown_brl_pct",
        "trades_count",
        "total_fees_brl",
        "wall_clock_sec",
        "steps_per_sec",
        "best_step",
    ]
    summary = (
        df_per_seed.groupby(["algo", "checkpoint"])[metric_cols]
        .agg(["mean", "std"])
        .round(3)
    )

    df_per_seed.to_csv(os.path.join(args.output_dir, "per_seed_test_metrics.csv"), index=False)
    df_baselines.to_csv(os.path.join(args.output_dir, "baselines_test_metrics.csv"), index=False)
    summary.to_csv(os.path.join(args.output_dir, "summary_test_metrics.csv"))

    log("\n=== RESUMO NO TESTE INDEPENDENTE (Média ± Desvio Padrão entre Seeds) ===")
    log(str(summary[["real_return_brl_pct", "real_return_usd_pct", "max_drawdown_brl_pct", "trades_count", "wall_clock_sec"]]))
    log("\n=== BASELINES ECONÔMICOS (TESTE) ===")
    log(str(df_baselines[["algo", "real_return_brl_pct", "real_return_usd_pct", "max_drawdown_brl_pct", "trades_count"]]))
    log(f"\nArquivos salvos em: {args.output_dir}/")


if __name__ == "__main__":
    main()
