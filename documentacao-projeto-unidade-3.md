# Gerenciamento de Ativos Financeiros Multimoeda com Aprendizado por Reforço Profundo: Objetivos, Metodologia e Documentação da Implementação

O projeto da 3ª unidade da disciplina de Aprendizagem por Reforço (IMD1103) investiga o desempenho de diferentes famílias de algoritmos de Aprendizado por Reforço Profundo (*Deep Reinforcement Learning*) aplicadas ao **gerenciamento de uma carteira de ativos financeiros em duas moedas (BRL e USD)** ao longo de mais de duas décadas de dados históricos. A partir da especificação aprovada — comparar modelos distintos em termos de resultado final, custo de treinamento, estabilidade e risco —, este documento consolida os objetivos experimentais, o protocolo metodológico desenhado para superar as limitações observadas na 2ª unidade e a documentação técnica completa do pipeline implementado em Python, Gymnasium e PyTorch.

---

## 1. Contextualização e Superação das Limitações da Unidade Anterior

Na 2ª unidade, o experimento de *Stock Trading* aplicou a arquitetura Deep Q-Network com extensões (*Double DQN*, *Dueling* e retorno de dois passos) sobre barras de um minuto da ação YNDX, treinando em 2016 e avaliando em 2015. Conforme registrado no relatório daquela etapa, o estudo revelou quatro fragilidades experimentais que comprometiam a atribuição causal entre algoritmos e a capacidade de generalização:

1. **Ausência de múltiplas sementes de treinamento:** cada arquitetura (*feed-forward* e convolucional 1D) foi treinada com apenas uma execução, impedindo medir a variabilidade intrínseca do processo de otimização.
2. **Orçamentos e durações assimétricos:** as execuções consumiram cerca de 20 horas cada até interrupção manual, acumulando volumes distintos de iterações (aproximadamente 2,146 milhões na rede *feed-forward* e 1,636 milhão na rede convolucional 1D).
3. **Reutilização do período de validação na avaliação final:** o ano de 2015 foi usado simultaneamente para selecionar *checkpoints* e para reportar o desempenho fora da amostra, inviabilizando uma avaliação verdadeiramente independente.
4. **Sobreajuste (*overfitting*), penalização por taxas e métrica de seleção:** a rede *feed-forward* obteve retorno acumulado de $+58{,}9 \pm 5{,}1\%$ no conjunto de treino (2016), mas caiu para $-20{,}7 \pm 14{,}2\%$ em 2015, em parte devido ao giro excessivo penalizado pela comissão de $0{,}1\%$ por operação — sem superar a estratégia passiva *Buy-and-Hold* ($+20{,}4\%$ em 2015). Além disso, observou-se que o crescimento do valor $Q$ médio estimado não correspondeu a uma melhora do desempenho econômico na validação.

Para corrigir essas limitações dentro do cronograma de execução da 3ª unidade, o novo projeto substitui barras intradiárias de um minuto por **séries de fechamento diário ao longo de mais de 20 anos** (entre 2002 e 2025), reduzindo o tempo de treinamento de dezenas de horas para poucos minutos por execução. Esse ganho de velocidade computacional viabiliza o uso sistemático de múltiplas sementes independentes, divisão cronológica estrita em três partições (Treino, Validação e Teste) e orçamentos idênticos de interação entre todas as famílias de algoritmos avaliadas.

---

## 2. Objetivos e Hipóteses Experimentais

O projeto tem como **objetivo geral** avaliar e comparar empiricamente métodos de Aprendizado por Reforço Profundo baseados em valor, baseados em gradiente de política puro e baseados em arquitetura Ator-Crítico na tarefa de alocação dinâmica de capital entre Brasil e Estados Unidos, considerando custos de transação, variação cambial e perda de poder de compra pela inflação.

### 2.1. Objetivos Específicos

Para cumprir o objetivo geral com rigor experimental, o trabalho estrutura-se em cinco metas operacionais:

* **Modelagem multimoeda em Gymnasium:** construir um ambiente customizado (`MultiCurrencyPortfolioEnv`) que represente simultaneamente ativos de renda variável e renda fixa nos EUA e no Brasil, reservas de caixa em USD e BRL, conversão cambial e taxas fixas de corretagem e câmbio.
* **Comparação controlada entre famílias de Deep RL:** confrontar **Double DQN** (*off-policy*, baseado em valor), **REINFORCE com *baseline* e bônus de entropia** (*on-policy*, Monte Carlo por gradiente de política) e **A2C — *Advantage Actor-Critic*** (*on-policy*, diferença temporal *n-step*) sob o mesmo orçamento de passos ambientais e múltiplas sementes independentes.
* **Avaliação econômica em duas moedas e termos reais:** mensurar o desempenho fora da amostra não apenas pelo retorno nominal em BRL e USD, mas também pelo **retorno real descontado pela inflação acumulada** (IPCA no Brasil e CPI nos EUA), confrontando os agentes com estratégias passivas *Buy-and-Hold*.
* **Análise de custo computacional e estabilidade:** quantificar o tempo de relógio (*wall-clock time*), a taxa de processamento em passos por segundo, o passo de convergência para o melhor *checkpoint* na validação, o desvio padrão entre sementes, o *Maximum Drawdown* e o impacto das taxas sobre o número de operações (*turnover*).
* **Estudo de ablação com sinais de tendência:** investigar se a inclusão de desvios causais de médias móveis trimestrais no vetor de estado reduz o giro excessivo e melhora o retorno líquido após taxas no conjunto de teste independente.

### 2.2. Hipóteses Orientadoras

O protocolo experimental foi desenhado para testar quatro hipóteses explícitas:

* **H1 (Estabilidade entre famílias):** O algoritmo **A2C**, ao combinar o estimador de vantagem por diferença temporal com redução de variância via crítico, deve apresentar menor variabilidade entre sementes e convergência mais estável na validação do que o **REINFORCE** (sujeito à alta variância dos retornos completos de Monte Carlo) e menor oscilação entre *checkpoints* finais e melhores *checkpoints* do que o **Double DQN**.
* **H2 (Impacto das taxas e do câmbio no giro da carteira):** Políticas com alta frequência de operações e conversões cambiais (penalizadas em $0{,}1\%$ nos ativos e $1{,}1\%$ no câmbio) tendem a degradar o retorno líquido fora da amostra em comparação com políticas mais seletivas.
* **H3 (Generalização *out-of-sample* frente a *baselines* passivos):** Ganhos obtidos no bloco de treino ou na seleção de *checkpoints* em validação não garantem superação consistente de estratégias passivas (*Buy-and-Hold* em renda fixa ou carteira diversificada) no bloco independente de teste, especialmente após descontar taxas e inflação.
* **H4 (Efeito dos desvios de médias móveis):** Fornecer desvios percentuais e nominais em relação a médias móveis causais de 63 pregões (aproximadamente um trimestre) permite ao agente distinguir ruído diário de tendências sustentadas, reduzindo operações desnecessárias e atenuando o *drawdown*.

---

## 3. Modelagem Formal do Problema como MDP Multimoeda

O problema de gerenciamento de carteira é formulado como um Processo de Decisão de Markov (MDP) episódico $(S, A, R, \gamma)$ implementado sobre a interface padrão do Gymnasium, adaptando a representação relativa de preços proposta no Capítulo 10 de *Deep Reinforcement Learning Hands-On*.

### 3.1. Universo de Ativos, Moedas e Séries Macroeconômicas

Em cada instante discreto $t$ (correspondente a um dia útil do calendário unificado Brasil–EUA), o ambiente acompanha quatro ativos negociáveis, duas reservas de caixa, a taxa de câmbio e os índices de inflação das duas economias:

| Componente | Símbolo no Ambiente | Série de Referência | Papel na Carteira |
| :--- | :--- | :--- | :--- |
| Renda Variável EUA | `rv_usd` | `SPY` (*Adj Close*) | Exposição acionária ao mercado americano em USD |
| Renda Fixa EUA | `rf_usd` | `SHY` (*Adj Close*) | Exposição a títulos curtos do Tesouro americano em USD |
| Renda Variável Brasil | `rv_brl` | `PETR4.SA` ou `^BVSP` | Exposição acionária brasileira em BRL |
| Renda Fixa Brasil | `rf_brl` | `CDI` acumulado (base 100) | Remuneração diária da taxa básica brasileira em BRL |
| Câmbio | `fx_usd_brl` | `PTAX` (BRL por 1 USD) | Conversão entre caixa em USD e caixa em BRL |
| Inflação EUA | `inf_usd` | `CPIAUCNS` (mensal equivalente diária) | Deflator do poder de compra em USD |
| Inflação Brasil | `inf_brl` | `IPCA` (mensal equivalente diária) | Deflator do poder de compra em BRL |

### 3.2. Espaço de Estados (`spaces.Box`)

Seguindo a diretriz do Capítulo 10 de evitar preços nominais absolutos — cuja escala varia substancialmente ao longo de 20 anos —, o vetor de observação $s_t \in \mathbb{R}^{d}$ concatena variações relativas recentes de mercado e a composição atual da carteira:

1. **Janela móvel de mercado ($W \times 7$ entradas):** para os últimos $W = 10$ passos (`bars_count = 10`), registra a variação percentual diária dos quatro ativos ($P_{i,k}/P_{i,k-1} - 1$), a variação percentual do câmbio ($FX_k/FX_{k-1} - 1$) e as taxas de inflação periódicas dos EUA e do Brasil.
2. **Estado atual da carteira ($6$ entradas):** fração proporcional do patrimônio total (em USD, somando $1{,}0$) alocada em cada uma das seis posições possíveis: caixa em USD, renda variável EUA, renda fixa EUA, caixa em BRL convertido para USD, renda variável BR convertida para USD e renda fixa BR convertida para USD.
3. **Extensão opcional para ablação ($+7$ entradas):** quando o parâmetro `use_ma_features` está ativo, acrescenta ao vetor do passo atual os desvios em relação às médias móveis trimestrais dos quatro ativos, do câmbio e das duas taxas de inflação.

Na configuração padrão sem médias móveis, o espaço de observações possui **76 dimensões** ($7 \times 10 + 6$); com a extensão de médias móveis ativa, passa a ter **83 dimensões**.

### 3.3. Espaço de Ações Discretas (`spaces.Discrete(11)`)

Para que os três algoritmos comparados (Double DQN, REINFORCE e A2C) operem exatamente sobre a mesma interface de decisão sem exigir adaptação para ações contínuas, o ambiente define **11 ações discretas e mutuamente exclusivas** na enumeração `PortfolioActions`. Cada movimentação opera sobre uma fração fixa `trade_fraction` (padrão de $25\%$) do saldo disponível na origem:

| Índice | Ação (`PortfolioActions`) | Efeito Operacional | Taxa Aplicada |
| :---: | :--- | :--- | :--- |
| `0` | `HOLD` | Mantém todas as posições inalteradas | Nenhuma |
| `1` / `2` | `BUY_RV_USD` / `BUY_RF_USD` | Converte $25\%$ do caixa em USD para o ativo americano selecionado | `asset_fee` ($0{,}1\%$) |
| `3` / `4` | `SELL_RV_USD` / `SELL_RF_USD` | Liquida $25\%$ das cotas do ativo americano para o caixa em USD | `asset_fee` ($0{,}1\%$) |
| `5` / `6` | `BUY_RV_BRL` / `BUY_RF_BRL` | Converte $25\%$ do caixa em BRL para o ativo brasileiro selecionado | `asset_fee` ($0{,}1\%$) |
| `7` / `8` | `SELL_RV_BRL` / `SELL_RF_BRL` | Liquida $25\%$ das cotas do ativo brasileiro para o caixa em BRL | `asset_fee` ($0{,}1\%$) |
| `9` | `FX_USD_TO_BRL` | Converte $25\%$ do caixa em USD para caixa em BRL via `fx_usd_brl` | `fx_fee` ($1{,}1\%$) |
| `10` | `FX_BRL_TO_USD` | Converte $25\%$ do caixa em BRL para caixa em USD via $1 / \text{fx\_usd\_brl}$ | `fx_fee` ($1{,}1\%$) |

Quando o agente seleciona uma compra, venda ou operação cambial sem saldo relevante na origem ($\le 10^{-8}$), a operação é ignorada sem custo, preservando a integridade contábil da carteira.

### 3.4. Avaliação Patrimonial em Duas Moedas e Função de Recompensa

Em cada passo $t$, o patrimônio total atualizado é apurado simultaneamente em dólares e em reais pela conversão da parcela brasileira à taxa de câmbio vigente $FX_t$:

$$V^{\text{USD}}_t = C_{\text{USD}} + q^{\text{RV}}_{\text{USD}} P^{\text{RV}}_{\text{USD}, t} + q^{\text{RF}}_{\text{USD}} P^{\text{RF}}_{\text{USD}, t} + \frac{C_{\text{BRL}} + q^{\text{RV}}_{\text{BRL}} P^{\text{RV}}_{\text{BRL}, t} + q^{\text{RF}}_{\text{BRL}} P^{\text{RF}}_{\text{BRL}, t}}{FX_t}$$

$$V^{\text{BRL}}_t = V^{\text{USD}}_t \cdot FX_t$$

A recompensa escalar entregue ao agente a cada transição ($t \to t+1$) corresponde exclusivamente à variação percentual líquida do valor total atualizado da carteira na moeda de referência escolhida (`ref_currency`, padrão `"BRL"`), já descontadas as penalidades fixas aplicadas no instante da operação:

$$r_t = 100 \cdot \left(\frac{V^{\text{ref}}_{t+1}}{V^{\text{ref}}_t} - 1\right)$$

A multiplicação por $100$ expressa o retorno em pontos percentuais por passo, evitando gradientes numericamente diminutos e mantendo a recompensa densa a cada pregão, enquanto `info` registra passo a passo os valores em ambas as moedas (`value_brl` e `value_usd`), o total acumulado de operações (`trades_count`) e as taxas pagas em reais (`total_fees_brl`).

---

## 4. Metodologia Experimental e Protocolo de Avaliação

A metodologia experimental foi estruturada para garantir comparabilidade justa entre algoritmos distintos e validade estatística fora da amostra.

### 4.1. Divisão Cronológica Estrita

Para impedir vazamento de informação futura (*data leakage*) e corrigir a reutilização de dados observada na 2ª unidade, a série histórica consolidada é particionada em três blocos cronológicos contínuos e disjuntos:

* **Conjunto de Treino ($60\%$ iniciais):** utilizado exclusivamente para interação ambiental e atualização dos pesos das redes neurais, com episódios iniciando em deslocamentos aleatórios (`random_ofs_on_reset=True`, duração de `episode_steps=252` pregões, equivalente a um ano útil) para diversificar os regimes de mercado amostrados.
* **Conjunto de Validação ($20\%$ intermediários):** percorrido deterministicamente do início ao fim a cada `eval_every` passos de treino (padrão $5.000$ passos), com política gulosa ($\text{argmax}$), exclusivamente para monitorar a curva de aprendizado e selecionar o melhor *checkpoint* (`best`) segundo o retorno real em BRL.
* **Conjunto de Teste *Out-of-Sample* ($20\%$ finais):** mantido intocado durante todo o treinamento e seleção de modelos, servindo apenas para a avaliação final dos *checkpoints* `best` e `last` e dos *baselines* econômicos.

### 4.2. Algoritmos Comparados e *Baselines* Econômicos

O experimento compara três algoritmos estudados nas Aulas 18, 19, 25 e 26, cobrindo paradigmas distintos de aprendizado:

| Modelo / Estratégia | Paradigma | Atualização / Memória | Mecanismo Principal |
| :--- | :--- | :--- | :--- |
| **Double DQN** | Baseado em Valor (*off-policy*) | *Replay Buffer* ($50.000$ transições) + rede-alvo sincronizada | Desacopla seleção da ação (rede *online*) e avaliação do valor $Q$ (rede-alvo), reduzindo viés de superestimação |
| **REINFORCE + Baseline** | Gradiente de Política (*on-policy*) | Episódio completo (Monte Carlo), sem *replay buffer* | Atualiza a política $\pi(a \mid s)$ pelo retorno descontado $G_t$ subtraído da estimativa de valor $V(s)$, com bônus de entropia $H(\pi)$ |
| **A2C** | Ator-Crítico (*on-policy*) | *Bootstrap* em janela de $n=16$ passos, tronco compartilhado | Substitui o retorno completo de Monte Carlo por estimativa TD *n-step* na vantagem $A(s,a)$, trocando leve viés por forte redução de variância |
| **Buy-and-Hold** (4 variantes) | Referência econômica passiva | Estática (sem aprendizado) | Aloca o caixa inicial nos primeiros passos em Renda Fixa BR (`rf_brl`), Renda Variável BR (`rv_brl`), Renda Fixa EUA (`rf_usd`) ou carteira equiponderada (`equal_4`) e mantém (`HOLD`) |

### 4.3. Orçamento Controlado, Múltiplas Sementes e Métricas

Todos os agentes são treinados sob o **mesmo orçamento total de interações** (`--total_steps`, padrão $60.000$ passos, expansível para $100.000$ passos na rodada principal) e avaliados sobre múltiplas sementes independentes (por exemplo, `--seeds 42 43 44 45 46`). Para atender aos três eixos exigidos pelo tema do projeto, o protocolo registra e agrega em média e desvio padrão:

* **Resultado Final (em BRL e USD):** retorno nominal acumulado e **retorno real acumulado**, calculado pela deflação composta frente à inflação do período de teste via $R_{\text{real}} = (1 + R_{\text{nom}}) / \prod_t (1 + \pi_t) - 1$.
* **Custo de Treinamento:** tempo total de relógio (`wall_clock_sec`), velocidade de processamento (`steps_per_sec`), passo em que o melhor *checkpoint* foi atingido (`best_step`) e tempo até o melhor *checkpoint* (`time_to_best_sec`).
* **Estabilidade e Risco:** desvio padrão entre sementes no teste, divergência entre o melhor *checkpoint* (`best`) e o último (`last`), *Maximum Drawdown* em BRL e USD ($\min_t (V_t / \max_{k \le t} V_k - 1)$), número total de operações (`trades_count`) e taxas acumuladas em reais (`total_fees_brl`).

---

## 5. Documentação Técnica da Implementação

A implementação organiza-se em um pipeline modular de scripts Python localizados junto à pasta `data/`, separando coleta, pré-processamento, definição do ambiente e execução experimental.

### 5.1. Coleta das Séries Brutas e Pré-Processamento (`prepare_data.py`)

O script de coleta original baixa as séries do **Yahoo Finance** (`SPY`, `SHY`, `PETR4.SA` ou `^BVSP`), do **FRED** (`CPIAUCNS`, além de indicadores auxiliares como `VIXCLS`, `T10Y2Y` e `BAA10Y`) e do **Banco Central do Brasil** (`PTAX` código 1, `CDI` código 12 e `IPCA` código 433) entre `2002-10-01` e `2026-01-01`.

Em seguida, o módulo `prepare_data.py` consolida essas fontes no arquivo único `data/portfolio_dataset_aligned.csv` por meio das seguintes transformações:

* **Ativos americanos (`load_yahoo_series`):** prioriza a coluna `Adj Close` para incorporar dividendos e proventos ao retorno de `SPY` e `SHY`, ordenando por data e removendo eventuais duplicatas.
* **Renda fixa brasileira (`rf_brl`):** converte a taxa percentual diária do `CDI` em índice acumulado base 100 por produto composto de $(1 + \text{CDI}_t / 100)$.
* **Alinhamento de calendários (`prepare_dataset`):** constrói o índice de datas pela união dos pregões brasileiros e americanos e aplica preenchimento *forward-fill* (`ffill`) nos preços e na `PTAX` para lidar com feriados não coincidentes, descartando apenas o trecho inicial sem cobertura completa.
* **Conversão de inflação mensal para diária equivalente e proteção contra vazamento (`monthly_rate_to_daily`):** extrai a variação mensal do `CPIAUCNS` (via `pct_change()`) e converte o `IPCA` para decimal. Como os índices oficiais de inflação só são divulgados após o encerramento do mês de referência, aplica por padrão um **atraso de publicação de 1 mês** (`--inflation_lag_months 1`, via `shift(1)`) antes de mapear a série para os pregões, impedindo que o agente observe durante o mês corrente uma inflação que ainda não foi publicada (*look-ahead bias*). Em seguida, distribui cada taxa mensal defasada $m$ pelos $n$ dias úteis do respectivo mês via $(1 + m)^{1/n} - 1$, garantindo que a composição diária reproduza exatamente a taxa mensal sem inflar o acumulado.
* **Integração opcional de médias móveis (`--include_ma`):** lê os arquivos `*_medias_moveis.csv` gerados em `data/medias_moveis/`, extrai apenas as colunas de desvio (dividindo `_desvio_pct` por $100$ para manter compatibilidade de escala com os retornos decimais), aplica o mesmo atraso de `--inflation_lag_months` às séries mensais de inflação (`IPCA` e `CPIAUCNS`) e remove o período inicial de aquecimento (`NaN`).

### 5.2. Scripts Analíticos Auxiliares (`gerar_medias_moveis.py` e `gerar_retornos_reais.py`)

Dois scripts complementares de processamento econômico integram-se diretamente ao estudo:

* **`gerar_medias_moveis.py`:** detecta automaticamente a frequência de cada CSV em `data/` (63 observações para séries diárias, 13 semanas para semanais e 3 meses para mensais) e calcula médias móveis estritamente causais (`rolling(janela, min_periods=janela).mean()`). Para preços (`Adj Close`, `Close`) e `PTAX`, exporta o desvio percentual (`_desvio_pct`); para taxas e índices (`CDI`, `IPCA`, `CPIAUCNS`), exporta a diferença na unidade original (`_desvio_unidade_original`). Na utilização com o `IPCA`, recomenda-se atenção à validação `if meses.has_duplicates` antes do agrupamento mensal caso o CSV bruto contenha registros duplicados no mesmo mês.
* **`gerar_retornos_reais.py`:** consolida a avaliação econômica mensal entre `2002-12` e `2025-12`, convertendo os seis instrumentos (`petr4`, `cdi_bruto`, `caixa_brl`, `caixa_usd`, `spy`, `shy`) para BRL e USD via `PTAX` de fechamento mensal e deflacionando cada série pelo índice acumulado de `IPCA` (para BRL) e `CPIAUCNS` (para USD). Gera `inflacao_mensal.csv`, `retornos_reais_brl.csv` e `retornos_reais_usd.csv` em `data/retornos_reais/`, fornecendo séries de referência em base 100 real para confrontar os agentes no relatório. Como o cálculo acumulado usa `cumprod(skipna=False)`, caso o mês final ainda não tenha IPCA ou CPIAUCNS divulgado, o último registro dos CSVs de retorno real permanecerá vazio.

### 5.3. Ambiente Gymnasium (`multi_currency_portfolio_env.py`)

O módulo implementa a classe `MultiCurrencyPortfolioEnv(gym.Env)` e a função de apuração de métricas `compute_portfolio_metrics`.

* **Pré-computação em NumPy (`__init__`):** converte preços, câmbio, inflação e desvios opcionais em arrays `float32`, pré-computando a matriz de variações diárias `_market_features` para acelerar o laço de treinamento. Define `action_space = spaces.Discrete(11)` e `observation_space = spaces.Box(...)` com 76 ou 83 dimensões.
* **Execução contábil (`_buy_asset`, `_sell_asset`, `_execute_action`):** aplica `trade_fraction` sobre o saldo disponível, deduz `asset_fee` ($0{,}001$) ou `fx_fee` ($0{,}011$) antes de creditar o ativo ou moeda de destino, incrementa `_trades_count` e acumula o custo equivalente em reais em `_total_fees_brl`.
* **Ciclo `reset()` e `step()`:** em `reset()`, restaura os saldos iniciais (`initial_cash_brl = 10_000.0`, `initial_cash_usd = 0.0`) e posiciona o ponteiro no início da série ou em deslocamento aleatório no treino. Em `step()`, apura o valor de referência anterior, executa a ação escolhida, avança o índice temporal, recalcula os valores em USD e BRL e devolve `(obs, reward, terminated, False, info)`.
* **Métricas financeiras (`compute_portfolio_metrics`):** recebe as trajetórias completas de `value_brl` e `value_usd`, as séries de inflação do período avaliado, a contagem de operações e as taxas pagas, retornando retorno nominal e real nas duas moedas e o *Maximum Drawdown*.

### 5.4. Pipeline de Treinamento e Comparação (`train_compare_agents.py`)

O script principal orquestra o treinamento, a seleção de *checkpoints*, a avaliação fora da amostra e a exportação dos resultados, utilizando otimizador `Adam` com taxa de aprendizado `lr = 3e-4` e fator de desconto `gamma = 0.99` em todos os agentes:

* **Arquiteturas em PyTorch:** `QNetwork` (MLP com duas camadas ocultas de 128 neurônios e ativação ReLU) para o **Double DQN**, e `PolicyValueNetwork` (tronco compartilhado de duas camadas de 128 neurônios com ReLU e duas cabeças lineares independentes: `actor` para os *logits* das 11 ações e `critic` para $V(s)$) compartilhada por **REINFORCE** e **A2C**.
* **Treinadores (`train_double_dqn`, `train_reinforce_baseline`, `train_a2c`):**
  * `train_double_dqn` usa `ReplayBuffer(50_000)`, aquecimento de $1.000$ passos, `batch_size = 64`, decaimento linear de $\epsilon$ de $1{,}0$ a $0{,}05$ nos primeiros $80\%$ do orçamento, perda `smooth_l1_loss` com recorte de gradiente ($1{,}0$) e sincronização da rede-alvo a cada $1.000$ passos.
  * `train_reinforce_baseline` coleta episódios completos pela política estocástica `Categorical(logits=logits)`, calcula os retornos descontados $G_t$, normaliza as vantagens $G_t - V(s_t)$ e combina perda de política, perda quadrática do crítico (`value_coef = 0.5`) e bônus de entropia (`entropy_coef = 0.01`) com recorte de gradiente ($0{,}5$).
  * `train_a2c` realiza *rollouts* de $n = 16$ passos, aplica *bootstrap* do valor do próximo estado $V(s_{t+n})$ quando o episódio não termina e atualiza ator e crítico com a mesma estrutura de perda regularizada por entropia.
* **Avaliação e Saídas:** a cada `eval_every` passos (padrão $5.000$), avalia deterministicamente no conjunto de validação (`df_val`) e salva o melhor modelo (`*_best.pt`) segundo o critério econômico `real_return_brl_pct` — evitando a falha da 2ª unidade em que o aumento do valor $Q$ não refletia ganho real na validação. Ao fim do orçamento, salva também o modelo final (`*_last.pt`), avalia ambos os *checkpoints* no conjunto de teste (`df_test`) junto aos quatro *baselines* econômicos e grava quatro CSVs no diretório de saída: `validation_curves.csv`, `per_seed_test_metrics.csv`, `baselines_test_metrics.csv` e `summary_test_metrics.csv`.

---

## 6. Guia de Execução e Limitações Conhecidas

Para reproduzir integralmente o experimento principal e o estudo de ablação com médias móveis a partir do diretório dos scripts, a sequência operacional compreende quatro etapas (substituindo `<script_coleta>.py` pelo nome do script de download de séries brutas):

```bash
# 1. Coletar séries históricas brutas (EUA e Brasil)
python <script_coleta>.py SPY SHY PETR4.SA PTAX CDI IPCA CPIAUCNS

# 2. (Opcional para ablação) Gerar desvios causais de médias móveis trimestrais
python gerar_medias_moveis.py

# 3. Alinhar dados diários, CDI acumulado, inflação equivalente e desvios de médias móveis
python prepare_data.py --rv_brl PETR4.SA --include_ma

# 4. Executar comparação principal (sem médias móveis) e ablação (com médias móveis)
python train_compare_agents.py --data_csv ../data/portfolio_dataset_aligned.csv --total_steps 100000 --seeds 42 43 44 45 46 --output_dir results_sem_ma
python train_compare_agents.py --data_csv ../data/portfolio_dataset_aligned.csv --use_ma_features --total_steps 100000 --seeds 42 43 44 45 46 --output_dir results_com_ma
```

Caso se deseje validar o funcionamento do pipeline antes de baixar as séries reais, executar `python train_compare_agents.py` sem argumentos gera automaticamente uma série sintética de 20 anos ($5.040$ pregões) e executa todo o ciclo de treino, validação, teste e exportação dos CSVs.

### Limitações do Modelo Atual

Na interpretação dos resultados do relatório final e da apresentação em vídeo (limitada a 10 minutos), devem ser explicitadas quatro limitações estruturais da modelagem:

* **Taxas e impostos constantes:** as alíquotas `asset_fee` ($0{,}1\%$) e `fx_fee` ($1{,}1\%$) são fixas ao longo de todo o período de 20 anos, não capturando alterações históricas de IOF, emolumentos ou imposto de renda sobre ganho de capital por faixa de isenção.
* **Execução ao preço de fechamento sem *slippage*:** assume-se liquidez plena ao preço de fechamento diário para todas as ordens de fração fixa ($25\%$).
* **Discretização do espaço de ações:** o agente movimenta uma posição por passo em lotes de $25\%$, em vez de definir diretamente um vetor contínuo de pesos-alvo da carteira (como ocorreria em algoritmos contínuos fora da ementa, tais como DDPG, TD3 ou SAC).
* **Tratamento da inflação em frequência diária vs. avaliação real:** como IPCA e CPIAUCNS têm apuração mensal e divulgação defasada, a recompensa passo a passo do agente é mantida em **termos nominais** (variação do patrimônio atualizado em posse), evitando distorções diárias artificiais no sinal de aprendizado. Na entrada do modelo, a inflação recebe atraso de 1 mês (`--inflation_lag_months 1`) para proteger contra vazamento futuro e é convertida *pro-rata* por dias úteis ($(1 + m)^{1/n} - 1$), funcionando estritamente como indicador de regime macroeconômico e deflator acumulado no horizonte completo do conjunto de teste — enquanto a comparação econômica em termos reais mês a mês apoia-se diretamente nos índices mensais exatos gerados por `gerar_retornos_reais.py`.
