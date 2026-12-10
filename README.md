# Gêmeo digital cardíaco

Implementação do Trabalho de Conclusão "**Gêmeo digital cardíaco para detecção de arritmias em tempo real a partir
de sinais de eletrocardiograma com aprendizado profundo**". Leonardo Nunes Alves, Ciência da Computação, UNISC.
Orientação: Profa. Dra. Rejane Frozza.

O sistema classifica cada batimento do ECG (classes AAMI N, S, V, F, Q) com uma rede híbrida CNN 1D + BiLSTM +
atenção e combina essa saída a um **perfil estatístico individual do paciente** (divergência de Kullback-Leibler
sobre RR, largura do QRS e amplitude R). Um alerta só é emitido quando classificador e desvio do perfil concordam.
A hipótese é que isso reduz falsos positivos em relação a um classificador genérico. Taquicardia ventricular
(≥ 3 V consecutivos) gera alerta crítico imediato. O especialista confirma ou descarta alertas, e os descartes
realimentam o perfil.

> Ferramenta acadêmica de apoio à decisão. Não emite diagnóstico.

## Arquitetura

```
MIT-BIH (360 Hz) ─▶ simulador ──WebSocket──▶ servidor Python (FastAPI) ──WebSocket/REST──▶ dashboard (React)
                                             │
                                             └─ StreamingPipeline (uma por sessão)
                                                filtro causal → picos R → batimentos e features
                                                → classificador → perfil (KL × L) → regras de decisão → SQLite
```

A avaliação offline usa a mesma classe `StreamingPipeline` do servidor. Os detalhes de cada módulo, os contratos de
dados e o protocolo WebSocket estão em [`ARQUITETURA.md`](ARQUITETURA.md).

## Estrutura do repositório

| Caminho | Conteúdo |
|---|---|
| `src/cardiac_twin/` | pacote Python: sinal, modelo, perfil, decisão, engine, servidor, armazenamento, avaliação |
| `scripts/` | linhas de comando de cada etapa (ver [`scripts/README.md`](scripts/README.md)) |
| `dashboard/` | interface web em React + Vite + TypeScript (ver [`dashboard/README.md`](dashboard/README.md)) |
| `configs/default.yaml` | todos os parâmetros numéricos do sistema |
| `configs/experiments/` | variações do classificador usadas nos experimentos de treino |
| `tests/` | testes automatizados (pytest) |
| `data/` | MIT-BIH e conjuntos processados (gerados localmente, não versionados) |
| `artifacts/runs/` | um diretório por execução de treino ou avaliação (não versionado) |

## Requisitos

- Python 3.11 e [uv](https://docs.astral.sh/uv/)
- Node.js 20.19 ou superior (só para o dashboard)
- GPU opcional: o treino roda em CPU, mais devagar

## Instalação

```bash
uv sync --extra dev                       # GPU NVIDIA no Linux: acrescente --extra gpu-cuda
uv run python scripts/download_data.py    # MIT-BIH Arrhythmia Database (PhysioNet) em data/raw/mitdb
uv run python scripts/check_env.py        # confere Python, TensorFlow, GPU e os 48 registros
```

## Reprodução dos resultados

Cada comando grava um diretório novo em `artifacts/runs/<AAAAMMDD-HHMMSS>_<nome>/` com a config efetiva, o hash do
git, a seed, as métricas (JSON) e as figuras.

```bash
uv run python scripts/build_dataset.py                    # data/processed/{ds1,ds2}.npz
uv run python scripts/train.py                            # classificador (DS1-train, early stopping no DS1-val)
uv run python scripts/evaluate_classifier.py --run artifacts/runs/<treino>   # métricas por batimento em DS2
uv run python scripts/tune_profile.py --run artifacts/runs/<treino>          # k, janela e p(V) no DS1
uv run python scripts/tune_baseline.py --run artifacts/runs/<treino>         # limiar da configuração C no DS1
uv run python scripts/evaluate_system.py --run artifacts/runs/<treino>       # configurações A, B e C em DS2
```

As configurações comparadas em DS2 são:

- **A**: classificador isolado; todo batimento ≠ N gera alerta.
- **B**: classificador + perfil do paciente (proposta do trabalho).
- **C**: classificador isolado com limiar de confiança na probabilidade da classe.

Protocolo da avaliação: divisão interpaciente DS1/DS2 (De Chazal; O'Dwyer; Reilly, 2004); nenhum registro de DS2
entra em treino ou ajuste; realimentação desligada; os 5 min iniciais de cada registro (calibração do perfil) ficam
fora das métricas.

## Execução em tempo real

O servidor carrega o modelo indicado em `server.model_run`. Para usar um modelo treinado por você, crie um arquivo
com só a chave que muda (por exemplo `configs/local.yaml`):

```yaml
server:
  model_run: artifacts/runs/<treino>
```

e passe `--config configs/local.yaml` aos scripts. Depois:

```bash
uv run python scripts/run_server.py                      # http://127.0.0.1:8000
cd dashboard && npm install && npm run dev               # http://localhost:5173
```

No dashboard, escolha um registro, a configuração (com ou sem perfil) e a velocidade; o servidor inicia o
simulador. Para transmitir um registro pela linha de comando: `uv run python scripts/run_simulator.py --record 100`.

## Testes

```bash
uv run pytest -q                     # todos os testes
uv run pytest -q -m "not slow"       # sem os testes que leem a MIT-BIH ou treinam modelo
uv run ruff check . && uv run ruff format --check .
cd dashboard && npm test && npm run lint && npm run build
```

## Dados

MIT-BIH Arrhythmia Database (Moody; Mark, 2001), disponível no PhysioNet. Os registros com marcapasso (102, 104,
107, 217) ficam fora, conforme a recomendação AAMI. Os dados não são versionados: `scripts/download_data.py` os
baixa.
