# scripts/

CLIs finas: só fazem parse de argumentos e chamam funções de `cardiac_twin`. Nenhuma lógica de negócio aqui.
Aceitam `--config` (padrão: `configs/default.yaml`), exceto `evaluate_classifier.py`, que usa a config gravada
no run de treino.

| Etapa | Script | Função |
|---|---|---|
| Ambiente | `download_data.py` | baixa a MIT-BIH para `data/raw/mitdb` |
| Ambiente | `check_env.py` | confere Python, TensorFlow, GPU (`--require-gpu`) e os 48 registros |
| Dados | `select_val_records.py` | sorteia o DS1-val (lê só DS1) e imprime o valor a fixar na config |
| Dados | `build_dataset.py` | gera `data/processed/{ds1,ds2}.npz` e `stats.json` |
| Classificador | `train.py` | treina o classificador (`--loss weighted_ce\|focal`) |
| Classificador | `summarize_runs.py` | tabela dos runs de treino no DS1-val (média ± dp por experimento) |
| Classificador | `evaluate_classifier.py` | métricas por batimento em DS2 |
| Perfil | `tune_profile.py` | ajusta `k`, janela e p(V) no DS1 |
| Perfil | `tune_baseline.py` | ajusta o limiar de probabilidade da configuração C no DS1 |
| Sistema | `evaluate_system.py` | replay do DS2: configurações A, B e C |
| Tempo real | `run_server.py` | sobe o servidor FastAPI em `:8000` |
| Tempo real | `run_simulator.py` | transmite um registro via WebSocket a 360 Hz |
