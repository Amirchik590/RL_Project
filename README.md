# SCoRe на MATH

Кодовая реализация алгоритма **SCoRe** из статьи *Training Language Models to Self-Correct via Reinforcement Learning* в ограниченном single-GPU setup.

## Что есть в репозитории

- `src/` — загрузка данных, prompts, reward, RL trainer, evaluation и analysis code
- `configs/` — YAML-конфиги для base eval, full SCoRe, абляций и scaling
- `scripts/` — готовые bash entry points
- `tests/` — тесты для prompts, answer parsing, metrics и rollout utilities

## Быстрый запуск

### 1. Установка

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Авторизация Hugging Face

Нужен доступ к `google/gemma-2-2b-it`.

```bash
hf auth login
```

### 3. Создание split

```bash
python -m src.data.make_math500_split --config configs/exp_eval_base.yaml
```

### 4. Оценка base model

```bash
python -m src.eval.evaluate_math --config configs/exp_eval_base.yaml
```

### 5. Полный SCoRe

```bash
python -m src.rl.trainer_stage1 --config configs/exp_full_score.yaml
python -m src.rl.trainer_stage2 --config configs/exp_full_score.yaml
```

### 6. Абляции

Без `Stage I`:

```bash
python -m src.rl.trainer_stage2 --config configs/exp_no_stage1.yaml
```

Без `reward shaping`:

```bash
python -m src.rl.trainer_stage1 --config configs/exp_no_reward_shaping.yaml
python -m src.rl.trainer_stage2 --config configs/exp_no_reward_shaping.yaml
```

### 7. Scaling experiment

```bash
python -m src.eval.inference_scaling --config configs/exp_scaling.yaml
```

## Готовые скрипты

Можно использовать готовые entry points:

```bash
bash scripts/run_base_eval.sh
bash scripts/run_full_score.sh
bash scripts/run_no_stage1.sh
bash scripts/run_no_reward_shaping.sh
bash scripts/run_scaling.sh
```

## Примечания

- По умолчанию используется `google/gemma-2-2b-it`
- QLoRA включается через соответствующие конфиги
- Все основные гиперпараметры вынесены в `configs/`
