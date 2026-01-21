# CLEF 2026 FinMMEval - Team Tasks
> **Leader отсутствует до 28 января.** Следуйте инструкциям ниже.

---

## 🎯 Общая цель
Сгенерировать CoT reasoning и обучить модель за 1 неделю.

## 📊 Распределение

| Участник | Задача | Данные | Дедлайн |
|----------|--------|--------|---------|
| **Teammate A** | CoT: English + Hindi | 3,500 samples | 23 янв |
| **Teammate B** | CoT: Arabic + Greek + Spanish | 1,395 samples | 23 янв |
| **Teammate C** | Merge + Training | Финал | 25 янв |

---

# 👤 Teammate A: H100 GPU

## Задача
Сгенерировать CoT для English (2000) и Hindi (1500) через Qwen-72B.

## Setup
```bash
git clone <repo_url>
cd CLEF
pip install -r requirements.txt

# Проверить GPU
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

## Шаг 1: Тест Hindi (10 минут)
```bash
python scripts/test_hindi_quality.py --model local --samples 5 --local-model Qwen/Qwen2.5-72B-Instruct
```
**⚠️ Проверь:** Если Qwen переключается на английский — напиши в чат, Hindi пойдёт через API.

## Шаг 2: Генерация CoT
```bash
# English (2000 samples)
python scripts/gen_reasoning_local.py \
  --model Qwen/Qwen2.5-72B-Instruct \
  --file english.jsonl \
  --max-samples 2000 \
  --batch-size 4

# Hindi (1500 samples) — если тест прошёл
python scripts/gen_reasoning_local.py \
  --model Qwen/Qwen2.5-72B-Instruct \
  --file hindi.jsonl \
  --max-samples 1500 \
  --batch-size 4
```

## Выход
```
data/cot/english_cot.jsonl  (~2000 строк)
data/cot/hindi_cot.jsonl    (~1500 строк)
```

## Время: ~3-4 часа

## Чеклист
- [ ] Тест Hindi пройден
- [ ] `english_cot.jsonl` готов
- [ ] `hindi_cot.jsonl` готов
- [ ] Файлы загружены (Google Drive / Git)

---

# 👤 Teammate B: API (OpenAI/Gemini)

## Задача
Сгенерировать CoT для Arabic, Greek, Spanish через API.

## Setup
```bash
git clone <repo_url>
cd CLEF
pip install -r requirements.txt

# Установить API ключ
export OPENAI_API_KEY="sk-..."
# ИЛИ для Gemini:
export GOOGLE_API_KEY="AIza..."
```

## Запуск
```bash
# OpenAI (рекомендуется)
python scripts/gen_reasoning_openai.py --file arabic.jsonl
python scripts/gen_reasoning_openai.py --file greek.jsonl
python scripts/gen_reasoning_openai.py --file spanish.jsonl
```

## Альтернатива: Gemini
Если OpenAI недоступен, используй `gen_reasoning.py` с Gemini API.

## Выход
```
data/cot/arabic_cot.jsonl   (873 строки)
data/cot/greek_cot.jsonl    (288 строк)
data/cot/spanish_cot.jsonl  (234 строки)
```

## Время: ~1-2 часа

## Стоимость
- OpenAI GPT-4o-mini: ~$0.50-1.00
- Gemini Flash: ~$0.10-0.20

## Чеклист
- [ ] `arabic_cot.jsonl` готов
- [ ] `greek_cot.jsonl` готов
- [ ] `spanish_cot.jsonl` готов
- [ ] Файлы загружены

---

# 👤 Teammate C: Merge + Training

## Задача
Объединить данные и запустить Sequential Fine-Tuning.

## Prerequisites
- Все 5 файлов от Teammates A и B
- Доступ к H100 GPU

## Шаг 1: Проверка файлов
```bash
# Проверить что все файлы есть
ls -la data/cot/
# Ожидаем:
#   english_cot.jsonl  (~2000)
#   hindi_cot.jsonl    (~1500)  
#   arabic_cot.jsonl   (~873)
#   greek_cot.jsonl    (~288)
#   spanish_cot.jsonl  (~234)

# Подсчёт строк
wc -l data/cot/*.jsonl
```

## Шаг 2: Проверка формата (1 минута)
```bash
head -1 data/cot/english_cot.jsonl | python -m json.tool | grep -A5 '"output"'
```
Должно быть: `"Explanation: ... Answer: X"`

## Шаг 3: Sequential Training
```bash
python scripts/train_sequential.py \
  training.output_dir=./outputs \
  wandb.project=clef-finmmeval-2026
```

## Время: ~4-5 часов

## Выход
```
outputs/
├── stage_1/model/   (после English+Hindi)
├── stage_2/model/   (после Arabic+Greek+Spanish)
└── final/           (финальная модель)
```

## Чеклист
- [ ] Все 5 CoT файлов получены
- [ ] Формат проверен
- [ ] Stage 1 завершён
- [ ] Stage 2 завершён
- [ ] Финальная модель в `outputs/final/`
- [ ] Логи W&B сохранены

---

# � Контакты при проблемах

| Проблема | Решение |
|----------|---------|
| Скрипт упал | Просто перезапусти — есть checkpointing |
| Нет GPU памяти | Уменьши `--batch-size` до 2 или 1 |
| API ошибка 429 | Подожди 1 минуту и перезапусти |
| Странный CoT формат | Проверь `src/prompts.py` |

---

# 📅 Timeline

```
21 янв (пн): Старт генерации CoT
23 янв (ср): Все CoT готовы → передать Teammate C
25 янв (пт): Тренировка завершена
26-27 янв: Тестирование и валидация
28 янв (пн): Leader возвращается → ревью
```

---

## ✅ Критерии успеха
1. Все 5 `*_cot.jsonl` файлов сгенерированы
2. Формат: `Explanation: ... Answer: X`
3. Модель обучена 10 epochs (5+5 sequential)
4. Финальный checkpoint сохранён
