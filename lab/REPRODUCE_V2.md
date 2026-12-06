# Воспроизведение проверенной версии

Основная серия находится в `results_v2/`; её протокол записан до итоговых запусков. Старые `results/` и `Report_26_27.pdf` относятся к первому черновику и не обосновывают новые выводы.

## Окружение

Эксперимент выполнен на CPython 3.10.1, NumPy 1.26.4, SciPy 1.15.3, Matplotlib 3.10.8, pybind11 3.0.3, macOS ARM64. Полная версия Python и платформы сохранена в protocol.json. Стоимости и seeds воспроизводимы в этой среде; измеренное время будет зависеть от компьютера.

Установка из каталога `lab`:

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install -e ".[notebook]"
.venv/bin/python -m pip install numpy==1.26.4 scipy==1.15.3 matplotlib==3.10.8 pybind11==3.0.3
.venv/bin/python setup.py build_ext --inplace
```

На macOS при ошибочно выбранном Xcode CLI можно указать существующий Xcode:

```bash
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer .venv/bin/python setup.py build_ext --inplace
```

Расширения собираются под выбранный Python. Файл расширения для CPython 3.10 не загружается Python 3.12; переносить собранный `.so` между версиями не следует. Финальный ZIP содержит исходники, а не бинарные расширения.

## Проверка кода и сохранённых результатов

```bash
.venv/bin/python -m unittest discover -s checks -p 'check_*.py' -v
.venv/bin/python -m experiments.audit_revised
```

Аудит проверяет неизменность предоставленных прототипов и fitness, хеши зафиксированных исходников, исключение старых тестов и train из нового test, 2000 уникальных seeds, бюджет каждой строки, стоимость лучшей перестановки исходным Python DP, архивы QD и вычисление p-значений.

Дополнительный содержательный аудит от 6 декабря (независимый пересчёт статистики, ретроспективная проверка влияния стратификации и диагностика нулевых мутаций в первом повторе на каждой задаче):

```bash
.venv/bin/python checks/review_context.py --mutation --output checks/context-review.txt
```

Он сохраняет отдельный журнал и не меняет исходный протокол или результаты. Подробные замечания и границы интерпретации приведены в `ALGORITHM-REVIEW.md` в корне проекта.

## Повторное построение таблиц, графиков и PDF

```bash
.venv/bin/python -m experiments.revised analyze
.venv/bin/python checks/review_context.py --mutation --output checks/context-review.txt
.venv/bin/python report/make_revised_report.py
cd report
latexmk -pdf -interaction=nonstopmode -halt-on-error Report_revised.tex
```

Требуются LaTeX, русский babel, шрифты T2A, BibTeX, пакеты booktabs/tabularx/placeins и latexmk. Итог: `report/Report_revised.pdf`. Личные данные задаются в `report/identity.json`, например:

```json
{"name": "Нехаенко Павел", "group": "М4142"}
```

Если поле isu отсутствует или пустое, строка ИСУ не печатается. После изменения данных снова выполните генератор отчёта и latexmk.

## Повторный эксперимент с теми же зафиксированными параметрами

В отдельной копии проекта переименуйте `results_v2/runs.csv` и сохраните резервную копию `progress.json`, `archives.json`, `mutation_trace.csv`. Затем:

```bash
.venv/bin/python -m experiments.revised run
.venv/bin/python -m experiments.audit_revised
```

Команда run читает существующий protocol.json и проверяет хеши кода. Поэтому редактирование исходников после freeze требует нового протокола и новой серии, а не повторного использования прежней фиксации. Скрипт защищён от случайной перезаписи runs.csv.

## Полное повторение настройки и отбора test

В отдельной копии проекта переименуйте каталог `results_v2`, затем выполните:

```bash
.venv/bin/python -m experiments.revised tune
.venv/bin/python -m experiments.revised freeze
.venv/bin/python -m experiments.revised run
.venv/bin/python -m experiments.audit_revised
```

Настройка выполняет 540 запусков: четыре train-задачи, пять seeds и 27 конфигураций (включая прототипы и диагностическую ранговую EDA). Итоговая серия выполняет 2000 запусков: десять новых задач, десять методов, двадцать seeds. Все запуски используют ровно 100n оценок. Для фиксированного контроля интенсивность равна начальному параметру выбранного адаптивного метода.

## Что читать

- `CVRP/solvers.py`: неэлитический EA, отжиг, адаптация/контроль, ранговая EDA, QD, старый swap EA и gray-box.
- `CVRP/revised_solvers.py`: LehmerEDA и BlackBoxMixedEA, используемые в итоговом эксперименте.
- `CVRP/fast_routes.py`, `CVRP/cpp/split_trace.cpp`: ускорение внутреннего DP восстановления маршрутов с сохранением tie-break.
- `results_v2/tuning_plan.json`, `tuning_runs.csv`, `tuning_scores.csv`: сетка и результаты настройки.
- `results_v2/protocol.json`: фиксированные параметры, выборка, seeds, тест и SHA-256.
- `results_v2/runs.csv`: все итоговые оценки, времена и лучшие перестановки.
- `results_v2/archives.json`: все элиты QD по числу маршрутов, включая перестановки.
- `results_v2/per_instance.csv`, `comparisons.csv`: итоговые таблицы качества и статистики.
- `checks/all-checks.txt`: результат 20 автоматических проверок.
- В корне проекта `STEP-02-FOUNDATION.md` и `ALGORITHM-REVIEW.md`: пошаговый разбор и ссылки на страницы лекций.
