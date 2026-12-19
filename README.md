# Ансамбли для регрессии

Случайный лес и градиентный бустинг используют `DecisionTreeRegressor` для базовых деревьев. Обучение ансамблей, вычисление RMSLE и сохранение обученных моделей реализованы в пакете `ensembles`.

## Запуск

Соберите образ и запустите оба сервиса из каталога репозитория.

```bash
docker compose build
docker compose up -d
```

- [Веб-интерфейс](http://localhost:8501) работает на порту 8501.
- [Документация API](http://localhost:8000/docs) работает на порту 8000.

Оба сервиса используют Python 3.11. Эксперименты хранятся в томе `ensemble-runs`. Остановить сервисы можно командой `docker compose down`.

## Работа в веб-интерфейсе

1. Выберите **start new**. Введите имя из латинских букв, цифр, дефисов и подчёркиваний. Выберите модель, число деревьев, глубину и число или долю признаков на разбиение.
2. Загрузите обучающий CSV с заголовком и выберите целевую колонку. Для King County это `price`. Цель должна быть числовой, конечной и неотрицательной. Сервис отбросит текстовые столбцы и оставит конечные числовые признаки.
3. Нажмите **Register Experiment**, обновите страницу и выберите эксперимент в списке. Нажмите **Train Model**. Сервис выделяет около 20% строк для контроля с фиксированным seed. Панель **Learning Curves** показывает RMSLE на обучении и контроле после каждого дерева.
4. В **Inference on your data** загрузите CSV с числовыми признаками, использованными при обучении. Порядок колонок может отличаться. Целевая колонка необязательна. Интерфейс покажет по одному прогнозу на строку.

![Кривые обучения бустинга на данных King County](docs/learning-curves.png)

UI задаёт для бустинга `learning_rate=0.1`. При регистрации через API можно передать другое значение в диапазоне `(0, 1]` и задать `max_depth: null` для деревьев без ограничения глубины.

## HTTP API

| Метод и путь | Назначение |
| --- | --- |
| `GET /existing_experiments/` | Список зарегистрированных экспериментов |
| `POST /experiments` | Multipart с JSON-строкой `config` и файлом `train_file` |
| `GET /experiment_config` | Параметры выбранного эксперимента |
| `GET /needs_training` | Доступность обученной модели |
| `POST /train` | Обучение с сохранением модели и кривых |
| `GET /convergence_history` | Массивы `train` и `val` |
| `POST /predict` | Multipart с файлом `test_file`, ответ с массивом `predictions` |

Для действий с выбранной моделью передайте параметр запроса `experiment_name`. Поля конфигурации и форматы ответов перечислены на странице Swagger UI.

## Эксперименты и отчёт

[Ноутбук experiments.ipynb](experiments.ipynb) содержит выполненные ячейки, таблицы и графики всех требуемых серий. В комплекте есть исходный CSV и полные результаты трёх повторов каждой конфигурации.

Данные взяты из [House Sales in King County, USA](https://www.kaggle.com/datasets/harlfoxem/housesalesprediction). Файл находится в data/kc_house_data.csv. Разбиение по уникальным ID предотвращает пересечение повторных продаж одного дома между обучением и контролем.

Для просмотра ноутбука подойдёт Jupyter в VS Code. Создайте окружение и установите зависимости.

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-notebook.txt
python -m ipykernel install --user --name ensembles --display-name "Python ensembles"
```

Выберите ядро **Python ensembles**. По умолчанию ноутбук читает приложенные измерения и проверяет хеш CSV. Чтобы пересчитать всё, задайте **RECOMPUTE = True** и выполните все ячейки. Три повтора используют seed 317, 318, 319. Время усредняется арифметически, в таблицах также показано стандартное отклонение.

Эксперименты можно запустить без Jupyter.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.run data/kc_house_data.csv experiments/results
python -m experiments.report
xelatex report.tex
xelatex report.tex
```

Командный скрипт продолжает прерванные измерения из *_raw.json. Для полностью нового прогона удалите только rf_raw.json и gb_raw.json из experiments/results либо используйте RECOMPUTE = True в ноутбуке. При изменении кода моделей, датасета или списка seed требуется новый прогон.

[Отчёт](report.pdf) подготовлен в LaTeX. В report.tex описаны постановка задачи, методы и метрики, все серии экспериментов, их ограничения и устройство сервиса. Таблицы создаются из CSV модулем experiments.report. Для сборки нужны XeLaTeX, fontspec, polyglossia, caption, needspace и шрифты DejaVu.

## Самопроверка

Из корня репозитория выполните команды.

```bash
python -m pytest -q
python - < tests/scripts/check_api.py
python tests/scripts/check_structure.py
python -m pip install flake8 pylint
python -m flake8 --max-line-length=120 ensembles experiments checks
python -m pylint --max-line-length=120 --disable=C0103,C0114,C0115 ensembles experiments checks
```

Файлы ui.py, tests и .github/workflows сохранены в исходном виде. Дополнительные проверки повторного обучения и сохранения модели после ранней остановки находятся в checks. Полная самопроверка из GitHub Actions дополнительно проверяет историю PR, публикацию образа и работу Docker.

## Публикация образа

Войдите в Docker Hub и замените `github-user` своим именем на GitHub в нижнем регистре.

```bash
export ENSEMBLES_IMAGE=docker.io/isorokin2718/ensembles:latest
docker compose build
docker push "$ENSEMBLES_IMAGE"
```

Имя образа по условию связано с именем GitHub, поэтому требуется пространство Docker Hub **isorokin2718**. Вход в Docker Hub выполните командой `docker login`. После публикации запустите workflow **Самопроверка решения** из вкладки Actions.

Для ручного запуска без Docker откройте два терминала из корня проекта с активным окружением.

```bash
python -m uvicorn ensembles.backend.app:app --host 127.0.0.1 --port 8000
```

Во втором терминале запустите интерфейс.

```bash
BASE_URL=http://localhost:8000 python -m streamlit run ui.py --server.port=8501
```
