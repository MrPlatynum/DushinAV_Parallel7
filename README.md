# Лабораторная работа № 7

## Параллельный метод прогонки для решения СЛАУ с трёхдиагональной матрицей

| Студент | Группа | Дисциплина |
|---|---|---|
| Душин Александр Владимирович | ПИН-м-о-26-1 | Параллельные вычисления |

Последовательный метод прогонки (вариант из лекции и оптимизированные варианты), параллельный метод прогонки
с редуцированной системой на процессе 0 и сравнение их по времени, ускорению и точности. Отчёт: [report.md](report.md).

## Установка

Windows (MPI ставится в виртуальное окружение пакетом Intel MPI `impi-rt` из `requirements-dev.txt`):

```bat
py -3.13 -m venv .venv
.venv\Scripts\pip install -r requirements.txt -r requirements-dev.txt
set PATH=%CD%\.venv\Library\bin;%CD%\.venv\Scripts;%PATH%
```

В PowerShell последняя строка выглядит так:

```powershell
$env:PATH = "$PWD\.venv\Library\bin;$PWD\.venv\Scripts;$env:PATH"
```

Linux / WSL2:

```bash
sudo apt install openmpi-bin libopenmpi-dev
python3 -m pip install -r requirements.txt -r requirements-dev.txt
```

## Запуск

Команды выполняются из каталога `lab7/`.

```bash
mpiexec -n 4 python src/tridiagonal_parallel.py
mpiexec -n 8 python src/tridiagonal_parallel.py --N 1000000
mpiexec -n 2 python src/tridiagonal_parallel.py --N 10000 --kind poisson
```

Программа создаёт на процессе 0 систему порядка `--N` (по умолчанию 100 000) с известным решением, рассылает
строки по процессам, решает её параллельной прогонкой и печатает время (всего и по фазам алгоритма) и
расхождение с последовательной прогонкой и с точным решением (ускорение честно измеряет `benchmark.py`); решение пишется в `--output`
(по умолчанию `Results_tridiagonal.dat`). `--kind random` — случайная матрица с диагональным преобладанием,
`--kind poisson` — матрица $(-1, 2, -1)$, `--seed` — зерно генератора. Нужно $N \ge 2P$: в каждом блоке должно
быть не меньше двух строк, иначе программа печатает ошибку и завершается.

| Файл | Что внутри |
|---|---|
| `src/tridiagonal.py` | генератор тестовых систем, последовательные прогонки `thomas_lecture`, `thomas`, `thomas_factor` + `thomas_solve` |
| `src/tridiagonal_parallel.py` | `distribute`, `parallel_tridiagonal_matrix_algorithm`, `gather_solution` и программа части 2 |

### Проверка

```bash
mpiexec -n 1 python scripts/check.py
mpiexec -n 3 python scripts/check.py
mpiexec -n 8 python scripts/check.py
```

`check.py` сравнивает последовательные версии с `numpy.linalg.solve` (N = 100, 1000, 10 000), проверяет рассылку
блоков и сравнивает параллельную прогонку с последовательной и с точным решением на обоих видах матриц, в том
числе на крайних $N = 2P$ и $N = 2P + 1$.

## Замеры (часть 3)

```bash
python scripts/benchmark.py
python scripts/analyze.py
```

`benchmark.py` (около 25 минут) запускает `mpiexec` на 1, 2, 4, 8 процессах для $N = 10^2 \ldots 10^7$ и пишет
сырые результаты в `report/raw/strong.json`; `analyze.py` строит графики `report/*.png` и таблицы `report/*.csv`.
Если `mpiexec` нет в `PATH`, путь к нему задаётся переменной `MPIEXEC`; списки процессов и размеров — переменными
`LAB7_PROCS` и `LAB7_SIZES` (например, `LAB7_SIZES=1e4,1e5`), имя файла результатов — `LAB7_OUTPUT`
(по умолчанию `strong`; при частичном прогоне лучше задать другое, чтобы не затереть основные данные).

## Проверки кода

```bash
flake8 src/ scripts/ --max-line-length=120 && black --check src/ scripts/ && mypy src/ scripts/ --ignore-missing-imports
```
