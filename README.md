# Leekiller

Leekiller is a quantitative trading framework for backtesting and optimizing
trading strategies. It pairs a [Differential Evolution](https://en.wikipedia.org/wiki/Differential_evolution)
(DE) optimizer with a set of custom [Backtrader](https://www.backtrader.com/)
indicators, letting you search a strategy's parameter space for the
configuration that maximizes a chosen objective (e.g. win rate or ROI).

> The name is a nod to "韭菜" (leek) — retail traders who get harvested by the
> market. Leekiller is the tool that tries to flip the table.

## Features

- **Differential Evolution optimizer** — a parallelized, population-based
  global optimizer for tuning integer strategy parameters within bounded
  ranges.
- **Custom Backtrader indicators** — ready-to-use technical indicators:
  - `SuperTrend` — trend-following indicator built on Average True Range.
  - `TSV` — Time Segmented Volume.
- **Backtrader integration** — objective functions run full backtests through
  Backtrader's `Cerebro` engine with analyzers, sizers, and commission models.

## Project structure

```
leekiller/
├── leekiller/
│   ├── optimizer/
│   │   └── de.py                     # Differential Evolution base class (DE)
│   └── backtrader_plugin/
│       └── indicators/
│           ├── supertrend.py         # SuperTrend indicator
│           └── tsv.py                # Time Segmented Volume indicator
├── expt/
│   └── run_optimize_mutant.py        # Example optimization experiment
├── setup.py
├── LICENSE                           # Apache License 2.0
└── README.md
```

## Installation

Leekiller is a Python package. Install it (in editable mode for development)
from the repository root:

```bash
git clone https://github.com/leekiller/leekiller.git
cd leekiller
pip install -e .
```

### Dependencies

The framework depends on:

- [`numpy`](https://numpy.org/)
- [`pandas`](https://pandas.pydata.org/)
- [`backtrader`](https://www.backtrader.com/)

```bash
pip install numpy pandas backtrader
```

## Usage

### The DE optimizer

`leekiller.optimizer.DE` is an abstract base class that implements the
Differential Evolution loop (mutation, crossover, and selection). To use it,
subclass `DE` and implement two methods:

- `load_data()` — load market data into `self.dataframe`.
- `get_objective_value(control_params)` — run a backtest with the given
  parameters and return a `(objective_value, info)` tuple. The optimizer
  searches for parameters that **maximize** the objective value.

You also need to provide:

- `control_params` — a dict mapping each parameter name to its current
  value(s).
- `control_params_range` — a dict mapping each tunable parameter name to a
  `[min, max]` range.

A minimal sketch:

```python
from leekiller.optimizer import DE

class MyOptimizer(DE):
    def __init__(self):
        self.control_params = {"fast": [10], "slow": [30]}
        self.control_params_range = {"fast": [5, 50], "slow": [20, 200]}
        super().__init__()

    def load_data(self, data_path=None):
        self.dataframe = ...  # a pandas DataFrame of OHLCV data

    def get_objective_value(self, control_params):
        # run a backtest with control_params, return (score, info)
        return score, info

optimizer = MyOptimizer()
optimizer.load_data()
optimizer.run(itr=60, batch=8)
```

`run(itr, batch)` evolves the population for `itr` iterations, evaluating
`batch` candidates in parallel each step. Progress and the best parameters are
printed to stdout and checkpointed to `out.npz` / `out-op_control_param.npz`.

### Tunable DE hyperparameters

The `DE` constructor accepts:

| Parameter | Default | Description                                            |
| --------- | ------- | ------------------------------------------------------ |
| `mu`      | `0.5`   | Mutation factor.                                       |
| `xi`      | `0.9`   | Crossover rate.                                        |
| `c`       | `15`    | Population-size multiplier (population = `c × k`).      |

where `k` is the total number of tunable control parameters.

### Example experiment

[`expt/run_optimize_mutant.py`](expt/run_optimize_mutant.py) shows a complete
optimization run against a "Mutant" strategy (using EMA, MACD, and RSI
parameters). It loads BTC/USD data, runs randomized backtest sessions through
Backtrader, and uses the average session win rate as the objective value:

```bash
cd expt
python run_optimize_mutant.py
```

> Note: this example imports an external `mutant` package (the strategy model
> and Backtrader strategy) and expects market data at `../data/BTCUSD_latest.csv`.
> Provide your own strategy and data to adapt it.

### Using the indicators

The custom indicators plug directly into a Backtrader strategy:

```python
from leekiller.backtrader_plugin.indicators import SuperTrend, TSV

class MyStrategy(bt.Strategy):
    def __init__(self):
        self.supertrend = SuperTrend(period=10, multiplier=3)
        self.tsv = TSV(tsv_length=13, tsv_ma_length=7)
```

## License

Licensed under the [Apache License 2.0](LICENSE).
