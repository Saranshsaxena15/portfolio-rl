# Portfolio Strategy Simulator

Open the simulator from the project root by double-clicking:

```text
Open Portfolio Simulator.bat
```

Or run:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\open_portfolio_simulator.ps1
```

The launcher starts a local static server and opens:

```text
http://127.0.0.1:8765/frontend/index.html?v=simulator-20260520-4
```

The simulator reads frozen fair out-of-sample result files from:

```text
portfolio_rl/results/fair_oos/tables/
```

It does not make live predictions. It shows historical walk-forward,
net-of-cost performance for selected strategies and benchmarks.
