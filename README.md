# ⚽ Brasileirão 2027 — Bayesian Prediction Model

[![Update predictions](https://github.com/davescordova/brasileirao/actions/workflows/update.yml/badge.svg)](https://github.com/davescordova/brasileirao/actions/workflows/update.yml)
[![Live page](https://img.shields.io/badge/live-GitHub%20Pages-2ea44f?logo=github)](https://davescordova.github.io/brasileirao/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyMC](https://img.shields.io/badge/PyMC-Bayesian-1F77B4)](https://www.pymc.io/)
[![JAX](https://img.shields.io/badge/JAX%20%2B%20NumPyro-NUTS-A8B1FF)](https://num.pyro.ai/)
[![Plotly](https://img.shields.io/badge/Plotly-interactive-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/python/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Daily-updated probabilities of every club's final position in the **Campeonato Brasileiro Série A 2027**: title, Libertadores, Sul-Americana, mid-table and relegation.

👉 **[See the interactive chart](https://davescordova.github.io/brasileirao/)**. Hover over the bars to see the exact percentages.

---

## 📊 What it shows

| Category | Positions |
|---|---|
| 🏆 Champion | 1st |
| 🟡 Libertadores | 2nd – 6th |
| 🔵 Sul-Americana | 7th – 12th |
| ⚪ None | 13th – 16th |
| 🔻 Relegation | 17th – 20th |

## 🧠 How it works

1. **Data**: fetches every round of the season from the Globo Esporte JSON API. Before the fixture is published, all 380 home/away pairings are simulated.
2. **Chained prior**: team strengths do not start from zero. The 2021–2026 seasons ([football-data.co.uk](https://www.football-data.co.uk/brazil.php)) are fitted in order, and each season's posterior becomes the next season's prior, multiplied by `shrink = 0.5`.
   - Teams that stayed keep half of last season's strength.
   - Promoted clubs that played Série A earlier in the period reuse their old strength, weighted by `0.5 ** seasons away` and completed with the newcomer value.
   - Clubs new to the period get the average of the teams that had a single Série A season and went down.

   The prior is built once and saved in [`data/prior_2027.json`](data). Delete it to rebuild.
3. **Model**: Bayesian Poisson model with an attack and a defense strength per team plus a global home-advantage term, fitted with NUTS (PyMC + NumPyro) on the 2027 matches played so far, starting from the chained prior.
4. **Simulation**: 10,000 Monte Carlo simulations of the remaining fixtures, each one using a posterior draw. Real results are kept, and the tie-breakers are points, wins, then goal difference.
5. **Output**: an interactive Plotly page and a CSV with the probabilities.

## 🧪 Backtest

Walk-forward test on 2026 (each round predicted only with matches played before it; `shrink` chosen on 2025):

| Model | Log-loss | Brier | Accuracy |
|---|---|---|---|
| Chained prior (2021–2025, shrink 0.5) | **1.017** | **0.610** | **51.1%** |
| Current season only (previous model) | 1.054 | 0.633 | 46.8% |

The biggest gain is early in the season (rounds 1–10: 1.037 vs 1.121). For reference, the betting market's closing odds scored 0.975.

## 🤖 Automation

A [GitHub Actions workflow](.github/workflows/update.yml) runs every day at **02:39 (Brasília)**:

- runs `brasileirao.py`
- commits a dated snapshot to [`data/history/`](data/history) (and `data/prior_2027.json` on the first run)
- publishes `site/` to GitHub Pages


## 💻 Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python brasileirao.py
```

The page is written to `site/index.html` and the table to `site/probabilities.csv`.

## 📁 Structure

```
├── brasileirao.py              # data → model → simulation → page
├── requirements.txt
├── data/history/               # daily CSV snapshots
├── data/prior_2027.json        # chained prior (built on the first run)
└── .github/workflows/update.yml
```

## ⚠️ Disclaimer

The data comes from an unofficial endpoint, and the probabilities are model estimates, not certainties.

## 📄 License

[MIT](LICENSE) © 2026 Daves de Azevedo Cordova