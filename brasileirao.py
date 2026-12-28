"""Brasileirão Bayesian prediction model with a chained prior.

Team strengths do not start from zero: they start from a prior built from the
previous seasons (football-data.co.uk results, 2021-2026), where each season's
posterior becomes the next season's prior, shrunk towards the league average.
During the season the model is refit on the matches already played (Globo
Esporte JSON API) and the rest of the season is simulated with Monte Carlo.

Outputs:
    site/index.html                 -> published on GitHub Pages
    site/probabilities.csv          -> latest table (downloadable from the page)
    data/history/<dated>.csv        -> one snapshot per run, committed to the repo
    data/prior_<season>.json        -> chained prior, built once and committed
"""

import io
import json
import os
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pymc as pm
import pytensor.tensor as pt
import requests

SEASON = 2027
HISTORY = [2021, 2022, 2023, 2024, 2025, 2026]
N_ROUNDS = 38  # Brasileirão Série A: 20 clubs, 38 rounds, 380 matches
REQUEST_DELAY_SECONDS = 1.0
COMPETITION_UUID = "d1a37fa4-e948-43a6-ba53-ab24ab3a45b1"
HISTORY_URL = "https://www.football-data.co.uk/new/BRA.csv"
N_SIMS = 10_000
DRAWS = 2000
TUNE = 1000
CHAINS = 4
SEED = 42

# Chained prior settings (chosen in the 2025/2026 backtest)
SHRINK = 0.5
RETURNING_SD = 0.25
PROMOTED_SD = 0.35
FIRST_SEASON_SD = 1.0

# 2027 Série A clubs (CBF table), Globo Esporte "nome_popular" names
TEAMS = [
    "Athletico-PR", "Atlético-MG", "Bahia", "Corinthians", "Coritiba", "Cruzeiro",
    "Flamengo", "Fluminense", "Fortaleza", "Grêmio", "Juventude", "Mirassol",
    "Novorizontino", "Palmeiras", "Bragantino", "Santos", "São Paulo", "Vasco",
    "Vila Nova", "Vitória",
]

# football-data.co.uk name -> Globo Esporte name (only names that differ)
FD_TO_GE = {
    "Atletico-MG": "Atlético-MG", "Botafogo RJ": "Botafogo", "Ceara": "Ceará",
    "Chapecoense-SC": "Chapecoense", "Flamengo RJ": "Flamengo", "Gremio": "Grêmio",
    "Sao Paulo": "São Paulo", "Sport Recife": "Sport", "Vitoria": "Vitória",
    "Atletico GO": "Atlético-GO", "America MG": "América-MG", "Cuiaba": "Cuiabá",
    "Goias": "Goiás", "Avai": "Avaí", "Criciuma": "Criciúma",
}

SITE_DIR = "site"
DATA_DIR = "data"
HISTORY_DIR = os.path.join(DATA_DIR, "history")
PRIOR_PATH = os.path.join(DATA_DIR, f"prior_{SEASON}.json")
LOCAL_TZ = ZoneInfo("America/Sao_Paulo")

SCHEDULE_COLUMNS = ["season", "round", "date", "home_team", "away_team",
                    "home_score", "away_score"]

# (column, legend label, color, text color inside the bar)
CATEGORIES = [
    ("Champion (%)", "Campeão", "#2ecc71", "white"),
    ("Libertadores 2nd-6th (%)", "Libertadores", "#f1c40f", "black"),
    ("Sul-Americana 7th-12th (%)", "Sul-Americana", "#3498db", "white"),
    ("None 13th-16th (%)", "Nenhum", "#95a5a6", "black"),
    ("Relegation (%)", "Rebaixamento", "#e74c3c", "white"),
]


# --------------------------------------------------------------------------
# Data collection
# --------------------------------------------------------------------------
def fetch_round(round_number, season=SEASON):
    """Fetch a single round. Any non-200 answer (not published yet) -> empty frame."""
    url = (
        "https://api.globoesporte.globo.com/tabela/"
        f"{COMPETITION_UUID}/fase/fase-unica-campeonato-brasileiro-{season}/"
        f"rodada/{str(round_number).zfill(2)}/jogos/"
    )
    time.sleep(REQUEST_DELAY_SECONDS)
    response = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
    if response.status_code != 200:
        return pd.DataFrame(columns=SCHEDULE_COLUMNS)

    rows = []
    for match in response.json():
        teams = match.get("equipes", {})
        rows.append({
            "season": season,
            "round": round_number,
            "date": match.get("data_realizacao", ""),
            "home_team": teams.get("mandante", {}).get("nome_popular", "N/A"),
            "away_team": teams.get("visitante", {}).get("nome_popular", "N/A"),
            "home_score": match.get("placar_oficial_mandante"),
            "away_score": match.get("placar_oficial_visitante"),
        })
    return pd.DataFrame(rows, columns=SCHEDULE_COLUMNS)


def all_pairings(teams, season=SEASON):
    """Every home/away pairing (380 matches): used before the fixture is published."""
    return pd.DataFrame(
        [{"season": season, "round": np.nan, "date": pd.NaT, "home_team": h,
          "away_team": a, "home_score": np.nan, "away_score": np.nan}
         for h in teams for a in teams if h != a],
        columns=SCHEDULE_COLUMNS,
    )


def fetch_full_schedule(season=SEASON, n_rounds=N_ROUNDS):
    """Fetch every round; fall back to all pairings when nothing is published."""
    rounds = [fetch_round(r, season) for r in range(1, n_rounds + 1)]
    rounds = [r for r in rounds if not r.empty]
    schedule = pd.concat(rounds, ignore_index=True) if rounds else all_pairings(TEAMS, season)
    if not rounds:
        print("No fixture published yet: using all 380 home/away pairings.")

    schedule["date"] = pd.to_datetime(schedule["date"], errors="coerce")
    schedule["home_score"] = pd.to_numeric(schedule["home_score"]).astype("Int64")
    schedule["away_score"] = pd.to_numeric(schedule["away_score"]).astype("Int64")
    schedule = schedule.drop_duplicates(subset=["home_team", "away_team"], keep="first")

    unknown = sorted(set(schedule[["home_team", "away_team"]].values.ravel()) - set(TEAMS))
    assert not unknown, f"Team names not in TEAMS (fix TEAMS or FD_TO_GE): {unknown}"
    return schedule.reset_index(drop=True)


def load_history():
    """Historical seasons from football-data.co.uk, with Globo Esporte team names."""
    response = requests.get(HISTORY_URL, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
    response.raise_for_status()
    raw = pd.read_csv(io.StringIO(response.content.decode("utf-8-sig")))
    raw = raw.dropna(subset=["HG", "AG"]).copy()
    raw["season"] = raw["Season"].astype(str).str[:4].astype(int)
    raw["home_team"] = raw["Home"].replace(FD_TO_GE)
    raw["away_team"] = raw["Away"].replace(FD_TO_GE)
    raw["home_score"] = raw["HG"].astype(int)
    raw["away_score"] = raw["AG"].astype(int)

    history = {s: raw[raw["season"] == s].reset_index(drop=True) for s in HISTORY}
    for s, df in history.items():
        assert len(df) == 380, f"Season {s} has {len(df)} matches, expected 380."
    return history


# --------------------------------------------------------------------------
# Standings
# --------------------------------------------------------------------------
def build_standings(matches, teams):
    """Current table from played matches (vectorized)."""
    home = pd.DataFrame({
        "team": matches["home_team"],
        "GF": matches["home_score"],
        "GA": matches["away_score"],
    })
    away = pd.DataFrame({
        "team": matches["away_team"],
        "GF": matches["away_score"],
        "GA": matches["home_score"],
    })
    rows = pd.concat([home, away], ignore_index=True)
    rows["W"] = (rows["GF"] > rows["GA"]).astype(int)
    rows["D"] = (rows["GF"] == rows["GA"]).astype(int)
    rows["L"] = (rows["GF"] < rows["GA"]).astype(int)
    rows["P"] = 1

    table = (
        rows.groupby("team")[["P", "W", "D", "L", "GF", "GA"]].sum()
        .reindex(teams, fill_value=0)
    )
    table["GD"] = table["GF"] - table["GA"]
    table["Pts"] = table["W"] * 3 + table["D"]
    table = table.sort_values(["Pts", "W", "GD", "GF"], ascending=False)
    return table.rename_axis("team").reset_index()


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
def flat_prior(teams, sd):
    n = len(teams)
    return {
        "teams": list(teams),
        "source": ["flat"] * n,
        "att_mu": np.zeros(n), "att_sd": np.full(n, sd),
        "def_mu": np.zeros(n), "def_sd": np.full(n, sd),
        "home_mu": 0.0, "home_sd": 1.0,
        "int_mu": 0.0, "int_sd": 2.0,
    }


def draws_from_prior(prior, n_draws):
    """Used when no match has been played yet."""
    rng = np.random.default_rng(SEED)
    n = len(prior["teams"])
    att = rng.normal(prior["att_mu"], prior["att_sd"], size=(n_draws, n))
    dfn = rng.normal(prior["def_mu"], prior["def_sd"], size=(n_draws, n))
    return {
        "att": att - att.mean(axis=1, keepdims=True),
        "def": dfn - dfn.mean(axis=1, keepdims=True),
        "home": rng.normal(prior["home_mu"], prior["home_sd"], size=n_draws),
        "intercept": rng.normal(prior["int_mu"], prior["int_sd"], size=n_draws),
    }


def fit_model(matches, prior):
    """Bayesian Poisson model (attack/defense per team + home advantage) with the given prior.

    Returns posterior draws with centered strengths.
    """
    if len(matches) == 0:
        return draws_from_prior(prior, DRAWS * CHAINS)

    team_to_idx = {t: i for i, t in enumerate(prior["teams"])}
    home_idx = matches["home_team"].map(team_to_idx).to_numpy()
    away_idx = matches["away_team"].map(team_to_idx).to_numpy()
    n = len(prior["teams"])

    with pm.Model():
        att_offset = pm.ZeroSumNormal("att_offset", sigma=1.0, shape=n)
        def_offset = pm.ZeroSumNormal("def_offset", sigma=1.0, shape=n)
        atts_raw = prior["att_mu"] + prior["att_sd"] * att_offset
        defs_raw = prior["def_mu"] + prior["def_sd"] * def_offset
        atts = pm.Deterministic("atts", atts_raw - atts_raw.mean())
        defs = pm.Deterministic("defs", defs_raw - defs_raw.mean())
        home_adv = pm.Normal("home_adv", mu=prior["home_mu"], sigma=prior["home_sd"])
        intercept = pm.Normal("intercept", mu=prior["int_mu"], sigma=prior["int_sd"])

        home_theta = pt.exp(intercept + home_adv + atts[home_idx] - defs[away_idx])
        away_theta = pt.exp(intercept + atts[away_idx] - defs[home_idx])
        pm.Poisson("home_goals", mu=home_theta, observed=matches["home_score"].to_numpy())
        pm.Poisson("away_goals", mu=away_theta, observed=matches["away_score"].to_numpy())

        idata = pm.sample(
            draws=DRAWS,
            tune=TUNE,
            chains=CHAINS,
            nuts_sampler="numpyro",
            random_seed=SEED,
            progressbar=False,
        )

    post = idata.posterior
    return {
        "att": post["atts"].values.reshape(-1, n),
        "def": post["defs"].values.reshape(-1, n),
        "home": post["home_adv"].values.reshape(-1),
        "intercept": post["intercept"].values.reshape(-1),
    }


# --------------------------------------------------------------------------
# Chained prior
# --------------------------------------------------------------------------
def season_teams(df):
    return sorted(pd.unique(df[["home_team", "away_team"]].values.ravel()))


def season_strengths(draws, teams):
    """Posterior mean attack/defense of each team at the end of a season."""
    return {t: (float(draws["att"][:, i].mean()), float(draws["def"][:, i].mean()))
            for i, t in enumerate(teams)}


def newcomer_base(strengths, last_season, new_teams):
    """Average strength of teams with a single Série A season in the period that went down.
    Falls back to the teams relegated last season."""
    appearances = {}
    for s in sorted(strengths):
        for t in strengths[s]:
            appearances.setdefault(t, []).append(s)
    one_and_done = [strengths[ss[0]][t] for t, ss in appearances.items()
                    if len(ss) == 1 and t not in new_teams]
    if not one_and_done:
        one_and_done = [v for t, v in strengths[last_season].items() if t not in new_teams]
    return np.mean(one_and_done, axis=0), len(one_and_done)


def carry_over_prior(strengths, last_season, last_draws, new_teams, shrink):
    """Prior for the season after `last_season`.

    - Stayed:    shrink * strength at the end of last season.
    - New team:  shrink * average of one-and-done teams (newcomer value).
    - Returning: weight * old strength + (1 - weight) * newcomer value,
                 weight = shrink ** (seasons since its last Série A season).
    """
    newcomer_mean, n_ref = newcomer_base(strengths, last_season, new_teams)
    newcomer = shrink * newcomer_mean
    next_season = last_season + 1

    att_mu, def_mu, sd, source = [], [], [], []
    for t in new_teams:
        if t in strengths[last_season]:
            base = shrink * np.array(strengths[last_season][t])
            label, team_sd = "stayed", RETURNING_SD
        else:
            seasons_played = [s for s in sorted(strengths) if t in strengths[s]]
            team_sd = PROMOTED_SD
            if seasons_played:
                last = seasons_played[-1]
                weight = shrink ** (next_season - last)
                base = weight * np.array(strengths[last][t]) + (1 - weight) * newcomer
                label = f"returning (last in {last}, weight {weight:.2f})"
            else:
                base = newcomer
                label = f"new (mean of {n_ref} one-and-done teams)"
        att_mu.append(base[0])
        def_mu.append(base[1])
        sd.append(team_sd)
        source.append(label)

    att_mu, def_mu, sd = np.array(att_mu), np.array(def_mu), np.array(sd)
    return {
        "teams": list(new_teams),
        "source": source,
        "att_mu": att_mu - att_mu.mean(), "att_sd": sd,
        "def_mu": def_mu - def_mu.mean(), "def_sd": sd.copy(),
        "home_mu": float(last_draws["home"].mean()), "home_sd": 0.1,
        "int_mu": float(last_draws["intercept"].mean()), "int_sd": 0.2,
    }


def build_prior(history, next_teams, shrink=SHRINK):
    """Fit every historical season in order and return the prior for the next one."""
    seasons = sorted(history)
    prior = flat_prior(season_teams(history[seasons[0]]), FIRST_SEASON_SD)
    team_lists = [season_teams(history[s]) for s in seasons[1:]] + [list(next_teams)]
    strengths = {}
    for s, nxt_teams in zip(seasons, team_lists):
        print(f"Fitting {s} ({len(history[s])} matches) for the chained prior...")
        draws = fit_model(history[s], prior)
        strengths[s] = season_strengths(draws, prior["teams"])
        prior = carry_over_prior(strengths, s, draws, nxt_teams, shrink)
    return prior


def save_prior(prior, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in prior.items()},
                  f, indent=1, ensure_ascii=False)


def load_prior(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {k: (np.array(v) if k in ("att_mu", "att_sd", "def_mu", "def_sd") else v)
            for k, v in data.items()}


def get_prior():
    """Load the committed prior, or build it from the historical seasons on first run."""
    if not os.path.exists(PRIOR_PATH):
        os.makedirs(DATA_DIR, exist_ok=True)
        save_prior(build_prior(load_history(), TEAMS), PRIOR_PATH)
    prior = load_prior(PRIOR_PATH)
    assert prior["teams"] == TEAMS, f"{PRIOR_PATH} has a different team list: delete it to rebuild."
    return prior


# --------------------------------------------------------------------------
# Monte Carlo simulation
# --------------------------------------------------------------------------
def simulate_season(schedule, draws, team_to_idx, n_teams, n_sims=N_SIMS):
    """Simulate unplayed matches, keep real results, return position probabilities.

    Each simulated season uses one posterior draw, so the uncertainty about team
    strength (large before the season starts) is carried into the probabilities.
    """
    rng = np.random.default_rng(SEED)
    home_idx = schedule["home_team"].map(team_to_idx).to_numpy()
    away_idx = schedule["away_team"].map(team_to_idx).to_numpy()
    n_total = len(schedule)

    actual_home = schedule["home_score"].fillna(-1).to_numpy(dtype="int64")
    actual_away = schedule["away_score"].fillna(-1).to_numpy(dtype="int64")

    pick = rng.integers(0, len(draws["home"]), size=n_sims)
    att, dfn = draws["att"][pick], draws["def"][pick]
    intercept = draws["intercept"][pick][:, None]
    home_adv = draws["home"][pick][:, None]

    lam_home = np.exp(intercept + home_adv + att[:, home_idx] - dfn[:, away_idx])
    lam_away = np.exp(intercept + att[:, away_idx] - dfn[:, home_idx])

    goals_home = rng.poisson(lam_home)
    goals_away = rng.poisson(lam_away)
    goals_home = np.where(actual_home != -1, actual_home, goals_home)
    goals_away = np.where(actual_away != -1, actual_away, goals_away)

    home_win = goals_home > goals_away
    away_win = goals_away > goals_home
    draw = goals_home == goals_away
    points_home = 3 * home_win + draw
    points_away = 3 * away_win + draw
    gd_home = goals_home - goals_away

    m_home = np.zeros((n_teams, n_total))
    m_home[home_idx, np.arange(n_total)] = 1
    m_away = np.zeros((n_teams, n_total))
    m_away[away_idx, np.arange(n_total)] = 1

    total_points = points_home @ m_home.T + points_away @ m_away.T
    total_wins = home_win @ m_home.T + away_win @ m_away.T
    total_gd = gd_home @ m_home.T - gd_home @ m_away.T

    score = total_points * 1_000_000 + total_wins * 1000 + total_gd
    ranks = np.argsort(np.argsort(-score, axis=1), axis=1)  # 0 = champion

    return {
        "expected_points": total_points.mean(axis=0),
        "champion": (ranks == 0).mean(axis=0),
        "libertadores": ((ranks >= 1) & (ranks <= 5)).mean(axis=0),
        "sulamericana": ((ranks >= 6) & (ranks <= 11)).mean(axis=0),
        "none": ((ranks >= 12) & (ranks < n_teams - 4)).mean(axis=0),
        "relegation": (ranks >= n_teams - 4).mean(axis=0),
    }


def build_results_table(teams, probs):
    return pd.DataFrame({
        "Team": teams,
        "Expected points": probs["expected_points"].round(1),
        "Champion (%)": (probs["champion"] * 100).round(2),
        "Libertadores 2nd-6th (%)": (probs["libertadores"] * 100).round(2),
        "Sul-Americana 7th-12th (%)": (probs["sulamericana"] * 100).round(2),
        "None 13th-16th (%)": (probs["none"] * 100).round(2),
        "Relegation (%)": (probs["relegation"] * 100).round(2),
    }).sort_values("Expected points", ascending=False)


# --------------------------------------------------------------------------
# Interactive chart / page
# --------------------------------------------------------------------------
def build_figure(results_df, standings, n_played, n_total, updated_at):
    # Before the season: order by expected points. During it: current standings.
    order = standings["team"].tolist() if n_played > 0 else results_df["Team"].tolist()
    plot_df = results_df.set_index("Team").loc[order[::-1]]
    plot_df = plot_df.join(standings.set_index("team")[["Pts", "P"]])
    positions = {team: i + 1 for i, team in enumerate(order)}
    y_labels = [f"{positions[t]}º {t}" for t in plot_df.index]

    fig = go.Figure()
    for col, label, color, text_color in CATEGORIES:
        values = plot_df[col].to_numpy()
        fig.add_trace(go.Bar(
            name=label,
            y=y_labels,
            x=values,
            orientation="h",
            marker_color=color,
            text=[f"{v:.0f}%" if v >= 4 else "" for v in values],
            textposition="inside",
            insidetextanchor="middle",
            textfont={"color": text_color, "size": 11},
            customdata=np.stack([plot_df.index, plot_df["Pts"], plot_df["P"],
                                 plot_df["Expected points"]], axis=1),
            hovertemplate=(
                "<b>%{customdata[0]}</b> (%{customdata[1]} pts em %{customdata[2]} jogos, "
                "projeção %{customdata[3]} pts)"
                f"<br>{label}: <b>%{{x:.2f}}%</b><extra></extra>"
            ),
        ))

    subtitle = (
        f"Pré-temporada: força inicial dos times a partir das temporadas {HISTORY[0]}–{HISTORY[-1]}"
        if n_played == 0 else f"Com base nos {n_played} de {n_total} jogos realizados"
    )
    fig.update_layout(
        barmode="stack",
        title={
            "text": (
                f"<b>Brasileirão {SEASON} – Probabilidade de classificação final por time</b><br>"
                f"<sup>{subtitle} (atualizado em {updated_at})</sup>"
            ),
            "x": 0.5,
        },
        xaxis={"range": [0, 100], "title": "Probabilidade (%)", "ticksuffix": "%"},
        yaxis={"automargin": True},
        legend={"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.08,
                "traceorder": "normal"},
        height=max(600, 32 * len(plot_df) + 200),
        margin={"l": 20, "r": 20, "t": 90, "b": 60},
        plot_bgcolor="white",
        hoverlabel={"bgcolor": "white", "font_size": 13},
        uniformtext={"minsize": 8, "mode": "hide"},
    )
    return fig


def write_page(fig, path):
    chart_html = fig.to_html(full_html=False, include_plotlyjs="cdn",
                             config={"displaylogo": False, "responsive": True})
    page = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Brasileirão {SEASON} – Probabilidades</title>
<style>
  body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
         max-width: 1100px; margin: 0 auto; padding: 16px; color: #222; }}
  footer {{ font-size: 13px; color: #666; margin-top: 12px; }}
  a {{ color: #2471a3; }}
</style>
</head>
<body>
{chart_html}
<footer>
  Modelo bayesiano de Poisson (ataque/defesa por time + mando de campo) com prior encadeado:
  a força de cada time começa a temporada a partir das temporadas {HISTORY[0]}–{HISTORY[-1]}
  (shrink {SHRINK}). {N_SIMS:,} simulações de Monte Carlo do restante da temporada.
  <a href="probabilities.csv" download>Baixar tabela (CSV)</a>
</footer>
</body>
</html>
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def run(schedule, prior):
    now = datetime.now(LOCAL_TZ)

    played = schedule.dropna(subset=["home_score", "away_score"]).copy()
    played["home_score"] = played["home_score"].astype(int)
    played["away_score"] = played["away_score"].astype(int)
    print(f"Played matches: {len(played)} / {len(schedule)}")

    teams = prior["teams"]
    team_to_idx = {team: i for i, team in enumerate(teams)}
    n_teams = len(teams)

    standings = build_standings(played, teams)
    print(standings.to_string(index=False))

    draws = fit_model(played, prior)
    probs = simulate_season(schedule, draws, team_to_idx, n_teams)
    results_df = build_results_table(teams, probs)
    print(results_df.to_string(index=False))

    os.makedirs(SITE_DIR, exist_ok=True)
    os.makedirs(HISTORY_DIR, exist_ok=True)
    results_df.to_csv(os.path.join(SITE_DIR, "probabilities.csv"), index=False)
    results_df.to_csv(
        os.path.join(HISTORY_DIR, f"brasileirao_{SEASON}_probabilities_{now:%Y_%m_%d}.csv"),
        index=False,
    )

    fig = build_figure(results_df, standings, len(played), len(schedule),
                       now.strftime("%d/%m/%Y %H:%M"))
    write_page(fig, os.path.join(SITE_DIR, "index.html"))
    print(f"Page written to {os.path.join(SITE_DIR, 'index.html')}")


if __name__ == "__main__":
    prior = get_prior()
    print(f"Fetching Brasileirão {SEASON} schedule ({N_ROUNDS} rounds)...")
    run(fetch_full_schedule(), prior)
