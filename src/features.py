"""Feature engineering for the NBA home-win prediction project.

Every feature describes information that was available BEFORE tip-off.
The key rule: any rolling / cumulative statistic for a team is computed on
that team's previous games only (``shift(1)`` before aggregating), so a
game's own box score can never leak into its own features.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"

# Warm-up seasons (1996-97 .. 1999-2000) are used only to initialise Elo and
# rolling windows; modelling starts with the 2000-01 season.
FIRST_LOADED_SEASON = 21996
FIRST_MODEL_SEASON = 22000
LAST_SEASON = 22022

BOX_STATS = ["pts", "fg_pct", "fg3_pct", "ft_pct", "reb", "ast", "tov", "stl", "blk"]
EXTRA_STATS = ["pts_paint", "pts_fb", "pts_2nd_chance"]  # from other_stats.csv
WINDOW = 10


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_games(raw_dir=RAW):
    """Regular-season games, 1996-97 through 2022-23, one row per game."""
    games = pd.read_csv(Path(raw_dir) / "game.csv", parse_dates=["game_date"])
    games = games[
        (games["season_type"] == "Regular Season")
        & (games["season_id"] >= FIRST_LOADED_SEASON)
        & (games["season_id"] <= LAST_SEASON)
    ].copy()
    games["home_win"] = (games["wl_home"] == "W").astype(int)
    return games.sort_values(["game_date", "game_id"]).reset_index(drop=True)


def load_other_stats(raw_dir=RAW):
    other = pd.read_csv(Path(raw_dir) / "other_stats.csv")
    return other.drop_duplicates("game_id")


def load_line_score(raw_dir=RAW):
    return pd.read_csv(Path(raw_dir) / "line_score.csv", parse_dates=["game_date_est"])


def align_line_score(games, line_score):
    """Quarter scores labelled by the HOME/AWAY teams in game.csv.

    Data-quality note: in line_score.csv the 'home' and 'away' labels are
    swapped relative to game.csv for ~47% of games (the points are identical
    once the sides are matched on team_id). We therefore match on team_id
    instead of trusting the labels. 40 duplicated game_ids are also dropped.
    """
    ls = line_score.drop_duplicates("game_id").set_index("game_id")
    g = games.set_index("game_id")
    ls = ls.loc[ls.index.intersection(g.index)]
    g = g.loc[ls.index]
    swapped = (ls["team_id_home"] != g["team_id_home"]).to_numpy()
    cols = [f"pts_qtr{i}" for i in range(1, 5)] + [f"pts_ot{i}" for i in range(1, 6)]
    out = pd.DataFrame(index=ls.index)
    for c in cols:
        h, a = ls[f"{c}_home"].to_numpy(), ls[f"{c}_away"].to_numpy()
        out[f"{c}_home"] = np.where(swapped, a, h)
        out[f"{c}_away"] = np.where(swapped, h, a)
    out["labels_swapped"] = swapped
    return out.reset_index()


def load_teams(raw_dir=RAW):
    return pd.read_csv(Path(raw_dir) / "team.csv")


# --------------------------------------------------------------------------- #
# Long (team-game) table
# --------------------------------------------------------------------------- #
def make_team_game_table(games, other_stats):
    """Reshape to one row per (team, game) with the team's and opponent's stats."""
    other = other_stats.set_index("game_id")
    frames = []
    for side, opp in (("home", "away"), ("away", "home")):
        df = pd.DataFrame({
            "game_id": games["game_id"],
            "game_date": games["game_date"],
            "season_id": games["season_id"],
            "team_id": games[f"team_id_{side}"],
            "is_home": int(side == "home"),
            "win": (games["wl_home"] == "W").astype(int) if side == "home"
                   else (games["wl_away"] == "W").astype(int),
            "opp_pts": games[f"pts_{opp}"],
        })
        for s in BOX_STATS:
            df[s] = games[f"{s}_{side}"]
        for s in EXTRA_STATS:
            df[s] = games["game_id"].map(other[f"{s}_{side}"])
        frames.append(df)
    tg = pd.concat(frames, ignore_index=True)
    tg["margin"] = tg["pts"] - tg["opp_pts"]
    return tg.sort_values(["team_id", "game_date", "game_id"]).reset_index(drop=True)


def add_rolling_features(tg, window=WINDOW):
    """Pre-game form features per team. Everything is shifted by one game."""
    g = tg.groupby("team_id", sort=False)
    out = tg.copy()

    roll_cols = BOX_STATS + EXTRA_STATS + ["opp_pts", "margin", "win"]
    for c in roll_cols:
        out[f"{c}_l{window}"] = g[c].transform(
            lambda s: s.shift(1).rolling(window, min_periods=3).mean()
        )

    # season-to-date record and number of games already played this season
    gs = out.groupby(["team_id", "season_id"], sort=False)
    out["games_played"] = gs.cumcount()
    out["season_win_pct"] = gs["win"].transform(lambda s: s.shift(1).expanding().mean())

    # rest days (capped so the off-season does not look like 100+ days of rest)
    out["rest_days"] = (
        g["game_date"].diff().dt.days.clip(upper=10).fillna(10)
    )
    out["back_to_back"] = (out["rest_days"] <= 1).astype(int)
    return out


# --------------------------------------------------------------------------- #
# Elo
# --------------------------------------------------------------------------- #
def compute_elo(games, k=20.0, home_adv=100.0, carryover=0.75, base=1500.0):
    """Pre-game Elo for both teams. Ratings regress toward 1500 each new season."""
    ratings, last_season = {}, {}
    elo_home, elo_away = [], []
    for row in games.itertuples(index=False):
        h, a, season = row.team_id_home, row.team_id_away, row.season_id
        for t in (h, a):
            if t not in ratings:
                ratings[t] = base
            elif last_season[t] != season:
                ratings[t] = base + carryover * (ratings[t] - base)
            last_season[t] = season
        rh, ra = ratings[h], ratings[a]
        elo_home.append(rh)
        elo_away.append(ra)
        expected_home = 1.0 / (1.0 + 10 ** (-(rh + home_adv - ra) / 400.0))
        margin = abs(row.pts_home - row.pts_away)
        winner_elo_diff = (rh + home_adv - ra) if row.home_win else (ra - rh - home_adv)
        mov_mult = ((margin + 3) ** 0.8) / (7.5 + 0.006 * winner_elo_diff)
        shift = k * mov_mult * (row.home_win - expected_home)
        ratings[h] = rh + shift
        ratings[a] = ra - shift
    return np.array(elo_home), np.array(elo_away)


# --------------------------------------------------------------------------- #
# Game-level modelling table
# --------------------------------------------------------------------------- #
def build_model_table(raw_dir=RAW):
    games = load_games(raw_dir)
    other = load_other_stats(raw_dir)
    teams = load_teams(raw_dir)

    tg = add_rolling_features(make_team_game_table(games, other))
    keep = (
        ["game_id", "team_id", "games_played", "season_win_pct", "rest_days", "back_to_back"]
        + [c for c in tg.columns if c.endswith(f"_l{WINDOW}")]
    )
    feats = tg[keep]

    home = feats.add_suffix("_home").rename(columns={"game_id_home": "game_id"})
    away = feats.add_suffix("_away").rename(columns={"game_id_away": "game_id"})
    df = (
        games[["game_id", "season_id", "game_date", "team_id_home", "team_id_away",
               "team_abbreviation_home", "team_abbreviation_away", "pts_home", "pts_away",
               "home_win"]]
        .merge(home, left_on=["game_id", "team_id_home"], right_on=["game_id", "team_id_home"])
        .merge(away, left_on=["game_id", "team_id_away"], right_on=["game_id", "team_id_away"])
    )

    elo_h, elo_a = compute_elo(games.set_index("game_id").loc[df["game_id"]].reset_index())
    df["elo_home"], df["elo_away"] = elo_h, elo_a

    # ---- difference features: home minus away ---------------------------------
    diff_stems = (
        [f"{c}_l{WINDOW}" for c in BOX_STATS + ["opp_pts", "margin", "win"]]
        + ["season_win_pct"]
    )
    for stem in diff_stems:
        df[f"{stem}_diff"] = df[f"{stem}_home"] - df[f"{stem}_away"]
    for c in EXTRA_STATS:
        stem = f"{c}_l{WINDOW}"
        df[f"{stem}_diff"] = df[f"{stem}_home"] - df[f"{stem}_away"]
    df["elo_diff"] = df["elo_home"] - df["elo_away"]
    df["rest_diff"] = df["rest_days_home"] - df["rest_days_away"]

    df = df[df["season_id"] >= FIRST_MODEL_SEASON].reset_index(drop=True)
    return df


# --------------------------------------------------------------------------- #
# Feature groups (used by the modelling notebook)
# --------------------------------------------------------------------------- #
ELO_FEATURES = ["elo_diff"]

CORE_FEATURES = (
    ["elo_diff", "season_win_pct_diff", "win_l10_diff", "margin_l10_diff",
     "pts_l10_diff", "opp_pts_l10_diff",
     "fg_pct_l10_diff", "fg3_pct_l10_diff", "ft_pct_l10_diff",
     "reb_l10_diff", "ast_l10_diff", "tov_l10_diff", "stl_l10_diff", "blk_l10_diff",
     "rest_days_home", "rest_days_away", "back_to_back_home", "back_to_back_away",
     "games_played_home", "games_played_away"]
)

EXTENDED_FEATURES = CORE_FEATURES + [
    "pts_paint_l10_diff", "pts_fb_l10_diff", "pts_2nd_chance_l10_diff"
]

if __name__ == "__main__":
    PROCESSED.mkdir(parents=True, exist_ok=True)
    table = build_model_table()
    table.to_csv(PROCESSED / "model_table.csv", index=False)
    print(table.shape)
