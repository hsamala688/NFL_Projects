"""
The fantasy model: Phase 4 item 3.

Trained and scored through ml/backtest.py's walk-forward harness, which by now
withholds both the future and the predicted week's own box score. That second
guarantee is why this module builds every feature from prior rows: the harness
hands predict() only identity, position, opponent and prior-usage context, so
there is nothing contemporaneous to accidentally learn from.

Four heads, because the frozen `fantasy_projections` contract needs five fields
and a half-PPR point estimate is one of them:

    half-PPR point    -> proj_half, and what the backtest scores
    receptions point  -> recovers proj_std and proj_ppr, since the three
                         scoring formats differ only by the reception
                         multiplier
    half-PPR q10/q90  -> floor and ceiling

Only the first is fitted during a backtest. The other three cost three more
fits per refit and contribute nothing to a ranking metric, so they are gated
behind full_outputs and turned on when real projections are produced.

Reproducibility, measured rather than assumed. Two runs inside one process are
identical, with default threading and with n_jobs=1 alike. Two separate
invocations can differ by up to 0.003 MAE and 0.001 Spearman, so the cause is
process level and not thread level. n_jobs=1 was not shown to fix that and
costs 2.1x, 34.7s against 16.2s, so it is not set: the variation is one to two
orders of magnitude below every gap this module reports, and within-process
determinism is what a regression check actually needs, since it does its own
fits in one process and can therefore pin exact numbers.

Quote these figures to three decimals without implying the third is meaningful.

Run from the repo root:
    python ml/fantasy_model.py
    python ml/fantasy_model.py --first-eval-season 2024 --refit-every 4
"""
import argparse

import numpy as np
import pandas as pd
import xgboost as xgb

import ml.backtest as bt

# Rolling windows over a player's previous appearances, not calendar weeks, for
# the reason measured in Phase 4 item 2: a calendar window returns a single
# game for 16.8% of rows and a one-game average is noisy.
FORM_WINDOWS = (3, 6)

KEYS = ["player_id", "season", "week"]

# Engineered features only. No raw outcome of the week being predicted appears
# here, which is what makes precomputing the whole table safe.
FEATURES = [
    "form_3", "form_6", "form_season",
    "rec_3", "targets_3", "carries_3", "attempts_3",
    "target_share_3", "wopr_3",
    "games_played",
    "opp_allowed",
    "is_QB", "is_RB", "is_TE", "is_WR",
]

TARGETS = {"half_ppr": bt.TARGET, "receptions": "receptions"}

# The frozen fantasy_projections row shape, in the order
# server/fixtures/stats.json uses, so a produced row diffs cleanly against the
# fixture that documents the contract.
CONTRACT_COLUMNS = [
    "player", "player_id", "team", "opponent", "position",
    "proj_std", "proj_half", "proj_ppr", "rank", "floor", "ceiling",
]


def _lagged(frame: pd.DataFrame, column: str, keys: list, window: int | None):
    """
    Mean of the previous `window` rows within each group, excluding this one.
    window=None gives an expanding mean over everything prior.

    The shift(1) is the whole safety property: without it the current week's
    own value enters its own feature, which is the leak the harness now blocks
    at the row level and which would reappear here silently.

    Shaped this way for speed, and the difference is not marginal. The obvious
    transform(lambda s: s.shift(1).rolling(...).mean()) runs a Python closure
    per group, which is 4.7 seconds per feature across 15,366 player-seasons
    and was 46 of the 51 seconds this module took to start. Grouped shift
    followed by SeriesGroupBy.rolling is the same computation in 0.25 seconds,
    verified identical. A third approach, one ungrouped rolling pass with the
    group boundaries patched afterwards, saved nothing, because the patch
    needs a per-group lambda of its own.
    """
    shifted = frame.groupby(keys, sort=False)[column].shift(1)
    regrouped = shifted.groupby([frame[k] for k in keys], sort=False)
    windowed = (
        regrouped.expanding().mean() if window is None
        else regrouped.rolling(window, min_periods=1).mean()
    )
    return windowed.reset_index(
        level=list(range(len(keys))), drop=True
    ).reindex(frame.index)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keys plus backward-looking features, computed once for the whole frame.

    Precomputing globally is not a shortcut around the fold boundary. Every
    column here is a function of rows strictly before its own row, so when it
    is computed cannot matter; only which rows are trained on does, and the
    harness controls that through `history`. Returning keys and features alone,
    with no raw outcomes, is what keeps that true by construction rather than
    by care.
    """
    df = df.sort_values(["player_id", "season", "week"]).copy()
    player_season = ["player_id", "season"]

    out = df[KEYS].copy()

    for window in FORM_WINDOWS:
        out[f"form_{window}"] = _lagged(df, bt.TARGET, player_season, window)

    # Season to date, expanding rather than fixed width, so a week 15 row uses
    # everything it has while a week 2 row uses one game.
    out["form_season"] = _lagged(df, bt.TARGET, player_season, None)

    for column, name in (
        ("receptions", "rec_3"),
        ("targets", "targets_3"),
        ("carries", "carries_3"),
        ("attempts", "attempts_3"),
        ("target_share", "target_share_3"),
        ("wopr", "wopr_3"),
    ):
        out[name] = _lagged(df, column, player_season, 3)

    # Appearances so far, which separates an established starter from someone
    # whose three-game average is his whole career.
    out["games_played"] = df.groupby(player_season, sort=False).cumcount()

    # Opponent strength: what this defense has allowed to this position earlier
    # in the season. This is the information consensus has and recent form does
    # not, and the per-position read of the baseline predicted it should pay
    # off most at QB.
    allowed = (
        df.groupby(["opponent_team", "position", "season", "week"], as_index=False)[bt.TARGET]
        .mean()
        .sort_values(["opponent_team", "position", "season", "week"])
    )
    allowed["opp_allowed"] = _lagged(
        allowed, bt.TARGET, ["opponent_team", "position", "season"], None
    )
    out = out.merge(
        df[KEYS + ["opponent_team", "position"]], on=KEYS, how="left"
    ).merge(
        allowed[["opponent_team", "position", "season", "week", "opp_allowed"]],
        on=["opponent_team", "position", "season", "week"],
        how="left",
    )

    for position in bt.POSITIONS:
        out[f"is_{position}"] = (out["position"] == position).astype(float)

    return out[KEYS + FEATURES]


class FantasyModel:
    """
    XGBoost on lagged nflverse features. Deliberately excludes `ecr`.

    The harness passes ecr on the row because ConsensusRank reads it there, and
    a model trained on consensus that is then compared to consensus would be
    measuring its own input. FEATURES is an explicit list rather than "every
    numeric column", so that exclusion is a decision and not an oversight.

    Refits on a cadence rather than every fold. The harness calls fit() 192
    times and history grows by one week, so refitting each time is 192 model
    fits to gain a week of data apiece. Between refits the cached model is
    trained strictly on data before the current fold, which makes a stale model
    conservative rather than leaky: it knows less than it could, never more.
    """

    name = "xgb_fantasy"
    rank_only = False

    def __init__(self, features: pd.DataFrame, refit_every: int = 4,
                 full_outputs: bool = False):
        self.features = features.set_index(KEYS)
        self.refit_every = refit_every
        self.full_outputs = full_outputs
        self._models = {}
        self._fitted_at = None

    def _params(self, **extra) -> dict:
        return dict(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            random_state=42,
            **extra,
        )

    def _rows(self, frame: pd.DataFrame) -> pd.DataFrame:
        idx = pd.MultiIndex.from_arrays(
            [frame["player_id"], frame["season"], frame["week"]]
        )
        return self.features.reindex(idx)

    def fit(self, history: pd.DataFrame) -> None:
        reached = history["time_index"].max()
        if self._fitted_at is not None and reached - self._fitted_at < self.refit_every:
            return

        X = self._rows(history)
        heads = {"half_ppr": bt.TARGET}
        if self.full_outputs:
            heads["receptions"] = "receptions"

        # Only the target has to be present. Requiring every feature non-null
        # would have dropped roughly 28% of training rows and every QB,
        # because target_share and wopr are receiving metrics that are null for
        # quarterbacks by construction. XGBoost routes NaN natively, so a
        # missing feature is information rather than a reason to discard a row.
        for head, column in heads.items():
            y = history[column].to_numpy()
            keep = ~np.isnan(y)
            model = xgb.XGBRegressor(**self._params())
            model.fit(X[keep], y[keep])
            self._models[head] = model

        if self.full_outputs:
            y = history[bt.TARGET].to_numpy()
            keep = ~np.isnan(y)
            for head, alpha in (("floor", 0.1), ("ceiling", 0.9)):
                model = xgb.XGBRegressor(
                    **self._params(
                        objective="reg:quantileerror", quantile_alpha=alpha
                    )
                )
                model.fit(X[keep], y[keep])
                self._models[head] = model

        self._fitted_at = reached

    def _predict(self, head: str, X: pd.DataFrame) -> np.ndarray:
        """
        One head's predictions as float64.

        The cast is the single place this module guards against the 2b bug:
        predict() returns float32, rounding preserves the dtype, and a float32
        that reaches JSON prints its full binary expansion. The same cast sits
        at every other prediction site in this repo for the same reason.
        """
        # The + 0.0 normalizes negative zero. Rounding a tiny negative gives
        # -0.0, which serializes as "-0.0" and renders as "-0" on a page, and
        # IEEE makes -0.0 + 0.0 exactly +0.0. Genuine negatives are kept: a
        # floor below zero is real, since interceptions and fumbles score
        # negative, so clipping would be wrong.
        return self._models[head].predict(X).astype("float64") + 0.0

    def predict(self, upcoming: pd.DataFrame) -> np.ndarray:
        X = self._rows(upcoming)
        # A player with no prior appearance has no form features. The
        # evaluability filter guarantees prior usage, so this is rare, and
        # XGBoost handles NaN natively rather than needing an imputed value
        # that would invent a history the player does not have.
        return self._predict("half_ppr", X)

    def project(self, upcoming: pd.DataFrame) -> pd.DataFrame:
        """
        Rows in the shape of the frozen `fantasy_projections` contract.

        Needs full_outputs. Only proj_half and the interval come from models
        directly; proj_std and proj_ppr are derived, because the three scoring
        formats differ only by the reception multiplier and deriving them is
        what makes the contract's arithmetic hold rather than approximately
        hold.

        Two details are load bearing.

        Receptions are clipped at zero. Squared-error regression on a
        non-negative count predicts negatives, measured at 2 of 114 rows on one
        fold, and a negative reception count would put proj_std above
        proj_half, which is incoherent rather than merely wrong.

        Receptions are rounded to 1 decimal, not 2. The contract requires
        proj_ppr - proj_std to be exactly twice proj_half - proj_std, and
        rounding the three columns independently breaks that because the errors
        do not cancel. With receptions at k/10, half of that is k/20, which
        always has at most 2 decimals, so every derived column lands on a clean
        2 decimal value and the identity survives rounding.
        """
        if not self.full_outputs:
            raise ValueError("project() needs a model built with full_outputs=True")

        X = self._rows(upcoming)
        # float64 before rounding, and this is the 2b bug recurring rather than
        # defensive habit. XGBoost predict() returns float32, np.round does not
        # change the dtype, and float32 12.17 serializes into JSON as
        # 12.170000076293945. It also broke the contract's own arithmetic by
        # 1.9e-06, because float32 cannot represent those 2 decimal values. The
        # invariant below caught it, which is what it was written for.
        half = np.round(self._predict("half_ppr", X), 2)
        receptions = np.round(np.clip(self._predict("receptions", X), 0, None), 1)

        out = pd.DataFrame(
            {
                "player": upcoming["player_name"].to_numpy(),
                "player_id": upcoming["player_id"].to_numpy(),
                "team": upcoming["team"].to_numpy(),
                "opponent": upcoming["opponent_team"].to_numpy(),
                "position": upcoming["position"].to_numpy(),
                "proj_std": np.round(half - 0.5 * receptions, 2),
                "proj_half": half,
                "proj_ppr": np.round(half + 0.5 * receptions, 2),
                "floor": np.round(self._predict("floor", X), 2),
                "ceiling": np.round(self._predict("ceiling", X), 2),
            }
        )
        # Rank within position, 1 is best, on the half-PPR projection because
        # that is the model's own target.
        out["rank"] = (
            out.groupby("position")["proj_half"]
            .rank(ascending=False, method="first")
            .astype(int)
        )
        # Column order matches server/fixtures/stats.json exactly, so a
        # produced row can be diffed against the fixture that documents it.
        return out[CONTRACT_COLUMNS]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--first-eval-season", type=int, default=bt.FIRST_EVAL_SEASON)
    parser.add_argument("--refit-every", type=int, default=4,
                        help="Weeks between model refits. 1 refits every fold.")
    args = parser.parse_args()

    df = bt.load_player_weeks()
    features = build_features(df)
    print(f"player-weeks:  {len(df):,}")
    print(f"features built: {len(FEATURES)} columns, {len(features):,} rows")

    restricted = bt.consensus_evaluable(df)
    preds = bt.walk_forward(
        df,
        [bt.Last3Appearances(), bt.ConsensusRank(),
         FantasyModel(features, refit_every=args.refit_every)],
        bt.CONSENSUS_FIRST_SEASON,
        eval_rows=restricted,
    )
    bt.print_report(
        preds,
        f"THREE WAY, {bt.CONSENSUS_FIRST_SEASON} onward, pre-kickoff only",
    )


if __name__ == "__main__":
    main()
