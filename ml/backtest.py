"""
Walk-forward backtest harness for the fantasy model.

Built before any model, deliberately. A random train/test split over
player-weeks leaks the future: it trains on week 14 to predict week 3, and
produces a number that looks excellent and means nothing. Building the
evaluation first makes the honest path the easy path, because by the time a
model exists the only way to score it already respects time.

The split is walk-forward. For each evaluated week, a predictor is fit on
every player-week strictly before it and asked for that week alone, then the
window expands by one week and it refits. Training accumulates across seasons
rather than restarting, because that is what is genuinely available on a
Tuesday morning.

Run from the repo root:
    python ml/backtest.py
    python ml/backtest.py --first-eval-season 2020
"""
import argparse
from pathlib import Path

import duckdb
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "db" / "nfl.duckdb"

TARGET = "fpts_half_ppr"
POSITIONS = ("QB", "RB", "WR", "TE")

# A player-week is evaluated only if the player had an attempt, carry or target
# in the previous 3 weeks. This is a pre-kickoff filter, so it cannot leak:
# selecting on what a player actually scored is exactly the mistake the
# walk-forward split exists to prevent. It also matters for the metrics. A
# fifth of WR and TE rows are exactly 0.0, so scoring every row would make MAE
# partly a measure of predicting zeros, and rank correlation would be driven by
# separating non-players from players rather than ranking startable ones.
USAGE_LOOKBACK_WEEKS = 3

# Evaluation starts here; everything earlier is training history only. 1999 is
# the first season in the mart, so some burn-in is unavoidable.
FIRST_EVAL_SEASON = 2015

# The consensus table cannot start earlier: the weekly FantasyPros pages in the
# nflverse archive begin 2020-10-16, which is partway through 2020.
CONSENSUS_FIRST_SEASON = 2020

# Everything predict() is allowed to see. An allowlist rather than a denylist,
# because a column added to the mart later would otherwise silently become
# available.
#
# Dropping the target alone is not enough, and the gap is not a time leak so
# the walk-forward assertion never catches it. The mart row for the week being
# predicted carries that week's own box score, and half-PPR is a deterministic
# function of exactly those columns. A naive feature list of "everything except
# the target" scored MAE 0.2551 and within-week Spearman 0.9867 against
# consensus's 0.450 to 0.670, which is not a model, it is arithmetic on the
# answer. The harness withholds the future; this withholds the present.
#
# It costs a legitimate model nothing. Features have to be derived from
# history, and all a predictor needs from the row itself is who, where, when
# and against whom. ecr stays because ConsensusRank reads it off the row and it
# is verified pre-kickoff information, but a model must exclude it from its
# features or it beats consensus by consulting consensus.
PRE_KICKOFF_COLUMNS = [
    "player_id",
    "player_name",
    "position",
    "season",
    "week",
    "team",
    "opponent_team",
    "time_index",
    "prior_usage_weeks",
    "ecr",
    "pre_kickoff",
]


def load_player_weeks(db_path: Path = DB_PATH, con=None) -> pd.DataFrame:
    """
    Regular-season player-weeks, with the prior-usage count already computed.

    The window is RANGE, not ROWS, and that is not a style choice. A player
    absent from the mart in a week has no row for it, so his rows might be
    weeks 4, 6 and 7. ROWS BETWEEN 3 PRECEDING would span those three rows and
    reach back five calendar weeks. RANGE compares the week values themselves,
    which is the definition the filter is supposed to express.

    Partitioning by (player_id, season) also settles the season boundary, by
    refusing to let last December's usage qualify a September row: roles do not
    survive an offseason. It costs one week per season, not three. Week 1 has
    no preceding weeks and is never evaluable, but weeks 2 and 3 simply have
    fewer to count, and are evaluable at 68.6% and 75.8% against a steady state
    near 79% from week 4 on.

    The coalesce is load-bearing. SUM over an empty window returns NULL, not 0,
    so a player with a single week in a season had a NULL prior-usage count.
    The filter happened to behave because NaN > 0 is false, but a NULL standing
    in for a count propagates silently through anything that later touches it.
    """
    # An open connection can be handed in, and the publish path has to.
    # DuckDB refuses a second connection to the same file under a different
    # configuration, and serving.duckdb is opened there with external access
    # disabled, which this function must not assume: against nfl.duckdb the
    # views are parquet backed and need it.
    owns_connection = con is None
    if owns_connection:
        con = duckdb.connect(str(db_path), read_only=True)
    try:
        df = con.execute(
            f"""
            SELECT
                player_id,
                player_name,
                position,
                season,
                week,
                team,
                opponent_team,
                attempts, carries, targets, receptions,
                passing_yards, rushing_yards, receiving_yards,
                passing_tds, rushing_tds, receiving_tds,
                target_share, air_yards_share, wopr,
                {TARGET},
                coalesce(
                    sum(CASE WHEN attempts + carries + targets > 0 THEN 1 ELSE 0 END)
                        OVER (
                            PARTITION BY player_id, season
                            ORDER BY week
                            RANGE BETWEEN {USAGE_LOOKBACK_WEEKS} PRECEDING AND 1 PRECEDING
                        ),
                    0
                ) AS prior_usage_weeks
            FROM mart_player_week
            WHERE season_type = 'REG'
              AND position IN {POSITIONS}
            """
        ).df()
        # Consensus arrives as a column rather than through history, because
        # the rank for week N comes from the week N scrape, which is
        # information available before kickoff. ecr_weekly is unique on
        # (player_id, season, week) by construction, so this stays 1:1 and the
        # window above is unaffected.
        #
        # Optional on purpose. ECR exists for the consensus comparison and the
        # projection path never reads it, so requiring it here would make the
        # weekly job depend on a pull that only the backtest needs. Absent, the
        # merge below leaves ecr null and consensus_evaluable returns nothing,
        # which is the honest answer to "compare against consensus" when no
        # consensus data is present.
        has_ecr = con.execute(
            """
            SELECT count(*) FROM information_schema.tables
            WHERE table_name = 'ecr_weekly'
            """
        ).fetchone()[0]
        consensus = (
            con.execute(
                "SELECT player_id, season, week, ecr, pre_kickoff FROM ecr_weekly"
            ).df()
            if has_ecr
            else pd.DataFrame(
                {
                    "player_id": pd.Series(dtype="object"),
                    "season": pd.Series(dtype="int32"),
                    "week": pd.Series(dtype="int32"),
                    "ecr": pd.Series(dtype="float64"),
                    "pre_kickoff": pd.Series(dtype="boolean"),
                }
            )
        )
    finally:
        if owns_connection:
            con.close()
    df = df.merge(consensus, on=["player_id", "season", "week"], how="left")
    # Deterministic order, and this is not cosmetic. The query has no ORDER BY
    # and DuckDB parallelizes the scan, so row order varied between processes:
    # one run started at player 00-0000145 and the next at 00-0000166. Nothing
    # downstream reorders it before a model sees it, so XGBoost's subsample
    # drew a different subset each process and two fits of identical data with
    # an identical seed produced models differing by up to 1.08 fantasy points
    # per player. build_features sorts internally and so looked stable, which
    # is what made this hard to see.
    df = df.sort_values(["player_id", "season", "week"]).reset_index(drop=True)
    return add_time_index(df)


def add_time_index(df: pd.DataFrame) -> pd.DataFrame:
    """
    A dense integer ordering over the distinct (season, week) pairs present.

    Comparing (season, week) tuples row by row is awkward and an arithmetic
    encoding like season * 100 + week bakes in an assumption about how many
    weeks a season has. Ranking the pairs that actually exist assumes nothing
    and gives the harness a single column to cut on.
    """
    weeks = (
        df[["season", "week"]]
        .drop_duplicates()
        .sort_values(["season", "week"])
        .reset_index(drop=True)
    )
    weeks["time_index"] = weeks.index
    return df.merge(weeks, on=["season", "week"], how="left")


def evaluable(df: pd.DataFrame) -> pd.DataFrame:
    """The rows every predictor is scored on, identical for all of them."""
    return df[df["prior_usage_weeks"] > 0]


def consensus_evaluable(df: pd.DataFrame) -> pd.DataFrame:
    """
    The subset where consensus is a genuine forecast, for the second table.

    Two restrictions on top of the usage filter. The player-week has to carry
    an ECR at all, which covers about 81% of mart rows because FantasyPros
    ranks a slate of roughly 434 players rather than everyone in a box score.
    And pre_kickoff has to hold, because the scrapes are Friday dominant and
    7.11% of ECR rows ranked players whose own game had already started.

    Scoring consensus on rows the other predictors do not see, or the reverse,
    would break the harness's only real guarantee. So this defines a whole
    population and every predictor is re-scored on it, which is why the phase
    reports two tables instead of one blended number.
    """
    rows = evaluable(df)
    return rows[rows["ecr"].notna() & rows["pre_kickoff"].fillna(False)]


def walk_forward(
    df: pd.DataFrame,
    predictors: list,
    first_eval_season: int = FIRST_EVAL_SEASON,
    eval_rows: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Fit each predictor on the past, score it on one week, roll, and stack.

    Returns one row per (predictor, player_id, season, week) with the actual
    and the prediction, so the metrics step can group it any way it likes and
    every predictor is guaranteed to have been asked the same questions.

    eval_rows narrows what is scored, never what is trained on. History is
    always the full frame up to the fold, because restricting training to the
    rows a comparison happens to cover would handicap the baselines for no
    reason. Passing consensus_evaluable(df) is what produces the second table.
    """
    eval_rows = evaluable(df) if eval_rows is None else eval_rows
    eval_times = sorted(
        eval_rows.loc[eval_rows["season"] >= first_eval_season, "time_index"].unique()
    )
    if not eval_times:
        raise ValueError(f"no evaluable weeks at or after season {first_eval_season}")

    out = []
    for t in eval_times:
        history = df[df["time_index"] < t]
        upcoming = eval_rows[eval_rows["time_index"] == t]

        # The guarantee the whole harness exists to provide. Asserted every
        # fold rather than reasoned about once, because this is the failure
        # that does not announce itself: it just looks like a good model.
        assert history["time_index"].max() < upcoming["time_index"].min(), (
            f"leak at time_index {t}: history reaches "
            f"{history['time_index'].max()}"
        )

        # Selected, not merely documented. A predictor cannot read the answer
        # it is being asked for, nor the box score that determines it, if the
        # columns are not there. Indexing by the allowlist rather than dropping
        # the target also fails loudly if a name in it ever disappears.
        asked = upcoming[PRE_KICKOFF_COLUMNS]

        for predictor in predictors:
            predictor.fit(history)
            preds = predictor.predict(asked)
            out.append(
                pd.DataFrame(
                    {
                        "predictor": predictor.name,
                        "player_id": upcoming["player_id"].values,
                        "position": upcoming["position"].values,
                        "season": upcoming["season"].values,
                        "week": upcoming["week"].values,
                        "actual": upcoming[TARGET].values,
                        "predicted": preds,
                        # Carried with the data so the report cannot forget it.
                        # A rank has no MAE, and printing one anyway would be
                        # a confidently meaningless number.
                        "rank_only": getattr(predictor, "rank_only", False),
                    }
                )
            )
    return pd.concat(out, ignore_index=True)


class HistoryMean:
    """
    Predicts the mean of all history, per position. Not a baseline worth
    reporting, it exists to exercise the harness end to end.
    """

    name = "history_mean"

    def __init__(self):
        self._by_position = {}
        self._overall = 0.0

    def fit(self, history: pd.DataFrame) -> None:
        self._overall = history[TARGET].mean()
        self._by_position = history.groupby("position")[TARGET].mean().to_dict()

    def predict(self, upcoming: pd.DataFrame) -> pd.Series:
        return upcoming["position"].map(self._by_position).fillna(self._overall)


class Last3Appearances:
    """
    Predicts a player's mean half-PPR over his last 3 appearances this season.

    PLAN.md calls this baseline "last 3 weeks average", and the first version
    took that literally, averaging the three calendar weeks before the one
    being predicted. Measured through this harness on identical rows, that was
    worse at every position on both MAE and rank correlation, because the
    calendar window returns a single game for 16.8% of evaluated rows and a
    one-game average is noisy. Reaching back for three actual games is the
    stronger bar, and a baseline's job is to be the strongest simple thing so
    that a model has to earn its complexity. Picking the weaker of two equally
    simple baselines would not produce a wrong model, it would produce a
    flattering number, which is the one thing this phase is supposed to avoid.

    The filter in load_player_weeks stays calendar-based on purpose. It is
    asking a different question: not "what is this player's scoring level" but
    "is he fantasy-relevant right now", which genuinely is about recency.

    Weeks the player did not appear in are absent from the list rather than
    counted as zeros, so his form is judged on the games he played. A genuine
    0.0 is a different thing and is present, because he did play and did not
    score. Still bounded by the season: a week 10 prediction cannot reach into
    last December, since roles do not survive an offseason.

    Implemented through fit/predict rather than as a precomputed SQL window,
    although the window would have been provably backward-looking. The point is
    to make the harness carry a real predictor before the model arrives, which
    tests whether `history` is sufficient to compute what a predictor needs.
    """

    name = "last3_appearances"

    def __init__(self, games: int = 3):
        self.games = games
        self._by_player = {}
        self._ingested = None  # highest time_index already absorbed

    def fit(self, history: pd.DataFrame) -> None:
        """
        One week-ordered list of scores per (player_id, season), built
        incrementally.

        Rebuilding this index from scratch on every fold was 99% of a 68 second
        run: 192 folds each sorting and grouping a history growing toward
        140,000 rows. The harness itself accounted for 0.7 seconds of that, so
        there was nothing to gain there and it is left alone.

        Folds advance in time and history grows by exactly one week, so all but
        the first call has a handful of new rows to append. Appending is safe
        because a delta taken by time_index can only contain weeks later than
        anything already stored for a given player-season, which keeps each
        list in week order without re-sorting it.

        State across folds is the price, and state is where a leak could hide,
        so the guard is deliberately blunt: unless this call strictly extends
        the last one, the index is thrown away and rebuilt. A fresh run on a
        reused instance therefore cannot inherit the previous run's rows.
        """
        max_time = history["time_index"].max() if len(history) else None

        if max_time is None or self._ingested is None or max_time <= self._ingested:
            self._by_player = {}
            new_rows = history
        else:
            new_rows = history[history["time_index"] > self._ingested]

        if len(new_rows):
            ordered = new_rows.sort_values("week")
            for key, group in ordered.groupby(["player_id", "season"], sort=False):
                self._by_player.setdefault(key, []).extend(
                    zip(group["week"], group[TARGET])
                )
        self._ingested = max_time

    def predict(self, upcoming: pd.DataFrame) -> list:
        """
        Mean of the last `games` appearances strictly before the target week.

        `upcoming` has the target column dropped by the harness, so the only
        way to produce a number is from what fit() stored.
        """
        out = []
        for player_id, season, week in zip(
            upcoming["player_id"], upcoming["season"], upcoming["week"]
        ):
            appearances = self._by_player.get((player_id, season), [])
            prior = [score for w, score in appearances if w < week][-self.games:]

            # The evaluability filter guarantees at least one prior usage week,
            # and usage implies an appearance, so this cannot be empty.
            # Asserted rather than defaulted, because if the invariant ever
            # breaks a loud failure is worth more than a quietly wrong number.
            assert prior, (
                f"{player_id} {season} week {week}: no prior appearances, which "
                "the evaluability filter should have excluded"
            )
            out.append(sum(prior) / len(prior))
        return out


class ConsensusRank:
    """
    FantasyPros expert consensus rank, the baseline PLAN.md calls the one to
    beat. Hundreds of analysts aggregated, so this is the honest bar.

    It predicts nothing and fits nothing. The rank for week N comes from the
    week N scrape, which is information available before kickoff, so it rides
    in on the row being asked about rather than being derived from history.
    fit() is therefore a no-op that exists to satisfy the harness, which is
    itself worth noting: the interface accommodates a predictor that is really
    a lookup, without the harness needing to know the difference.

    predict returns the negated rank. Spearman only cares about monotonic
    order, and negating makes a better rank a higher score, matching the
    direction of the target so the correlation sign is comparable with
    everything else rather than inverted.

    rank_only because ECR carries no projected points anywhere in the source.
    There is no units-of-fantasy-points reading of a rank, so MAE is suppressed
    rather than computed.
    """

    name = "consensus_ecr"
    rank_only = True

    def fit(self, history: pd.DataFrame) -> None:
        pass

    def predict(self, upcoming: pd.DataFrame) -> pd.Series:
        ranks = upcoming["ecr"]
        # consensus_evaluable guarantees every scored row carries a rank, so a
        # gap here means the population and the predictor have diverged.
        assert ranks.notna().all(), (
            f"{int(ranks.isna().sum())} scored rows have no ECR; the "
            "evaluation population should have excluded them"
        )
        return -ranks


def metrics(preds: pd.DataFrame) -> pd.DataFrame:
    """
    MAE and mean within-week rank correlation, per predictor and position.

    Rank correlation is computed inside each (position, season, week) and then
    averaged over weeks, rather than pooled across every row of a position.
    Pooling would reward a predictor for knowing that week 12 outscored week 3
    league-wide, which is not the question. A fantasy decision ranks players
    against each other for one specific week, so that is the unit.

    A week contributes a correlation only if it has at least two rows and some
    spread in both columns; a predictor that emits one value for everyone has
    no ranking to score. The contributing week count is reported so that an
    average taken over fewer weeks is visible rather than quietly different.
    """
    rows = []
    for (name, position), group in preds.groupby(["predictor", "position"]):
        correlations = []
        for _, week_rows in group.groupby(["season", "week"]):
            if len(week_rows) < 2:
                continue
            r = week_rows["predicted"].corr(week_rows["actual"], method="spearman")
            if pd.notna(r):
                correlations.append(r)
        rank_only = bool(group["rank_only"].iloc[0])
        rows.append(
            {
                "predictor": name,
                "position": position,
                "n": len(group),
                # A rank has no units of fantasy points, so there is no MAE to
                # report. Left as NaN and rendered blank rather than filled
                # with an arithmetic result that would mean nothing.
                "mae": float("nan") if rank_only
                else (group["predicted"] - group["actual"]).abs().mean(),
                "spearman": sum(correlations) / len(correlations) if correlations else float("nan"),
                "weeks": len(correlations),
            }
        )
    return pd.DataFrame(rows).sort_values(["predictor", "position"])


def print_report(preds: pd.DataFrame, title: str) -> None:
    """One table. The phase prints two, over two populations, deliberately."""
    table = metrics(preds)
    rows_per = preds.groupby("predictor").size().iloc[0]
    print(f"\n{title}")
    print(
        f"  {rows_per:,} player-weeks per predictor, "
        f"seasons {preds['season'].min()} to {preds['season'].max()}\n"
    )
    print(f"{'predictor':<20}{'pos':<5}{'n':>8}{'MAE':>9}{'spearman':>11}{'weeks':>7}")
    for _, r in table.iterrows():
        mae = "        -" if pd.isna(r["mae"]) else f"{r['mae']:>9.3f}"
        print(
            f"{r['predictor']:<20}{r['position']:<5}{r['n']:>8,}"
            f"{mae}{r['spearman']:>11.3f}{r['weeks']:>7}"
        )
    print()
    for name, group in preds.groupby("predictor"):
        if bool(group["rank_only"].iloc[0]):
            print(f"{name:<20}overall MAE        -  (rank only, no projected points)")
        else:
            mae = (group["predicted"] - group["actual"]).abs().mean()
            print(f"{name:<20}overall MAE {mae:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument(
        "--first-eval-season",
        type=int,
        default=FIRST_EVAL_SEASON,
        help="First season to score. Earlier seasons are training history only.",
    )
    args = parser.parse_args()

    df = load_player_weeks()
    rows = evaluable(df)
    restricted = consensus_evaluable(df)
    print(f"player-weeks loaded:  {len(df):,}")
    print(f"evaluable:            {len(rows):,}")
    print(f"consensus-restricted: {len(restricted):,}")

    # Table one: the full span, where consensus does not reach.
    full = walk_forward(df, [Last3Appearances()], args.first_eval_season)
    print("\nno leak detected across any fold")
    print_report(full, f"FULL BACKTEST, {args.first_eval_season} onward")

    # Table two: only where consensus is a genuine forecast, with recent-form
    # re-scored on exactly those rows so the columns are comparable.
    preds = walk_forward(
        df,
        [Last3Appearances(), ConsensusRank()],
        CONSENSUS_FIRST_SEASON,
        eval_rows=restricted,
    )
    print_report(
        preds, f"CONSENSUS-RESTRICTED, {CONSENSUS_FIRST_SEASON} onward, pre-kickoff only"
    )


if __name__ == "__main__":
    main()
