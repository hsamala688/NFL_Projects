"""
Semantic layer for the NFL analyst agent.

Single source of truth for what the agent knows about the schema before it
writes a query. Authored as structured data, rendered to a prompt string by
render_for_prompt(). The structured form is also importable directly, so tools
and CI checks can pull the view whitelist or filter rules without re-typing
them.

Scope note: mart_qb_season, int_qb_plays, mart_player_week and
fantasy_projection are exposed. stg_pbp is intentionally not queryable. It
carries the full raw nflverse surface, which widens what the agent can get
wrong, and everything the agent needs is already present in the views below.

Ranges are documentation: observed min/max, taken by query rather than
SUMMARIZE, which overflows on mart_player_week's NaN share columns. Only a
column's meaning reaches the prompt, so a meaning must never name an end year.
"Data covers 1999 to 2025" once told the agent the 2026 season did not exist.

Columns marked in_prompt False are left out of the rendered prompt to keep it
small, since it is paid on every model call. They stay in COLUMNS, so queries
can use them and get_definition still finds them.
"""

# Views the agent is allowed to read. query_marts rejects anything else.
QUERYABLE_VIEWS = ["mart_qb_season", "int_qb_plays", "mart_player_week", "fantasy_projection"]


# Column dictionary: view -> column -> metadata.
#   meaning: plain English
#   type: SQL/python type
#   range: observed min/max, documentation only (see the module docstring)
#   in_prompt: False keeps a column out of the rendered prompt (default True)
#   renamed_from: the raw nflverse column it was renamed from, where applicable
COLUMNS = {
    "mart_qb_season": {
        "season": {
            "meaning": "NFL season year, 1999 through the current season.",
            "type": "int",
            "range": "1999 to 2026",
        },
        "passer_player_id": {
            "meaning": "nflverse unique player id (GSIS id) for the quarterback.",
            "type": "string",
            "range": "one value per QB",
        },
        "passer_player_name": {
            "meaning": "Quarterback name, first initial plus last name (e.g. B.Nix).",
            "type": "string",
            "range": "one row per QB per season",
        },
        "team": {
            "meaning": "Possession team abbreviation for the QB-season (e.g. DEN). 32 distinct current abbreviations; nflreadpy normalizes all historical codes (e.g. SD to LAC, STL to LA, OAK to LV).",
            "type": "string",
            "range": "32 distinct current abbreviations (nflreadpy normalizes all historical codes to current ones, e.g. SD to LAC, STL to LA, OAK to LV)",
            "renamed_from": "possession_team",
        },
        "attempts": {
            "meaning": "Pass attempts in the QB-season. One attempt is one row in int_qb_plays.",
            "type": "int",
            "range": "100 to 733 (100 minimum enforced by construction)",
        },
        "completions": {
            "meaning": "Completed passes (attempts where is_complete = 1).",
            "type": "int",
            "range": "44 to 490",
        },
        "completion_pct": {
            "meaning": (
                "Raw completion percentage, completions / attempts times 100, one decimal. "
                "Misleading on its own because it ignores throw difficulty. This is the metric "
                "the project argues against using alone. For 'most accurate QB' style questions, "
                "prefer model_cpoe from the run_cpoe tool."
            ),
            "type": "float",
            "range": "38.6 to 74.4",
        },
        "avg_epa": {
            "meaning": "Mean Expected Points Added per play. The leaderboard is sorted by this descending.",
            "type": "float",
            "range": "-0.483 to 0.549",
        },
        "avg_air_yards": {
            "meaning": "Mean air yards per attempt. A rough proxy for how aggressive the throw diet is. Null for seasons before 2006 (air_yards was not charted).",
            "type": "float",
            "range": "5.1 to 12.9 (null for seasons before 2006; about 26% of QB-seasons are null)",
        },
        "avg_yac": {
            "meaning": "Mean yards after catch on completed passes only. Null for seasons before 2006.",
            "type": "float",
            "range": "-1.0 to 11.7 (null for seasons before 2006; about 24% of QB-seasons are null)",
        },
        "avg_cpoe": {
            "meaning": (
                "Mean of nflverse's BUILT-IN completion percentage over expected (the cpoe field). "
                "This is NOT the project's model_cpoe. It comes from nflfastR's own model, not the "
                "XGBoost model. See METRICS for the distinction and which tool produces which. "
                "Null for seasons before 2006 (cpoe was not charted)."
            ),
            "type": "float",
            "range": "-14.35 to 10.78 percentage points (null for seasons before 2006; about 26% of QB-seasons are null)",
        },
        "interceptions": {
            "meaning": "Total interceptions thrown in the QB-season.",
            "type": "int",
            "range": "0 to 30",
        },
        "total_wpa": {
            "meaning": "Sum of Win Probability Added across the QB's plays.",
            "type": "float",
            "range": "-2.783 to 7.359",
        },
    },
    "int_qb_plays": {
        "play_id": {
            "meaning": "Identifier of the play within its game. Sequential within a game, not unique across games.",
            "type": "int",
            "range": "54 to 5461 within a game",
        },
        "game_id": {
            "meaning": "Unique game identifier (e.g. 2025_01_DEN_SEA).",
            "type": "string",
            "range": "one value per game",
        },
        "season": {
            "meaning": "NFL season year, 1999 through the current season.",
            "type": "int",
            "range": "1999 to 2026",
        },
        "week": {
            "meaning": "Regular-season week.",
            "type": "int",
            "range": "1 to 18",
        },
        "possession_team": {
            "meaning": "Offense (passing) team abbreviation on the play. 32 distinct current abbreviations; nflreadpy normalizes all historical codes to current ones.",
            "type": "string",
            "range": "32 distinct current abbreviations (nflreadpy normalizes all historical codes to current ones)",
        },
        "passer_player_id": {
            "meaning": "nflverse unique player id (GSIS id) for the quarterback.",
            "type": "string",
            "range": "one value per QB",
        },
        "passer_player_name": {
            "meaning": "Quarterback name, first initial plus last name (e.g. B.Nix).",
            "type": "string",
            "range": "non-null by construction",
        },
        "down": {
            "meaning": "The down on which the pass was attempted.",
            "type": "int",
            "range": "1 to 4",
        },
        "yards_to_go": {
            "meaning": "Yards needed for a first down at the snap.",
            "type": "int",
            "range": "1 to 50",
            "renamed_from": "ydstogo",
        },
        "yards_from_endzone": {
            "meaning": "Distance to the opponent end zone at the snap (field position).",
            "type": "int",
            "range": "1 to 99",
            "renamed_from": "yardline_100",
        },
        "is_complete": {
            "meaning": "Completion label, 1 if the pass was caught else 0. The ML target.",
            "type": "int (0/1)",
            "range": "{0, 1}",
            "renamed_from": "complete_pass",
        },
        "is_interception": {
            "meaning": "1 if the pass was intercepted else 0.",
            "type": "int (0/1)",
            "range": "{0, 1}",
            "renamed_from": "interception",
        },
        "air_yards": {
            "meaning": "Yards the ball traveled in the air past the line of scrimmage. Dominant completion-probability feature. Null before 2006 (not charted); about 25% null overall.",
            "type": "float",
            "range": "-93 to 78 (mostly 0 to 50; large negatives are laterals or charting quirks; null before 2006, about 25% null overall)",
        },
        "yards_after_catch": {
            "meaning": "Yards gained after the catch. Null on non-completions, so it exists for about 65% of rows.",
            "type": "float",
            "range": "-72 to 91 on completions (about 53% null overall; higher rate because the column is absent before 2006)",
        },
        "yards_gained": {
            "meaning": "Total yards gained on the play.",
            "type": "float",
            "range": "-24 to 99",
        },
        "epa": {
            "meaning": "Expected Points Added on the play.",
            "type": "float",
            "range": "-13.15 to 8.93 per play",
        },
        "win_probability_added": {
            "meaning": "Change in win probability attributable to the play.",
            "type": "float",
            "range": "-1.0 to 1.0 per play",
            "renamed_from": "wpa",
        },
        "completion_pct_over_expected": {
            "meaning": (
                "nflverse's BUILT-IN per-play CPOE in percentage points (actual completion minus "
                "nflfastR's expected completion probability). This is the per-play source of avg_cpoe "
                "in the mart. It is NOT the project's model_cpoe. See METRICS. "
                "Null before 2006 (not charted); about 27% null overall."
            ),
            "type": "float",
            "range": "-92 to 85 per play (null before 2006, about 27% null overall)",
            "renamed_from": "cpoe",
        },
        "pass_location": {
            "meaning": "Side of the field targeted. One-hot encoded for the model into loc_left, loc_middle, loc_right. Null before 2006 (not charted); about 25% null overall.",
            "type": "string",
            "range": "{left, middle, right} (null before 2006, about 25% null overall)",
        },
        "score_differential": {
            "meaning": "Possession team score minus opponent score at the snap. Negative means trailing.",
            "type": "int",
            "range": "-59 to 59",
        },
        "game_seconds_remaining": {
            "meaning": "Seconds remaining in the game at the snap.",
            "type": "int",
            "range": "0 to 3600",
        },
        "shotgun": {
            "meaning": "1 if the play was run from shotgun formation else 0.",
            "type": "int (0/1)",
            "range": "{0, 1}",
        },
        "no_huddle": {
            "meaning": "1 if the play was run no-huddle else 0.",
            "type": "int (0/1)",
            "range": "{0, 1}",
        },
        "distance_bucket": {
            "meaning": "Derived grouping of yards_to_go: short (<= 3), medium (<= 7), long (> 7).",
            "type": "string",
            "range": "{short, medium, long}",
        },
    },
    "mart_player_week": {
        "player_id": {
            "meaning": "nflverse GSIS id (e.g. 00-0036442), the stable player key. Group and join on this, never on player_name.",
            "type": "string",
            "range": "one value per player",
        },
        "player_name": {
            "meaning": "Full display name (e.g. Ja'Marr Chase). Neither unique nor stable across seasons. mart_qb_season abbreviates instead (J.Burrow).",
            "type": "string",
            "range": "display only",
        },
        "position": {
            "meaning": "QB, RB, WR or TE. The mart holds only these four.",
            "type": "string",
            "range": "QB, RB, WR, TE",
        },
        "season": {
            "meaning": "NFL season year, 1999 through the current season.",
            "type": "int",
            "range": "1999 to 2026",
        },
        "week": {
            "meaning": "Week within the season. A week number alone does not say regular season or playoffs; season_type does.",
            "type": "int",
            "range": "1 to 22",
        },
        "season_type": {
            "meaning": "'REG' for the regular season, 'POST' for the playoffs.",
            "type": "string",
            "range": "REG, POST",
        },
        "game_id": {
            "meaning": "nflverse game id, season_week_away_home (e.g. 2026_12_WAS_ARI).",
            "type": "string",
            "range": "one value per game",
            "in_prompt": False,
        },
        "team": {
            "meaning": "The player's team abbreviation that week.",
            "type": "string",
            "range": "32 current abbreviations",
        },
        "opponent_team": {
            "meaning": "The opposing team's abbreviation that week.",
            "type": "string",
            "range": "32 current abbreviations",
        },
        "completions": {
            "meaning": "Completed passes that week.",
            "type": "int",
            "range": "0 to 47",
        },
        "attempts": {
            "meaning": "Pass attempts that week.",
            "type": "int",
            "range": "0 to 69",
        },
        "passing_yards": {
            "meaning": "Passing yards that week.",
            "type": "int",
            "range": "-7 to 527",
        },
        "passing_tds": {
            "meaning": "Passing touchdowns that week.",
            "type": "int",
            "range": "0 to 7",
        },
        "passing_interceptions": {
            "meaning": "Interceptions thrown that week.",
            "type": "int",
            "range": "0 to 7",
        },
        "sacks_suffered": {
            "meaning": "Times sacked that week.",
            "type": "int",
            "range": "0 to 12",
            "in_prompt": False,
        },
        "passing_air_yards": {
            "meaning": "Air yards on all pass attempts that week, complete or not.",
            "type": "int",
            "range": "-29 to 770",
            "in_prompt": False,
        },
        "passing_first_downs": {
            "meaning": "First downs gained by passing that week.",
            "type": "int",
            "range": "0 to 29",
            "in_prompt": False,
        },
        "passing_epa": {
            "meaning": "Expected points added on the player's dropbacks that week. Null when the player did not pass.",
            "type": "float",
            "range": "-36.8 to 36.3, null on 88% of rows",
            "in_prompt": False,
        },
        "passing_cpoe": {
            "meaning": "nflverse completion percentage over expectation for the week, in percentage points. Null when the player did not pass. Not the project's model_cpoe.",
            "type": "float",
            "range": "-89.5 to 77.1, null on 91% of rows",
            "in_prompt": False,
        },
        "carries": {
            "meaning": "Rushing attempts that week.",
            "type": "int",
            "range": "0 to 43",
        },
        "rushing_yards": {
            "meaning": "Rushing yards that week.",
            "type": "int",
            "range": "-34 to 296",
        },
        "rushing_tds": {
            "meaning": "Rushing touchdowns that week.",
            "type": "int",
            "range": "0 to 6",
        },
        "rushing_first_downs": {
            "meaning": "First downs gained by rushing that week.",
            "type": "int",
            "range": "0 to 15",
            "in_prompt": False,
        },
        "rushing_epa": {
            "meaning": "Expected points added on the player's rushes that week. Null when the player did not rush.",
            "type": "float",
            "range": "-18.7 to 17.9, null on 64% of rows",
            "in_prompt": False,
        },
        "targets": {
            "meaning": "Times the player was thrown to that week.",
            "type": "int",
            "range": "0 to 28",
        },
        "receptions": {
            "meaning": "Catches that week. The only input that differs between the three scoring formats.",
            "type": "int",
            "range": "0 to 21",
        },
        "receiving_yards": {
            "meaning": "Receiving yards that week.",
            "type": "int",
            "range": "-22 to 329",
        },
        "receiving_tds": {
            "meaning": "Receiving touchdowns that week.",
            "type": "int",
            "range": "0 to 4",
        },
        "receiving_air_yards": {
            "meaning": "Air yards on passes thrown to the player that week, caught or not.",
            "type": "int",
            "range": "-70 to 414",
            "in_prompt": False,
        },
        "receiving_first_downs": {
            "meaning": "First downs gained by receiving that week.",
            "type": "int",
            "range": "0 to 16",
            "in_prompt": False,
        },
        "receiving_epa": {
            "meaning": "Expected points added on passes thrown to the player that week. Null when the player was not targeted.",
            "type": "float",
            "range": "-21.0 to 23.3, null on 29% of rows",
            "in_prompt": False,
        },
        "target_share": {
            "meaning": "Share of the team's targets that week, as a fraction (0.25 means 25%). NaN on many rows before 2020; see the filter rules.",
            "type": "float",
            "range": "0 to 1, NaN on 30,738 rows, all before 2020",
        },
        "air_yards_share": {
            "meaning": "Share of the team's air yards that week, as a fraction. NaN on many rows before 2020.",
            "type": "float",
            "range": "fraction, NaN on 23,108 rows and inf on 3, all before 2020",
            "in_prompt": False,
        },
        "wopr": {
            "meaning": "Weighted Opportunity Rating, a receiver usage measure: 1.5 x target share plus 0.7 x air yards share. NaN on many rows before 2020.",
            "type": "float",
            "range": "NaN on 38,334 rows and inf on 3, all before 2020",
            "in_prompt": False,
        },
        "racr": {
            "meaning": "Receiver Air Conversion Ratio: receiving yards divided by receiving air yards.",
            "type": "float",
            "range": "-102 to 150, null on 31% of rows",
            "in_prompt": False,
        },
        "fumbles_lost": {
            "meaning": "Fumbles lost on sacks, rushes and receptions combined. Scored negatively in every format.",
            "type": "int",
            "range": "0 to 4",
        },
        "fpts_std": {
            "meaning": "Fantasy points that week, standard scoring (no points per reception).",
            "type": "float",
            "range": "-7.34 to 55.4",
        },
        "fpts_half_ppr": {
            "meaning": "Fantasy points that week, half PPR: fpts_std plus 0.5 per reception.",
            "type": "float",
            "range": "-7.34 to 56.4",
        },
        "fpts_ppr": {
            "meaning": "Fantasy points that week, full PPR: fpts_std plus 1 per reception.",
            "type": "float",
            "range": "-7.34 to 62.1",
        },
    },
    "fantasy_projection": {
        "season": {
            "meaning": "The season these projections are for.",
            "type": "int",
            "range": "the current season",
        },
        "week": {
            "meaning": "The week these projections are for. The table holds exactly one week: the upcoming one.",
            "type": "int",
            "range": "one week",
        },
        "player": {
            "meaning": "Full display name, as in mart_player_week.player_name. Display only.",
            "type": "string",
            "range": "display only",
        },
        "player_id": {
            "meaning": "nflverse GSIS id. Joins to mart_player_week.player_id.",
            "type": "string",
            "range": "one value per player",
        },
        "team": {
            "meaning": "The player's team abbreviation.",
            "type": "string",
            "range": "32 current abbreviations",
        },
        "opponent": {
            "meaning": "The opponent this week.",
            "type": "string",
            "range": "32 current abbreviations",
        },
        "position": {
            "meaning": "QB, RB, WR or TE.",
            "type": "string",
            "range": "QB, RB, WR, TE",
        },
        "proj_std": {
            "meaning": "Projected fantasy points, standard scoring.",
            "type": "float",
            "range": "0.61 to 22.45 in week 13 of 2026",
        },
        "proj_half": {
            "meaning": "Projected fantasy points, half PPR.",
            "type": "float",
            "range": "0.76 to 24.65 in week 13 of 2026",
        },
        "proj_ppr": {
            "meaning": "Projected fantasy points, full PPR.",
            "type": "float",
            "range": "0.91 to 26.85 in week 13 of 2026",
        },
        "rank": {
            "meaning": "Rank within position by proj_half, 1 is best. It does not follow proj_ppr or proj_std; for those formats, order by that column instead.",
            "type": "int",
            "range": "1 to 136",
        },
        "floor": {
            "meaning": "Low end of the projection interval, the model's 10th percentile, in half PPR points. Can be below zero.",
            "type": "float",
            "range": "-0.91 to 6.59 in week 13 of 2026",
        },
        "ceiling": {
            "meaning": "High end of the projection interval, the model's 90th percentile, in half PPR points.",
            "type": "float",
            "range": "1.74 to 36.13 in week 13 of 2026",
        },
    },
}


# Filter rules the agent must respect. Stated once, here, so it cannot reinvent
# them wrong. These reflect what the dbt models actually do, not generic advice.
FILTER_RULES = [
    "int_qb_plays already contains only regular-season passing plays. The passing-play filter "
    "(complete_pass = 1 OR incomplete_pass = 1 OR interception = 1) and the season_type = 'REG' "
    "filter are applied upstream in dbt. Do not re-apply them. The raw columns complete_pass, "
    "incomplete_pass, pass_attempt, and season_type are NOT present in int_qb_plays; only the "
    "outcome flags is_complete and is_interception survive. Referencing the raw columns will error.",
    "In int_qb_plays, one row is one pass attempt. attempts = count of rows; completions = count "
    "of rows where is_complete = 1.",
    "mart_qb_season already contains only QB-seasons with at least 100 attempts. The threshold is "
    "enforced by a HAVING clause in the model. Do not re-apply it.",
    "For QB-season aggregates (completion %, EPA, air yards, interceptions, WPA), query "
    "mart_qb_season directly rather than re-aggregating int_qb_plays, so the 100-attempt rule and "
    "the model's rounding stay consistent.",
    "Use int_qb_plays for per-play or situational slices (by down, distance_bucket, pass_location, "
    "field position, etc.) that the season mart does not pre-aggregate.",
    "yards_after_catch is null on non-completions and completion_pct_over_expected is null on a "
    "small share of plays. SQL AVG ignores nulls, but COUNT(*) and COUNT(column) will differ on "
    "these columns. Use AVG for means and be explicit about the denominator when counting.",
    "mart_player_week has one row per player per game week; its grain is (player_id, season, week). "
    "There is no season-level fantasy table, so sum or average over weeks for season totals.",
    "Use season_type to separate the regular season from the playoffs, never the week number. "
    "Regular seasons ran 17 weeks before 2021, so week 18 is a playoff week in those seasons. "
    "Fantasy questions mean season_type = 'REG' unless the user asks about the playoffs.",
    "player_name in mart_player_week is neither unique nor stable. Group by and join on player_id, "
    "and carry player_name only for display.",
    "The three scoring columns differ only by points per reception: fpts_half_ppr = fpts_std + 0.5 x "
    "receptions and fpts_ppr = fpts_std + receptions. Use the format the question names, and say which "
    "one you used.",
    "target_share, air_yards_share and wopr are NaN on many rows before 2020, and DuckDB sorts NaN above "
    "every number. Add isfinite(column) to the WHERE clause before ranking or averaging any of them.",
    "fantasy_projection holds projections for one week only, the upcoming one, stated in its season and "
    "week columns. A projection is not a result: never present proj_* as points a player scored. To "
    "compare a projection with recent form, join to mart_player_week on player_id.",
    "query_marts returns at most 50 rows. When a result is truncated, aggregate in SQL or use ORDER BY "
    "with LIMIT rather than asking for everything.",
]


# Metric definitions. The agent reads these instead of guessing. The two CPOEs
# are the conflation most likely to break tool selection, so they are stated
# explicitly and tied to the tool that produces each.
METRICS = {
    "model_cpoe": (
        "The project's headline metric. Actual completion percentage minus the XGBoost model's "
        "expected completion probability over the same plays. Positive means the QB completes more "
        "than the difficulty of their throws predicts. Produced ONLY by the run_cpoe tool, never by "
        "querying a column. Use this for expectation-adjusted questions such as 'who is the most "
        "accurate QB once you account for what they were asked to throw'."
    ),
    "avg_cpoe / completion_pct_over_expected": (
        "nflverse's built-in CPOE, available as columns (avg_cpoe in mart_qb_season, "
        "completion_pct_over_expected per play in int_qb_plays). Conceptually similar to model_cpoe "
        "but from nflfastR's own model, not the project's XGBoost model. Prefer model_cpoe for "
        "expectation-adjusted questions. Mention avg_cpoe only when the user asks about it directly."
    ),
    "completion_pct": (
        "Raw completion percentage. Useful as a factual lookup but misleading as a measure of skill "
        "because it ignores throw difficulty and schedule. When a question is really about accuracy "
        "or who is 'good', surface model_cpoe and explain why the raw ranking would mislead."
    ),
    "EPA / avg_epa": "Expected Points Added. The change in expected points from a play, measuring play value in points.",
    "WPA / total_wpa / win_probability_added": "Win Probability Added. The change in win probability attributable to a play.",
    "outperforming expectation": "model_cpoe greater than 0. The QB completes more passes than the situation predicts.",
}


# The abstention boundary. The play-by-play does not contain these, so the agent
# answers the measurable part and explicitly declines the rest, naming what would
# be needed.
OUT_OF_SCOPE = [
    "injuries and player health",
    "defensive coverage and scheme",
    "offensive line performance, pressure, and pass protection",
    "weather and field conditions",
    "play-calling intent or coaching decisions",
    "receiver separation, drops, and anything requiring film or tracking data",
    "kickers and team defenses (fantasy K and DST): the data covers only QB, RB, WR and TE",
]


def render_for_prompt() -> str:
    """Render the structured layer into the string injected into the agent's system prompt."""
    lines = ["# NFL schema and rules\n"]
    lines.append(
        f"You may issue read-only SELECT queries against these views only: "
        f"{', '.join(QUERYABLE_VIEWS)}. Any other table, and any non-SELECT statement, is rejected.\n"
    )

    for view, cols in COLUMNS.items():
        lines.append(f"\n## {view}")
        for name, meta in cols.items():
            if not meta.get("in_prompt", True):
                continue
            rename = f" (renamed from {meta['renamed_from']})" if "renamed_from" in meta else ""
            lines.append(f"- {name}{rename}: {meta['meaning']} ")
        hidden = [name for name, meta in cols.items() if not meta.get("in_prompt", True)]
        if hidden:
            lines.append(
                f"- Also queryable, described by get_definition: {', '.join(hidden)}"
            )

    lines.append("\n## Filter rules")
    lines += [f"- {rule}" for rule in FILTER_RULES]

    lines.append("\n## Metric definitions")
    lines += [f"- {term}: {desc}" for term, desc in METRICS.items()]

    lines.append("\n## Out of scope (abstain on these, name what would be needed)")
    lines += [f"- {item}" for item in OUT_OF_SCOPE]

    return "\n".join(lines)


if __name__ == "__main__":
    print(render_for_prompt())