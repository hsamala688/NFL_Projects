-- One row per skill-position player per week, with fantasy points
-- precomputed in all three common scoring formats.
--
-- Grain: (player_id, season, week). Unique even with postseason rows present,
-- because nflverse numbers playoff weeks 19 and up rather than restarting at
-- 1. season_type is carried as a column so Phase 4 can train on REG alone
-- without this model having to decide that now.
--
-- Not an aggregation: stg_player_stats already arrives at player-week grain,
-- so this filters to the four fantasy positions and projects the columns the
-- agent and the model read.
with skill_positions as (
    select * from {{ ref('stg_player_stats') }}
    where position in ('QB', 'RB', 'WR', 'TE')
)

select
    -- grain and identity
    player_id,
    player_name,
    position,
    season,
    week,
    season_type,
    game_id,
    team,
    opponent_team,

    -- passing volume and outcome
    completions,
    attempts,
    passing_yards,
    passing_tds,
    passing_interceptions,
    sacks_suffered,
    passing_air_yards,
    passing_first_downs,
    passing_epa,
    passing_cpoe,

    -- rushing volume and outcome
    carries,
    rushing_yards,
    rushing_tds,
    rushing_first_downs,
    rushing_epa,

    -- receiving volume and outcome
    targets,
    receptions,
    receiving_yards,
    receiving_tds,
    receiving_air_yards,
    receiving_first_downs,
    receiving_epa,

    -- usage shares
    target_share,
    air_yards_share,
    wopr,
    racr,

    -- ball security, scored negatively in every format
    sack_fumbles_lost
        + rushing_fumbles_lost
        + receiving_fumbles_lost                        as fumbles_lost,

    -- Materialize all three scoring formats rather than computing them at
    -- request time, so the agent's rank_fantasy(position, week, scoring) is a
    -- column lookup. They differ only by the per-reception multiplier:
    -- standard 0, half 0.5, full 1.
    --
    -- Verified against 2022 to 2024, all 18,316 skill-position rows:
    --   fantasy_points_ppr = fantasy_points + receptions, exactly, max gap 0.0
    -- so half-PPR has two algebraically identical forms available.
    -- Half-PPR is written as the scoring rule the column is named for rather
    -- than as the midpoint of the other two. Both are exact today, but the
    -- explicit form keeps meaning what it says if nflverse ever changes how
    -- it computes fantasy_points_ppr.
    --
    -- Rounded at 2 because these columns serialize into stats.json. An
    -- unrounded binary float reaches the site as 63.599998474121094, which is
    -- the Phase 2b bug arriving by a different road.
    round(fantasy_points, 2)                            as fpts_std,
    round(fantasy_points + 0.5 * receptions, 2)         as fpts_half_ppr,
    round(fantasy_points_ppr, 2)                        as fpts_ppr

from skill_positions
