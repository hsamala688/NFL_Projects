-- Weekly player stats, renamed and narrowed from the 150 raw nflverse columns
-- to the ones fantasy scoring and the Phase 4 model actually read.
--
-- No position filter and no season_type filter here, matching stg_pbp: staging
-- selects and renames, the marts decide what to keep. That leaves the door
-- open for a kicker or defense mart later without touching this model.
with source as (
    select * from {{ source('nflverse', 'player_stats') }}
)

select
    -- identifiers
    player_id,
    player_display_name     as player_name,
    position,
    position_group,
    season,
    week,
    season_type,
    game_id,
    team,
    opponent_team,

    -- passing
    completions,
    attempts,
    passing_yards,
    passing_tds,
    passing_interceptions,
    sacks_suffered,
    sack_fumbles_lost,
    passing_air_yards,
    passing_yards_after_catch,
    passing_first_downs,
    passing_epa,
    passing_cpoe,
    passing_2pt_conversions,

    -- rushing
    carries,
    rushing_yards,
    rushing_tds,
    rushing_fumbles_lost,
    rushing_first_downs,
    rushing_epa,
    rushing_2pt_conversions,

    -- receiving
    targets,
    receptions,
    receiving_yards,
    receiving_tds,
    receiving_fumbles_lost,
    receiving_air_yards,
    receiving_yards_after_catch,
    receiving_first_downs,
    receiving_epa,
    receiving_2pt_conversions,

    -- usage and efficiency shares, strong Phase 4 feature candidates
    target_share,
    air_yards_share,
    wopr,
    racr,

    -- fantasy points as nflverse scores them
    fantasy_points,
    fantasy_points_ppr

from source
