-- mart_player_week must be one row per player per week.
--
-- A singular test rather than dbt_utils.unique_combination_of_columns: there
-- is no packages.yml in this project, and adding one would put a `dbt deps`
-- download between the weekly job and its artifacts. The pipeline invokes dbt
-- as a CLI with no package installs, so a composite grain assertion is cheaper
-- to write by hand than to take a hub dependency for.
--
-- Postseason rows do not need excluding. nflverse numbers playoff weeks 19 and
-- up rather than restarting at 1, so REG and POST never collide on week.
select
    player_id,
    season,
    week,
    count(*) as row_count
from {{ ref('mart_player_week') }}
group by player_id, season, week
having count(*) > 1
