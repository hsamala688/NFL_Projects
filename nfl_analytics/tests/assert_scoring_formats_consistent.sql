-- The three scoring columns must stay in the fixed relationship that makes
-- them worth materializing: they differ only by the per-reception multiplier.
--
-- This is not tautological. fpts_half_ppr is computed here from fantasy_points
-- and receptions, while fpts_ppr is passed through from nflverse's own
-- fantasy_points_ppr. The invariant fantasy_points_ppr = fantasy_points +
-- receptions held exactly across 2022 to 2024, and this test is what notices
-- if nflverse ever changes that, because the explicit half-PPR form would
-- then no longer sit halfway between the other two.
select
    player_id,
    season,
    week,
    receptions,
    fpts_std,
    fpts_half_ppr,
    fpts_ppr
from {{ ref('mart_player_week') }}
where fpts_half_ppr <> round(fpts_std + 0.5 * receptions, 2)
   or fpts_ppr      <> round(fpts_std + receptions, 2)
