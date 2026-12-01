# nfl_analytics (dbt)

The dbt project for the pipeline. Models, tests and how they fit the weekly flow are covered in the [root README](../README.md#dbt-models).

```bash
cp ../profiles.yml.example ~/.dbt/profiles.yml   # set path to your absolute db/nfl.duckdb
dbt run && dbt test
```

Singular tests live in `tests/` rather than using `dbt_utils`, so the weekly job never needs a `dbt deps` download.
