\# Failure Log — Team CineSync



\## Failure: Spark job hangs at 0% with `Initial job has not accepted any resources`

\- \*\*Symptom\*\*: When submitting `als\_spark.py` on MovieLens 1M (`spark-submit --master spark://spark-master:7077 ...`), the driver started and registered `SparkUI`, then stalled repeatedly printing:

&#x20; `WARN TaskSchedulerImpl: Initial job has not accepted any resources; check your cluster UI to ensure that workers are registered and have sufficient resources`

&#x20; even though `docker compose ps` showed `cinesync-spark-master` and all `spark-worker` containers `Up`.

\- \*\*Hypotheses\*\*:

&#x20; 1. Workers failed to register with `spark-master` over the `clusternet` Docker bridge network.

&#x20; 2. Worker memory (`1g`) or cores (`1`) were insufficient for the driver's requested executor configuration.

&#x20; 3. A previously interrupted `spark-submit` application had not released its allocated worker cores yet, leaving `0` free cores on the cluster.

\- \*\*Tests\*\*:

&#x20; 1. Checked `docker compose ps` — all 4 worker containers were running.

&#x20; 2. Queried the Spark Master REST API (`http://localhost:8080/json/`) via `Invoke-RestMethod`:

&#x20;    - `Alive workers: 4 | Cores used: 4/4`

&#x20;    - `activeapps` showed an earlier `CineSync-ALS` application still in `RUNNING` state holding all `4/4` cores.

\- \*\*Root cause\*\*: In Spark Standalone mode, an active application claims all available cluster cores by default (`spark.cores.max` unset). When a previous client run was cancelled abruptly without `spark.stop()`, its executors kept holding `4/4` cores until the Spark Master heartbeat timeout expired, starving the new job.

\- \*\*Fix\*\*:

&#x20; 1. Wrapped the Spark driver execution in `src/distributed/als\_spark.py` inside a `try ... finally: spark.stop()` block so resources are always released cleanly on exit or error.

&#x20; 2. Updated the benchmark harness to poll `http://localhost:8080/json/` and wait until `activeapps.Count == 0` and `alive == W` before launching the next `spark-submit`.

\- \*\*Verification\*\*: Re-ran `spark-submit --master spark://spark-master:7077 src/distributed/als\_spark.py --data data/ml-1m/ratings.dat ...` and the full 1/2/4/6-worker × 3-run benchmark suite (`benchmarks/results.csv`). All 12 runs acquired executors immediately and completed with `RMSE=0.889161`.

\- \*\*AI use\*\*: Used AI assistance to inspect the Spark Master `/json/` REST endpoint, diagnose the `coresused == cores` starvation, add the `try/finally: spark.stop()` guard in `als\_spark.py`, and verify all 12 benchmark runs completed cleanly.



