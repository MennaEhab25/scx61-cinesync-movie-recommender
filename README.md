\# CineSync — Distributed Movie Recommender with Spark ALS \& Cold-Start Fallback



> Distributed Alternating Least Squares (ALS) recommender on a multi-node PySpark Docker cluster, with parallel `CrossValidator` hyperparameter tuning and a popularity-based cold-start fallback for brand-new users.



\---



\## 1. Team

\*\*Team CineSync\*\* — SCx61 Distributed Computing, Faculty of Computers and Artificial Intelligence (BFCAI), Benha University, Fall 2026.



| Member | GitHub Handle | Role |

|---|---|---|

| منة الله ايهاب ابراهيم محى (Team Leader) | `@MennaEhab25` | Docker Cluster \& Setup |

| منة الله حسن محمد حسن | `@engmennaah-design` | Data \& Serial Baseline |

| منه عبدالله عبدالعزيز محمد | `@mennaabdullah2006` | Distributed Spark ALS |

| هناء سامح محمد نجم محمد | `@hanaasameh27-rgb` | CineSync Extension (CrossValidator + Cold-Start) |

| وفاء احمد حسن حسن توفيق | `@wafaaahmed21` | Correctness \& Benchmarks |

| يمنى خالد محمد محمود حسن | `@kyomna34-sketch` | Documentation, Failure Log \& Slides |



\---



\## 2. Demo

\- \*\*Demo Video:\*\* \*(add 3–5 min unlisted YouTube / Google Drive link before 14/12 freeze)\*

\- \*\*LinkedIn Post:\*\* \*(add LinkedIn post link by 26/12)\*



\---



\## 3. The Problem

Collaborative filtering on millions of user–movie ratings requires factorizing a large sparse matrix into user and item latent factors. On a single machine, matrix factorization and grid-searching hyperparameters (`rank`, `regParam`) across cross-validation folds quickly become CPU- and memory-bound as datasets scale from 100K to 1M–25M ratings. Furthermore, standard ALS cannot generate recommendations for brand-new users with zero ratings (\*\*cold start\*\*).



\---



\## 4. Architecture

!\[System Architecture](docs/architecture.png)



\- `cinesync-spark-master` runs the Spark Master, Web UI (`:8080`), and PySpark driver (`als\_spark.py`).

\- `spark-worker` containers (scaled 1, 2, 4, 6) execute distributed ALS block-matrix updates and parallel `CrossValidator` tasks.

\- Ratings are partitioned across workers over the `clusternet` Docker bridge network (`:7077`), with `/app` mounted as a shared volume.

\- Known users receive personalized ALS top-K recommendations; unseen users (`userId` absent from training) fall back to the `Most Popular` aggregator.



\---



\## 5. Quick Start

```bash

git clone https://github.com/MennaEhab25/scx61-cinesync-movie-recommender.git \&\& cd scx61-cinesync-movie-recommender

docker compose up -d --build

bash run.sh run

bash run.sh test

bash run.sh bench

docker compose down

```



\---



\## 6. Results

Measured on \*\*MovieLens 1M\*\* (`1,000,209` ratings, `rank=10`, `regParam=0.1`, `maxIter=5`, 3 repetitions per worker count; `RMSE=0.889161`):



| Workers | Median Time (s) | Speedup | Efficiency |

|---:|---:|---:|---:|

| 1 | 41.617 | 1.00x | 100.0% |

| 2 | 49.326 | 0.84x | 42.2% |

| 4 | 55.623 | 0.75x | 18.7% |

| 6 | 74.739 | 0.56x | 9.3% |



!\[Speedup Chart](docs/speedup.png)



\*\*Why scaling stops:\*\* On a single-host Docker cluster, all worker JVMs compete for the same physical CPU cores and memory. ALS also performs two full shuffle-and-join stages per iteration (user factors $\\leftrightarrow$ item factors); on MovieLens 1M (\~24 MB), inter-container network serialization over `clusternet` and JVM context-switching outweigh the parallel compute gain, making 1 worker fastest on a single laptop.



\---



\## 7. Correctness

`tests/test\_correctness.py` runs both `src/serial/als\_serial.py` and `src/distributed/als\_spark.py` on `data/sample/ratings.csv` (`3,000` ratings) with a deterministic hash-based 80/20 split (`seed=42`, `634` test samples):

\- \*\*Serial ALS:\*\* `RMSE = 0.9428` (`0.147s`)

\- \*\*Spark ALS:\*\* `RMSE = 0.9466` (`diff = 0.0038 <= 0.05`)

\- \*\*Cold-start fallback (user `999999`):\*\* `5/5` overlap on top-5 most popular movies $\\rightarrow$ prints \*\*`PASS`\*\*.



\---



\## 8. Our Extension

\- \*\*Problem it solves:\*\* New users have no ratings, so ALS cannot recommend anything to them (cold start), and model settings (`rank`, `regParam`) determine recommendation quality.

\- \*\*Course concept used:\*\* Week 7 Spark ALS + `CrossValidator` running hyperparameter tuning in parallel across the cluster.

\- \*\*What we built:\*\* Parallel 3-fold `CrossValidator` grid search over `rank in \[5, 10, 20]` and `regParam in \[0.01, 0.1, 0.5]` (`parallelism=2`), combined with a Spark `Most Popular` fallback for unseen users.

\- \*\*Baseline:\*\* Single-setting ALS (`rank=10, regParam=0.1`) vs tuned grid on `data/sample/ratings.csv`:

&#x20; - Best setting: `rank=20, regParam=0.1` (`CV RMSE = 1.1322`, `Test RMSE = 0.9305`, vs `3.4637` at `rank=5, regParam=0.01`).

&#x20; - Tuning time (`parallelism=2`): `174.483s`.

&#x20; - Brand-new user `999999` (`popular\_fallback`): `\[\[58, 3.7917], \[44, 3.5667], \[25, 3.56], \[54, 3.5], \[40, 3.4722]]`.

\- \*\*Proof:\*\* `docker exec cinesync-spark-master spark-submit --master spark://spark-master:7077 src/distributed/als\_spark.py --data data/sample/ratings.csv --tune --parallelism 2`

\- \*\*Limits:\*\* Popularity fallback is non-personalized until a new user submits their first ratings, and 27-model cross-validation has high scheduling overhead on small datasets.



\---



\## 9. What Broke and How We Fixed It

When submitting a new `spark-submit` job after cancelling an earlier run, Spark stalled at 0% with `Initial job has not accepted any resources`. Querying `http://localhost:8080/json/` showed a leftover Spark app holding `4/4` cores; we fixed it by wrapping `spark.stop()` in `try/finally` and waiting for `activeapps == 0` between runs. See \[docs/FAILURE\_LOG.md](docs/FAILURE\_LOG.md).



\---



\## 10. Limitations and Next Steps

\- On a single-machine Docker cluster, scaling beyond 1–2 workers degrades performance due to shared CPU/RAM contention and shuffle overhead; true speedup requires multi-host physical nodes or larger datasets (MovieLens 25M).

\- Next steps: persist trained ALS factors to Parquet/disk for low-latency serving and update new-user factors incrementally after initial ratings.



\---



\## 11. Tech Stack

\- \*\*Python:\*\* 3.11

\- \*\*PySpark:\*\* 3.5.3

\- \*\*NumPy:\*\* 1.26.4 | \*\*Pandas:\*\* 2.2.3 | \*\*Matplotlib:\*\* 3.9.2

\- \*\*Docker \& Docker Compose\*\* (Debian Bookworm Slim + OpenJDK 17 headless)



\---



\## 12. Acknowledgements

\- \*\*Course:\*\* SCx61 Distributed Computing — BFCAI, Benha University (Fall 2026), Instructor \& TA (`@Nourhan`).

\- \*\*Dataset:\*\* GroupLens Research MovieLens (`ml-1m` / `ml-25m`).





