<div align="center">

# 🎬 CineSync

### Distributed Movie Recommender with Spark ALS and Cold-Start Fallback

A distributed collaborative-filtering system that compares a serial ALS baseline
with a PySpark implementation running on a multi-worker Docker cluster, tunes
model hyperparameters in parallel, and still returns useful recommendations
for brand-new users with no rating history.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PySpark](https://img.shields.io/badge/PySpark-3.5.3-E25A1C?logo=apachespark&logoColor=white)
![Docker Compose](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-MovieLens%201M-0F766E)
![RMSE](https://img.shields.io/badge/RMSE-0.889161-2563EB)

**SCx61 Distributed Computing** · Faculty of Computers and Artificial
Intelligence (BFCAI), Benha University · Fall 2026

</div>

---

## Highlights

| | |
|---|---|
| **Problem** | Personalized movie recommendation from a large, sparse user–movie rating matrix |
| **Approach** | Alternating Least Squares (ALS) matrix factorization, implemented serially and with Spark MLlib |
| **Cluster** | Spark Standalone master with 1, 2, 4, or 6 workers, orchestrated with Docker Compose |
| **Dataset** | MovieLens 1M — 1,000,209 ratings from 6,040 users on 3,706 movies |
| **Benchmark result** | RMSE **0.889161** on MovieLens 1M, identical across all 12 benchmark runs |
| **Correctness** | Serial vs. Spark RMSE difference of **0.0038** on the sample dataset (tolerance: 0.05) — **PASS** |
| **Extension** | Parallel `CrossValidator` hyperparameter tuning plus a popularity-based cold-start fallback |
| **Live demo website** | Whole site runs live against the local cluster: live model training, live 1/2/4/6-worker runs, and a kill-a-worker fault-tolerance demo (`python3 web/server.py`) |

> **Key finding:** On a single host, adding Docker workers did **not** speed up
> training — one worker was fastest. All worker JVMs compete for the same
> physical CPU and memory, and ALS shuffle/serialization overhead outweighs
> the parallel-compute gain on a dataset of this size. The
> [Results](#results) section explains this in detail.

## Project Links

| Deliverable | Status |
|---|---|
| Demo video (3–5 min) | _To be added before the 14 December freeze_ |
| LinkedIn post | _To be added by 26 December_ |
| Team contributions | [CONTRIBUTIONS.md](CONTRIBUTIONS.md) |
| Failure log | [docs/FAILURE_LOG.md](docs/FAILURE_LOG.md) |
| Live demo website | [web/README.md](web/README.md) — run `python3 web/server.py`, open <http://localhost:8000> |
| Break / recover demo | [docs/BREAK_FIX_DEMO.md](docs/BREAK_FIX_DEMO.md) — run `bash run.sh fault` |
| Complete project guide (Arabic) | [docs/GUIDE_AR.md](docs/GUIDE_AR.md) |

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Dataset](#dataset)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Methodology](#methodology)
- [Results](#results)
- [Correctness Validation](#correctness-validation)
- [CineSync Extension](#cinesync-extension)
- [Failure Analysis](#failure-analysis)
- [Project Structure](#project-structure)
- [Team](#team)
- [Limitations and Future Work](#limitations-and-future-work)
- [Acknowledgements](#acknowledgements)
- [Citation](#citation)

## Overview

Collaborative filtering learns a user's taste from rating patterns rather than
from movie content. ALS does this by factorizing the sparse user–movie rating
matrix into low-dimensional **user factors** and **item factors**; the predicted
rating for a user–movie pair is the dot product of the corresponding factors.

As datasets grow from thousands to millions of ratings, two costs dominate on a
single machine:

1. **Training** — repeatedly solving least-squares problems for every user and
   every movie in each ALS iteration.
2. **Model selection** — searching hyperparameters such as `rank` and
   `regParam` across cross-validation folds.

CineSync addresses both by distributing ALS training and hyperparameter tuning
across a Spark cluster. It also handles the **cold-start problem**: a new user
with zero ratings has no learned factors, so standard ALS cannot recommend
anything to them.

## Key Features

| Feature | Implementation |
|---|---|
| Serial baseline | Single-process ALS-WR in NumPy (`src/serial/als_serial.py`), matching Spark MLlib's formulation |
| Distributed training | PySpark MLlib ALS on a Spark Standalone cluster (`src/distributed/als_spark.py`) |
| Parallel tuning | 3-fold `CrossValidator` over `rank ∈ {5, 10, 20}` × `regParam ∈ {0.01, 0.1, 0.5}`, with configurable parallelism |
| Cold-start fallback | Most-popular movies (average rating, minimum 5 ratings) for users absent from the training data |
| Reproducibility | Deterministic hash-based 80/20 train/test split with `seed=42` in both implementations |
| Correctness testing | Automated comparison of serial vs. Spark RMSE and cold-start behaviour (`tests/test_correctness.py`) |
| Benchmarking | Automated 1/2/4/6-worker scaling study, 3 repetitions each, with speedup chart generation |
| One-command setup | Docker Compose cluster with `run.sh` / `Makefile` wrappers for run, test, benchmark, web, and fault demo |
| Live demo website | Bilingual (EN/AR) interactive site; with the local backend every tab runs real commands and streams terminal output live (`web/`) |
| Fault tolerance demo | Kill a Spark worker mid-training and watch Spark retry its tasks and finish with unchanged RMSE (`scripts/fault_injection_demo.sh`) |

## Architecture

![CineSync system architecture](docs/architecture.png)

| Component | Responsibility |
|---|---|
| `cinesync-spark-master` | Spark Master, Spark Web UI (`:8080`), and the PySpark driver running `als_spark.py` |
| `spark-worker` (×1–6) | Execute distributed ALS block-matrix updates and parallel `CrossValidator` tasks; each worker is allocated 1 core and 1 GB of memory |
| `clusternet` | Docker bridge network connecting master and workers (Spark RPC on `:7077`) |
| Shared volume | The project directory is mounted at `/app` in every container, so all nodes read the same code and data |
| Serial baseline | Runs inside the master container as a single Python process for comparison |

**Data flow**

1. Ratings are loaded from CSV (`userId,movieId,rating,...`) or the original
   MovieLens `::`-separated format and partitioned across workers.
2. Each ALS iteration alternates between updating user factors and item
   factors, shuffling factor blocks between workers.
3. The trained model is evaluated on the held-out test split (RMSE).
4. A known user receives personalized ALS top-K recommendations, excluding
   movies they have already rated.
5. An unseen user receives the most-popular fallback list instead.

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11 |
| Distributed computing | Apache Spark / PySpark 3.5.3 (Spark MLlib ALS, `CrossValidator`) |
| Numerical computing | NumPy 1.26.4, Pandas 2.2.3 |
| Visualization | Matplotlib 3.9.2 |
| Containerization | Docker and Docker Compose (Debian Bookworm Slim, OpenJDK 17 headless) |
| Dataset | GroupLens MovieLens |

## Dataset

| Dataset | Size | Purpose |
|---|---|---|
| `data/sample/` | 200 users, 100 movies, ~3,000 ratings (CSV, committed to the repo) | Offline demo and correctness tests |
| MovieLens 1M (`ml-1m`) | 1,000,209 ratings · 6,040 users · 3,706 movies | Main benchmark dataset |
| MovieLens 25M (`ml-25m`) | ~250 MB archive | Stretch dataset for larger scaling experiments |

The full datasets are **not committed to Git** (see `.gitignore`); they are
downloaded on demand:

```bash
docker exec cinesync-spark-master bash data/download.sh 1m    # or: 25m
```

Source: [GroupLens Research](https://grouplens.org/datasets/movielens/) —
free for research and educational use. See [data/README.md](data/README.md)
and the [Citation](#citation) section.

## Getting Started

### Prerequisites

- [Docker](https://docs.docker.com/get-docker/) with Docker Compose v2
- Git
- Ports `8080` (Spark Web UI) and `7077` (Spark Master) available on your machine

No local Python or Spark installation is required — everything runs inside
the containers.

### Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/MennaEhab25/scx61-cinesync-movie-recommender.git
cd scx61-cinesync-movie-recommender

# 2. Build and start the cluster (default: 2 workers)
bash run.sh up
#    …or choose the worker count:  WORKERS=4 bash run.sh up

# 3. Run the demo: serial baseline, then distributed Spark ALS
#    (both on the committed sample dataset)
bash run.sh run

# 4. Run the correctness test (serial vs. Spark)
bash run.sh test

# 5. Shut the cluster down
bash run.sh down
```

While the cluster is running, the Spark Web UI is available at
<http://localhost:8080>. The first build downloads the base image and Python
dependencies, so it may take a few minutes.

<details>
<summary><strong>Equivalent Makefile targets</strong></summary>

```bash
make up WORKERS=2   # build and start the cluster
make run            # serial baseline + Spark ALS on the sample data
make test           # correctness test
make bench          # full 1/2/4/6-worker benchmark on MovieLens 1M
make web            # live demo website at http://localhost:8000
make fault          # kill-a-worker fault-tolerance demo
make down           # stop the cluster
```

</details>

## Usage

All commands below assume the cluster is running (`bash run.sh up`).

**Serial baseline**

```bash
docker exec cinesync-spark-master python3 src/serial/als_serial.py \
  --data data/sample/ratings.csv
```

**Distributed Spark ALS**

```bash
docker exec cinesync-spark-master spark-submit \
  --master spark://spark-master:7077 \
  src/distributed/als_spark.py \
  --data data/sample/ratings.csv
```

**Hyperparameter tuning (CineSync Extension)**

```bash
docker exec cinesync-spark-master spark-submit \
  --master spark://spark-master:7077 \
  src/distributed/als_spark.py \
  --data data/sample/ratings.csv --tune --parallelism 2
```

**Scaling benchmark**

```bash
bash run.sh bench
```

> ⚠️ The benchmark scales the cluster to 1, 2, 4, and 6 workers and runs
> training 3 times at each size on MovieLens 1M (downloading it first if
> needed). It overwrites `benchmarks/results.csv` and `docs/speedup.png`,
> and takes considerably longer than the demo.

**Live demo website (whole site live)**

```bash
python3 web/server.py     # or: bash run.sh web
```

Open <http://localhost:8000>. With the local backend running, every tab
executes real commands on this machine and streams the terminal output
into the page: **Train live model** trains Spark ALS on MovieLens 1M and
the recommendations/explore/try-it-yourself views switch to that model's
factors; **Performance** runs live 1/2/4/6-worker and serial training and
accumulates the measured times/RMSE; **Fault Tolerance** kills a worker
mid-training and recovers it. The backend binds to `127.0.0.1` only and
runs fixed whitelisted commands. Opening `web/index.html` as a file
instead gives a clearly labeled recorded/simulation fallback.
Details: [web/README.md](web/README.md).

**Fault-tolerance demo (break → recover → verify)**

```bash
bash run.sh fault
```

Trains ALS on MovieLens 1M with 4 workers, kills one worker container
mid-training, watches Spark retry its tasks on the survivors, restarts
the worker, and verifies the job completes with RMSE 0.889161 unchanged.
Full explanation: [docs/BREAK_FIX_DEMO.md](docs/BREAK_FIX_DEMO.md).

### Command-Line Options

`src/distributed/als_spark.py` (the serial script accepts the same options,
except `--partitions`, `--tune`, and `--parallelism`):

| Option | Default | Description |
|---|---|---|
| `--data` | `data/sample/ratings.csv` | Ratings file (CSV or MovieLens `::` format) |
| `--rank` | `10` | Number of latent factors |
| `--reg` | `0.1` | ALS regularization parameter (`regParam`) |
| `--max-iter` | `10` | Maximum ALS iterations (benchmarks use `5`) |
| `--seed` | `42` | Random seed for the split and initialization |
| `--top-k` | `5` | Number of recommendations to return |
| `--partitions` | `8` | Number of Spark partitions |
| `--tune` | off | Run `CrossValidator` hyperparameter tuning |
| `--parallelism` | `2` | `CrossValidator` parallelism |
| `--json-out` | — | Optional path to write results as JSON |

## Methodology

- **Model.** Explicit-feedback ALS with weighted regularization (ALS-WR).
  The serial implementation follows the same formulation as Spark MLlib so
  the two are directly comparable.
- **Train/test split.** A deterministic hash-based 80/20 split
  (`seed=42`) is used in both implementations, so serial and distributed
  runs are evaluated on exactly the same held-out ratings.
- **Evaluation.** Root Mean Squared Error (RMSE) on the test split, with
  `coldStartStrategy="drop"` so that unseen users/items do not distort the
  score.
- **Recommendations.** Top-K predicted movies the user has not rated.
- **Cold start.** Users absent from the training data receive the
  most-popular list: movies ranked by average rating among those with at
  least 5 ratings.
- **Benchmark protocol.** MovieLens 1M, `rank=10`, `regParam=0.1`,
  `maxIter=5`, `seed=42`, partitions = 2 × workers; 3 repetitions per worker
  count, reporting the median elapsed time. Raw measurements are in
  [benchmarks/results.csv](benchmarks/results.csv).

## Results

Measured on **MovieLens 1M** (1,000,209 ratings) with `rank=10`,
`regParam=0.1`, `maxIter=5`, and 3 repetitions per worker count.
**RMSE was 0.889161 in every one of the 12 runs**, confirming that the
distributed model produces consistent results regardless of worker count.

| Workers | Median time (s) | Speedup | Efficiency |
|---:|---:|---:|---:|
| 1 | 41.617 | 1.00× | 100.0% |
| 2 | 49.326 | 0.84× | 42.2% |
| 4 | 55.623 | 0.75× | 18.7% |
| 6 | 74.739 | 0.56× | 9.3% |

![Speedup vs. number of workers](docs/speedup.png)

### Why scaling stops

This is a **single-host** Docker cluster: every worker JVM competes for the
same physical CPU cores and memory. ALS also performs two full
shuffle-and-join stages per iteration (user factors ↔ item factors). On
MovieLens 1M (~24 MB of ratings), inter-container network serialization over
`clusternet` plus JVM context-switching costs more than the parallel compute
saves — so one worker is fastest on a single laptop.

The result is a useful reminder that distribution has a break-even point:
the same setup is expected to pay off with physically separate nodes and/or
a much larger dataset such as MovieLens 25M, where per-worker computation
dominates communication.

## Correctness Validation

`tests/test_correctness.py` runs both implementations on
`data/sample/ratings.csv` (~3,000 ratings) with identical settings
(`rank=10`, `regParam=0.1`, `maxIter=10`, `seed=42`; 634 test samples):

| Check | Result |
|---|---|
| Serial ALS RMSE | 0.9428 |
| Spark ALS RMSE | 0.9466 |
| Difference | **0.0038** (tolerance ≤ 0.05) |
| Cold-start fallback (user `999999`) | 5/5 overlap with the top-5 most popular movies |
| **Overall** | **PASS** |

```bash
bash run.sh test
```

## CineSync Extension

The extension combines two improvements on top of the baseline ALS model.

**Problem.** Recommendation quality depends heavily on `rank` and `regParam`,
and new users with no ratings receive no recommendations at all.

**What we built**

1. **Parallel hyperparameter tuning** — a 3-fold `CrossValidator` grid search
   over `rank ∈ {5, 10, 20}` × `regParam ∈ {0.01, 0.1, 0.5}` (9 combinations,
   27 models), evaluated in parallel across the cluster
   (`parallelism=2`).
2. **Cold-start fallback** — a Spark most-popular aggregator that serves
   brand-new users until they submit their first ratings.

**Results on the sample dataset**

| | |
|---|---|
| Best configuration | `rank=20`, `regParam=0.1` |
| Cross-validation RMSE (best) | 1.1322 |
| Test RMSE (best) | 0.9305 |
| Weakest grid point reported | 3.4637 at `rank=5`, `regParam=0.01` |
| Tuning time (`parallelism=2`) | 174.483 s |
| New user `999999` recommendations | `[[58, 3.7917], [44, 3.5667], [25, 3.56], [54, 3.5], [40, 3.4722]]` |

**Limits.** The popularity fallback is non-personalized until a new user
rates something, and 27-model cross-validation carries high scheduling
overhead on small datasets.

## Failure Analysis

During benchmarking, a new Spark job stalled at 0% with
`Initial job has not accepted any resources`, even though all worker
containers were up.

| | |
|---|---|
| **Root cause** | A previously cancelled application still held all 4/4 cluster cores. In Spark Standalone mode an active application claims all available cores by default, and its executors kept them until the master heartbeat timeout expired, starving the new job. |
| **Diagnosis** | Queried the Spark Master REST API (`http://localhost:8080/json/`), which showed `Cores used: 4/4` and the leftover application still in `RUNNING` state. |
| **Fix** | Wrapped the driver in `try … finally: spark.stop()` so resources are always released, and made the benchmark harness wait until `activeapps == 0` and all workers are alive before each run. |
| **Verification** | Re-ran the full 1/2/4/6-worker × 3-run benchmark suite; all 12 runs acquired executors immediately and completed with RMSE 0.889161. |

Full write-up: [docs/FAILURE_LOG.md](docs/FAILURE_LOG.md).

## Project Structure

```text
scx61-cinesync-movie-recommender/
├── benchmarks/
│   ├── plot_speedup.py        # Median aggregation + speedup chart
│   ├── results.csv            # Raw benchmark measurements (12 runs)
│   └── run_benchmarks.sh      # 1/2/4/6-worker scaling harness
├── data/
│   ├── download.sh            # Downloads MovieLens 1M / 25M on demand
│   ├── README.md              # Dataset source, sizes, and citation
│   └── sample/                # Small committed dataset for demo/tests
├── docs/
│   ├── architecture.png       # System architecture diagram
│   ├── BREAK_FIX_DEMO.md      # Kill-a-worker fault-tolerance demo guide
│   ├── DEMO_SCRIPT_AR.md      # Arabic presentation/demo-video script
│   ├── GUIDE_AR.md            # Complete Arabic project guide
│   ├── FAILURE_LOG.md         # Incident analysis and fix
│   └── speedup.png            # Speedup vs. workers chart
├── scripts/
│   └── fault_injection_demo.sh # Break -> recover -> verify, one command
├── web/
│   ├── index.html             # Bilingual interactive demo website
│   ├── server.py              # Local backend: whole site runs live
│   ├── live_recommend.py      # Live Spark ALS training + data export
│   ├── data.json / data.js    # Embedded demo data (fallback)
│   ├── generate_data.py       # Regenerate embedded demo data
│   └── screens/               # Website screenshots
├── src/
│   ├── distributed/
│   │   └── als_spark.py       # Spark ALS + CrossValidator + cold-start fallback
│   └── serial/
│       └── als_serial.py      # Single-process ALS-WR baseline
├── tests/
│   └── test_correctness.py    # Serial vs. Spark correctness comparison
├── CONTRIBUTIONS.md           # Per-member ownership and contribution shares
├── docker-compose.yml         # Spark master + scalable workers
├── Dockerfile                 # Python, OpenJDK 17, and PySpark image
├── Makefile                   # up / run / test / bench / web / fault / down
├── requirements.txt           # Pinned Python dependencies
└── run.sh                     # Cluster lifecycle and demo commands
```

## Team

**Team CineSync** — SCx61 Distributed Computing, BFCAI, Benha University.

| Member | GitHub | Responsibility |
|---|---|---|
| منة الله ايهاب ابراهيم محى *(Team Leader)* | [@MennaEhab25](https://github.com/MennaEhab25) | Docker cluster and project setup |
| منة الله حسن محمد حسن | [@engmennaah-design](https://github.com/engmennaah-design) | Dataset and serial baseline |
| منه عبدالله عبدالعزيز محمد | [@mennaabdullah2006](https://github.com/mennaabdullah2006) | Distributed Spark ALS training and evaluation |
| هناء سامح محمد نجم محمد | [@hanaasameh27-rgb](https://github.com/hanaasameh27-rgb) | CineSync Extension — `CrossValidator` and cold-start fallback |
| وفاء احمد حسن حسن توفيق | [@wafaaahmed21](https://github.com/wafaaahmed21) | Correctness tests and benchmarks |
| يمنى خالد محمد محمود حسن | [@kyomna34-sketch](https://github.com/kyomna34-sketch) | Documentation, failure log, and slides |

Detailed ownership and contribution percentages:
[CONTRIBUTIONS.md](CONTRIBUTIONS.md).

## Limitations and Future Work

- **Single-host cluster.** Beyond 1–2 workers, performance degrades due to
  shared CPU/RAM contention and shuffle overhead. A true speedup evaluation
  needs multi-host physical nodes and/or the MovieLens 25M dataset.
- **Non-personalized cold start.** New users receive popular movies until
  they provide their first ratings.
- **Tuning cost.** Cross-validation is expensive on small datasets relative
  to the quality gain.
- **Next steps.** Persist trained ALS factors (e.g., to Parquet) for
  low-latency serving, update new-user factors incrementally after their
  first ratings, and repeat the scaling study on MovieLens 25M across
  separate machines.

## Acknowledgements

- **Course:** SCx61 Distributed Computing, Faculty of Computers and
  Artificial Intelligence (BFCAI), Benha University — Fall 2026.
  Instructor and TA (`@Nourhan`).
- **Dataset:** GroupLens Research MovieLens.

## Citation

If you use the MovieLens dataset, please cite:

```bibtex
@article{harper2015movielens,
  title   = {The MovieLens Datasets: History and Context},
  author  = {Harper, F. Maxwell and Konstan, Joseph A.},
  journal = {ACM Transactions on Interactive Intelligent Systems},
  volume  = {5},
  number  = {4},
  pages   = {19:1--19:19},
  year    = {2015},
  doi     = {10.1145/2827872}
}
```

---

<div align="center">

**Team CineSync** · SCx61 Distributed Computing · BFCAI, Benha University

</div>
