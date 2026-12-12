#!/usr/bin/env python3
"""Regenerate web/data.json and web/data.js from the CineSync project.

Run from the repository root after downloading MovieLens 1M:

    bash data/download.sh 1m
    python3 web/generate_data.py

This uses the project's own serial ALS functions to precompute demo
recommendations once, so the website itself stays fast and does not train a
model when a visitor clicks a button. Training on MovieLens 1M with the
serial implementation can take a few minutes; that is expected and happens
only during this generation step, not during the demo.

Performance numbers are read from benchmarks/results.csv (recorded previous
experiments). The Serial sample correctness numbers are the recorded values
from README.md.
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from src.serial.als_serial import (  # noqa: E402
    compute_popular_movies,
    evaluate_rmse,
    load_ratings,
    recommend_for_user,
    train_als_serial,
    train_test_split,
)

RANK = 10
REG_PARAM = 0.1
MAX_ITER = 10
SEED = 42
TOP_K = 10
EXISTING_USER_IDS = list(range(1, 21))
CATALOG_SIZE = 600
# The sample dataset uses min_ratings=5. On MovieLens 1M that threshold lets
# obscure movies with only five ratings top the "popular" list, so the demo
# requires at least 100 ratings before ranking by average rating.
POPULAR_MIN_RATINGS_ML1M = 100


def load_movies(path: Path) -> dict[int, dict]:
    movies: dict[int, dict] = {}
    for line in path.read_text(encoding="latin-1").splitlines():
        parts = line.split("::")
        if len(parts) >= 3:
            movie_id = int(parts[0])
            year_match = __import__("re").search(r"\((\d{4})\)\s*$", parts[1])
            movies[movie_id] = {
                "movieId": movie_id,
                "title": parts[1],
                "year": int(year_match.group(1)) if year_match else None,
                "genres": parts[2].split("|"),
            }
    return movies


def movie_card(movies: dict[int, dict], movie_id: int, score: float, **extra) -> dict:
    movie = movies.get(movie_id, {"title": f"Movie {movie_id}", "genres": []})
    return {
        "movieId": movie_id,
        "title": movie["title"],
        "genres": movie["genres"],
        "score": round(float(score), 4),
        **extra,
    }


def benchmark_workers(path: Path) -> list[dict]:
    by_workers: dict[int, list[float]] = defaultdict(list)
    rmse_by_workers: dict[int, float] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            workers = int(row["workers"])
            by_workers[workers].append(float(row["elapsed_sec"]))
            rmse_by_workers[workers] = float(row["rmse"])

    medians = {w: statistics.median(times) for w, times in by_workers.items()}
    base = medians[min(medians)]
    result = []
    for workers in sorted(by_workers):
        speedup = base / medians[workers]
        result.append(
            {
                "workers": workers,
                "medianSec": round(medians[workers], 3),
                "speedup": round(speedup, 2),
                "efficiencyPercent": round(speedup / workers * 100, 1),
                "rmse": rmse_by_workers[workers],
                "runsSec": by_workers[workers],
            }
        )
    return result


def main() -> None:
    ratings_path = REPO_ROOT / "data" / "ml-1m" / "ratings.dat"
    movies_path = REPO_ROOT / "data" / "ml-1m" / "movies.dat"
    if not ratings_path.exists() or not movies_path.exists():
        raise SystemExit(
            "MovieLens 1M not found. Run: bash data/download.sh 1m"
        )

    movies = load_movies(movies_path)
    ratings = load_ratings(str(ratings_path))
    train, test = train_test_split(ratings, test_ratio=0.2, seed=SEED)

    print("Training serial ALS on MovieLens 1M (one-time generation step)...")
    user_factors, item_factors = train_als_serial(
        train, rank=RANK, reg_param=REG_PARAM, max_iter=MAX_ITER, seed=SEED
    )
    rmse, n_eval = evaluate_rmse(test, user_factors, item_factors)

    seen_by_user: dict[int, set[int]] = defaultdict(set)
    ratings_by_user: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for user_id, movie_id, rating in train:
        seen_by_user[user_id].add(movie_id)
        ratings_by_user[user_id].append((movie_id, rating))

    popular = compute_popular_movies(
        train, min_ratings=POPULAR_MIN_RATINGS_ML1M, top_k=TOP_K
    )

    existing_users = {}
    for user_id in EXISTING_USER_IDS:
        _, recommendations = recommend_for_user(
            user_id,
            user_factors,
            item_factors,
            seen_by_user[user_id],
            popular,
            top_k=TOP_K,
        )
        history = sorted(
            ratings_by_user[user_id], key=lambda item: (-item[1], item[0])
        )[:10]
        existing_users[str(user_id)] = {
            "userId": user_id,
            "trainRatings": len(ratings_by_user[user_id]),
            "factor": [round(float(x), 6) for x in user_factors[user_id]],
            "seenMovieIds": sorted(seen_by_user[user_id]),
            "history": [
                {
                    **movie_card(movies, movie_id, rating),
                    "rating": rating,
                }
                for movie_id, rating in history
            ],
            "recommendations": [
                movie_card(movies, movie_id, score)
                for movie_id, score in recommendations
            ],
        }

    # Interactive catalog: most-rated movies, with ALS item factors so the
    # browser can score recommendations and fold in a new user's ratings.
    movie_stats: dict[int, list[float]] = defaultdict(list)
    for _, movie_id, rating in train:
        movie_stats[movie_id].append(rating)
    catalog_ids = sorted(
        movie_stats, key=lambda movie_id: (-len(movie_stats[movie_id]), movie_id)
    )[:CATALOG_SIZE]
    catalog = []
    for movie_id in catalog_ids:
        values = movie_stats[movie_id]
        catalog.append(
            {
                **movies[movie_id],
                "avgRating": round(sum(values) / len(values), 3),
                "ratingsCount": len(values),
                "factors": [
                    round(float(x), 6) for x in item_factors[movie_id]
                ],
            }
        )
    genres = sorted({genre for movie in catalog for genre in movie["genres"]})

    data = {
        "meta": {
            "dataset": "MovieLens 1M",
            "ratings": len(ratings),
            "settings": {
                "rank": RANK,
                "regParam": REG_PARAM,
                "maxIter": MAX_ITER,
                "seed": SEED,
                "split": "80/20 deterministic hash",
            },
            "recommendationsSource": (
                "Precomputed demo data generated by web/generate_data.py "
                "using the project serial ALS implementation."
            ),
            "performanceSource": (
                "Recorded previous experiments from README.md and "
                "benchmarks/results.csv. Buttons only switch the displayed "
                "result; they do not start a new training run."
            ),
        },
        "catalog": catalog,
        "genres": genres,
        "existingUsers": existing_users,
        "newUser": {
            "userId": 999999,
            "minRatings": POPULAR_MIN_RATINGS_ML1M,
            "recommendations": [
                movie_card(movies, movie_id, average, ratingsCount=count)
                for movie_id, average, count in popular
            ],
        },
        "modelRmseMl1m": round(rmse, 6),
        "performance": {
            "serialSample": {
                "label": "Serial ALS",
                "dataset": "Sample dataset",
                "ratings": 3000,
                "rmse": 0.9428,
                "timeSec": 0.147,
                "source": "Recorded correctness run in README",
            },
            "sparkSample": {
                "label": "Spark ALS",
                "dataset": "Sample dataset",
                "ratings": 3000,
                "rmse": 0.9466,
                "rmseDiffVsSerial": 0.0038,
                "source": "Recorded correctness run in README",
            },
            "benchmark": {
                "dataset": "MovieLens 1M",
                "ratings": len(ratings),
                "settings": (
                    "rank=10, regParam=0.1, maxIter=5, seed=42, "
                    "3 repetitions per worker count"
                ),
                "rmse": 0.889161,
                "workers": benchmark_workers(
                    REPO_ROOT / "benchmarks" / "results.csv"
                ),
            },
        },
    }

    (WEB_DIR / "data.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (WEB_DIR / "data.js").write_text(
        "window.CINESYNC_DATA = "
        + json.dumps(data, ensure_ascii=False, indent=2)
        + ";\n",
        encoding="utf-8",
    )
    print(f"Done. Test RMSE={rmse:.6f} on {n_eval} evaluated samples.")
    print(f"Wrote {WEB_DIR / 'data.json'} and {WEB_DIR / 'data.js'}")


if __name__ == "__main__":
    main()
