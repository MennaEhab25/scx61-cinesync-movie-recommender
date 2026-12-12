#!/usr/bin/env python3
"""Train CineSync ALS live in Spark and export website data from that model.

Run inside the spark-master container by web/server.py:

    spark-submit --master spark://spark-master:7077 web/live_recommend.py

Writes:
  web/live_data.json          same schema as web/data.json, but every factor,
                              recommendation and RMSE comes from the model
                              trained in THIS run
  /tmp/cinesync_live_result.json   {rmse, elapsed_sec, trainedAt, n_eval}
"""

import json
import re
import time
from datetime import datetime
from pathlib import Path

from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.recommendation import ALS
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import FloatType, IntegerType

RANK, REG, MAX_ITER, SEED, PARTITIONS = 10, 0.1, 10, 42, 8
CATALOG_SIZE = 600
USER_IDS = list(range(1, 21))
MIN_RATINGS_FALLBACK = 100


def load_movies(path="data/ml-1m/movies.dat"):
    movies = {}
    with open(path, encoding="latin-1") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("::")
            if len(parts) != 3:
                continue
            movie_id, title, genres = parts
            match = re.search(r"\((\d{4})\)\s*$", title)
            movies[int(movie_id)] = {
                "title": title,
                "year": int(match.group(1)) if match else None,
                "genres": genres.split("|") if genres else [],
            }
    return movies


def main():
    t0 = time.perf_counter()
    spark = (
        SparkSession.builder.appName("CineSync-Live-Recommendations")
        .master("spark://spark-master:7077")
        .config("spark.sql.shuffle.partitions", str(PARTITIONS))
        .config("spark.default.parallelism", str(PARTITIONS))
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    try:
        print("[live] loading MovieLens 1M ratings...", flush=True)
        raw = spark.read.text("data/ml-1m/ratings.dat")
        parts = F.split(raw["value"], "::")
        ratings = raw.select(
            parts.getItem(0).cast(IntegerType()).alias("userId"),
            parts.getItem(1).cast(IntegerType()).alias("movieId"),
            parts.getItem(2).cast(FloatType()).alias("rating"),
        ).repartition(PARTITIONS).cache()
        num_ratings = ratings.count()
        print(f"[live] ratings loaded: {num_ratings}", flush=True)

        bucket = (
            (F.col("userId").cast("long") * 2654435761
             + F.col("movieId").cast("long") * 2246822519
             + F.lit(SEED)) % 100
        )
        train = ratings.filter(bucket >= 20).cache()
        test = ratings.filter(bucket < 20).cache()
        print(f"[live] train={train.count()} test={test.count()} (80/20 hash split)", flush=True)

        print(f"[live] training Spark ALS rank={RANK} regParam={REG} "
              f"maxIter={MAX_ITER} seed={SEED}...", flush=True)
        als = ALS(userCol="userId", itemCol="movieId", ratingCol="rating",
                  rank=RANK, regParam=REG, maxIter=MAX_ITER, seed=SEED,
                  coldStartStrategy="drop", nonnegative=False)
        model = als.fit(train)
        preds = model.transform(test)
        n_eval = preds.count()
        rmse = RegressionEvaluator(
            metricName="rmse", labelCol="rating", predictionCol="prediction"
        ).evaluate(preds)
        print(f"[live] training done. RMSE={rmse:.6f} on {n_eval} test ratings", flush=True)

        movies = load_movies()
        item_factors = {
            int(r["id"]): [round(float(x), 6) for x in r["features"]]
            for r in model.itemFactors.collect()
        }
        user_factors = {
            int(r["id"]): [round(float(x), 6) for x in r["features"]]
            for r in model.userFactors.collect()
            if int(r["id"]) in USER_IDS
        }

        stats = {
            int(r["movieId"]): (float(r["avg"]), int(r["cnt"]))
            for r in train.groupBy("movieId")
            .agg(F.avg("rating").alias("avg"), F.count("rating").alias("cnt"))
            .collect()
        }
        catalog_ids = sorted(stats, key=lambda m: -stats[m][1])[:CATALOG_SIZE]
        catalog = []
        for movie_id in catalog_ids:
            if movie_id not in movies or movie_id not in item_factors:
                continue
            avg, cnt = stats[movie_id]
            catalog.append({
                "movieId": movie_id,
                "title": movies[movie_id]["title"],
                "year": movies[movie_id]["year"],
                "genres": movies[movie_id]["genres"],
                "avgRating": round(avg, 4),
                "ratingsCount": cnt,
                "factors": item_factors[movie_id],
            })
        catalog.sort(key=lambda m: -m["ratingsCount"])
        print(f"[live] catalog exported: {len(catalog)} movies with live factors", flush=True)

        def dot(a, b):
            return sum(x * y for x, y in zip(a, b))

        existing_users = {}
        train_rows = (
            train.filter(F.col("userId").isin(USER_IDS))
            .select("userId", "movieId", "rating").collect()
        )
        by_user = {}
        for r in train_rows:
            by_user.setdefault(int(r["userId"]), []).append(
                (int(r["movieId"]), float(r["rating"])))
        for user_id in USER_IDS:
            if user_id not in user_factors:
                continue
            history_rows = sorted(by_user.get(user_id, []),
                                  key=lambda x: (-x[1], x[0]))
            seen = [m for m, _ in history_rows]
            factor = user_factors[user_id]
            scored = sorted(
                ((dot(factor, m["factors"]), m) for m in catalog
                 if m["movieId"] not in set(seen)),
                key=lambda x: -x[0],
            )[:10]
            existing_users[str(user_id)] = {
                "userId": user_id,
                "trainRatings": len(seen),
                "factor": factor,
                "seenMovieIds": seen,
                "history": [
                    {"movieId": m, "title": movies[m]["title"],
                     "year": movies[m]["year"], "genres": movies[m]["genres"],
                     "rating": rating}
                    for m, rating in history_rows[:5] if m in movies
                ],
                "recommendations": [
                    {"movieId": m["movieId"], "title": m["title"],
                     "year": m["year"], "genres": m["genres"],
                     "score": round(score, 4)}
                    for score, m in scored
                ],
            }
        print(f"[live] existing users exported: {len(existing_users)}", flush=True)

        popular = sorted(
            ((avg, cnt, m) for m, (avg, cnt) in stats.items()
             if cnt >= MIN_RATINGS_FALLBACK and m in movies),
            key=lambda x: (-x[0], -x[1], x[2]),
        )[:10]
        new_user = {
            "userId": 999999,
            "minRatings": MIN_RATINGS_FALLBACK,
            "recommendations": [
                {"movieId": m, "title": movies[m]["title"],
                 "year": movies[m]["year"], "genres": movies[m]["genres"],
                 "score": round(avg, 4), "ratingsCount": cnt}
                for avg, cnt, m in popular
            ],
        }

        performance = {}
        existing = Path("web/data.json")
        if existing.exists():
            try:
                performance = json.loads(existing.read_text()).get("performance", {})
            except Exception:
                performance = {}

        trained_at = datetime.now().isoformat(timespec="seconds")
        data = {
            "meta": {
                "dataset": "MovieLens 1M",
                "ratings": num_ratings,
                "settings": {"rank": RANK, "regParam": REG,
                             "maxIter": MAX_ITER, "seed": SEED,
                             "split": "80/20 deterministic hash"},
                "recommendationsSource":
                    f"Live Spark ALS model trained at {trained_at} "
                    f"(rank={RANK}, regParam={REG}, maxIter={MAX_ITER}, seed={SEED}).",
                "performanceSource":
                    "Live runs measured in this session; recorded benchmark "
                    "kept only as reference.",
                "interactiveCatalogSize": len(catalog),
                "interactiveNote":
                    "Browser computes scores from the live-trained ALS "
                    "user/item factors exported by web/live_recommend.py.",
                "trainedAt": trained_at,
            },
            "catalog": catalog,
            "genres": sorted({g for m in catalog for g in m["genres"]}),
            "existingUsers": existing_users,
            "newUser": new_user,
            "modelRmseMl1m": round(float(rmse), 6),
            "performance": performance,
        }
        Path("web/live_data.json").write_text(json.dumps(data))
        elapsed = time.perf_counter() - t0
        Path("/tmp/cinesync_live_result.json").write_text(json.dumps({
            "rmse": round(float(rmse), 6),
            "elapsed_sec": round(elapsed, 1),
            "n_eval": n_eval,
            "trainedAt": trained_at,
        }))
        print(f"[live] exported web/live_data.json in {elapsed:.1f}s. "
              f"RMSE={rmse:.6f}", flush=True)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
