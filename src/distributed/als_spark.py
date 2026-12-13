"""Distributed PySpark ALS recommender + CineSync Extension (CrossValidator + Cold-Start Fallback)."""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.recommendation import ALS
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import FloatType, IntegerType, StructField, StructType


def load_ratings_spark(spark: SparkSession, path: str) -> DataFrame:
    """Load ratings from CSV (userId,movieId,rating,...) or MovieLens :: format."""
    with open(path, "r", encoding="utf-8") as f:
        first_line = f.readline()

    if "::" in first_line:
        raw = spark.read.text(path)
        parts = F.split(raw["value"], "::")
        return raw.select(
            parts.getItem(0).cast(IntegerType()).alias("userId"),
            parts.getItem(1).cast(IntegerType()).alias("movieId"),
            parts.getItem(2).cast(FloatType()).alias("rating"),
        )

    schema = StructType(
        [
            StructField("userId", IntegerType(), True),
            StructField("movieId", IntegerType(), True),
            StructField("rating", FloatType(), True),
        ]
    )
    has_header = first_line.lower().startswith("userid")
    return (
        spark.read.option("header", str(has_header).lower())
        .schema(schema)
        .csv(path)
        .dropna()
    )


def compute_popular_fallback_spark(
    train_df: DataFrame, min_ratings: int = 5, top_k: int = 5
) -> List[Tuple[int, float, int]]:
    """Compute most-popular movies fallback in Spark for brand-new (cold-start) users."""
    agg = (
        train_df.groupBy("movieId")
        .agg(F.avg("rating").alias("avg_rating"), F.count("rating").alias("cnt"))
        .filter(F.col("cnt") >= min_ratings)
        .orderBy(F.desc("avg_rating"), F.desc("cnt"), F.asc("movieId"))
        .limit(top_k)
        .collect()
    )
    if not agg:
        agg = (
            train_df.groupBy("movieId")
            .agg(F.avg("rating").alias("avg_rating"), F.count("rating").alias("cnt"))
            .orderBy(F.desc("avg_rating"), F.desc("cnt"), F.asc("movieId"))
            .limit(top_k)
            .collect()
        )
    return [(int(r["movieId"]), float(r["avg_rating"]), int(r["cnt"])) for r in agg]


def recommend_for_user_spark(
    spark: SparkSession,
    model,
    train_df: DataFrame,
    user_id: int,
    popular_fallback: List[Tuple[int, float, int]],
    top_k: int = 5,
) -> Tuple[str, List[List[float]]]:
    """Recommend top-K unseen movies using ALS, or popular fallback if user is unseen."""
    user_exists = train_df.filter(F.col("userId") == user_id).limit(1).count() > 0
    if not user_exists:
        return "popular_fallback", [[m, round(avg, 4)] for m, avg, _ in popular_fallback[:top_k]]

    seen = {
        int(r["movieId"])
        for r in train_df.filter(F.col("userId") == user_id).select("movieId").collect()
    }
    user_df = spark.createDataFrame([(user_id,)], ["userId"])
    recs_row = model.recommendForUserSubset(user_df, top_k + len(seen)).collect()
    if not recs_row:
        return "popular_fallback", [[m, round(avg, 4)] for m, avg, _ in popular_fallback[:top_k]]

    recs = []
    for rec in recs_row[0]["recommendations"]:
        m_id = int(rec["movieId"])
        if m_id not in seen:
            recs.append([m_id, round(float(rec["rating"]), 4)])
        if len(recs) >= top_k:
            break
    return "als", recs


def run_single_als(
    spark: SparkSession,
    train_df: DataFrame,
    test_df: DataFrame,
    rank: int,
    reg_param: float,
    max_iter: int,
    seed: int,
):
    """Train a single Spark ALS model and return (model, rmse, n_eval)."""
    als = ALS(
        userCol="userId",
        itemCol="movieId",
        ratingCol="rating",
        rank=rank,
        regParam=reg_param,
        maxIter=max_iter,
        seed=seed,
        coldStartStrategy="drop",
        nonnegative=False,
    )
    model = als.fit(train_df)
    preds = model.transform(test_df)
    n_eval = preds.count()
    evaluator = RegressionEvaluator(
        metricName="rmse", labelCol="rating", predictionCol="prediction"
    )
    rmse = evaluator.evaluate(preds)
    return model, rmse, n_eval


def run_cross_validator_tuning(
    train_df: DataFrame,
    test_df: DataFrame,
    max_iter: int,
    seed: int,
    parallelism: int,
    num_folds: int = 3,
):
    """CineSync Extension: Parallel CrossValidator tuning over rank and regParam."""
    als = ALS(
        userCol="userId",
        itemCol="movieId",
        ratingCol="rating",
        maxIter=max_iter,
        seed=seed,
        coldStartStrategy="drop",
        nonnegative=False,
    )
    ranks = [5, 10, 20]
    regs = [0.01, 0.1, 0.5]
    param_grid = (
        ParamGridBuilder()
        .addGrid(als.rank, ranks)
        .addGrid(als.regParam, regs)
        .build()
    )
    evaluator = RegressionEvaluator(
        metricName="rmse", labelCol="rating", predictionCol="prediction"
    )
    cv = CrossValidator(
        estimator=als,
        estimatorParamMaps=param_grid,
        evaluator=evaluator,
        numFolds=num_folds,
        parallelism=parallelism,
        seed=seed,
    )

    t0 = time.perf_counter()
    cv_model = cv.fit(train_df)
    tuning_time = time.perf_counter() - t0

    grid_results: List[Dict[str, float]] = []
    for params, metric in zip(param_grid, cv_model.avgMetrics):
        grid_results.append(
            {
                "rank": int(params[als.rank]),
                "regParam": float(params[als.regParam]),
                "cv_rmse": round(float(metric), 6),
            }
        )

    best_model = cv_model.bestModel
    preds = best_model.transform(test_df)
    test_rmse = evaluator.evaluate(preds)
    n_eval = preds.count()
    return best_model, grid_results, test_rmse, n_eval, tuning_time


def main() -> None:
    parser = argparse.ArgumentParser(description="Distributed PySpark ALS + CineSync Extension")
    parser.add_argument("--data", default="data/sample/ratings.csv")
    parser.add_argument("--master", default="spark://spark-master:7077")
    parser.add_argument("--rank", type=int, default=10)
    parser.add_argument("--reg", type=float, default=0.1)
    parser.add_argument("--max-iter", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--partitions", type=int, default=8)
    parser.add_argument("--tune", action="store_true", help="Run CineSync CrossValidator tuning")
    parser.add_argument("--parallelism", type=int, default=2, help="CrossValidator parallelism")
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    spark = (
        SparkSession.builder.appName("CineSync-ALS")
        .master(args.master)
        .config("spark.sql.shuffle.partitions", str(args.partitions))
        .config("spark.default.parallelism", str(args.partitions))
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    try:
        t0 = time.perf_counter()
        ratings_df = load_ratings_spark(spark, args.data).repartition(args.partitions).cache()
        num_ratings = ratings_df.count()
        bucket_col = (
            (F.col("userId").cast("long") * 2654435761
             + F.col("movieId").cast("long") * 2246822519
             + F.lit(args.seed))
            % 100
        )
        train_df = ratings_df.filter(bucket_col >= 20).cache()
        test_df = ratings_df.filter(bucket_col < 20).cache()

        grid_results = []
        tuning_time = None
        if args.tune:
            model, grid_results, rmse, n_eval, tuning_time = run_cross_validator_tuning(
                train_df,
                test_df,
                max_iter=args.max_iter,
                seed=args.seed,
                parallelism=args.parallelism,
            )
            best_rank = model.rank
            best_reg = None
            if grid_results:
                best_entry = min(grid_results, key=lambda x: x["cv_rmse"])
                best_reg = best_entry["regParam"]
        else:
            model, rmse, n_eval = run_single_als(
                spark, train_df, test_df, args.rank, args.reg, args.max_iter, args.seed
            )
            best_rank = args.rank
            best_reg = args.reg

        elapsed = time.perf_counter() - t0
        popular = compute_popular_fallback_spark(train_df, min_ratings=5, top_k=args.top_k)
        mode_known, recs_known = recommend_for_user_spark(
            spark, model, train_df, 1, popular, args.top_k
        )
        mode_new, recs_new = recommend_for_user_spark(
            spark, model, train_df, 999999, popular, args.top_k
        )

        result = {
            "mode": "distributed_tuned" if args.tune else "distributed",
            "data": args.data,
            "master": args.master,
            "num_ratings": num_ratings,
            "rank": best_rank,
            "reg_param": best_reg,
            "max_iter": args.max_iter,
            "rmse": round(float(rmse), 6),
            "evaluated_test_samples": n_eval,
            "elapsed_sec": round(elapsed, 4),
            "tuning_time_sec": round(tuning_time, 4) if tuning_time is not None else None,
            "parallelism": args.parallelism if args.tune else None,
            "grid_results": grid_results,
            "user1_mode": mode_known,
            "user1_top_k": recs_known,
            "new_user_mode": mode_new,
            "new_user_top_k": recs_new,
        }

        print(
            f"[Spark ALS] ratings={num_ratings} | rank={best_rank} reg={best_reg} "
            f"| RMSE={rmse:.4f} (n={n_eval}) | time={elapsed:.3f}s"
        )
        if grid_results:
            print("  CrossValidator Grid (rank, regParam -> CV RMSE):")
            for g in grid_results:
                print(f"    rank={g['rank']:>2}, regParam={g['regParam']:<4} -> CV RMSE={g['cv_rmse']:.4f}")
            print(f"  Tuning time (parallelism={args.parallelism}): {tuning_time:.3f}s")
        print(f"  User 1 ({mode_known}): {recs_known}")
        print(f"  Brand-new user 999999 ({mode_new}): {recs_new}")

        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
