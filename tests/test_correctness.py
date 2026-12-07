"""Correctness test: compares serial ALS baseline against distributed PySpark ALS."""

import json
import subprocess
import sys
from pathlib import Path


def run_cmd(cmd: list[str]) -> None:
    print(f"Running: {' '.join(cmd)}")
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        print(f"FAIL: command exited with code {res.returncode}")
        sys.exit(1)


def main() -> None:
    serial_json = Path("/tmp/cinesync_serial.json")
    spark_json = Path("/tmp/cinesync_spark.json")

    run_cmd(
        [
            sys.executable,
            "src/serial/als_serial.py",
            "--data",
            "data/sample/ratings.csv",
            "--rank",
            "10",
            "--reg",
            "0.1",
            "--max-iter",
            "10",
            "--seed",
            "42",
            "--json-out",
            str(serial_json),
        ]
    )

    run_cmd(
        [
            "spark-submit",
            "--master",
            "spark://spark-master:7077",
            "src/distributed/als_spark.py",
            "--data",
            "data/sample/ratings.csv",
            "--rank",
            "10",
            "--reg",
            "0.1",
            "--max-iter",
            "10",
            "--seed",
            "42",
            "--partitions",
            "4",
            "--json-out",
            str(spark_json),
        ]
    )

    s = json.loads(serial_json.read_text(encoding="utf-8"))
    d = json.loads(spark_json.read_text(encoding="utf-8"))

    rmse_diff = abs(s["rmse"] - d["rmse"])
    pop_serial = {m for m, _ in s["new_user_top_k"]}
    pop_spark = {m for m, _ in d["new_user_top_k"]}
    pop_overlap = len(pop_serial & pop_spark)

    print("\n=== Correctness Comparison ===")
    print(f"Ratings count : serial={s['num_ratings']} | spark={d['num_ratings']}")
    print(f"Test RMSE     : serial={s['rmse']:.4f} | spark={d['rmse']:.4f} | diff={rmse_diff:.4f}")
    print(f"User 1 mode   : serial={s['user1_mode']} | spark={d['user1_mode']}")
    print(f"New user mode : serial={s['new_user_mode']} | spark={d['new_user_mode']}")
    print(f"Popular overlap (top-5): {pop_overlap}/5")

    ok = (
        s["num_ratings"] == d["num_ratings"]
        and s["evaluated_test_samples"] == d["evaluated_test_samples"]
        and rmse_diff <= 0.05
        and s["user1_mode"] == "als"
        and d["user1_mode"] == "als"
        and s["new_user_mode"] == "popular_fallback"
        and d["new_user_mode"] == "popular_fallback"
        and pop_overlap == 5
    )

    if ok:
        print("PASS")
        sys.exit(0)
    else:
        print("FAIL")
        sys.exit(1)


if __name__ == "__main__":
    main()
