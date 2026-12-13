"""Serial (single-process) ALS-WR baseline matching Spark MLlib's formulation."""

import argparse
import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def load_ratings(path: str) -> List[Tuple[int, int, float]]:
    """Load ratings from CSV (userId,movieId,rating,...) or MovieLens :: format."""
    ratings: List[Tuple[int, int, float]] = []
    with open(path, "r", encoding="utf-8") as f:
        first = f.readline()
        if "::" in first:
            parts = first.strip().split("::")
            ratings.append((int(parts[0]), int(parts[1]), float(parts[2])))
            for line in f:
                p = line.strip().split("::")
                if len(p) >= 3:
                    ratings.append((int(p[0]), int(p[1]), float(p[2])))
        else:
            reader = csv.reader(f)
            # If first line was not a header, parse it
            if first and not first.lower().startswith("userid"):
                p = next(csv.reader([first]))
                ratings.append((int(p[0]), int(p[1]), float(p[2])))
            for p in reader:
                if len(p) >= 3:
                    ratings.append((int(p[0]), int(p[1]), float(p[2])))
    return ratings


def train_test_split(
    ratings: List[Tuple[int, int, float]], test_ratio: float = 0.2, seed: int = 42
) -> Tuple[List[Tuple[int, int, float]], List[Tuple[int, int, float]]]:
    """Partition-independent deterministic train/test split matching Spark."""
    threshold = int(test_ratio * 100)
    train: List[Tuple[int, int, float]] = []
    test: List[Tuple[int, int, float]] = []
    for u, m, r in ratings:
        bucket = (u * 2654435761 + m * 2246822519 + seed) % 100
        if bucket < threshold:
            test.append((u, m, r))
        else:
            train.append((u, m, r))
    return train, test


def train_als_serial(
    train: List[Tuple[int, int, float]],
    rank: int = 10,
    reg_param: float = 0.1,
    max_iter: int = 10,
    seed: int = 42,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """Single-process Alternating Least Squares with Weighted-Lambda Regularization."""
    rng = np.random.default_rng(seed)

    user_ratings: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
    item_ratings: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
    for u, m, r in train:
        user_ratings[u].append((m, r))
        item_ratings[m].append((u, r))

    users = sorted(user_ratings.keys())
    items = sorted(item_ratings.keys())

    # Initialize factors with small positive random values
    X = {u: rng.normal(0.0, 0.1, size=rank) for u in users}
    Y = {m: rng.normal(0.0, 0.1, size=rank) for m in items}
    eye = np.eye(rank, dtype=np.float64)

    for _ in range(max_iter):
        # Update user factors (items fixed)
        for u in users:
            obs = user_ratings[u]
            n_u = len(obs)
            Y_u = np.array([Y[m] for m, _ in obs], dtype=np.float64)
            r_u = np.array([r for _, r in obs], dtype=np.float64)
            A = Y_u.T @ Y_u + (reg_param * n_u) * eye
            b = Y_u.T @ r_u
            X[u] = np.linalg.solve(A, b)

        # Update item factors (users fixed)
        for m in items:
            obs = item_ratings[m]
            n_m = len(obs)
            X_m = np.array([X[u] for u, _ in obs], dtype=np.float64)
            r_m = np.array([r for _, r in obs], dtype=np.float64)
            A = X_m.T @ X_m + (reg_param * n_m) * eye
            b = X_m.T @ r_m
            Y[m] = np.linalg.solve(A, b)

    return X, Y


def evaluate_rmse(
    test: List[Tuple[int, int, float]],
    X: Dict[int, np.ndarray],
    Y: Dict[int, np.ndarray],
) -> Tuple[float, int]:
    """Compute RMSE on test pairs where both user and item are known (drop cold-start)."""
    sq_errs: List[float] = []
    for u, m, r in test:
        if u in X and m in Y:
            pred = float(np.dot(X[u], Y[m]))
            sq_errs.append((r - pred) ** 2)
    if not sq_errs:
        return float("nan"), 0
    return math.sqrt(sum(sq_errs) / len(sq_errs)), len(sq_errs)


def compute_popular_movies(
    train: List[Tuple[int, int, float]], min_ratings: int = 5, top_k: int = 5
) -> List[Tuple[int, float, int]]:
    """Most-popular fallback ranked by average rating among movies with >= min_ratings."""
    stats: Dict[int, List[float]] = defaultdict(list)
    for _, m, r in train:
        stats[m].append(r)
    ranked = [
        (m, sum(rs) / len(rs), len(rs))
        for m, rs in stats.items()
        if len(rs) >= min_ratings
    ]
    if not ranked:
        ranked = [(m, sum(rs) / len(rs), len(rs)) for m, rs in stats.items()]
    ranked.sort(key=lambda x: (-x[1], -x[2], x[0]))
    return ranked[:top_k]


def recommend_for_user(
    user_id: int,
    X: Dict[int, np.ndarray],
    Y: Dict[int, np.ndarray],
    seen_movies: set,
    popular_fallback: List[Tuple[int, float, int]],
    top_k: int = 5,
) -> Tuple[str, List[Tuple[int, float]]]:
    """Return ('als', recs) for known users or ('popular_fallback', recs) for new users."""
    if user_id not in X:
        return "popular_fallback", [(m, avg) for m, avg, _ in popular_fallback[:top_k]]
    u_vec = X[user_id]
    scores = [
        (m, float(np.dot(u_vec, y_vec)))
        for m, y_vec in Y.items()
        if m not in seen_movies
    ]
    scores.sort(key=lambda x: (-x[1], x[0]))
    return "als", scores[:top_k]


def main() -> None:
    parser = argparse.ArgumentParser(description="Serial ALS Baseline")
    parser.add_argument("--data", default="data/sample/ratings.csv")
    parser.add_argument("--rank", type=int, default=10)
    parser.add_argument("--reg", type=float, default=0.1)
    parser.add_argument("--max-iter", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    t0 = time.perf_counter()
    ratings = load_ratings(args.data)
    train, test = train_test_split(ratings, test_ratio=0.2, seed=args.seed)
    X, Y = train_als_serial(
        train, rank=args.rank, reg_param=args.reg, max_iter=args.max_iter, seed=args.seed
    )
    rmse, n_eval = evaluate_rmse(test, X, Y)
    elapsed = time.perf_counter() - t0

    popular = compute_popular_movies(train, min_ratings=5, top_k=args.top_k)
    seen_u1 = {m for u, m, _ in train if u == 1}
    mode_known, recs_known = recommend_for_user(1, X, Y, seen_u1, popular, args.top_k)
    mode_new, recs_new = recommend_for_user(999999, X, Y, set(), popular, args.top_k)

    result = {
        "mode": "serial",
        "data": args.data,
        "num_ratings": len(ratings),
        "rank": args.rank,
        "reg_param": args.reg,
        "max_iter": args.max_iter,
        "rmse": round(rmse, 6),
        "evaluated_test_samples": n_eval,
        "elapsed_sec": round(elapsed, 4),
        "user1_mode": mode_known,
        "user1_top_k": [[m, round(s, 4)] for m, s in recs_known],
        "new_user_mode": mode_new,
        "new_user_top_k": [[m, round(s, 4)] for m, s in recs_new],
    }

    print(
        f"[Serial ALS] ratings={len(ratings)} | rank={args.rank} reg={args.reg} "
        f"| RMSE={rmse:.4f} (n={n_eval}) | time={elapsed:.3f}s"
    )
    print(f"  User 1 ({mode_known}): {result['user1_top_k']}")
    print(f"  Brand-new user 999999 ({mode_new}): {result['new_user_top_k']}")

    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
