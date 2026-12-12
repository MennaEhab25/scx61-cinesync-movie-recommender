# CineSync Website — Whole Site Live

Interactive demo website for the CineSync distributed movie recommender
(SCx61 Distributed Computing, BFCAI, Benha University).

## Run it LIVE (the intended way)

From the repository root, with Docker running:

```bash
python3 web/server.py
```

Open <http://localhost:8000>. The page detects the local backend and the
WHOLE site switches to LIVE mode: a "LIVE — real cluster" badge and a live
terminal drawer visible from every tab, streaming the real command output
line by line with an elapsed timer. Every number shown in live mode is
measured from the run that just happened on your machine.

- **Recommendations** — "Train live model" trains Spark ALS on MovieLens 1M
  (`web/live_recommend.py`, rank=10, regParam=0.1, maxIter=10, seed=42),
  then Existing User / Try It Yourself / Explore all run on the factors
  exported from that live-trained model, with its real RMSE and train time.
- **Performance** — pick 1/2/4/6 workers and "Run live": the cluster is
  scaled and ALS (maxIter=5) really trains; the card, chart and table
  accumulate your live runs, speedup computed against your live 1-worker
  run. "Run serial live" measures the serial baseline the same way.
  Recorded benchmark values remain only as a small reference line.
- **Fault Tolerance** — Break / Observe / Recover / Verify: start training
  on 4 workers, kill one worker container mid-run (`docker kill`), watch
  Spark retry its tasks on the survivors in the live terminal, recover it
  (`docker start`), and verify the measured RMSE. See
  `docs/BREAK_FIX_DEMO.md`. Terminal equivalent:
  `bash scripts/fault_injection_demo.sh` (or `bash run.sh fault`).
- English/Arabic toggle with RTL. One live run at a time across the site.

Safety: the backend binds to 127.0.0.1 only and runs fixed whitelisted
commands; parameters are validated against enums and nothing from the
browser is executed as shell input.

## Fallback (no backend)

`web/index.html` is self-contained and opens directly as a file. Without
the backend, Performance shows the recorded benchmark and Fault Tolerance
runs a clearly labeled interactive simulation. Nothing recorded or
simulated is ever presented as live.

## Data notes

- Movie titles mapped by `movieId` from MovieLens 1M; interactive catalog
  is 600 movies / 20 users, a demo sample of the full 1,000,209 ratings.
- Embedded demo model RMSE 0.866879 (maxIter=10); recorded performance
  benchmark RMSE 0.889161 (maxIter=5); Serial performance card is from the
  sample-dataset correctness test, Spark benchmark on MovieLens 1M, so
  their runtimes are not directly comparable.
- Popularity fallback ranks by average rating after a minimum-ratings
  threshold (100 on MovieLens 1M for the website data).

Screenshots are in `web/screens/`.
