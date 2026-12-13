# Dataset: MovieLens

- **Source:** GroupLens Research — https://grouplens.org/datasets/movielens/
- **Paper / Citation:** F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4: 19:1–19:19. https://doi.org/10.1145/2827872
- **Licence:** Free for research and educational use (see `README` inside the downloaded archive).

## Available Sizes
1. **`data/sample/`** (committed, `< 100 KB`): 200 users, 100 movies, ~3,000 ratings in CSV format (`userId,movieId,rating,timestamp`) so the demo and `tests/test_correctness.py` run offline.
2. **MovieLens 1M (`ml-1m`, ~6 MB zip / ~24 MB extracted):** 1,000,209 ratings from 6,040 users on 3,706 movies. Downloaded via `bash data/download.sh`.
3. **MovieLens 25M (`ml-25m`, ~250 MB zip):** Stretch dataset for scaling experiments (`bash data/download.sh 25m`).
