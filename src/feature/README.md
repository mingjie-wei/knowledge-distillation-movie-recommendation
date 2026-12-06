# Feature preparation reference

Prepare movie content, titles, user profiles, ZIP codes, and interaction context here. Notebooks 02 and 03 select features independently for the teacher and ordinary student. Notebook 04 uses the ordinary student’s selected features for KD.

## From a raw rating to a prediction

A MovieLens rating contains `user_id`, `movie_id`, `rating` and a Unix `timestamp`. `movies.dat` supplies title and genre metadata; `users.dat` supplies age category, occupation category, gender and ZIP. Raw IDs identify records.

The prediction time is the start of a fixed UTC hour. A training example predicts the positive movies (ratings 4 or 5) in that hour from earlier positive ratings. The first positive hour of a user supplies context only because it has no earlier positive history. Histories are ordered by hour, with movie ID breaking ties within an hour; the 50-item window can cut through a historical hour. Movie IDs are mapped into the frozen catalog of movies with positive training ratings. Item 0 is padding. Every movie rated before the target hour, including a low-rated movie outside the last 50 inputs, is excluded from ranking.

Validation and test each use one eligible hour per user. Users need at least five positive training ratings. Histories include positive interactions recorded before the prediction hour, including earlier validation interactions for test queries.

## Variables and transformations

| Group / module | Raw variable | Prepared representation | How the model uses it |
| --- | --- | --- | --- |
| Core sequence, prepared by `src/data/` | Movie ID | Last 50 positive catalog item IDs, in historical order, left-padded with 0 | A learned item vector plus a position vector; the same item table scores candidates |
| `content` / `movie_content.py` | Genre string, e.g. `Comedy\|Romance` | Multi-hot vector over training-catalog genres, with a zero padding row | Divide by the number of genres, then project to the model’s hidden width |
| `content` / `movie_content.py` | Terminal year in title, e.g. `(1995)` | Two values: standardized year and a missing-year flag | Project and add to the genre contribution, for both historical and candidate movies |
| `text` / `movie_text.py` | Movie title | Strip terminal release year; lowercase; extract `[a-z0-9]+` tokens; sorted vocabulary from training catalog; right-pad titles with 0 | Learn 8-dimensional token embeddings, average non-padding tokens, then project to hidden width; use for both history and candidates |
| `profile` / `user_profile.py` | Age category | Categorical ID | Learn a 4-dimensional embedding |
| `profile` / `user_profile.py` | Occupation code | Categorical ID | Learn a 4-dimensional embedding |
| `profile` / `user_profile.py` | Recorded gender | Categorical ID | Learn a 4-dimensional embedding; concatenate all three profile vectors and project to hidden width, then add to the user representation |
| `location` / `location.py` | ZIP code | Exact string category if represented by at least 5 distinct training-example users; rare training ZIP=1; unseen ZIP=0 | Learn a 4-dimensional embedding and project into the user representation |
| `context` / `interaction_context.py` | Historical rating strength | Rating 4→1, rating 5→2, padding→0 | One 4-dimensional embedding per context variable at each history position |
| `context` / `interaction_context.py` | Historical hour recency | Prediction-hour start minus historical-hour start, bucketed | Distinguishes recent from older feedback |
| `context` / `interaction_context.py` | Previous positive-hour gap | Gap from that historical hour to the same user’s preceding positive catalog hour; first hour=0 | Encodes spacing between completed historical rating hours, including a preceding hour outside the model’s 50-item window |
| `context` / `interaction_context.py` | Historical hour membership | 1 if the hour contains one positive catalog rating, 2 if multiple; padding=0 | Indicates whether an interaction belongs to a historical rating batch; concatenate four context vectors and project into the history item representation |

“32” in the ordinary student configuration is the **hidden vector width**. Movie IDs, positions and projected feature groups all contribute vectors of that width. Teacher width is configurable independently.

Time buckets use edges `[1 hour, 1 day, 7 days, 30 days, 365 days]`. The code applies `searchsorted(..., side='right') + 1`, giving six non-padding bucket IDs. An exact boundary enters the next bucket. Zero is reserved for padding or an unavailable previous-hour gap. All movies within a historical hour share its recency, gap and membership features. These values describe the user’s completed rating hours.

Year mean and sample standard deviation are fitted across catalog movies. Missing years use the mean and set the missing flag; a missing/zero standard deviation falls back to 1. Genres and title vocabulary are fitted on the catalog. Profile mappings are fitted on users who contribute actual training examples. Age/occupation/gender values absent from these mappings become 0. ZIP distinguishes known rare values from values never seen in this fitted population. Movie features cover the training catalog.

## Saved files

- `pipeline.py` joins metadata, checks timestamps, and writes `features.npz` plus `feature_schema.json`. The schema records category maps, normalization values, the context length, and checks tying features to their canonical data files.
- `features.npz` holds `genre`, `year`, `text`, and packed `train`/`val` inputs. Each split also retains user IDs and target-hour starts to verify row alignment.
- A packed input has 254 integers: 50 item IDs, 50 × 4 context IDs in position-major order, then age, occupation, gender and ZIP IDs. Float genre/year tables are separate and stored in feature-model checkpoints as buffers.
- `src/training/feature_model.py` performs learned embedding, projection and combination. `src/training/factory.py` builds either feature-aware SASRec or the ID-only baseline from the selected configuration.
- Notebook 05 applies the saved mappings to test inputs with `--transform-test`, then saves `test_features.npz` and its metadata.

From the repository root:

```bash
python -m src.feature.pipeline --source data/raw/ml-1m.zip \
  --data-dir outputs/processed --output-dir outputs/workflow/example/features
```

Choose a new output directory and keep the data, features, and selected models in the same run folder.

## Data assumptions

Release year comes from the movie title. Candidate movies come from the full training catalog, including movies first observed later in the training period. User profiles are static MovieLens snapshots. ZIP codes with few training users share a rare-category ID.

Feature-removal experiments measure validation performance after retraining. Integrated Gradients measures each feature group’s contribution to a fitted model’s score relative to a reference input. Use the retrained comparisons to select features and the attributions to explain predictions.
