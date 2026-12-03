# T20 Ball Outcome Model

This script predicts the result of each delivery in a T20 match using a lgm classifier.
For each ball, the model gives a probability for each of these 8 classes:

`0`, `1`, `2`, `3`, `4`, `6`, `Wicket`, `Wide`

The initial project sat within a pipeline of baselines for an inplay cricket simulation model. Ultimately, a decoder model that encodes batter and bowler history shall be used. This model represents an intermediate step between empirical baseline and the decoder model.

## Requirements

- Python 3.10 or later.
- These packages:

```bash
pip install numpy pandas matplotlib lightgbm scikit-learn scipy
```

## Data

Data used taken from [cricsheet.org/downloads](https://cricsheet.org/downloads/). 

```
data/cricinfo/ball_by_ball_data.csv
```

The file must have these columns:

| Column                    | Description                                              |
| ------------------------- | -------------------------------------------------------- |
| `match_id`              | Unique ID of the match                                   |
| `start_date`            | Start date of the match                                  |
| `format`                | Match format. The script uses only `T20` rows.         |
| `innings`               | Innings number                                           |
| `over`                  | Over number. The first over is 0 (Cricsheet convention). |
| `ball_in_over`          | Ball number in the over                                  |
| `batting style_striker` | Batting style of the striker                             |
| `bowling style_bowler`  | Bowling style of the bowler                              |
| `runs_off_bat`          | Runs from the bat                                        |
| `wides`                 | Wide runs                                                |
| `noballs`               | No-ball runs                                             |
| `wicket`                | 1 if a wicket fell on the ball                           |

## Usage

Run the script from the project root:

```bash
python scripts/t20_ball_model.py
```

## Method

1. Load the data and keep only T20 rows.
2. Remove all no-balls.
3. Make the target label for each ball:
   - A wide is `Wide`, also when a wicket fell on that ball.
   - Else, a ball with a wicket is `Wicket`.
   - Else, the label is the runs off the bat.
   - The script removes balls with 5, 7 or 8 runs. These values are rare.
4. Make the features:
   - `innings`, `over`, `ball_in_over`
   - `phase`: `powerplay` (overs 1-6), `middle` (overs 7-15) or `death` (overs 16-20)
   - `batting_style`, `bowling_style` (missing values become `Unknown`)
5. Split the matches by date. The first 80% of matches are the training set. The last 20% are the test set.
6. Train the LightGBM model on the training set.
7. Evaluate the model on the test set.

## Evaluation

The script prints these results:

- The log loss of the model.
- The log loss of two baselines:
  - **Empirical**: the class frequencies in the test set.
  - **Poisson + empirical**: a Poisson distribution for the run classes, and the empirical frequency for `Wicket` and `Wide`.
- A classification report (precision, recall and F1 for each class).

Note: The baselines use the test set frequencies. Thus, they have a small advantage over the model.

## Results

These results are from one run of the script.

### Data

| Step                              | Rows      |
| --------------------------------- | --------- |
| Rows loaded                       | 5,852,078 |
| After T20 filter                  | 2,387,553 |
| After no-balls removed            | 2,374,930 |
| Rare run values (5, 7, 8) removed | 363       |

| Set   | Balls     | Matches | Dates                    |
| ----- | --------- | ------- | ------------------------ |
| Train | 1,905,008 | 8,370   | 2005-02-17 to 2025-06-15 |
| Test  | 469,559   | 2,093   | 2025-06-15 to 2026-10-07 |

### Log loss (test set)

| Model                            | Log loss         |
| -------------------------------- | ---------------- |
| LightGBM                         | **1.5687** |
| Baseline: empirical distribution | 1.5948           |
| Baseline: Poisson + empirical    | 1.8973           |

### Interpretation

- The model is only a little better than the empirical baseline.
- The model almost always predicts `0` or `1`. These two classes are approximately 70% of all balls.
- Use the predicted probabilities, not the predicted class. Log loss and calibration are the correct measures for this model. Accuracy and recall are not.

## Outputs

The script saves these plots in the `outputs/` folder:

| File                       | Content                                                 |
| -------------------------- | ------------------------------------------------------- |
| `confusion_matrix.png`   | Confusion matrix, normalised by row                     |
| `feature_importance.png` | Feature importance (gain)                               |
| `calibration.png`        | Reliability diagram for each class                      |
| `class_distribution.png` | Actual and predicted class distribution on the test set |

The script makes the `outputs/` folder if it does not exist.

## Limits

- The features do not include match state (for example, score, wickets lost or target).
- The features do not include player identity. They include only player style.
- Categories in the test set that are not in the training set get the first known categor

# T20 Ball Outcome Model

This script predicts the result of each delivery in a T20 match.
For each ball, the model gives a probability for each of these 8 classes:

`0`, `1`, `2`, `3`, `4`, `6`, `Wicket`, `Wide`

The model is a LightGBM multiclass classifier.

THe initial model was used as a "second baseline" in a project ultimately used to calculate in play match win probability in cricket. Initial baselines also utilised a t20

## Requirements

- Python 3.10 or later.
- These packages:

```bash
pip install numpy pandas matplotlib lightgbm scikit-learn scipy
```

## Data

Data utilised is from [cricsheet.org/downloads](https://cricsheet.org/downloads/). Originall downloaded all matches then filtered to t20.

```
data/cricinfo/ball_by_ball_data.csv
```

The file must have these columns:

| Column                    | Description                                              |
| ------------------------- | -------------------------------------------------------- |
| `match_id`              | Unique ID of the match                                   |
| `start_date`            | Start date of the match                                  |
| `format`                | Match format. The script uses only `T20` rows.         |
| `innings`               | Innings number                                           |
| `over`                  | Over number. The first over is 0 (Cricsheet convention). |
| `ball_in_over`          | Ball number in the over                                  |
| `batting style_striker` | Batting style of the striker                             |
| `bowling style_bowler`  | Bowling style of the bowler                              |
| `runs_off_bat`          | Runs from the bat                                        |
| `wides`                 | Wide runs                                                |
| `noballs`               | No-ball runs                                             |
| `wicket`                | 1 if a wicket fell on the ball                           |

## Usage

Run the script from the project root:

```bash
python scripts/t20_ball_model.py
```

## Method

1. Load the data and keep only T20 rows.
2. Remove all no-balls.
3. Make the target label for each ball:
   - A wide is `Wide`, also when a wicket fell on that ball.
   - Else, a ball with a wicket is `Wicket`.
   - Else, the label is the runs off the bat.
   - The script removes balls with 5, 7 or 8 runs. These values are rare.
4. Make the features:
   - `innings`, `over`, `ball_in_over`
   - `phase`: `powerplay` (overs 1-6), `middle` (overs 7-15) or `death` (overs 16-20)
   - `batting_style`, `bowling_style` (missing values become `Unknown`)
5. Split the matches by date. The first 80% of matches are the training set. The last 20% are the test set.
6. Train the LightGBM model on the training set.
7. Evaluate the model on the test set.

## Evaluation

The script prints these results:

- The log loss of the model.
- The log loss of two baselines:
  - **Empirical**: the class frequencies in the test set.
  - **Poisson + empirical**: a Poisson distribution for the run classes, and the empirical frequency for `Wicket` and `Wide`.
- A classification report (precision, recall and F1 for each class).

Note: The baselines use the test set frequencies. Thus, they have a small advantage over the model.

## Outputs

The script saves these plots in the `outputs/` folder:

| File                       | Content                                                 |
| -------------------------- | ------------------------------------------------------- |
| `confusion_matrix.png`   | Confusion matrix, normalised by row                     |
| `feature_importance.png` | Feature importance (gain)                               |
| `calibration.png`        | Reliability diagram for each class                      |
| `class_distribution.png` | Actual and predicted class distribution on the test set |

The script makes the `outputs/` folder if it does not exist.

## Limits

- The features do not include match state (for example, score, wickets lost or target).
- The features do not include player identity. They include only player style.
