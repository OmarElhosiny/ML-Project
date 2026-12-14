# Leakage Audit

> Final audit. It covers feature selection for each task, data cleaning, the
> split, preprocessing, hyperparameter tuning, PCA/LDA and the use of the
> test set.

Unless stated otherwise, the numbers below come from the cleaned dataset
produced by `src/preprocessing/pipeline.py` (`clean_data`), with
`random_state = 42`. The parking evidence uses the raw data and the
special-requests analysis uses the deduplicated raw data, as noted where they
appear.

---

## 1. Prediction point

**All supervised predictions are made at the moment the booking is created.**

At that moment we know who booked, for when, for how long, through which
channel, which room type was requested, and the deposit type. We do **not**
know anything that happens later: room assignment at arrival, changes made
during the booking's life, or the booking's final outcome.

Every column is therefore judged by one question:
*"Would this value be known, with this exact value, when the booking is created?"*

All evidence numbers in this audit can be reproduced with
`python -m src.data.leakage_checks`.

---

## 2. Columns excluded from all tasks

| Column | Why it leaks | Evidence from the data |
|---|---|---|
| `ReservationStatus` | It *is* the outcome (Canceled / Check-Out / No-Show). Direct copy of `IsCanceled`. | Canceled + No-Show = 16,022 rows, exactly the canceled bookings |
| `ReservationStatusDate` | Date of the final status; only exists after the booking ends or is canceled. | — |
| `AssignedRoomType` | Assigned at check-in, after the prediction point. | Bookings whose assigned room differs from the reserved room are canceled **5.3%** of the time vs **33.3%** otherwise: a room change mostly happens to guests who arrived |
| `BookingChanges` | Counts changes made during the booking's life, so its final value is only known at the end. | Bookings with ≥ 1 change: **16.6%** canceled vs **32.9%** with none |
| `RequiredCarParkingSpaces` | Parking is recorded when the guest arrives. | In the raw data, **0 of 1,926** bookings with parking were canceled (0.0%) vs 42.8% without parking |
| `TotalOfSpecialRequests` | Only the final count is stored, not when each request was made. Requests can be added after booking, so bookings that reach arrival have more time to collect them. | Among canceled bookings, those canceled later in their life have more requests (0.41 → 0.62); bookings that arrived average 0.80. See below |
| `Company` | Mostly missing ID code; no stable meaning as a number. | — |
| `DaysInWaitingList` | Its final value depends on how long the booking stayed on the list after creation. Excluded to stay conservative. | — |

### How `RequiredCarParkingSpaces` and `TotalOfSpecialRequests` were found

Both columns were first included in **Set B** (Set A + `TotalOfSpecialRequests` +
`RequiredCarParkingSpaces`). Set B looked much better for classification
(F1 0.573 → 0.678), so we added two more sets to test each extra column on its
own, with the same model (XGBoost, default parameters) and the same stratified
split. These results were produced at commit `1e973cf` and are saved in
`outputs/tables/xgb_classification_feature_comparison.csv`:

| Set | Features | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| A | 21 base features | 0.774 | 0.667 | 0.502 | 0.573 | 0.844 |
| B | A + parking + special requests | 0.818 | 0.729 | 0.633 | 0.678 | 0.888 |
| C | A + parking | 0.783 | 0.681 | 0.528 | 0.595 | 0.853 |
| D | A + special requests | 0.816 | 0.723 | 0.634 | 0.676 | 0.883 |

Almost all of the gain comes from `TotalOfSpecialRequests` (Set D is within
0.002 F1 of Set B). Parking alone adds little because it appears in only about
3.6% of the cleaned bookings, but it is excluded because it reveals that the
guest arrived.

A gain this large from one column made us check *when* special requests are
made. The dataset stores only the final count, so we looked at canceled
bookings (deduplicated data, 16,049 canceled bookings) and grouped them by how much of their life (measured against
`LeadTime`) had passed before they were canceled:

| Canceled after this share of the booking's life | Mean special requests |
|---|---|
| 0–25% | 0.41 |
| 25–50% | 0.53 |
| 50–75% | 0.61 |
| 75–100% | 0.62 |
| Not canceled (guest arrived) | 0.80 |

The longer a booking survives, the more requests it has. Inside every
`LeadTime` band, bookings canceled in the first quarter of their life have the
fewest requests (0.38–0.43) and later cancellations have more (0.53–0.70); for
lead times above 180 days the rise is steady (0.39 → 0.50 → 0.69 → 0.70). So the
pattern is not explained by lead time alone. This suggests requests accumulate after the
booking is created, the same mechanism that makes `BookingChanges` leak. An
alternative explanation is that committed guests both request more and cancel
later; the data cannot separate the two, because request dates are not stored.

**Decision: all supervised models use Set A only.** `TotalOfSpecialRequests`
and `RequiredCarParkingSpaces` are excluded. We accept the lower F1
(0.573 instead of 0.676) because we cannot show that the special-request count
is known at the prediction point. Sets B, C and D were removed from
`src/features/feature_selection.py` after this experiment; their results remain
above as evidence.

---

## 3. Regression task — target `ADR`

**Feature set used: Set A (21 features)** from `src/features/feature_selection.py`.

| Feature group | Columns | Why it is valid at booking time |
|---|---|---|
| Timing | `LeadTime`, `ArrivalDateYear`, `ArrivalDateMonth`, `ArrivalDateWeekNumber`, `ArrivalDateDayOfMonth` | Arrival date and lead time are fixed when the booking is made; price depends on season and week |
| Stay | `StaysInWeekendNights`, `StaysInWeekNights` | Requested length of stay |
| Guests | `Adults`, `Children`, `Babies` | Party size is entered at booking |
| Product | `Meal`, `ReservedRoomType`, `DepositType` | Chosen at booking; directly affect the price |
| Customer & channel | `Country`, `MarketSegment`, `DistributionChannel`, `Agent`, `CustomerType` | Known from the booking source |
| History | `IsRepeatedGuest`, `PreviousCancellations`, `PreviousBookingsNotCanceled` | Past behaviour, known before this booking |

**Specific regression risks**

- `IsCanceled` is **not** used to predict ADR: whether the booking will be
  canceled is a future event relative to pricing.
- `AssignedRoomType` would leak strongly: the real room decides the real price.
  The model uses `ReservedRoomType` only.
- Rows with `ADR <= 0` or `ADR > 1000` are removed **for regression only**
  (723 rows). The single `ADR = 5400` row is a room type A, 1 night, 2 adults,
  BB, March booking, while the next highest ADR in the whole dataset is 510, so
  it is treated as an input error.
- Set B (+ `TotalOfSpecialRequests` + `RequiredCarParkingSpaces`) gave no
  improvement (R² 0.857 vs 0.855, `outputs/tables/xgb_regression_baseline_set_b.csv`).
  Both extra columns are also excluded for the leakage reasons in Section 2,
  so Set A is used.

**Baseline result (XGBoost, default parameters, validation set):**
MAE 9.77, RMSE 14.98, R² 0.857.

---

## 4. Classification task — target `IsCanceled`

**Feature set used: Set A (21 features), the same set as regression.**

**Specific classification risks**

- `ReservationStatus`, `ReservationStatusDate`: direct copies of the target.
- `AssignedRoomType`, `BookingChanges`, `RequiredCarParkingSpaces`: indirect
  leakage. Each records something that happens after the booking is created,
  mostly to guests who do not cancel (see the evidence in Section 2).
- `ADR` is **not** used: it is the average rate over the stay and can be
  revised after booking. We exclude it to stay conservative.
- `TotalOfSpecialRequests` is **excluded**: the count is likely to grow while
  the booking survives (evidence in Section 2). It was the strongest extra
  feature (F1 0.573 → 0.676), which is exactly why we could not keep it
  without proof that it is known at booking time.
- `DepositType` is kept even though *Non Refund* bookings are canceled 97.2% of
  the time: the deposit type is chosen at booking, so it is a legitimate,
  strong signal, not leakage.
- `Country` is kept but flagged: Portuguese bookings cancel more
  (37.7% vs 27.8%). If the country were confirmed only at check-in this could
  leak. The difference is moderate and the dataset does not say when the
  country is recorded, so the column is kept and this is noted as a risk.

**Baseline result (XGBoost, default parameters, validation set, Set A):**
Accuracy 0.774, Precision 0.667, Recall 0.502, F1 0.573, ROC-AUC 0.844
(`outputs/tables/xgb_classification_baseline.csv`).
Full comparison of Sets A–D is in Section 2.

---

## 5. Clustering task

**Features:** `LeadTime`, `ADR`, `Adults`, `Children`, `TotalNights`
(defined in `src/models/clustering/features.py`).

- `IsCanceled`, `ReservationStatus` and `ReservationStatusDate` are **never**
  used as clustering inputs. If they were, the clusters would simply split
  canceled and non-canceled bookings, an answer we supplied rather than a
  pattern the algorithm discovered.
- `IsCanceled` may be used **only after** clustering, to describe each cluster
  (e.g. cancellation rate per cluster). It never affects the cluster assignment.
- `AssignedRoomType` and `BookingChanges` are excluded for the same reason as
  in the supervised tasks: they describe what happened later.
- `Agent` and `Company` are excluded because they are ID codes; distances
  between ID numbers have no meaning.
- Clusters are evaluated **only** with internal metrics (Silhouette and
  Davies-Bouldin, `src/evaluation/clustering_metrics.py`), never with labels.
- The `ADR = 5400` row is removed (`ADR <= 1000`), the same rule as regression.
- Clustering has no train/test split, so the `StandardScaler` is fitted on all
  rows. No target is involved, so this does not leak a label.

---

## 6. Separation of preprocessing, tuning and evaluation

| Step | How leakage is prevented |
|---|---|
| Duplicates | 25,902 duplicate rows are removed **before** splitting, so the same booking cannot appear in both train and test |
| Split | 80% development / 20% test (`split_data`, `random_state=42`). The development part is split again 75% train / 25% validation. For classification **both** splits are stratified on `IsCanceled` (`split_data(X, y, stratify=True)`), so train, validation and test keep the same cancellation rate |
| Test set | Never used for feature selection, tuning, PCA/LDA choices or model selection. Reserved for one final evaluation of the selected models |
| Imputation, encoding, scaling | Inside a scikit-learn `Pipeline` (`create_preprocessor`), so they are fitted on the training data only |
| Unknown categories | `OneHotEncoder(handle_unknown="ignore")`: new categories at inference do not break the model and are not learned from validation/test |
| Tuning | `tune_model()` (`src/evaluation/tuning.py`) runs `RandomizedSearchCV` on the development set only. It refuses anything that is not a full `Pipeline`, so preprocessing is refitted inside every fold. 5 folds, shuffled, `random_state=42`: `StratifiedKFold` with F1 for classification, `KFold` with RMSE for regression. Baseline and tuned models are compared under the same protocol |
| PCA | `PCA` is a `Pipeline` step after preprocessing (`src/dimred/pca.py`), fitted on the training split only. The number of components (95% of variance: 36 of 401 encoded features) is chosen from the training split; results are compared on the validation split |
| LDA | `LinearDiscriminantAnalysis` (1 component, because `IsCanceled` has 2 classes) is a `Pipeline` step fitted on the training split only (`src/dimred/lda.py`). LDA uses the labels, so fitting it on validation or test data would leak the target |
| Clustering | Clustering parameters are chosen with unsupervised criteria only (Silhouette and Davies-Bouldin; the Elbow method is also shown for K-Means). `IsCanceled` is never a clustering input; GMM and Agglomerative add the cancel rate to their cluster profiles after clustering, only to describe them. Agglomerative is fitted on a 5,000-row random sample, and its representativeness is checked (`agglomerative_sample_representativeness.csv`) |

### Known limitation

The split is random, not time-based. Bookings from 2015–2017 are mixed, so the
model can learn from bookings that arrive later than some validation bookings.
A time-based split would be stricter. We kept the random split so that all
models are compared on the same rows, and we note it as a limitation: scores on
truly future bookings may be somewhat lower.