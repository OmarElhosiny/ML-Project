## 2. Data Cleaning and Exploratory Data Analysis (EDA)

### 2.1 Data Loading and Quality Audit

The original hotel booking dataset contained 79,330 records and 31 columns. A data quality audit was performed to identify missing values, duplicate records, inconsistent categorical values, invalid bookings, and outliers.

The audit included checking data types, feature cardinality, guest counts, booking duration, LeadTime, and Average Daily Rate (ADR).

### 2.2 Data Cleaning

The following preprocessing steps were applied:

- Missing values in Children were replaced with 0.
- Missing values in Country were replaced with "Unknown".
- Missing agent identifiers were replaced with "NoAgent".
- Extra whitespace was removed from categorical values.
- Bookings with zero guests were removed.
- 264 bookings with zero nights were removed.
- Duplicate records were removed.
- Additional ADR filtering was applied according to the requirements of each modeling task.

After shared preprocessing, the dataset contained 53,043 records with no missing values or duplicate records. The regression dataset contained 52,320 records after removing 723 invalid ADR records.

### 2.3 Exploratory Data Analysis

EDA was performed to understand booking behavior, cancellation patterns, pricing trends, and feature distributions.

The main observations were:

- The overall cancellation rate was approximately 30.21%.
- Non-refundable bookings showed the highest observed cancellation rate among deposit types.
- Cancellation rates increased with lead time, from approximately 19.64% for bookings made within 30 days to 51.20% for bookings made more than 365 days in advance.
- LeadTime and TotalNights showed right-skewed distributions.
- Most bookings involved relatively short stays.
- ADR contained extreme outliers, so an additional distribution plot restricted to the range of 0–300 was generated.
- Average ADR showed seasonal variation, with higher rates during spring and summer.
- Average ADR increased across the observed years from 2015 to 2017.
- Room type and guest count showed clear relationships with average ADR.

All EDA figures were regenerated after applying the zero-night booking removal rule and saved in `outputs/figures/`.

## 6.1 K-Means Clustering

### Data Preparation

K-Means clustering was applied to identify different hotel booking profiles using the following numerical features:

- LeadTime
- ADR
- Adults
- Children
- TotalNights

The shared clustering preprocessing pipeline was used to ensure consistency across clustering algorithms. Records with ADR greater than 1,000 were excluded, and StandardScaler was applied to prevent features with larger numerical ranges from dominating distance calculations.

The final clustering dataset contained 53,042 records and five features, with no missing values.

### Baseline Model and Hyperparameter Optimization

K-Means was evaluated using different numbers of clusters, ranging from K=2 to K=8. The models were trained using random_state=42 and n_init=10.

The Silhouette Score, Davies-Bouldin Index, and Elbow Method were used to evaluate clustering performance.

| K | Silhouette Score | Davies-Bouldin Index |
|---|---:|---:|
| 2 | 0.4212 | 1.1588 |
| 3 | 0.2431 | 1.4988 |
| 4 | 0.2875 | 1.2614 |
| 5 | 0.2765 | 1.2273 |
| 6 | 0.3009 | 1.1390 |
| 7 | 0.2820 | 1.0956 |
| 8 | 0.2846 | 1.1462 |

### Baseline vs Optimized Model

| Model | K | Silhouette Score | Davies-Bouldin Index |
|---|---:|---:|---:|
| Baseline | 3 | 0.2431 | 1.4988 |
| Optimized | 6 | 0.3009 | 1.1390 |

Compared with the baseline, the optimized model improved the Silhouette Score by approximately 23.76% and reduced the Davies-Bouldin Index by approximately 24.00%.

### Justification for Selecting K=6

Although K=2 achieved the highest Silhouette Score and K=7 achieved the lowest Davies-Bouldin Index, K=6 was selected as a balance between clustering quality and business interpretability.

K=2 provided fewer customer segments, limiting the level of detail available for business analysis. K=6 achieved the highest Silhouette Score among the configurations from K=3 to K=8 while maintaining a relatively low Davies-Bouldin Index.

The Elbow Method also showed diminishing reductions in inertia beyond K=6, although no single sharp elbow was observed.

Therefore, K=6 was selected to provide more detailed and meaningful booking segmentation rather than to maximize a single evaluation metric.

### Cluster Profiles

| Cluster | Bookings | Percentage | LeadTime | ADR | TotalGuests | TotalNights |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 20,680 | 38.99% | 46.55 | 96.57 | 2.02 | 2.77 |
| 1 | 3,522 | 6.64% | 92.96 | 105.43 | 2.00 | 8.03 |
| 2 | 4,350 | 8.20% | 80.02 | 159.45 | 3.38 | 3.11 |
| 3 | 8,970 | 16.91% | 32.36 | 93.17 | 1.01 | 2.18 |
| 4 | 7,873 | 14.84% | 221.71 | 99.34 | 1.96 | 3.29 |
| 5 | 7,647 | 14.42% | 60.89 | 162.49 | 2.52 | 2.99 |

### Business Interpretation

**Cluster 0 — Standard Short-Stay Guests**

The largest segment, representing 38.99% of bookings. These bookings typically involve two guests staying for approximately three nights at moderate daily rates.

**Cluster 1 — Long-Stay Guests**

This segment has the longest average stay of approximately eight nights. Hotels could target this segment with extended-stay packages and loyalty offers.

**Cluster 2 — Larger High-Rate Groups**

This segment has the highest average number of guests and a relatively high ADR. Group packages and larger-room offers could be suitable for these bookings.

**Cluster 3 — Solo Short-Stay Guests**

This segment mainly represents individual guests with shorter lead times and shorter stays. Flexible short-stay offers could be suitable for this segment.

**Cluster 4 — Early Bookers**

This segment has the highest average lead time of approximately 222 days. Early-booking promotions and advance reservation strategies could be useful for these customers.

**Cluster 5 — Premium-Rate Guests**

This segment has the highest average ADR of 162.49. Hotels could target this segment with premium services and room upgrade offers.

These profiles are descriptive interpretations based on cluster averages.

### Saved Outputs

- `outputs/tables/kmeans_evaluation_experiment3.csv`
- `outputs/tables/kmeans_baseline_vs_optimized.csv`
- `outputs/tables/kmeans_cluster_profiles.csv`
- `outputs/figures/kmeans_elbow_experiment3.png`
- `outputs/figures/kmeans_clusters_experiment3_k6.png`

The final K-Means configuration provides six interpretable booking segments that can support customer segmentation, targeted marketing, and hotel pricing strategies.