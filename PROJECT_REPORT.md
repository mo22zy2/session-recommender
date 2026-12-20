# Session-Based Next-Item Recommendation Application

## Objective

The application predicts the next item in a YooChoose browsing session.
It compares sequential mining, similarity-based recommendation and neural
models, returning up to ten unseen catalog items per prefix.

## Data and preparation

The raw click file contains session IDs, timestamps, item IDs and categories.
The preparation notebook records missing values and consecutive duplicates,
removes invalid clicks and adjacent repeats, filters rare items and short
sessions, and retains approximately the most recent 1/64 of sessions.

The last day is test data, the preceding day is validation and earlier
sessions are training data. Sessions stay together. Item IDs are encoded
using the training vocabulary. Elapsed time is log-transformed and
standardized with a scaler fitted on training clicks. The scaled feature is
saved for analysis; the models primarily use item sequences.

Plots show cleaning counts, session lengths, item popularity and elapsed
time before and after scaling. Full raw counts and retained-sample plots have
separate labels because sampling also reduces the data volume. The activity
heatmap counts training clicks by weekday and hour in UTC. Gray rows indicate
weekdays outside the training date range. Counts reflect the retained sample
and its coverage, including partial days.

## Methods

| Method | Approach |
|---|---|
| Popularity | Rank by click count |
| Rules | Score adjacent transitions with confidence and lift |
| PrefixSpan | Match frequent ordered patterns |
| Session-KNN | Sum weighted item cosine similarities from recent clicks |
| GRU4Rec | Process item embeddings with a recurrent network |
| SR-SAN | Score items using a self-attention encoder |
| Hybrid | Blend mining and KNN scores for short prefixes, or GRU and KNN scores for longer prefixes |

The neural checkpoints are trained in Colab. Local scripts load the saved
weights for inference.

## Evaluation

Each session yields prefix/next-item pairs. Every model uses the same sampled
test prefixes. Previously clicked items are excluded, and incomplete lists
are filled in training-popularity order. Recall@10 measures target coverage,
MRR@10 measures rank position, NDCG@10 discounts lower ranks, and average
milliseconds measure prediction time. Hybrid weight selection uses validation
prefixes.

### Saved test results

| Model | Recall@10 | MRR@10 | NDCG@10 | Average ms |
|---|---:|---:|---:|---:|
| Popularity | 0.0327 | 0.0171 | 0.0208 | 6.496 |
| Rules | 0.2740 | 0.1560 | 0.1842 | 0.004 |
| PrefixSpan | 0.1246 | 0.0743 | 0.0864 | 3.991 |
| Session-KNN | 0.3943 | 0.1968 | 0.2435 | 0.536 |
| GRU4Rec | 0.3843 | 0.2000 | 0.2433 | 6.900 |
| SR-SAN | 0.3829 | 0.1943 | 0.2389 | 26.763 |
| Hybrid | 0.3352 | 0.1777 | 0.2148 | 8.876 |

The source is [metrics.json](artifacts/metrics.json).

### Additional comparisons

The [prefix-length plot](assets/performance_by_prefix_length.png) compares
Recall@10 and MRR@10 for short, medium and long observed sequences.
The [accuracy and time plot](assets/accuracy_vs_inference_time.png) compares
Recall@10 with measured average prediction time on a logarithmic time axis.
Timings depend on the evaluation machine and workload.

The [activity heatmap](assets/browsing_activity_heatmap.png) shows click
counts, which can reflect differences in date coverage as well as activity.

## Conclusion

Session-KNN achieved the highest Recall@10 (0.3943), while GRU4Rec achieved the highest MRR@10 (0.2000). The results apply to the retained recent-session sample and the shared ranking policy. The prefix-length plot shows how performance varies with the amount of observed browsing history.
