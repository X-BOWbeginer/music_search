# Experiment 8 · Short excerpts and full-song cover retrieval

[Interactive results](results/index.html) · [All metrics](results/metrics.csv) · [Paired intervals](results/paired.csv) · [Overlap audit](results/overlap.csv) · [Reproduction](README.md)

## Findings

**MERT with local alignment has its strongest case at five seconds.** On Covers80, Early9+11 retrieved the correct version first for 132 of 360 queries. The best specialist variant at this duration, Discogs-VINet-MIREX with cyclic padding, succeeded on 34. On SHS the corresponding comparison with the strongest specialist, CoverHunter with cyclic padding, was 44 versus 31 out of 300. The SHS difference is uncertain.

**How short inputs are padded matters.** Cycling the observed CQT instead of filling the rest of the context with a constant raised CoverHunter's 20-second Recall@1 from 30.6% to 52.2% on Covers80 and from 37.7% to 48.7% on SHS. The query contains exactly the same audio. This exploratory control was added after observing weak short-query results, so it needs independent validation.

**The crossover depends on the collection.** By 20 seconds CoverHunter with cyclic padding leads Early9+11 by 28.0 percentage points on SHS. On Covers80 the gap is only 2.8 points. Whole-song retrieval strongly favors the specialist systems on both sets. Using only middle-region queries preserves the broad pattern, but reverses the small SHS difference at 10 seconds (22% vs 19% in favor of Early9+11).

## Recall@1 (%)

| Covers80 · 60 query works | 5 s | 10 s | 20 s | 30 s | 60 s | Full |
|---|---:|---:|---:|---:|---:|---:|
| MERT L9 + z + DTW |35.8|43.6|50.0|51.7|56.7|51.7|
| MERT Early9+11 + z + DTW |36.7|43.6|49.4|48.3|56.7|51.7|
| MERIT melody + rhythm |19.7|21.1|23.9|24.2|25.0|21.7|
| CoverHunter |3.9|8.3|30.6|54.2|83.3|93.3|
| Discogs-VINet |1.7|4.7|11.9|26.7|70.0|84.2|
| Discogs-VINet-MIREX |1.7|1.9|18.6|37.5|88.3|96.7|
| CoverHunter cyclic |8.6|25.3|52.2|73.3|90.8|—|
| VINet cyclic |7.2|11.7|35.6|58.3|80.0|—|
| MIREX cyclic |9.4|17.8|50.0|73.3|92.5|—|

| SHS100K subset · 50 query works | 5 s | 10 s | 20 s | 30 s | 60 s | Full |
|---|---:|---:|---:|---:|---:|---:|
| MERT L9 + z + DTW |15.0|18.0|19.7|20.0|21.0|19.0|
| MERT Early9+11 + z + DTW |14.7|18.7|20.7|19.0|20.0|19.0|
| MERIT melody + rhythm |10.7|12.3|15.3|11.0|15.0|19.0|
| CoverHunter |2.3|8.7|37.7|54.0|77.0|94.0|
| Discogs-VINet |1.0|2.3|13.7|20.0|48.0|75.0|
| Discogs-VINet-MIREX |2.0|3.0|18.7|36.0|62.0|78.0|
| CoverHunter cyclic |10.3|22.7|48.7|63.0|85.0|—|
| VINet cyclic |5.0|11.0|24.7|40.0|56.0|—|
| MIREX cyclic |5.0|14.7|40.7|54.0|75.0|—|

### Five-second retrieval beyond the first result

| Collection | Method | R@1 | R@5 | R@10 | MRR |
|---|---|---:|---:|---:|---:|
| Covers80 | Early9+11 |36.7%|56.9%|68.6%|.460|
| Covers80 | MIREX cyclic |9.4%|22.8%|35.0%|.182|
| SHS | Early9+11 |14.7%|28.7%|39.7%|.232|
| SHS | CoverHunter cyclic |10.3%|26.3%|39.0%|.201|

The difference in SHS Recall@10 is just two queries. A practical next experiment would match the reference search strategy across encoders by indexing overlapping specialist windows and scoring the best reference window. This would help separate the benefit of temporal alignment from the difficulty of comparing a short excerpt with an entire song.

## Uncertainty and overlap

Paired 95% percentile intervals use 5,000 bootstrap draws of works, retaining both directions and all positions. For Early9+11 minus cyclic CoverHunter in Recall@1, the Covers80 differences at 5, 10 and 20 seconds are +28.1 [+18.9, +37.2], +18.3 [+7.8, +28.6] and −2.8 [−12.2, +6.4] percentage points. SHS differences are +4.3 [−3.0, +12.0], −4.0 [−12.7, +4.3] and −28.0 [−37.0, −18.3]. These are exploratory comparisons with no multiplicity adjustment.

All 120 sampled SHS recordings and all 60 works match [the public TEST partition](https://github.com/NovaFrost/SHS100K/tree/afabd073ebb71b4e0f75a70c2d44beb4888ccb26). None match TRAIN. [CoverHunter](https://github.com/Liu-Feng-deeplearning/CoverHunter) reports SHS100K-TRAIN training and exclusion of Covers80. This checks the stated split, with no access to a private run log.

[Discogs-VINet](https://github.com/raraz15/Discogs-VINet) uses a training split for the original checkpoint and the complete Discogs-VI-YT set for MIREX 2024. We compared YouTube IDs with [the released manifests](https://zenodo.org/records/13983028). The original split has zero direct or linked hits. The full manifest contains three sampled videos. Extending the lookup to every version listed for each SHS work links 21 of 50 query works in total plus one distractor work. Excluding the three directly matched query works leaves 47. Excluding all linked query works leaves 29. Both checks keep the same 60 candidates. On the stricter subset, Early9+11 and cyclic CoverHunter reach 12.1% and 8.6% at 5 seconds, then 17.8% and 45.4% at 20 seconds. MIREX full-song Recall@1 moves from 78.0% to 82.8%. The change in sample composition prevents causal attribution.

Other uploads of the same recording can evade ID matching. Covers80 lacks equivalent YouTube IDs here. Overlap with MERT or MERIT training material remains unknown. Results describe the local paired task and cannot be compared directly with MIREX leaderboard scores. The MIREX model here is Discogs-VINet-MIREX 2024. MuCrossCover3 was not evaluated.

## Protocol

- Use the existing Covers80 held-out pairs and the experiment 7 SHS subset separately. Each direction searches 60 opposite-side recordings with one designated target. SHS has 10 distractor pairs. Chance Recall@1 is 1.67%. With one relevant item, MAP equals MRR.
- Preserve three original excerpt centers for each of 5, 10 and 20 seconds. For 30 and 60 seconds use the middle region once, moving the excerpt inside the track if needed. Use each full recording once. This gives 1,440 Covers80 and 1,200 SHS queries per primary method. Repeated excerpts are dependent.
- MERT-330M uses independent five-second contexts, five frames per second, frozen Covers80 development statistics, coordinate-wise z-scoring and per-layer L2 normalization. Early9+11 averages frame cosines before one constrained subsequence DTW. Full-track pairs align the shorter recording inside the longer one, which can penalize structural differences. [Recomputed rankings](results/replication.csv) agree with experiments 6 and 7 on 3,944 of 3,960 target ranks and 3,958 top predictions. Mixed precision and batch sizes differ across runs.
- [MERIT](https://huggingface.co/amaai-lab/merit) uses pooled MERT layers 3, 4, 5, 6 and 23, normalized melody and rhythm projections and equal-weight cosine scoring. This is a global pooling baseline. CoverHunter uses 135-second blocks, −100 dB padding and maximum block-pair cosine. Following the upstream rule, a trailing partial block after a complete block is omitted. VINet uses track embeddings with CQT padding to at least 8,000 frames or 7,600 for MIREX. Audio starts from the same local 16 kHz waveform, with SoXR resampling for VINet. Cyclic variants change only the short query CQT. Full-song scores are shared.
- All comparisons use frozen weights. Training data, front ends, temporal coverage and scoring differ, so these results measure retrieval pipelines. They do not isolate the encoder alone.

