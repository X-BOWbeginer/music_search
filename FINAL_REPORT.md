# Finding a Song from Five Seconds of Melody

**Final Report** · Yiqi Chen (yc7781) · Music Search

**English** · [简体中文](FINAL_REPORT.zh-CN.md) · [English PDF](output/pdf/final_report.pdf) · [Architecture and code guide](#12-system-architecture-and-implementation)

## Abstract

Can five seconds of audio help a listener find another recording of a song and hear the matching phrase? We encode the query as 25 ordered MERT frames and learn to compare frames using song identities from SHS. Subsequence dynamic time warping ranks recordings and suggests playback intervals. Across three runs trained on the title-filtered set, the correct version ranked first on **49.81%** of 1,600 five-second Covers80 queries. This exceeded the strongest CoverHunter configuration we tested by 27.25 percentage points. Mean recall at ten was **69.56%**. For nearly seven queries in ten, the system narrowed 80 recordings to a shortlist of ten that included the correct version. Our web interface lets listeners record audio, select a clip and preview matching passages. We package the interface and search service in a single Docker image for deployment.

## 1. Motivation and task

A familiar tune suddenly comes to mind, but you cannot remember its name. How do you find the song if you cannot recall any lyrics? You could hum the tune into your phone or play it on any instrument you have handy. If you happened to record a few seconds when you heard the song, you could use that clip directly.

We chose a **five-second audio query** because a few seconds can capture the shape and rhythm of a phrase. That may be all a listener remembers of a chorus or had time to record. How can a search engine recognize the same melody when someone hums it, plays it solo or sings it with a band?

Given an audio query, the system ranks recordings in a collection and proposes a playback interval in each one. These outputs answer two different questions. *Which song is it?* asks whether the recording is a performance of the right work. *Where should I start listening?* asks whether the proposed interval contains the phrase in the query. A system can identify the song correctly and still take the listener to the wrong verse.

In Covers80 and a subset of SHS100K, we use an excerpt from one recording to find another performance of the same work. This tests changes in instrumentation, phrasing and production. A listener humming or playing from memory may miss a note, and a phone recording may pick up background noise. These cases require separate evaluation.

Our design keeps a sequence of musical features for each recording. As Figure 1 shows, we can do most of the encoding before a listener submits a query. At search time, we look for the passage in each recording that best matches the entire query.

![The offline path combines overlapping reference windows. The online path encodes one query. Subsequence DTW compares the two sequences and returns ranked recordings with playback intervals.](docs/figures/retrieval.png)

*Figure 1. Both paths use the same encoder and normalization statistics. Only the recording passes through multiple overlapping windows.*

## 2. From melody matching to recorded music

[Francu and Nevill-Manning (2000)](https://cristian.francu.com/Papers/icme00.pdf) studied how to find a tune from a sung excerpt in a collection of MIDI files. At ISMIR, [Mazzoni and Dannenberg (2001)](https://www.cs.cmu.edu/afs/cs.cmu.edu/user/rbd/www/papers/melodymatching-ismir01.pdf) matched a continuous pitch contour to MIDI melodies with time warping. We kept their idea of searching for an approximate sequence inside a longer work. Our collection adds a difficulty. The melody is mixed with accompaniment, and we have no score telling us which notes belong to the singer.

Our first baseline used [Chroma Energy Normalized Statistics (CENS)](https://www.audiolabs-erlangen.de/resources/MIR/FMP/C7/C7S2_CENS.html). Each frame summarizes the energy in twelve pitch classes, grouping notes an octave apart. Quantization and smoothing reduce sensitivity to small changes in loudness and timing. We compared two ways to search these frames. A sliding window tests each possible start at a fixed speed. Dynamic time warping (DTW) also lets the timing vary within a phrase.

CENS located excerpts reliably in their source recordings. It was less successful at finding another performance of the same work. One possible explanation is the contribution of the accompaniment. Suppose the query contains a single hummed or played E. In the reference recording, a singer holds that E over a C major chord. The accompaniment adds energy at C and G. Two songs with similar accompaniment can therefore look alike, while two performances of the same melody can look different. Allowing a flexible alignment still leaves those pitch profiles unchanged. We needed a representation that could use the musical context around each note.

## 3. Choosing the representation and its time scale

### 3.1 Why MERT and a five-second context?

[Li et al. (2024)](https://arxiv.org/pdf/2306.00107#page=6) trained MERT to predict information about masked audio using both acoustic codes from EnCodec and a constant-Q transform (CQT) target that emphasizes pitch structure. A frame can consequently carry information about nearby musical events as well as the sound at that instant. This made MERT a promising way to compare a note in the context of a phrase. Its training objective gives us no guarantee that the resulting features isolate the melody.

We kept the pretrained weights of **MERT-v1-330M** fixed. In our first comparisons, MERT with local alignment found alternate performances more often overall than either CENS system. We retained CENS as a useful baseline for matching excerpts to their source recording.

The listener's query length and the encoder's context length are separate design choices. For the latter, we followed the MERT authors, who [used five-second crops during pretraining](https://arxiv.org/pdf/2306.00107#page=7). MERT also accepts longer inputs. We tried encoding each reference track in one pass while keeping the five-second queries unchanged. The same audio acquired different frame vectors when surrounded by the rest of the song, and retrieval accuracy fell. This gave us a practical reason to use five-second contexts on both sides. The experiment leaves the cause of that sensitivity open.

### 3.2 Could a cover song identifier solve the problem directly?

[CoverHunter](https://arxiv.org/abs/2306.09025) learns to recognize different versions of the same work and uses attention to pool information over time. Our implementation compared embeddings of 135-second blocks and kept the best block-pair similarity. For a five-second query we tried both constant padding and repeating the observed CQT features. Repetition fills the input but supplies no new musical evidence.

In our exploratory comparisons, MERT with local alignment placed the correct recording first more often for five-second queries on both collections. The advantage was less clear on the SHS100K subset. CoverHunter was much stronger with long excerpts and full tracks. This comparison covers two complete search procedures. A five-second phrase may occupy only a small part of a pooled reference block, while local alignment can score that phrase directly and return its position. The comparison alone cannot tell us how much of the difference comes from the encoder.

### 3.3 Could we search specifically for melody?

[MERIT](https://arxiv.org/abs/2605.27346) averages MERT features over time and passes them through three learned projection heads. The heads produce separate vectors for melody, rhythm, and timbre. Could comparing melody and rhythm alone help us recognize a phrase across humming, a solo instrument and an accompanied recording despite their different timbres?

We tried each head and an equal combination of melody and rhythm. The combination improved on plain mean pooling in our segment search. The remaining difficulty was timing. Pooling a five-second query into one vector leaves the matcher with a single comparison per candidate window. It cannot explicitly align the first three notes and then allow extra time for a held fourth note.

We also split both sides into shorter overlapping segments and tried ordered matching, voting on time offsets, and DTW over segment vectors. The gains varied with segment length and overlap. For the short queries we chose to keep the order of events within each five-second window and let the matcher use that information directly.

## 4. Building comparable frames

### 4.1 Choosing a hidden layer

Our first MERT baseline used the final transformer layer. In a [public discussion about layer selection](https://huggingface.co/m-a-p/MERT-v1-330M/discussions/3), the authors explained that early layers often retain details such as singer identity, timbre, and pitch. Intermediate layers can capture musical relationships such as chords and key. Layers near the output can specialize in the pretraining task. They recommended testing layers on the intended application.

We wanted enough pitch detail to distinguish two short phrases and enough context to recognize a phrase across changes in timbre and instrumentation. We therefore compared all 24 layers, with and without standardization, and tried combining layers. We revisited the strongest single layers after changing how we built the reference index. **Layer 9** gave the most consistent first-place retrieval across our two collections in that configuration. Layer mixtures added work without a dependable advantage. The choice of layer 9 comes from our own comparisons.

For each five-second input at 24 kHz, we take 375 layer-9 vectors and average consecutive groups of 15. This gives **25 ordered frames**, each covering 200 ms and retaining all 1,024 coordinates. Figure 2 shows how this reduces the cost of alignment while preserving the progression of the phrase.

![Groups of 15 consecutive MERT outputs can be combined into a single clip vector or kept as 25 separate frames.](docs/figures/pooling.png)

*Figure 2. The middle row shows the encoder outputs grouped by time. Averaging across the entire clip gives one vector (top). Averaging within each group gives the matcher 25 positions to align (bottom).*

### 4.2 Why apply a Z-score to each coordinate?

We first asked whether a handful of coordinates consistently tracked the same work across performances. Some did correlate across versions, but a random subset drawn from the same layers was competitive with the selected subset. The revealing control was to keep that random subset fixed and remove standardization. Retrieval deteriorated. This led us to examine how we compared vectors before discarding any coordinates.

A coordinate with a large positive value in nearly every song contributes to the dot product even for unrelated frames. A coordinate with unusually large variation can also dominate the comparison. We estimate a mean $\mu_d$ and standard deviation $\sigma_d$ for each coordinate $d$ over a fixed collection of frames. Our original system used the Covers80 development recordings. The transfer benchmark in Section 8 fits both systems' statistics on the same SHS training recordings. For each frame $x$, we compute its coordinate-wise Z-scores and then normalize the vector to unit length.

$$
z_d = \frac{x_d-\mu_d}{\sigma_d},
\qquad
u = \frac{z}{\lVert z\rVert_2}.
$$

Centering removes the shared offset. Dividing by the standard deviation expresses a difference in units of typical variation for that coordinate. For example, a change of 0.2 is two standard deviations in a coordinate with a standard deviation of 0.1, but only one fifth of a standard deviation in a coordinate with a standard deviation of 1. We freeze these statistics and apply them to both queries and recordings. The final normalization gives each frame unit length, so a dot product measures cosine similarity. This procedure requires no labels identifying individual notes or melody dimensions.

## 5. Combining overlapping views of the recording

The listener chooses the starting point of the query. Our first index imposed its own boundaries every five seconds. A matching phrase that runs from second six to second eleven of the reference recording crosses the boundary at ten seconds. DTW can cross the boundary, but the encoder that produced the earlier frames never heard the end of the phrase. We had already observed that changing the surrounding audio could change the representation of the same sound.

We therefore encode a five-second reference window **every second**. One window now covers the entire phrase from 6 to 11 seconds. Figure 3 follows a single frame centered at 7.5 seconds through all five windows that contain it.

![Five staggered windows from 3–8 s through 7–12 s share the frame at 7.5 s. Its position within each window shifts from 4.5 s to 0.5 s.](docs/figures/windows.png)

*Figure 3. Each row shows one encoder input. Method C averages the five vectors in the orange column. Moving one column to the right gives the next frame in the index.*

The frame is near the end of the first window and near the beginning of the last. To combine these views of **the same 200 ms of audio**, we align the vectors by their timestamp in the recording. If $W(t)$ is the set of windows covering time $t$ and $u_{w,t}$ is the standardized unit vector from window $w$, we store

$$
m_t = \frac{1}{|W(t)|}\sum_{w\in W(t)}u_{w,t},
\qquad
r_t = \frac{m_t}{\lVert m_t\rVert_2}.
$$

The intuition is that components shared across contexts reinforce each other, while a component specific to one window boundary has less influence. The next instant gets its own vector, so the melody still unfolds over time. Near the beginning we average the available views. At the end we pad partial windows and discard frames beyond the recording.

We also tried keeping five separate sequences, each built from windows that start five seconds apart. The first sequence begins at zero seconds, the second at one second, and so on. We either aligned each sequence independently and kept the best score per song (method A), or chose the highest similarity across sequences for each frame pair before alignment (method B). Both methods required five sets of reference vectors at search time. Averaging during indexing retained much of the retrieval benefit with one stored sequence and one alignment per song.

We also gave more weight to frames near the center of a window, where the encoder can hear more context on both sides. Center weighting (method D) gave no consistent improvement over equal weights. We kept the **uniform average (method C)**. Starting windows every half second increased the offline encoding work without a clear overall gain, so we retained the one-second step. The query is encoded just once.

## 6. Ranking songs and locating the phrase

Suppose the pause before the final note is half a beat longer in the query than in the reference recording. Even if a fixed-speed comparison aligns the first notes perfectly, it can miss the last one. [Subsequence dynamic time warping](https://www.audiolabs-erlangen.de/resources/MIR/FMP/C7/C7S2_SubsequenceDTW.html) lets us adjust the timing locally and search for the phrase anywhere in a song.

Our early five-second comparison gave no clear accuracy advantage to DTW over fixed-speed sliding. We retained DTW for its ability to return an interval whose duration follows the performance. A phrase that lasts five seconds in the query may be slightly longer or shorter in the reference recording.

For each recording, we compare every query frame $q_i$ with every stored frame $r_j$ using the cosine distance $\max(0, 1-q_i^\top r_j)$. A path must cover the entire query in order. It may start and finish anywhere in the recording. We allow steps of $(1,1)$, $(1,2)$, and $(2,1)$, where the first number counts query frames and the second counts reference frames. We include the intervening cell in the cost of a longer step. These constraints let one performance stretch a note while limiting how far a path can stretch a single sound.

For each possible ending frame, we retain the path with the smallest accumulated cost. We divide its cost by the number of visited cells, then take the lowest of these averages for the song. Subtracting this value from one gives the ranking score.

The winning path gives a playback interval at 200 ms resolution. In Figure 4, the first match is at reference frame 30 and the last is at frame 54. Counting from zero, playback starts at $30 \times 0.2 = 6.0$ seconds and ends at $(54 + 1) \times 0.2 = 11.0$ seconds. The listener can start at the chorus even though it crosses the original ten-second boundary.

![An illustrative alignment of query frames 0 through 24 with recording frames 30 through 54. The path departs from the fixed-speed diagonal and returns to it.](docs/figures/alignment.png)

*Figure 4. Illustrative alignment. Time runs down the rows for the query and across the columns for the recording. Both phrases last five seconds, yet the notes in the middle occur at different times.*

The proposed interval gives the listener a way to check a result immediately. Our cross-version labels identify performances of the same work, but they do not specify which passages correspond. Verifying that the returned interval contains the phrase in the query requires passage-level annotations. Song retrieval and passage localization therefore remain separate evaluation questions.

## 7. Learning from alternate performances

Standardization gives every coordinate a comparable scale. Does a one-standard-deviation change carry the same musical information in every coordinate? To test this, we froze MERT and trained a transformation shared by both sides of the search. It acts on the 25 query frames and on each fused reference frame. After the transformation we restore unit length and run the same DTW search.

Each training example starts with five seconds from one performance and a full recording of another performance of the same work. The model searches the second recording for the strongest match. It also scores 23 other works in the same batch. We reward a higher score for the correct work. This uses the work labels alone. If a singer omits the verse heard in the query, even the best match in the correct recording can be misleading.

We tried three ways to learn the transformation.

* **Triplet** learns one positive multiplier per coordinate. It asks the correct recording to beat the strongest incorrect match by a margin of 0.1.
* **Contrastive** learns the same 1,024 multipliers. It compares the correct match with the five strongest incorrect matches together. Several confusing songs can therefore contribute to one update.
* **Residual** adds a rank-32 correction to the multipliers and uses the same contrastive objective. This lets the model combine coordinates. For example, it can respond to two coordinates rising together even when either one alone gives weak evidence.

We obtained 2,404 recordings across 116 work IDs from [SHS100K-A2A](https://huggingface.co/datasets/Wissam42/SHS100K-A2A/tree/c03fd2822b509053a25b42b8cbdbd582e683e736). A title check flagged 66 work IDs that could overlap with Covers80. We excluded those works from both calibration and model selection for the primary comparison. After removing duplicates and an unusable recording, 1,165 recordings remained across 50 works.

We trained on 40 works and used 300 queries drawn from the other ten works to choose each model's epoch and the overall method. SHS training and validation use consecutive five-second reference blocks to limit encoding cost. The Covers80 evaluation restores the overlapping reference windows from Section 5 for every method.

| SHS validation method | Epoch | R@1 | R@10 | MRR |
|---|---:|---:|---:|---:|
| Frozen L9 | — | 19.33% | 48.00% | 0.2880 |
| Triplet | 8 | 21.67% | 49.67% | 0.3147 |
| Contrastive | 7 | 22.00% | 50.67% | 0.3155 |
| Residual | 8 | 32.00% | 57.00% | 0.4016 |

The residual model had the highest validation MRR. We [recorded the selection](models/selection.json) and refit each method on all 50 retained works for the chosen number of epochs before scoring Covers80. We use the residual model for the main comparison. The two other learned models show the effect of using only per-coordinate weights.

## 8. Covers80 benchmark

We drew ten active, non-overlapping five-second clips from each of the two recordings of every work. Each clip searched the 80 recordings on the opposite side of the collection. The source recording was excluded and exactly one candidate was relevant. This produced 1,600 queries with the same gallery, timing and preprocessing across methods. R@K counts the fraction of queries with the correct recording in the first K results. MRR averages the reciprocal of its rank.

| Method | First-place hits | R@1 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|---:|
| C-L9 | 573 | 35.81% | 50.13% | 59.25% | 0.4353 |
| Triplet | 608 | 38.00% | 52.69% | 61.25% | 0.4580 |
| Contrastive | 619 | 38.69% | 53.50% | 61.13% | 0.4648 |
| **Residual** | **747** | **46.69%** | **60.31%** | **66.19%** | **0.5365** |

The SHS-selected residual model put the correct song first on **174 additional queries**. It corrected 203 misses and lost 29 previous hits. The gain extended across the collection. Of 80 works, 56 gained first-place hits, 16 stayed even and eight lost hits. Both search directions improved. Even with the learned metric, 541 queries still missed the top ten.

![Recall at ranks one through ten and paired intervals for the residual model's changes relative to C-L9.](results/covers80.png)

*Figure 5. The left panel shows recall for the two systems on identical five-second queries. The right panel shows the difference in percentage points. Each of 10,000 paired bootstrap draws resamples 80 works with replacement and keeps all 20 queries per work together.*

The R@1 gain was **10.88 percentage points** with a paired 95% interval of 8.13 to 13.81 points. R@10 increased by 6.94 points, with an interval of 4.38 to 9.63. MRR increased by 0.1012, with an interval of 0.0783 to 0.1263. These intervals capture differences across works for this gallery and these fitted models. They do not measure variability across training seeds.

With the same contrastive loss, adding the rank-32 correction raised R@1 from 38.69% to 46.69%. This suggests that combinations of layer-9 features carry useful information for matching versions. The experiment does not identify what any individual coordinate represents.

### Two checks on the interpretation

**Historical comparison.** We also used the original 60 candidates, 360 queries and frozen Covers80 development statistics. C-L9 reproduced every archived target rank and first-place prediction. Under those same conditions, the SHS-trained residual model improved R@1 from 43.33% to 51.11%, R@10 from 69.72% to 76.39%, and MRR from 0.5211 to 0.5961. The primary table uses a larger gallery, different excerpts and SHS calibration. Compare methods within each table.

**Including all eligible SHS works.** A separate training run used 2,400 recordings, including the 66 flagged work IDs. It reached 47.88% R@1, 68.56% R@10 and 0.5513 MRR. Its matched frozen control reached 35.56%, 59.06% and 0.4346. Training may have exposed this model to the test repertoire. We report it only to document the effect of changing the training pool.

Title filtering can miss alternate titles. We also used Covers80 during earlier system design. These results support the learned metric on this collection. Further tests should cover unfamiliar songs, humming and instrumental performances from memory, and clips recorded in everyday settings. The accuracy of the suggested intervals also remains open.

The [benchmark protocol](docs/benchmark.md) documents the sampling and training rules. The [metrics](results/metrics.csv), [per-query rankings](results/rankings.csv) and [paired intervals](results/paired.csv) contain the full results.

## 9. How large should the correction be?

The earlier experiment set the residual rank to 32 as a starting point. We repeated the comparison at eight ranks from 4 to 512, alongside diagonal gains alone (rank 0) and a directly trained 1,024 by 1,024 matrix (Dense). The rank limits the correction to the diagonal transformation. Every method still produces 1,024 coordinates per frame for the same search index.

Each method saw the same sequence of training excerpts within a seed. We used three seeds and selected a common epoch per method on SHS. Dense won the [validation comparison](results/rank_study/selection.json) at epoch 7 with mean MRR 0.4314. Rank 256 and rank 512 were nearly tied at 0.4186 and 0.4185. We fixed this selection before either Covers80 comparison.

We evaluated each fitted model separately on the same 1,600 five-second queries. The tables below average the metrics of three runs. Each frozen control uses its pool's normalization and needs one run. [Individual scores](results/rank_study/by_seed.csv) show how the results vary with the training seed.

### 9.1 Training on 50 title-filtered works

| Method | Epoch | R@1 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|---:|
| C-L9 | — | 35.81% | 50.13% | 59.25% | 0.4353 |
| Rank 0 | 6 | 38.58% | 53.29% | 61.17% | 0.4636 |
| Rank 4 | 8 | 41.00% | 55.46% | 63.25% | 0.4865 |
| Rank 8 | 8 | 43.46% | 57.85% | 64.31% | 0.5074 |
| Rank 16 | 8 | 45.29% | 59.69% | 65.13% | 0.5252 |
| Rank 32 | 8 | 46.60% | 60.13% | 66.19% | 0.5354 |
| Rank 64 | 7 | 47.19% | 60.44% | 66.77% | 0.5427 |
| Rank 128 | 7 | 48.33% | 61.46% | 67.83% | 0.5517 |
| Rank 256 | 8 | 48.38% | 61.29% | 67.67% | 0.5500 |
| Rank 512 | 7 | 48.35% | 61.48% | 68.19% | 0.5521 |
| **Dense** | **7** | **49.81%** | **62.54%** | **69.56%** | **0.5662** |

Dense ranked the correct recording first on 789, 799 and 803 queries across the three seeds. That averages **797 first-place hits**, compared with 573 for the frozen control. Relative to rank 32, Dense gained 3.21 percentage points of R@1, with a 95% interval of 2.02 to 4.35 points when resampling whole works. The corresponding gain in R@10 was 3.38 points. The [paired comparisons](results/rank_study/paired.csv) condition on the three seeds.

Rank 128, 256 and 512 all gave R@1 within 0.05 percentage points of one another. Doubling the rank beyond 128 had little effect on first-place retrieval in this pool. Rank 512 has 1,049,600 trainable parameters and Dense has 1,048,576. Dense improved R@1 by 1.46 points over rank 512 at nearly identical parameter counts. The parameterizations and optimizer settings differ, so this observation alone cannot explain why Dense performed better.

### 9.2 Training on all 116 eligible works

| Method | Epoch | R@1 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|---:|
| C-L9 | — | 35.56% | 50.25% | 59.06% | 0.4346 |
| Rank 0 | 6 | 38.52% | 53.27% | 61.17% | 0.4634 |
| Rank 4 | 8 | 42.38% | 57.27% | 64.00% | 0.4999 |
| Rank 8 | 8 | 43.96% | 58.23% | 65.25% | 0.5126 |
| Rank 16 | 8 | 46.02% | 60.02% | 66.90% | 0.5340 |
| Rank 32 | 8 | 48.19% | 61.54% | 68.29% | 0.5507 |
| Rank 64 | 7 | 48.58% | 62.31% | 68.42% | 0.5564 |
| Rank 128 | 7 | 48.96% | 63.58% | 70.10% | 0.5632 |
| Rank 256 | 8 | 50.79% | 63.71% | 70.35% | 0.5746 |
| Rank 512 | 7 | 50.60% | 63.60% | 70.50% | 0.5735 |
| **Dense** | **7** | **51.19%** | **64.54%** | **70.96%** | **0.5807** |

Dense again had the highest mean R@1, R@10 and MRR. It averaged 819 first-place hits, 48 more than rank 32 and 22 more than Dense trained on the filtered pool. For this larger training pool, rank 256 and 512 came within 0.6 percentage points of Dense on R@1.

![Mean first-place and top-ten recall by rank for the filtered and full SHS pools. Both curves flatten at higher ranks. Dense has the highest mean in both panels.](results/rank_study/ranks.png)

*Figure 6. Each marker reports one benchmark. Error bars show the sample standard deviation across seeds. The independent points at either end show frozen C-L9 and the direct dense matrix.*

### 9.3 How much does the training pool matter?

| Dense, all minus filtered | Works | R@1 change | Paired 95% interval | R@10 change |
|---|---:|---:|---:|---:|
| All Covers80 titles | 80 | +1.38 pp | +0.29 to +2.46 pp | +1.40 pp |
| Title matches SHS | 62 | +1.53 pp | +0.27 to +2.80 pp | +1.83 pp |
| No title match | 18 | +0.83 pp | −1.02 to +2.78 pp | −0.09 pp |

The average difference was modest. The 62 matching titles accounted for 19 of the 22 additional first-place hits per run. The remaining 18 titles gave an uncertain estimate. The larger training pool also changed calibration and increased updates per epoch from 99 to 132, so the comparison cannot tell us how much of the gain came from exposure to the test repertoire. We use **49.81% R@1, 69.56% R@10 and 0.5662 MRR** as the primary title-filtered result.

The [filtered](results/rank_study/filtered.csv) and [full](results/rank_study/all.csv) tables include standard deviations. We verified the metrics from all [99,200 query rankings](results/rank_study/rankings.csv.gz). An independent [CPU replay](results/rank_study/audit.csv) checked 2,560 song scores for 32 sampled rankings and reproduced every target rank, winner and winning interval. This checks computation. The dataset still lacks labels for passage location.

## 10. Does a larger training set help?

Section 9 increased the number of training works, introduced matching titles, changed normalization and increased the number of optimizer steps. To separate some of those effects, we trained Dense on five nested subsets of the title-filtered SHS data. For each of three seeds, we added works to the same initial 24 and kept their normalization statistics throughout. Every run used 99 updates per epoch. The [protocol](docs/benchmark.md#training-set-size-and-optimization) describes the controls and sampling.

The earlier Dense validation result determined our primary checkpoint, epoch 7. Each model had received exactly 693 updates. Moving from 24 to 40 works improved SHS validation MRR by 0.0194 and Covers80 MRR by 0.0271. The direction was consistent across all three seeds on both collections. On Covers80, the larger training set put the correct song first on **47 more queries per run** on average. The gain was 2.94 percentage points, with a paired 95% interval of 1.96 to 3.88 points.

| Training works | SHS R@1 | SHS R@10 | SHS MRR | Covers80 R@1 | Covers80 R@10 | Covers80 MRR |
|---:|---:|---:|---:|---:|---:|---:|
| 24 | 32.11% | 58.67% | 0.4071 | 45.13% | 65.63% | 0.5212 |
| 28 | 33.22% | 59.89% | 0.4184 | 46.15% | 66.17% | 0.5324 |
| 32 | 31.67% | 60.44% | 0.4095 | 47.04% | 67.58% | 0.5407 |
| 36 | 34.00% | 59.89% | 0.4213 | 47.69% | 67.23% | 0.5453 |
| 40 | 33.67% | 60.00% | 0.4265 | 48.06% | 67.29% | 0.5484 |

![SHS validation and Covers80 MRR by number of training works after seven and thirty epochs.](results/scaling/scaling.png)

*Figure 7. Each point averages three independent runs. Error bars give the sample standard deviation over seeds. The paired intervals in the text resample whole query works, holding the seeds and gallery fixed.*

The gain from the last four works was smaller. At epoch 7, Covers80 R@1 increased by 0.38 points from 36 to 40 works, with an interval from −0.31 to +1.04 points. This leaves the size of the next gain uncertain. Each added work also brought its recordings, so the experiment measures expanding the repertoire together with its performances.

### 10.1 What the weights reveal

We measured the size of each update relative to the previous epoch with the Frobenius norm of the matrix difference divided by the previous matrix norm. At epoch 7, this was 12.21% for 24 works and 12.22% for 40. By epoch 30 the values were still close at 10.04% and 10.26%. Very similar changes in the matrix accompanied different retrieval outcomes.

![Training loss, validation loss, validation MRR, gradient norm and two weight displacement measures over 30 epochs.](results/scaling/dynamics.png)

*Figure 8. Training loss fell across all sizes. With 24 works, the validation loss began to rise while the training loss continued falling. The bottom panels show why weight movement alone gave little guidance about generalization.*

| Works | Epoch | Training loss | SHS validation loss | SHS MRR | Covers80 R@1 | Covers80 R@10 | Covers80 MRR |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 24 | 7 | 1.395 | 1.937 | 0.4071 | 45.13% | 65.63% | 0.5212 |
| 24 | 30 | 1.107 | 2.032 | 0.3941 | 42.98% | 63.33% | 0.5013 |
| 40 | 7 | 1.451 | 1.848 | 0.4265 | 48.06% | 67.29% | 0.5484 |
| 40 | 30 | 1.268 | 1.855 | 0.4348 | 48.65% | 68.04% | 0.5565 |

With 24 works, every seed lost first-place hits on Covers80 between epochs 7 and 30. The mean drop was 2.15 points, consistent with overfitting. With 40 works, R@1 rose 0.58 points over the same period, with an interval of −0.44 to +1.60 points. Most of the wider separation at epoch 30 came from the loss of accuracy in the 24-work runs.

### 10.2 Implications for expanding SHS

Expanding beyond 40 works merits a larger trial. A useful next comparison would use 100, 200 and 500 title-filtered works and an independent validation gallery. Keep a matched update budget and check the effect of additional training separately. Only ten works supplied validation queries here. The transfer check used Covers80, which also informed earlier design choices. Both evaluations included one relevant recording per query. With several relevant versions in the gallery, first-hit recall and reciprocal rank would use the earliest relevant version.

The [per-epoch log](results/scaling/training.csv), [scores by seed](results/scaling/by_seed.csv), [summary](results/scaling/summary.csv) and [paired comparisons](results/scaling/paired.csv) cover all sizes. We checked the parameter changes against 450 saved matrices and recomputed scores from 135,000 [SHS validation ranks](results/scaling/validation_ranks.csv.gz) and 48,000 [Covers80 ranks](results/scaling/covers80.csv.gz). A separate [CPU replay](results/scaling/audit.csv) reproduced the target ranks, first-place predictions and winning intervals for 24 sampled Covers80 searches.

## 11. CoverHunter on the same five-second queries

How much of our advantage comes from giving the search engine a chance to match a short passage? We ran the [published CoverHunter checkpoint](https://github.com/Liu-Feng-deeplearning/CoverHunter/tree/8ab82d040f779195ff652afbc624aa3fce2ea6b0#evaluation) with its standard block settings and four adaptations. Every row below uses the same 1,600 five-second queries. Each ranks 80 recordings from the opposite side of Covers80, with exactly one correct performance and no copy of the query recording.

| System | R@1 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|
| **Dense, title-filtered SHS, three-run mean** | **49.81%** | 62.54% | 69.56% | **0.5662** |
| Dense, exported seed 42 | 49.31% | 62.75% | 69.81% | 0.5636 |
| Dense, all eligible SHS works, three-run mean | 51.19% | 64.54% | 70.96% | 0.5807 |
| Frozen C-L9, same calibration | 35.81% | 50.13% | 59.25% | 0.4353 |
| CoverHunter, padded query against 135 s blocks | 3.00% | 9.75% | 17.69% | 0.0918 |
| CoverHunter, direct query against 135 s blocks | 3.88% | 12.31% | 21.94% | 0.1058 |
| CoverHunter, repeated query against 135 s blocks | 5.69% | 17.56% | 27.44% | 0.1323 |
| CoverHunter, direct five-second windows on both sides | 20.88% | 36.81% | 48.63% | 0.3009 |
| CoverHunter, repeated five-second windows on both sides | 22.56% | 40.88% | 49.88% | 0.3230 |

**Reference length mattered.** Holding the repeated query fixed, replacing 135-second reference blocks with repeated five-second windows raised CoverHunter R@1 from 5.69% to 22.56%. Each repeat uses the same audio evidence. The local search also covers the ends of recordings that the published block rule skips, so the gain combines shorter context and wider coverage. With the direct input, the same change raised R@1 from 3.88% to 20.88%.

**The gap remained after that change.** The strongest CoverHunter adaptation ranked the target first 361 times. The three title-filtered Dense runs averaged 797 first-place hits, a difference of 436 per 1,600 queries. The paired R@1 difference was **27.25 percentage points** with a 95% interval of **22.79 to 31.58**. R@10 improved by 19.69 points with an interval of 15.48 to 23.77. MRR improved by 0.2432 with an interval of 0.2034 to 0.2821. These descriptive intervals resample works and use unrounded scores. All five CoverHunter settings and earlier design decisions used this familiar collection. The all-works result includes potential training overlap, so we use the title-filtered comparison throughout.

For the deployed seed-42 model, both methods ranked the correct version first on 282 queries. Dense alone succeeded on 507, the strongest CoverHunter adaptation alone succeeded on 79 and both missed on 732. This overlap leaves room to study whether their scores provide complementary information.

![Recall at ranks one through ten and the R@1 difference for each of 80 works.](results/coverhunter/comparison.png)

*Figure 9. Dense led the strongest CoverHunter adaptation on 71 works, tied on three and trailed on six. Each work contributes ten excerpts in each direction. The Dense curve averages the three runs without combining their predictions.*

**Whole recordings give a different result.** With full recordings as inputs on both sides, CoverHunter placed the correct performance first for 147 of 160 queries (91.88% R@1, 96.88% R@10, 0.9394 MRR). This separate check demonstrates that the published model can recognize covers in these galleries when it has long context. The five-second results support our choice of retrieval pipeline for short excerpts. They leave whole-song comparisons, the contribution of each encoder and the accuracy of predicted playback positions open.

The [protocol](docs/benchmark.md#coverhunter-comparison) gives preprocessing and evaluation details. The [metrics](results/coverhunter/metrics.csv), [query rankings](results/coverhunter/rankings.csv.gz) and [paired differences](results/coverhunter/paired.csv) contain all five settings. Across the searches using the published reference blocks, our maximum absolute cosine difference from the upstream scorer was below 0.000001 and every first choice agreed. The frozen MERT run and six Dense reruns reproduced all 11,200 archived target ranks and first choices.

## 12. System architecture and implementation

### 12.1 A browser, a local service and a shared search engine

The listener makes two different requests. **Search** asks where a phrase occurs in the current collection. **Add music** changes what future searches can find. The first operation needs five seconds of audio and a ready gallery. The second needs a full recording, a durable copy and a way to publish new vectors without interrupting a search halfway through a song.

![The browser enters through the HTTP service and Library. The search CLI enters at SearchEngine. Storage and Database manage persistent state. Encoder and SearchGpu perform inference.](docs/figures/architecture.png)

*Figure 10. Main runtime dependencies. Arrows point from callers to the components they use. Both entry points use the same scoring code. The CLI opens the database selected on its command line.*

[apps/server.cc](apps/server.cc) constructs one Library, then calls Serve. One C++ process serves the compiled web page, runs inference and opens DuckDB as an embedded library. All connected tabs share the same working collection. The application can rank a recording from its vectors even if the corresponding audio file is unavailable for playback.

The unit of retrieval is a **recording**. A work can have several performances with different timing. Keeping each recording separate lets the result carry a precise file identifier and a time interval in that file. The work label connects versions for training and evaluation.

### 12.2 Entry points and module boundaries

The four executables in [apps](apps/CMakeLists.txt) select inputs, parse options with CLI11 and call into [modules](modules/CMakeLists.txt). Each module keeps its public declarations, implementations, build target and available tests together. The following paths give a reading order from the user interface down to the numerical code.

| Entry point | Main function | Responsibility |
| --- | --- | --- |
| music_search_server | Serve | Web app and editable library |
| music_search build | BuildIndex | Create or refresh a seed database |
| music_search search | SearchEngine::Search | Rank a clip from a local file |
| music_search benchmark | BenchmarkCovers80 | Evaluate two fixed galleries |
| music_search_encode | EncodeCovers80 | Cache reference views and queries |
| music_search_train | Refit | Learn a metric on SHS features |

**Presentation and requests.** [main.tsx](web/src/main.tsx) owns the selected clip, pending request and results. [Query.tsx](web/src/Query.tsx) handles recording and cropping. [Results.tsx](web/src/Results.tsx) controls excerpt and full-track playback. [Library.tsx](web/src/Library.tsx) browses the collection and follows import jobs. [server.cc](modules/server/server.cc) translates HTTP into typed calls, serializes JSON and logs failures through spdlog.

**State and persistence.** [Library](modules/library/library.h) coordinates readers and writers. [Storage](modules/library/storage.cc) owns paths, file copies and cleanup. [Database](modules/database/database.cc) wraps the DuckDB C API. [index.cc](modules/retrieval/index.cc) gives those rows their musical meaning by reconstructing a timeline for each recording. Keeping these roles separate lets the CLI read a fixed index without creating a working library.

**Scoring.** [SearchEngine](modules/retrieval/search.cc) holds an Encoder and a replaceable Gallery. The [audio module](modules/audio/encoder.cc) owns the ONNX session. The [CUDA module](modules/cuda/gpu.cu) owns device buffers and the cuBLAS handle. [common](modules/common/constants.h) defines the sample rate and tensor dimensions, while [Metric](modules/common/metric.h) groups the per-coordinate means, standard deviations and optional weights.

**Experiments.** [io](modules/io/npz.cc) reads feature archives and checkpoints. [training](modules/training/trainer.cu) learns a transformation and [evaluation](modules/evaluation/benchmark.cc) measures rankings. They share the alignment code with the service. A deployed service can load a prepared database and model without reading the training corpus or the query cache.

**Build boundary.** The [Dockerfile](Dockerfile) separates the Node frontend build, CUDA development tools and runtime image. [Make](Makefile) runs CMake and Ninja in the development container. The development preset targets the local GPU. The release build compiles for several GPU architectures. The host still supplies the NVIDIA driver and GPU access.

### 12.3 Following a five-second request

Listeners can record themselves humming or playing an instrument, or open a clip they already recorded. For longer inputs they can select any five consecutive seconds. The WaveSurfer region and the slider share one start position, clamped between zero and the duration minus five seconds. [sliceWav](web/src/audio.ts) rounds this position to a sample offset and copies five seconds from the mono buffer. At 48 kHz that yields 240,000 samples. Previewing or moving the selection leaves the collection unchanged.

![The browser posts a WAV clip. Serve decodes it. Library locks the search engine for inference. Playback follows a separate request for the chosen recording.](docs/figures/query-flow.png)

*Figure 11. One search and a subsequent playback request. The green activation marks access to the shared engine. Playback uses the file identified by the hit and can proceed without another inference.*

**Input contract.** POST /api/search accepts a WAV body or one audio part within the 2 MiB request limit. [ReadQueryWav](modules/audio/query.cc) reads from memory with libsndfile and requires exactly five seconds of mono 16-bit PCM at 8–192 kHz. A malformed clip receives HTTP 400. An oversized request receives 413. The query stays out of the library.

**Response contract.** The server returns up to ten hits. Each includes the recording ID, labels, score, start and end in seconds, playback availability and an audio URL. The elapsed_ms field starts after WAV decoding and includes the wait for the engine. Browser decoding, network transfer and playback fall outside this measurement. Selecting a hit requests audio separately and seeks to its predicted start.

### 12.4 From samples to a ranked interval

**Encode one query.** [Encoder::Query](modules/audio/encoder.cc) resamples the selected samples to 24 kHz with [soxr](modules/audio/audio.cc). It appends 80 zeros to the resulting 120,000 samples to satisfy the exported model input. The session checks for shape [1, 120080] on input and [1, 25, 1024] on output. Each row of the result represents a 200 ms step. The 80 extra samples supply model context and do not extend the reported query.

**Prepare a reference.** Encoder::Views resamples the whole recording once, advances by one second and zero-pads incomplete windows at the end. For a recording lasting exactly 12 seconds this produces 12 windows, or 300 frame observations. SearchGpu::Fuse keeps just 60 time positions. At 7.4 seconds, for example, the windows beginning at seconds 3 through 7 all contribute to frame 37.

**Compare like coordinates.** The Normalize kernel applies the saved Z-score and unit-length normalization to each view. Merge sums the aligned views, then another normalization removes the scale factor that an explicit average would introduce. The query already has one view. Both branches apply the same learned transformation and normalize again for the deployed Dense model.

**Align inside one recording.** [Dtw::Run](modules/cuda/gpu.cu) forms a 25 by F dot-product matrix for one query against F stored frames using cuBLAS. The [Align kernel](modules/cuda/alignment.cu) assigns one CUDA block to each query and recording pair. Offsets keep paths inside that recording. Three rows of costs, origins and path lengths suffice for the steps in Section 6. The widest path advances 48 columns across 24 steps, so adjacent 512-column tiles overlap by 48.

**Select and rank.** For each endpoint the recurrence retains a minimum-total-cost path. Its score is one minus cost divided by path length. The best score wins, with ties going to the earliest endpoint. RankMatches then orders recordings by descending score and resolves equal scores by gallery position. For N recordings, partial sorting selects the first K in O(N log K) comparisons. Evaluation requests the complete ordering to recover the target rank. [SearchEngine::Search](modules/retrieval/search.cc) converts frame indices to seconds when it constructs each hit.

```cpp
auto order = RankMatches(matches.data(), matches.size(), top);
std::vector<Hit> hits;
hits.reserve(order.size());
for (size_t i : order) {
  const auto& match = matches[i];
  hits.push_back({gallery_.tracks[i], match.score, match.begin / kFps, match.end / kFps});
}
return hits;
```

**Worked example.** In the [query grid](assets/queries.csv), region 1 of Annie Lennox's recording 00_1 begins at sample 751,984, or 46.999 seconds at 16 kHz. In the [saved predictions](results/native/filtered.csv), Procol Harum's 00_2 ranks first with score 0.29446. Its interval covers frames [222, 245), or [44.4, 49.0) seconds after division by five. A 4.6-second match is legal for a five-second query. The rank confirms the work identity. Listening or a human annotation would be needed to verify the phrase.

### 12.5 How an index becomes a gallery

The [build command](apps/search.cc) accepts cached Covers80 views or a folder of recordings. BuildIndex compares source hashes with existing rows, encodes changed inputs and reuses unchanged sequences. A missing input stops a folder refresh unless the caller explicitly requests pruning. The settings row binds the result to a feature pipeline, an encoder and a metric checkpoint.

![Logical schema of the working library. One work has multiple recordings, each with an ordered set of frame vectors. Settings describes the collection.](docs/figures/schema.png)

*Figure 12. Logical relationships in a managed DuckDB file. The seed takes its display title from works. The working copy adds a per-recording title and the seed_files count. The application checks the relationships when loading the gallery.*

**Write in chunks.** Database::WriteFrames uses a DuckDB appender. Each row carries a recording ID, a zero-based frame index and a fixed-width array of 1,024 floats. The name column points to audio on disk. Titles and artists help the listener browse and play results. The alignment uses the vectors and recording boundaries.

**Restore chronology.** LoadIndex chooses the catalog order, accumulates frame counts into offsets and streams the embedding rows. For two recordings with 40 and 60 frames, the offsets are [0, 40, 100]. Frame 7 of the second recording goes to row 47 even if DuckDB returns it first. The loader checks types, nulls, bounds, duplicate positions, missing frames and finite values before publishing a gallery.

**Keep one runtime view.** An Index temporarily holds the host arrays. The Gallery constructor transfers the frame bank to SearchGpu and retains the catalog in host memory. Subsequent searches reuse this bank. The database is opened for loading or updates. Each query can score the whole collection without running SQL over the embeddings.

### 12.6 Publishing a library update

The server opens a read-only seed at data/music.duckdb when it initializes a new library. It copies the database and available audio into data/library. On later starts it reopens the working database and recovers committed log entries. A file lock on the library marker prevents two server processes from managing the same directory at once.

![The importer stages accepted recordings in one transaction, builds a replacement gallery, commits and publishes it, or rolls back if preparation fails.](docs/figures/library-update.png)

*Figure 13. An import with at least one new recording. A batch of duplicates or rejected files skips the rebuild. File cleanup follows the catalog that remains active.*

**Why prepare before committing?** An upload may fit on disk while the GPU lacks space for a second gallery. [Library::Commit](modules/library/library.cc) reads the open transaction and prepares the replacement before taking both publication locks. If preparation fails, disconnecting rolls back the transaction. The old gallery stays searchable. After a successful commit, Replace moves the prepared gallery into the engine.

```cpp
Gallery gallery(LoadIndex(db, encoder_hash_));
SetRoot(gallery, storage_.Audio());
std::scoped_lock lock(gpu_, catalog_);
db.Query("COMMIT");
engine_.Replace(std::move(gallery));
```

**Files have a separate lifetime.** DuckDB cannot roll back filesystem changes. [Storage::Collect](modules/library/storage.cc) keeps referenced files and removes only recognized temporary or unreferenced managed audio. It also runs on startup, so a stop between moving a file and committing the corresponding row need not leave it behind permanently.

### 12.7 Concurrency, API behavior and cost

**Read paths.** GET /api/health returns the catalog size. GET /api/recordings takes a snapshot, filters by title or artist and sorts before returning a page of 12. A single recording or its audio uses FindTrack, a binary search on the managed catalog ordered by ID. Only the matching Track is copied. AudioPath checks that a file resolves inside the audio root before byte-range playback.

**Import.** POST /api/recordings accepts up to 32 files totaling 80 MiB. Each MP3, WAV, FLAC or Ogg recording must last between five seconds and 15 minutes. Imports starts one background job, returns HTTP 202 and exposes its progress at GET /api/jobs/{id}. The server retains the latest job in memory. Its processed count can reach the file total while the gallery is still being prepared.

The worker detects byte-identical files by content hash. It reads title and artist tags through libsndfile and falls back to the filename for an absent title. Each unique upload initially gets its own work ID. The application cannot infer a verified cover relationship from tags. Invalid inputs produce per-file errors. A failure during publication aborts the batch.

**Edits and recovery.** PATCH /api/recordings/{id} updates labels in DuckDB and in memory without encoding. DELETE on the same route removes frames and metadata, drops unreferenced works and refreshes the gallery. POST /api/library/reset requires explicit confirmation. Storage stages a fresh seed copy, checks the number of available seed files and prepares the gallery before renaming the staged database into place. Reset discards user edits and additions.

**Lock scope.** A writer mutex serializes changes. The catalog mutex protects metadata, and the GPU mutex covers a search or the encoding of one uploaded recording. A search can wait for that recording. Both locks cover publication. Other HTTP writes receive 409 during an active import. A same-origin check and a custom write header protect the local interface. A public multi-user service would also need authentication and separate access controls.

**Resource cost.** The 200,163 seed frames occupy 819,867,648 bytes (781.9 MiB) as float vectors. One 25-row similarity matrix adds about 19.1 MiB. Model memory, temporary buffers and the previous gallery during refresh add to this total. Only the added recording needs encoding. Refresh still reloads the bank, and each query still scans every frame. The server now hashes the 241.4 MiB encoder once when it opens and checks that identity on each refresh. This avoids rereading the model for every edit that changes membership.

### 12.8 Training, evaluation and verification

**Offline learning.** [LoadWorks](modules/training/shs.cc) groups cached SHS features by work. The filtered pool contains 1,165 recordings of 50 works. The full pool contains 2,400 recordings of 116 works. [SampleEpoch](modules/training/sampling.cc) draws 24 distinct works per batch, choosing an active query window and a positive version, preferably by a different performer. The SHS cache uses non-overlapping blocks. The deployed reference builder uses the overlapping views in Section 5.

[Refit](modules/training/trainer.cu) estimates per-coordinate statistics, starts the Dense matrix at the identity and runs the shared DTW scorer. Mine keeps the positive and five hard negatives. Trace reconstructs their selected paths, checks the scores and supplies frame pairs for the gradient. Adam updates the matrix while MERT stays fixed. A new checkpoint needs a compatible index because the stored frames already include the transformation.

**Fixed evaluation.** [EncodeCovers80](modules/evaluation/encode.cc) can generate cached reference views and crops. [BenchmarkCovers80](modules/evaluation/benchmark.cc) checks the catalog and sample offsets, selects the 80 opposite-side candidates and scores ten queries per source. Reversing the sides gives 1,600 queries. A web search can retrieve its own source, so the web results cannot stand in for this benchmark.

**Reproduction.** Running make benchmark with the distributed title-filtered seed-42 database gives 789 first choices, R@1 of 49.31%, R@5 of 62.75%, R@10 of 69.81% and MRR of 0.5636. The abstract averages three runs. After the code changes, all 1,600 prediction rows matched the archived C++ output byte for byte, including scores and intervals. The [native comparison](results/native/README.md) separates fixed-feature reproduction from fresh audio encoding.

Holding features and checkpoints fixed reproduced all 12,800 target ranks, first choices and intervals across two controls and six Dense runs. Encoding the 160 MP3s again shifted 30 of 3,200 target ranks by one place. Three first choices switched between incorrect candidates. Every hit decision at ranks 1, 5 and 10 stayed the same.

**Checks on implementation changes.** The [database tests](modules/database/database_test.cc) exercise shuffled rows and malformed inputs. The [ranking tests](modules/retrieval/retrieval_test.cc) compare the selected prefix with a full stable ordering, including ties. The [CUDA tests](modules/cuda/cuda_test.cc) place a match across a tile boundary. The [library tests](modules/library/library_test.cc) use a temporary collection to check restart, deletion and failed resets. [Browser tests](web/tests) cover the path from selecting a clip to listening to a result.

## 13. Conclusion

For the listener who cannot name a familiar tune, hearing the matching phrase is a direct way to check a suggested song. Keeping the five seconds in order lets us offer both a ranked recording and a place to start listening. The strongest evidence concerns the first part of that task. With the encoder, reference windows and alignment rule held fixed, learning a dense transformation raised first-place recall by 14.00 percentage points over the frozen baseline on the title-filtered comparison. That amounts to 224 additional correct first choices per 1,600 queries on average.

A useful next study would compare three kinds of query. Listeners could hum a phrase from memory, play it on an instrument of their choice or record a short clip while the song is playing. For each group we would measure how often the correct song appears in the top ten. Annotators could mark every occurrence of the phrase in the target recording, including repeated choruses. We could then check how often the suggested interval overlaps a marked passage for each type of query.
