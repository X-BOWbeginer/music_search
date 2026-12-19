# Finding a Song from Five Seconds of Melody

**Final Report** · Yiqi Chen (yc7781) · Music Search with MERT Embeddings

## Abstract

Can a search engine identify a song from five seconds of a different performance? We represent the query as a sequence of 25 frames from MERT and align it to each recording with subsequence dynamic time warping. We learn how to compare frames using song identities from SHS, without annotated passage boundaries. On 1,600 Covers80 queries, the correct recording ranked first in 49.81% of searches and in the top ten in 69.56%, averaged over three title-filtered training runs. The frozen baseline reached 35.81% and 59.25%. These results measure retrieval across recorded performances. The accuracy of the suggested playback intervals remains an open question.

## 1. Motivation and task

Imagine hearing a song in a café. The next day you can still play the opening notes of the chorus on a piano, but you cannot recall the title, the artist, or a single lyric. The song featured a singer, a guitar, and drums. Your phone recording contains a few piano notes and the sound of the room. What could a search engine use to connect the two?

We chose a **five-second audio query** as a practical starting point. A few seconds can capture the rise and fall of a melody and its rhythm. Asking for a whole verse would exclude the listener who remembers only the hook. Someone who remembers a longer passage may also recall enough lyrics to search by text.

Given an audio query, the system ranks recordings in a collection and proposes a playback interval in each one. These outputs answer two different questions. *Which song is it?* asks whether the recording is a performance of the right work. *Where should I start listening?* asks whether the proposed interval contains the phrase the listener remembers. A system can identify the song correctly and still take the listener to the wrong verse.

We use short excerpts from one performance to search for another performance of the same work in Covers80 and a subset of SHS100K. These recordings capture real changes in instrumentation, phrasing, and production. They leave open how well the system handles queries played or sung from memory, where the listener may omit a note or remember an interval incorrectly.

Our design keeps a sequence of musical features for each recording. As Figure 1 shows, we can do most of the encoding before a listener submits a query. At search time, we look for the passage in each recording that best matches the entire query.

![The offline path combines overlapping reference windows. The online path encodes one query. Subsequence DTW compares the two sequences and returns ranked recordings with playback intervals.](docs/figures/retrieval.png)

*Figure 1. Both paths use the same encoder and normalization statistics. Only the recording passes through multiple overlapping windows.*

## 2. From melody matching to recorded music

[Francu and Nevill-Manning (2000)](https://cristian.francu.com/Papers/icme00.pdf) studied how to find a tune from a sung excerpt in a collection of MIDI files. At ISMIR, [Mazzoni and Dannenberg (2001)](https://www.cs.cmu.edu/afs/cs.cmu.edu/user/rbd/www/papers/melodymatching-ismir01.pdf) matched a continuous pitch contour to MIDI melodies with time warping. We kept their idea of searching for an approximate sequence inside a longer work. Our collection adds a difficulty. The melody is mixed with accompaniment, and we have no score telling us which notes belong to the singer.

Our first baseline used [Chroma Energy Normalized Statistics (CENS)](https://www.audiolabs-erlangen.de/resources/MIR/FMP/C7/C7S2_CENS.html). Each frame summarizes the energy in twelve pitch classes, grouping notes an octave apart. Quantization and smoothing reduce sensitivity to small changes in loudness and timing. We compared two ways to search these frames. A sliding window tests each possible start at a fixed speed. Dynamic time warping (DTW) also lets the timing vary within a phrase.

CENS located excerpts reliably in their source recordings. It was less successful at finding another performance of the same work. One possible explanation is the contribution of the accompaniment. Suppose the piano plays an E while the singer sustains the same E over a C major chord. The recording also contributes energy at C and G. Two songs with similar accompaniment can therefore look alike, while two performances of the same melody can look different. Allowing a flexible alignment still leaves those pitch profiles unchanged. We needed a representation that could use the musical context around each note.

## 3. Choosing the representation and its time scale

### 3.1 Why MERT and a five-second context?

[Li et al. (2024)](https://arxiv.org/pdf/2306.00107#page=6) trained MERT to predict information about masked audio using both acoustic codes from EnCodec and a constant-Q transform (CQT) target that emphasizes pitch structure. A frame can consequently carry information about nearby musical events as well as the sound at that instant. This made MERT a promising way to compare a note in the context of a phrase. Its training objective gives us no guarantee that the resulting features isolate the melody.

We kept the pretrained weights of **MERT-v1-330M** fixed. In our first comparisons, MERT with local alignment found alternate performances more often overall than either CENS system. We retained CENS as a useful baseline for matching excerpts to their source recording.

The listener's query length and the encoder's context length are separate design choices. For the latter, we followed the MERT authors, who [used five-second crops during pretraining](https://arxiv.org/pdf/2306.00107#page=7). MERT also accepts longer inputs. We tried encoding each reference track in one pass while keeping the five-second queries unchanged. The same audio acquired different frame vectors when surrounded by the rest of the song, and retrieval accuracy fell. This gave us a practical reason to use five-second contexts on both sides. The experiment leaves the cause of that sensitivity open.

### 3.2 Could a cover song identifier solve the problem directly?

[CoverHunter](https://arxiv.org/abs/2306.09025) learns to recognize different versions of the same work and uses attention to pool information over time. Our implementation compared embeddings of 135-second blocks and kept the best block-pair similarity. For a five-second query we tried both constant padding and repeating the observed CQT features. Repetition fills the input but supplies no new musical evidence.

In our exploratory comparisons, MERT with local alignment placed the correct recording first more often for five-second queries on both collections. The advantage was less clear on the SHS100K subset. CoverHunter was much stronger with long excerpts and full tracks. This comparison covers two complete search procedures. A five-second phrase may occupy only a small part of a pooled reference block, while local alignment can score that phrase directly and return its position. The comparison alone cannot tell us how much of the difference comes from the encoder.

### 3.3 Could we search specifically for melody?

[MERIT](https://arxiv.org/abs/2605.27346) averages MERT features over time and passes them through three learned projection heads. The heads produce separate vectors for melody, rhythm, and timbre. This gives us a way to compare the piano and vocal performances by melody and rhythm even when their timbres differ.

We tried each head and an equal combination of melody and rhythm. The combination improved on plain mean pooling in our segment search. The remaining difficulty was timing. Pooling a five-second query into one vector leaves the matcher with a single comparison per candidate window. It cannot explicitly align the first three notes and then allow extra time for a held fourth note.

We also split both sides into shorter overlapping segments and tried ordered matching, voting on time offsets, and DTW over segment vectors. The gains varied with segment length and overlap. For the short queries we chose to keep the order of events within each five-second window and let the matcher use that information directly.

## 4. Building comparable frames

### 4.1 Choosing a hidden layer

Our first MERT baseline used the final transformer layer. In a [public discussion about layer selection](https://huggingface.co/m-a-p/MERT-v1-330M/discussions/3), the authors explained that early layers often retain details such as singer identity, timbre, and pitch. Intermediate layers can capture musical relationships such as chords and key. Layers near the output can specialize in the pretraining task. They recommended testing layers on the intended application.

We wanted enough pitch detail to distinguish two short phrases and enough context to recognize one phrase across instruments. We therefore compared all 24 layers, with and without standardization, and tried combining layers. We revisited the strongest single layers after changing how we built the reference index. **Layer 9** gave the most consistent first-place retrieval across our two collections in that configuration. Layer mixtures added work without a dependable advantage. The choice of layer 9 comes from our own comparisons.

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

The listener chooses the starting point of the query. Our first index imposed its own boundaries every five seconds. If the chorus begins six seconds into the reference and the remembered phrase ends at eleven seconds, that phrase crosses the boundary at ten seconds. DTW can cross the boundary, but the encoder that produced the earlier frames never heard the end of the phrase. We had already observed that changing the surrounding audio could change the representation of the same sound.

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

Suppose the listener pauses briefly before the last piano note. Even if a fixed-speed comparison aligns the first notes perfectly, it can miss the last one. [Subsequence dynamic time warping](https://www.audiolabs-erlangen.de/resources/MIR/FMP/C7/C7S2_SubsequenceDTW.html) lets us adjust the timing locally and search for the phrase anywhere in a song.

Our early five-second comparison gave no clear accuracy advantage to DTW over fixed-speed sliding. We retained DTW for its ability to return an interval whose duration follows the performance. A five-second piano query can match a vocal phrase that lasts slightly longer or ends a little sooner.

For each recording, we compare every query frame $q_i$ with every stored frame $r_j$ using the cosine distance $\max(0, 1-q_i^\top r_j)$. A path must cover the entire query in order. It may start and finish anywhere in the recording. We allow steps of $(1,1)$, $(1,2)$, and $(2,1)$, where the first number counts query frames and the second counts reference frames. We include the intervening cell in the cost of a longer step. These constraints let one performance stretch a note while limiting how far a path can stretch a single sound.

For each possible ending frame, we retain the path with the smallest accumulated cost. We divide its cost by the number of visited cells, then take the lowest of these averages for the song. Subtracting this value from one gives the ranking score.

The winning path gives a playback interval at 200 ms resolution. In Figure 4, the first match is at reference frame 30 and the last is at frame 54. Counting from zero, playback starts at $30 \times 0.2 = 6.0$ seconds and ends at $(54 + 1) \times 0.2 = 11.0$ seconds. The listener can start at the chorus even though it crosses the original ten-second boundary.

![An illustrative alignment of query frames 0 through 24 with recording frames 30 through 54. The path departs from the fixed-speed diagonal and returns to it.](docs/figures/alignment.png)

*Figure 4. Illustrative alignment. Time runs down the rows for the query and across the columns for the recording. Both phrases last five seconds, yet the notes in the middle occur at different times.*

The proposed interval gives the listener a way to check a result immediately. Our cross-version labels identify performances of the same work, but they do not specify which passages correspond. Verifying that the returned interval contains the remembered melody requires passage-level annotations. Song retrieval and passage localization therefore remain separate evaluation questions.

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

Title filtering can miss alternate titles. We also used Covers80 during earlier system design. These results support the learned metric on this collection. They leave open how well it handles entirely new repertoires, a listener humming from memory or the precise location of the intended passage.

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

## 12. Linux implementation and reproducibility

The deployed C++ system runs the first nine layers of MERT-v1-330M through ONNX Runtime. It uses cuBLAS for similarity matrices and CUDA for constrained subsequence DTW. Keeping the original features and checkpoints fixed reproduced the target rank, first choice and predicted interval in all 12,800 comparisons across two controls and six Dense runs.

Encoding the 160 MP3s again changed 30 target ranks by one place across 3,200 comparisons. Three top predictions switched between incorrect candidates. Every query retained its hit or miss status at ranks 1, 5 and 10. The [native evaluation](results/native/README.md) separates this check from two new SHS refits and provides individual predictions for both training pools.

## 13. Conclusion

The listener in our opening example wants to recognize a tune and hear the relevant passage. Keeping the five seconds in order lets us offer both a ranked recording and a place to start listening. The strongest evidence concerns the first part of that task. With the encoder, reference windows and alignment rule held fixed, learning a dense transformation raised first-place recall by 14.00 percentage points over the frozen baseline on the title-filtered comparison. That amounts to 224 additional correct first choices per 1,600 queries on average.

A useful next test would ask listeners to sing or play a phrase from memory and have annotators mark every corresponding passage, including repeated choruses, in each target recording. We could then report how often the correct song appears in the first ten results and, separately, how often its suggested playback interval overlaps a marked passage. That would tell us when a listener who found the right song could also hear the part they remembered.
