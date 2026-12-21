# Finding a Song from Five Seconds of Melody

**Final Report** · Yiqi Chen (yc7781) · Music Search

**English** · [简体中文](FINAL_REPORT.zh-CN.md) · [System architecture](#4-system-architecture)

## Abstract

Can five seconds of audio help a listener find another performance of a song and hear the matching phrase? We use MERT to encode a query as 75 ordered frames. A linear transformation learned from SHS100K-A2A recordings scores similarities between frames, and subsequence dynamic time warping aligns the query with each candidate. On 1,600 five-second Covers80 queries, the system ranked the correct recording first **57.50%** of the time and in the top ten **74.94%** of the time. That puts the correct performance among ten playable choices for nearly three in four queries. Our web interface supports recording, selecting a clip and previewing the suggested matches. The interface and search service run together in Docker.

## 1. Introduction

A familiar tune suddenly comes to mind, but you cannot remember its name. How do you find the song if you cannot recall any lyrics? You could hum the tune into your phone or play it on any instrument you have handy. If you happened to record a few seconds when you heard the song, you could use that clip directly.

We chose a **five-second audio query** because a few seconds can capture the shape and rhythm of a phrase. That may be all a listener remembers of a chorus or had time to record. How can a search engine recognize the same melody when someone hums it, plays it solo or sings it with a band?

Given an audio query, the system ranks recordings in a collection and proposes a playback interval in each one. These outputs answer two different questions. *Which song is it?* asks whether the recording is a performance of the right work. *Where should I start listening?* asks whether the proposed interval contains the phrase in the query. A system can identify the song correctly and still take the listener to the wrong verse.

To answer the first question, we use a five-second excerpt from one recording to search for another performance of the same work. This tests whether the system can recognize the song across changes in instrumentation, phrasing and production.

The second question remains even after the song has been identified. One version may have a longer introduction than another, and a chorus can recur several times. We want the listener to be able to select a result and hear the most likely matching passage immediately.

## 2. Related work

### 2.1 Traditional music information retrieval

Early query-by-humming systems could search a collection using a short tune. [Francu and Nevill-Manning (2000)](https://cristian.francu.com/Papers/icme00.pdf) studied how to retrieve MIDI melodies from a sung excerpt. [Mazzoni and Dannenberg (ISMIR 2001)](https://www.cs.cmu.edu/afs/cs.cmu.edu/user/rbd/www/papers/melodymatching-ismir01.pdf) used time warping to align a continuous pitch contour with a MIDI melody, allowing the singer's timing to vary.

In audio recordings, the melody often overlaps with accompaniment. [Chroma Energy Normalized Statistics (CENS)](https://www.audiolabs-erlangen.de/resources/MIR/FMP/C7/C7S2_CENS.html) summarize energy in twelve pitch classes and smooth it over time. This uses information from neighboring frames, but the profile gives little indication of which notes carry the melody. A short clip leaves few other clues.

### 2.2 MERT and MERIT

Just as BERT uses surrounding words to represent a word in text retrieval, [MERT](https://arxiv.org/pdf/2306.00107#page=6) uses surrounding sounds to represent a passage in music information retrieval (Music IR). MERT learns these representations by predicting information about masked audio, which may help it recognize the same phrase across performances. Pretraining leaves open how to use these features to rank other recordings of a work.

[MERIT](https://arxiv.org/html/2605.27346v1) averages MERT features over time and trains separate projection heads for melody, rhythm and timbre. We tested each head and an equal combination of melody and rhythm. The combination improved on simple mean pooling, but matching ordered frames worked better on our five-second queries.

### 2.3 Cover song identification and CoverHunter

The [MIREX Cover Song Identification task](https://www.music-ir.org/mirex/wiki/2024%3ACover_Song_Identification) uses each recording in turn as a query. Systems rank the other recordings, aiming to place different performances of the same composition near the top. The performances can differ in genre, instrumentation and arrangement.

Liu et al. introduced [CoverHunter](https://arxiv.org/abs/2306.09025) in 2023. It ranked second by Rank-1 accuracy in the [2024 MIREX evaluation](https://www.music-ir.org/mirex/wiki/2024%3ACover_Song_Identification_Results). The authors released the [code and pretrained model they used in the competition](https://github.com/Liu-Feng-deeplearning/CoverHunter/tree/8ab82d040f779195ff652afbc624aa3fce2ea6b0#update-for-mirex2024), so we chose CoverHunter as our specialist baseline. In our tests, CoverHunter identified covers reliably from full tracks, but its accuracy dropped when we limited the query to five seconds. Section 5 compares all three methods on the same five-second excerpts.

### 2.4 Related datasets

**[SHS100K](https://github.com/NovaFrost/SHS100K)** groups over 100,000 recordings of roughly 10,000 works by song ID. We used the full catalog to check the work and performer associated with each training recording.

**[SHS100K-A2A](https://huggingface.co/datasets/Wissam42/SHS100K-A2A)** is an audio subset of SHS100K. We used [2,400 performances of 116 works](assets/shs_split.csv) to train the retrieval model to recognize different versions of the same song.

**[Covers80](https://www.ee.columbia.edu/~dpwe/LabROSA/projects/coversongs/covers80/)** contains two recordings of each of 80 works. We used five seconds from one recording to test whether the system could find the other, and we used all 160 recordings as the initial library for the web application.

## 3. Proposed method

Given any line from a chorus as a query (whether hummed, played on an instrument or performed in some other way), we want the system to find the corresponding phrase in another recording. As Figure 1 shows, we store the features of each recording in time order. At search time we encode the query once and find the best matching passage in each recording.

![The offline path combines overlapping reference windows. The online path encodes one query. Subsequence DTW compares the two sequences and returns ranked recordings with playback intervals.](docs/figures/retrieval.png)

*Figure 1. Both paths use the same encoder and normalization statistics. Only the recording passes through multiple overlapping windows.*

### 3.1 Why use layer 9 of MERT?

Suppose a listener hums an E. In the recording, the singer holds the same E over a C major chord. The accompanying C and G change the pitch profile, even if the notes line up perfectly in time. CENS with either a sliding window or dynamic time warping worked well for finding the source recording of a clip. MERT, which can use the surrounding musical context, worked better across performances.

The [MERT authors recommend](https://huggingface.co/m-a-p/MERT-v1-330M/discussions/3) testing layers on the target task. Early layers retain details of pitch and timbre, while intermediate layers can capture relationships such as chords and key. We froze MERT-v1-330M and compared all 24 layers. We chose **layer 9** because it gave the most consistent top-rank accuracy across the two collections.

### 3.2 Why divide each song into overlapping five-second clips?

Listeners who remember a few lines of lyrics can often search for the words. We focus on people who remember only a short melody. Five seconds is usually enough to hum a short phrase. [MERT was also pretrained on five-second clips](https://arxiv.org/pdf/2306.00107#page=6). We chose this query length so the model could capture relationships between notes with as much context as it had during training.

Could we encode each song in a single pass and look for the five-second phrase in the resulting sequence? We tried this and found that retrieval accuracy was poor. MERT uses the surrounding music to represent each note. When we encode one line of a chorus on its own, the model hears only those five seconds. When we encode the entire song, the music before and after the line also shapes its features. Accuracy improved when we gave the query and the reference the same amount of context by encoding both in five-second windows.

This introduced a boundary problem. Suppose a line of the chorus runs from second 6 to second 11. Cutting the song every five seconds would split the line at second 10. We therefore start **a five-second window every second**. The window starting at second 6 now contains the entire line. (We also tried starting a window every half second. This nearly doubled the number of windows we had to encode and temporarily store during indexing, with no consistent gain in retrieval accuracy.)

![The same sound at 7.5 seconds occurs in five windows, moving from 4.5 seconds into the first window to 0.5 seconds into the last.](docs/figures/windows.png)

*Figure 2. Each row represents a five-second window. The orange column marks the same passage near the end of the first window and near the start of the last.*

In Figure 2, the sound at 7.5 seconds appears in five windows, each with different surrounding music. We average features at **the same timestamp** across windows, giving each window equal weight. This reduces the influence of window boundaries. After averaging, the index holds one vector per timestamp. Starting windows more frequently therefore leaves both the index size and the number of vector comparisons per search unchanged.

### 3.3 How do we balance retrieval accuracy, speed and storage?

MERT produces 75 feature vectors per second. Storing all of them at the original precision (FP32) would take about 70 MiB of GPU memory for a single four-minute song. More vectors also mean more comparisons during search.

We found that vectors close together in time were often similar, so we tried averaging them in small groups within each window (mean pooling). Of the group sizes we tested, **averaging every five consecutive vectors** gave the highest retrieval accuracy. This leaves 75 frames for a five-second phrase, spaced about **67 ms** apart.

At 120 beats per minute, a beat lasts half a second. If we sing two notes of equal duration per beat, each lasts 250 ms and spans three or four frames. That usually gives the matcher enough detail to follow the melody.

![Local pooling groups five consecutive MERT outputs into each of 75 frames.](docs/figures/pooling.png)

*Figure 3. Averaging the entire melody (top) gives a single vector. Averaging in small groups (bottom) preserves the order of the notes.*

Using lower precision for the calculations also sped up retrieval with little effect on accuracy. We use mixed precision for computation and INT4 for vector storage. Together with local averaging, this brings the feature storage for the same four-minute song down to about **1.9 MiB**.

### 3.4 Why use subsequence DTW?

When someone searches with a five-second melody, we do not know where the phrase occurs in the recording. A listener humming or playing from memory may also vary the tempo.

Dynamic time warping (DTW) is a common way to [align different performances of the same work](https://audiolabs-erlangen.de/content/05_fau/professor/00_mueller/03_publications/2010_KonzMuellerEwert_ChordRecognition_ISMIR.pdf#page=2). It preserves the order of notes while allowing local differences in tempo. We use [subsequence DTW](https://www.audiolabs-erlangen.de/resources/MIR/FMP/C7/C7S2_SubsequenceDTW.html) to find the continuous passage in a recording that best matches the entire five-second query. The passage can cross the window boundaries used during indexing, and its duration can vary with the performance.

For example, you might hum the first few notes a little faster and hold a later note longer. Both performances could last exactly five seconds, yet a fixed-speed comparison might pair your third note with the second note in the recording. DTW lets the same note span different numbers of frames in the two performances so the following notes can line up again.

![The green alignment path adjusts to changes in tempo. Blue cells mark where a fixed-speed comparison would differ, and orange marks the endpoints.](docs/figures/alignment.png)

*Figure 4. Each cell represents 200 ms. The green path follows the corresponding notes. Blue marks where a fixed-speed alignment would differ. The orange endpoints mark the playback interval from 6 to 11 seconds in the recording.*

We use cuBLAS to compute frame similarities and our own [CUDA kernel](modules/cuda/alignment.cu) to run subsequence DTW across recordings in parallel. The kernel returns a score for ranking each recording and a pair of timestamps for playing the suggested passage.

### 3.5 Why standardize features before learning how to combine them?

It is hard to tell from MERT's output alone which coordinates help us recognize the same melody played on different instruments. Even when all coordinates start with equal weights, those with greater variation can have more influence on the initial similarity scores. That variation may have little to do with the melody.

We estimate the mean and standard deviation of each coordinate on the SHS100K-A2A training set. For both queries and references, we subtract the mean and divide by the standard deviation (Z-score standardization), then normalize each vector to unit length. For references, we then average the vectors at the same timestamp across windows with equal weights and normalize the result again.

Finally, we use a **dense linear transformation** to combine these features. Using the work labels, the model learns weights that help rank other performances of the same song higher.

## 4. System architecture

### 4.1 From a query to playback

Listeners can hum as much of a tune as they remember and try a difficult phrase several times in one recording. They then choose the clearest five seconds on the waveform. The same editor works with an existing audio file. The browser sends only the selected clip to the local search service and displays up to ten results on the same page.

Each result includes a suggested playback interval. In one Covers80 trial, we took a five-second clip from En Vogue's recording of *Yesterday* (19.1–24.1 seconds). The Beatles' version ranked first, with a suggested interval of 72.0–76.3 seconds. Selecting that result would start playback at the 72-second mark so the listener could check whether the two excerpts contain the same phrase.

![The browser sends a five-second clip to the local service and receives ranked recordings with playback intervals. The service loads features at startup and reads audio files on demand.](docs/figures/architecture.png)

*Figure 5. The service compares recordings using features computed in advance. It reads the audio file only when the listener selects a result for playback.*

### 4.2 Storing and updating the library

A live performance may open with a longer introduction than the studio version or leave out a verse. We index each recording separately so that playback times refer to a specific performance. When a listener adds a recording, the system extracts its features with MERT, stores them in chronological order in DuckDB and keeps the original audio file for playback.

The features for all 160 recordings in the initial library occupy about 312 MiB of GPU memory. At this scale, we can load them all when the service starts. Each search then encodes only the new five-second clip and compares it with every recording on the GPU. This saves us from reading and encoding entire songs for each query, though every addition to the library adds one more comparison per search.

We package the web interface and search service in a single Docker image. On first launch, the service copies the initial library to local disk. Adding a recording, removing a track or editing a title changes only that copy. Edits persist across restarts, and listeners can reset the library to restore the original 160 recordings.

## 5. Experiments and evaluation

### 5.1 What counts as a correct result?

**Queries and candidates.** Covers80 contains two recordings of each of 80 works. We split the recordings into two groups of 80, with one performance of each work in each group. From every recording, we selected ten non-overlapping five-second excerpts, excluding silence. We used clips from each group to search the other, giving [1,600 queries](assets/queries.csv). Each query has one correct answer, the other recording of the same work.

**Metrics.** R@1, R@5 and R@10 measure the fraction of queries for which the correct version ranks first, in the top five and in the top ten, respectively. Mean reciprocal rank (MRR) averages the reciprocal of the correct version's rank across queries, giving more credit to earlier hits.

**Training data.** During development, excluding training works whose titles might overlap with Covers80 made little difference to retrieval accuracy. To retain a wider range of performances, we estimated the normalization parameters from the 2,400 recordings in our SHS100K-A2A subset. We kept MERT frozen and trained the linear transformation on non-overlapping five-second excerpts from these recordings.

### 5.2 Results for five-second queries

All three methods used the same queries and candidate recordings. The MERT baseline applies subsequence DTW directly to standardized features from layer 9 without learning additional retrieval weights. For CoverHunter, we report the best result we obtained on these five-second queries.

| Method | R@1 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|
| MERT baseline | 35.81% | 50.13% | 59.25% | 0.4353 |
| CoverHunter | 22.56% | 40.88% | 49.88% | 0.3230 |
| **Proposed method** | **57.50%** | **68.50%** | **74.94%** | **0.6336** |

The proposed method ranked the correct recording first for **920 of 1,600 queries**, 347 more than the MERT baseline. For another 70 queries, the correct recording ranked second.

![Recall for all three methods rises as the number of results considered increases from one to ten.](docs/figures/comparison.png)

*Figure 6. The proposed method reached 61.88% recall with just two results, exceeding the recall of both baselines at ten results.*

## 6. Conclusion and future work

For a listener who remembers only a few seconds, a shortlist of playable passages offers a practical way to check a song. In our cross-version evaluation, the correct recording ranked first on more than half the queries and appeared in the top ten on nearly three out of four. Keeping events in order lets the listener start at the most likely match.

Moving from a small cover song benchmark to everyday use raises several questions.

1. **Would more training data help the model recognize unfamiliar songs?** The 2,400 training recordings represent only 116 works. We could split the full SHS100K dataset by work and gradually increase the number of training works while keeping the test collection fixed.

2. **Why do hummed queries sometimes outperform instrumental ones?** We observed this gap in informal trials. Random sampling may favor passages with vocals. We could ask listeners to hum and play the same phrase, then test whether balancing vocal and instrumental training excerpts narrows the gap.

3. **Does playback start at the right phrase?** A chorus can recur several times, and song labels alone cannot identify all valid matches. Annotating every occurrence of a phrase across versions would let us measure localization error and train the model to locate the phrase more precisely.

4. **How can the model distinguish songs with similar melodies?** Training currently emphasizes recordings the model finds most confusing. We could compare different ways of choosing negative examples and different loss functions on the same data to see which combinations reduce these errors.

5. **What would we gain by retaining the original features?** Local averaging may obscure rapid changes in pitch, and quantization reduces numerical precision. We could test removing mean pooling and restoring FP32 precision, separately and together, and compare retrieval accuracy, latency and storage costs.

6. **Would longer context improve retrieval for longer queries?** MERT was pretrained on five-second excerpts. Continued pretraining on longer passages might help the model learn relationships between adjacent phrases. Comparing both models across query lengths would test this hypothesis.

7. **How can search stay fast as the collection grows?** The entire index currently resides in GPU memory, and each query requires an alignment against every recording. We could store the index on disk, load it in batches and shortlist candidates before running DTW. Larger collections could be partitioned across machines that search in parallel.
