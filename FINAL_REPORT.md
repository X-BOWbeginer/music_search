# Finding a Song from Five Seconds of Melody

**Final Report** · Yiqi Chen (yc7781) · Music Search

**English** · [简体中文](FINAL_REPORT.zh-CN.md) · [Architecture and code guide](#4-system-architecture-and-implementation)

## Abstract

Can five seconds of audio help a listener find another performance of a song and hear the matching phrase? We use MERT to encode a query as 75 ordered frames. A linear transformation learned from SHS recordings scores similarities between frames, and subsequence dynamic time warping aligns the query with each candidate. On 1,600 five-second Covers80 queries, the system ranked the correct recording first **57.50%** of the time and in the top ten **74.94%** of the time. That puts the correct performance among ten playable choices for nearly three in four queries. Our web interface supports recording, selecting a clip and previewing the suggested matches. The interface and search service run together in Docker.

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

The [MIREX 2025 cover song identification task](https://music-ir.org/mirex/wiki/2025%3ACover_Song_Identification) uses each recording as a query to retrieve other versions of the same work. This setup suggests that [MuCrossCover3](https://www.music-ir.org/mirex/wiki/2025%3ACover_Song_Identification_Results) primarily targets longer queries. The authors' [two-page technical report](https://futuremirex.com/portal/wp-content/uploads/2025/cover-song-identification/MuCrossCover3.pdf) briefly describes the system but gives no results for five-second queries or phrase localization. We found no public source code or model weights with which to test it on our task.

We therefore chose [CoverHunter](https://arxiv.org/abs/2306.09025) as a specialist baseline because it was trained for cover identification and the authors released the [code and pretrained weights](https://github.com/Liu-Feng-deeplearning/CoverHunter/tree/8ab82d040f779195ff652afbc624aa3fce2ea6b0#evaluation). In our tests it identified covers reliably given full tracks. Performance fell sharply with five-second queries. Section 5 compares both systems on the same clips.

## 3. Proposed method

Given any line from a chorus as a query (whether hummed, played on an instrument or performed in some other way), we want the system to find the corresponding phrase in another recording. As Figure 1 shows, we store the features of each recording in time order. At search time we encode the query once and find the best matching passage in each recording.

![The offline path combines overlapping reference windows. The online path encodes one query. Subsequence DTW compares the two sequences and returns ranked recordings with playback intervals.](docs/figures/retrieval.png)

*Figure 1. Both paths use the same encoder and normalization statistics. Only the recording passes through multiple overlapping windows.*

### 3.1 Why use layer 9 of MERT?

Suppose a listener hums an E. In the recording, the singer holds the same E over a C major chord. The accompanying C and G change the pitch profile, even if the notes line up perfectly in time. CENS with either a sliding window or dynamic time warping worked well for finding the source recording of a clip. MERT, which can use the surrounding musical context, worked better across performances.

The [MERT authors recommend](https://huggingface.co/m-a-p/MERT-v1-330M/discussions/3) testing layers on the target task. Early layers retain details of pitch and timbre, while intermediate layers can capture relationships such as chords and key. We froze MERT-v1-330M and compared all 24 layers. With our final indexing procedure, **layer 9 (L9)** gave the most consistent first-place retrieval across our two collections.

### 3.2 Why five seconds?

Someone who remembers just one line of a chorus may struggle to sing any more. A listener who recalls a longer passage may already have enough lyrics for a text search. Five seconds can capture a short phrase. [MERT was pretrained on five-second clips](https://arxiv.org/pdf/2306.00107#page=6) to predict masked audio from its surroundings. We expected that using the same context length during retrieval would help the model capture the relationships between notes in a phrase.

A reference recording typically lasts several minutes. We found that changing the start or length of a window could substantially change the sequence of features MERT produced for the same passage. When a note falls at the start of a window, the model cannot hear the melody leading up to it. Starting the window one second earlier lets the preceding notes influence how the model represents that note.

We kept queries at five seconds and tried encoding each reference in a single pass to produce a sequence of frames for the entire recording. Retrieval was poor with this setup. Accuracy improved when we switched to five-second reference windows to match the query length.

### 3.3 Why keep 75 frames?

Suppose a singer holds the last note of a phrase. We want to align the earlier notes and allow more time for the last one. Global mean pooling gives exactly the same result if we rearrange the output vectors. The pooled vector can still contain contextual information, but the matcher can no longer align individual events.

We average locally instead. Layer 9 produces 375 vectors for a five-second query. Averaging every five consecutive vectors gives **75 ordered frames** of 1,024 coordinates, spaced about 67 ms apart. Our earlier groups of 15 gave the matcher only 25 positions. Smaller groups let it follow faster notes. We reduce storage by lowering the precision of each coordinate.

![Local pooling groups five consecutive MERT outputs into each of 75 frames.](docs/figures/pooling.png)

*Figure 2. A global mean gives the whole clip one vector. Local means preserve the order of the 75 groups.*

### 3.4 What happens when a phrase crosses a window boundary?

Consider a chorus line that runs from second 6 to second 11. With consecutive five-second windows, one input ends at second 10 and the next misses the first four seconds of the phrase. Neither input contains the complete line.

We start a five-second reference window **every second**. One window now covers the line from 6 to 11 seconds exactly. In Figure 3, the frame centered at 7.5 seconds occurs in five windows, each with a different context.

![Five staggered windows from 3–8 s through 7–12 s share the frame at 7.5 s. Its position within each window shifts from 4.5 s to 0.5 s.](docs/figures/windows.png)

*Figure 3. Each row shows one encoder input. The orange column marks the same 200 ms interval in five windows. We average the five observations of each of its three frames separately.*

For both queries and references, we subtract each coordinate's mean and divide by its standard deviation (Z-score). We estimate both statistics on the SHS training set. We then normalize each frame to unit length. For the reference, we average the vectors at **the same timestamp** with equal weights and normalize again. This preserves the order of events and reduces the influence of any one window boundary.

Giving extra weight to the center of a window or halving the hop gave no consistent gain. We chose a one-second hop and uniform averaging (method C). Overlap increases offline encoding time. The final index stores one vector per timestamp, or 15 per second.

### 3.5 How can we match performances at different speeds?

A phrase that lasts five seconds in the query may take four and a half seconds in another performance. Even if the first notes line up, a fixed-speed comparison will miss the last ones. [Subsequence dynamic time warping (DTW)](https://www.audiolabs-erlangen.de/resources/MIR/FMP/C7/C7S2_SubsequenceDTW.html) lets the alignment adjust to local changes in timing.

We compare query and reference frames using cosine distance. A DTW path covers all 75 query frames in order and can start and end anywhere in a recording. Each step advances both sequences by one frame or advances one by two frames and the other by one. For each endpoint, we keep the path with the lowest cumulative distance and divide that distance by the path length.

![A DTW path across 25 time bins. Each bin represents three frames for display.](docs/figures/alignment.png)

*Figure 4. To make the path legible, the diagram groups three frames into each 200 ms bin. The matcher uses all 75 frames. The notes in the middle occur at different times in the two performances.*

The path with the lowest average distance among the retained paths determines the score and playback interval. In Figure 4, reference bins 30 through 54 cover frames 90 through 164. At 15 frames per second, that gives a start time of 6 seconds and an exclusive end time of 11 seconds.

### 3.6 Why standardize features before learning how to combine them?

It is hard to tell from MERT's output alone which coordinates help us recognize the same melody played on different instruments. Even when all coordinates start with equal weights, those with greater variation can have more influence on the initial similarity scores. That variation may have little to do with the melody.

We therefore apply Z-score standardization to put the coordinates on comparable scales. We then use a **dense linear transformation** to combine them. Using SHS work labels, the model learns weights that help rank other performances of the same song higher.

## 4. System architecture and implementation

### 4.1 A browser, a local service and a shared search engine

The listener makes two different requests. **Search** asks where a phrase occurs in the current collection. **Add music** changes what future searches can find. The first operation needs five seconds of audio and a ready gallery. The second needs a full recording, a durable copy and a way to publish new vectors without interrupting a search halfway through a song.

![The browser enters through the HTTP service and Library. The search CLI enters at SearchEngine. Storage and Database manage persistent state. Encoder and SearchGpu perform inference.](docs/figures/architecture.png)

*Figure 5. Main runtime dependencies. Arrows point from callers to the components they use. Both entry points use the same scoring code. The CLI opens the database selected on its command line.*

[apps/server.cc](apps/server.cc) constructs one Library, then calls Serve. One C++ process serves the compiled web page, runs inference and opens DuckDB as an embedded library. All connected tabs share the same working collection. The application can rank a recording from its vectors even if the corresponding audio file is unavailable for playback.

The unit of retrieval is a **recording**. A work can have several performances with different timing. Keeping each recording separate lets the result carry a precise file identifier and a time interval in that file. The work label connects versions for training and evaluation.

### 4.2 Entry points and module boundaries

The [applications](apps) parse arguments and call into [modules](modules/CMakeLists.txt). Each module keeps its declarations, implementation, build target and tests together. The offline preparation tools are separate from the web service.

| Entry point | Main function | Responsibility |
| --- | --- | --- |
| music_search_server | Serve | Web app and editable library |
| music_search build | BuildIndex | Create or refresh a seed database |
| music_search search | SearchEngine::Search | Rank a clip from a local file |
| music_search benchmark | BenchmarkCovers80 | Evaluate two fixed galleries |
| music_search_encode | EncodeCovers80 | Cache reference views and queries |
| music_search_prepare | [DecodeM4a](modules/training/decode.cc) | Decode SHS audio and extract new five-second blocks |
| music_search_pack | [PackTraining](modules/training/pack.cu) | Fit SHS statistics and store normalized frames as INT4 |
| music_search_train | Refit | Train the dense matrix from the identity |

**Presentation and requests.** [main.tsx](web/src/main.tsx) owns the selected clip, pending request and results. [Query.tsx](web/src/Query.tsx) handles recording and cropping. [Results.tsx](web/src/Results.tsx) controls excerpt and full-track playback. [Library.tsx](web/src/Library.tsx) browses the collection and follows import jobs. [server.cc](modules/server/server.cc) translates HTTP into typed calls, serializes JSON and logs failures through spdlog.

**State and persistence.** [Library](modules/library/library.h) coordinates readers and writers. [Storage](modules/library/storage.cc) owns paths, file copies and cleanup. [Database](modules/database/database.cc) wraps the DuckDB C API. [index.cc](modules/retrieval/index.cc) gives those rows their musical meaning by reconstructing a timeline for each recording. Keeping these roles separate lets the CLI read a fixed index without creating a working library.

**Scoring.** [SearchEngine](modules/retrieval/search.cc) holds an Encoder and a replaceable Gallery. The [audio module](modules/audio/encoder.cc) owns the ONNX session. The [CUDA module](modules/cuda/gpu.cu) owns device buffers and the cuBLAS handle. [common](modules/common/constants.h) defines the sample rate and tensor dimensions, while [Metric](modules/common/metric.h) groups the per-coordinate means, standard deviations and dense weights.

**Experiments.** [io](modules/io/npz.cc) reads feature archives and checkpoints. [training](modules/training/trainer.cu) learns a transformation and [evaluation](modules/evaluation/benchmark.cc) measures rankings. They share the alignment code with the service. A deployed service can load a prepared database and model without reading the training corpus or the query cache.

**Build boundary.** The [Dockerfile](Dockerfile) separates the Node frontend build, CUDA development tools and runtime image. [Make](Makefile) runs CMake and Ninja in the development container. The development preset targets the local GPU. The release build compiles for several GPU architectures. The host still supplies the NVIDIA driver and GPU access.

### 4.3 Following a five-second request

Listeners can record audio or open an existing file and select five consecutive seconds. The waveform region and slider share a start time. [sliceWav](web/src/audio.ts) converts that time to a sample offset and saves the five-second mono selection as WAV.

![The browser posts a WAV clip. Serve decodes it. Library locks the search engine for inference. Playback follows a separate request for the chosen recording.](docs/figures/query-flow.png)

*Figure 6. One search and a subsequent playback request. The green activation marks access to the shared engine. Playback uses the file identified by the hit and can proceed without another inference.*

The browser sends the clip to `POST /api/search`. [ReadQueryWav](modules/audio/query.cc) decodes and checks the input in memory using libsndfile. The service returns up to ten hits, each with recording details, a score, an interval and a playback URL. Selecting a hit requests the recording separately and seeks to the suggested start. The query stays out of the library.

### 4.4 From samples to a ranked interval

**Encoding.** [Encoder::Query](modules/audio/encoder.cc) uses [soxr](modules/audio/audio.cc) to resample the five seconds at 24 kHz. It appends 80 zeros to the resulting 120,000 samples to match the exported ONNX model, which returns a tensor of shape `[1, 75, 1024]`.

**Fusion.** For a 12-second recording, Encoder::Views takes 12 windows starting at seconds 0 through 11, padding partial windows with zeros. SearchGpu::Fuse aligns the 900 frame vectors by time and discards frames beyond the recording, leaving 180 time positions.

**Feature transformation.** Normalize standardizes each frame and scales it to unit length. Merge sums reference vectors at each timestamp. Normalizing the sum gives the same result as normalizing their mean. We apply the same 1,024 × 1,024 matrix to the query and fused reference frames, then normalize again.

**Quantization.** [Pack](modules/cuda/quantize.cuh) divides the 1,024 coordinates into 16 groups of 64. Each group uses a scale equal to its largest absolute value divided by seven, stored in FP16. We round each scaled coordinate to an integer from −7 to 7 and pack two codes per byte. A frame needs 512 bytes for codes and 32 for scales. We apply this step to both sides and restore unit length after unpacking.

**Alignment.** [SearchGpu::Search](modules/cuda/gpu.cu) keeps the full gallery on the GPU in INT4. It reuses a 32 MiB buffer to unpack reference frames for cuBLAS, which uses FP16 operands and FP32 accumulation. Each query yields a 75 × F matrix of dot products across F reference frames. The [Align kernel](modules/cuda/alignment.cu) processes each recording separately and accumulates path costs in double precision.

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

**Example.** A match from frame `666` up to but excluding `735` starts at 44.4 seconds and ends at 49.0 seconds. The passage lasts 4.6 seconds because DTW allows the two performances to differ in tempo.

### 4.5 How an index becomes a gallery

The [build command](apps/search.cc) accepts cached Covers80 views or a folder of recordings. BuildIndex compares source hashes with existing rows, encodes changed inputs and reuses unchanged sequences. A missing input stops a folder refresh unless the caller explicitly requests pruning. The settings row binds the result to a feature pipeline, an encoder and a metric checkpoint.

![Logical schema of the working library. One work has multiple recordings, each with an ordered set of frame vectors. Settings describes the collection.](docs/figures/schema.png)

*Figure 7. Logical relationships in a managed DuckDB file. The seed takes its display title from works. The working copy adds a per-recording title and the seed_files count. The application checks the relationships when loading the gallery.*

**Writing a recording.** Database::WriteFrames stores the ordered frames of one recording in a single DuckDB BLOB, keyed by recording ID. The file path, title, artist and frame count stay in the catalog. The audio remains on disk.

**Restoring chronology.** LoadIndex sums the frame counts to obtain recording boundaries. For recordings with 120 and 180 frames, the offsets are [0, 120, 300]. The second recording always starts at row 120, regardless of the order in which DuckDB returns the records. We check IDs, byte counts, scales and codes before uploading the vectors.

**Keep one runtime view.** An Index temporarily holds the host arrays. The Gallery constructor transfers the frame bank to SearchGpu and retains the catalog in host memory. Subsequent searches reuse this bank. The database is opened for loading or updates. Each query can score the whole collection without running SQL over the embeddings.

### 4.6 Publishing a library update

The server opens a read-only seed at data/music.duckdb when it initializes a new library. It copies the database and available audio into data/library. On later starts it reopens the working database and recovers committed log entries. A file lock on the library marker prevents two server processes from managing the same directory at once.

![The importer stages accepted recordings in one transaction, builds a replacement gallery, commits and publishes it, or rolls back if preparation fails.](docs/figures/library-update.png)

*Figure 8. An import with at least one new recording. A batch of duplicates or rejected files skips the rebuild. File cleanup follows the catalog that remains active.*

**Why prepare before committing?** An upload may fit on disk while the GPU lacks space for a second gallery. [Library::Commit](modules/library/library.cc) reads the open transaction and prepares the replacement before taking both publication locks. If preparation fails, disconnecting rolls back the transaction. The old gallery stays searchable. After a successful commit, Replace moves the prepared gallery into the engine.

```cpp
Gallery gallery(LoadIndex(db, encoder_hash_));
SetRoot(gallery, storage_.Audio());
std::scoped_lock lock(gpu_, catalog_);
db.Query("COMMIT");
engine_.Replace(std::move(gallery));
```

**Files have a separate lifetime.** DuckDB cannot roll back filesystem changes. [Storage::Collect](modules/library/storage.cc) keeps referenced files and removes only recognized temporary or unreferenced managed audio. It also runs on startup, so a stop between moving a file and committing the corresponding row need not leave it behind permanently.

### 4.7 Library management and resource use

**Browsing and importing.** Listeners can search the catalog by title or artist. A background import job checks for duplicate content and reads title and artist tags through libsndfile. The browser polls for progress. Each new recording initially gets a separate work ID because a shared title alone cannot establish a cover relationship.

**Editing, deleting and resetting.** Editing a title or artist updates the database and the in-memory catalog. Deletion removes the recording and its vectors and cleans up unreferenced audio. After confirmation, a reset rebuilds the working copy from the seed library and discards previous additions, deletions and edits.

**Concurrency and cost.** A writer lock serializes updates. The GPU lock covers one search or one recording at a time, so a search can run between songs in a batch import. The 600,658 packed frames occupy 311.6 MiB of GPU memory. Adding a track requires encoding only that track, but an update temporarily holds both galleries. Each search scans every frame.

### 4.8 Training and evaluation code

The offline [decoder](modules/training/decode.cc) reads M4A audio directly from SHS Parquet files with [FFmpeg](https://ffmpeg.org/download.html). We estimate the mean and standard deviation of each coordinate from the training frames. Before training, we normalize and pack the inputs as INT4. [LoadWorks](modules/training/shs.cc) groups the recordings by work. [SampleEpoch](modules/training/sampling.cc) draws a five-second query and a different performance as its positive.

[Refit](modules/training/trainer.cu) starts the dense matrix at the identity. Each step compares the positive with the five highest-scoring negatives in a batch of 24 works. We unpack the inputs for mixed-precision matrix multiplication and keep the weights and Adam states in FP32. MERT stays frozen.

[EncodeCovers80](modules/evaluation/encode.cc) stores temporary features during indexing. [BenchmarkCovers80](modules/evaluation/benchmark.cc) encodes the fixed five-second crops directly from the source MP3s or reads the cached crops. It searches only the opposite recording set. We verified that both paths produced identical [per-query rankings and playback intervals](results/pool5_int4/rankings.csv).

**Checks on implementation changes.** The [database tests](modules/database/database_test.cc) exercise shuffled rows and malformed inputs. The [ranking tests](modules/retrieval/retrieval_test.cc) compare the selected prefix with a full stable ordering, including ties. The [CUDA tests](modules/cuda/cuda_test.cc) place a match across a tile boundary. The [library tests](modules/library/library_test.cc) use a temporary collection to check restart, deletion and failed resets. [Browser tests](web/tests) cover the path from selecting a clip to listening to a result.

## 5. Experiments and evaluation

### 5.1 What counts as a correct result?

**Training set.** In our earlier experiment with 25 frames per query, excluding works whose titles matched Covers80 left 1,165 recordings of 50 works. Using the full [SHS100K-A2A subset](https://huggingface.co/datasets/Wissam42/SHS100K-A2A/tree/c03fd2822b509053a25b42b8cbdbd582e683e736) gave us 2,400 recordings of 116 works. Across [three runs per setting](results/rank_study/by_seed.csv), the full set improved R@1 by 1.38 percentage points and R@10 by 1.40 points. The difference was modest. We chose the full subset for the web application to expose the model to more performances.

**Current run.** We trained the 75-frame model once on all 2,400 recordings. We recomputed the SHS statistics and trained Dense for seven epochs with seed 42. SHS uses non-overlapping five-second blocks. The reference collection uses a one-second hop. Works in the test collection may also appear in training, so these results describe deployment on this collection.

**Testing.** [Covers80](https://www.ee.columbia.edu/~dpwe/LabROSA/projects/coversongs/covers80/) contains two recordings of each of 80 works. We sampled ten active, non-overlapping five-second clips from each recording. Each clip searched the 80 recordings on the opposite side. Searching in both directions gave 1,600 queries. Each search excluded the source recording and had exactly one relevant candidate, the other version of the work.

R@1 is the fraction of queries for which the correct version ranks first. R@5 and R@10 measure how often it appears in the first five and ten results. Mean reciprocal rank (MRR) averages the reciprocal of the correct version's rank, giving more credit to earlier hits.

### 5.2 Results for five-second queries

All systems use the same five-second queries and 80 candidates per query. The earlier 25-frame results provide context for the current 75-frame system. For CoverHunter, repetition reuses the same five seconds of features.

| System | R@1 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|
| Earlier C-L9, 25 frames, filtered calibration | 35.81% | 50.13% | 59.25% | 0.4353 |
| Earlier Dense, 25 frames, filtered, three-run mean | 49.81% | 62.54% | 69.56% | 0.5662 |
| Earlier Dense, 25 frames, full, three-run mean | 51.19% | 64.54% | 70.96% | 0.5807 |
| Earlier C++ Dense refit, 25 frames, full, seed 42 | 52.88% | 64.88% | 71.00% | 0.5926 |
| **Web model, 75 frames, full, seed 42, INT4** | **57.50%** | **68.50%** | **74.94%** | **0.6336** |
| CoverHunter, padded query against 135 s blocks | 3.00% | 9.75% | 17.69% | 0.0918 |
| CoverHunter, direct query against 135 s blocks | 3.88% | 12.31% | 21.94% | 0.1058 |
| CoverHunter, repeated query against 135 s blocks | 5.69% | 17.56% | 27.44% | 0.1323 |
| CoverHunter, direct five-second windows on both sides | 20.88% | 36.81% | 48.63% | 0.3009 |
| CoverHunter, repeated five-second windows on both sides | 22.56% | 40.88% | 49.88% | 0.3230 |

**How much does learning help?** In the earlier title-filtered comparison, Dense ranked the correct version first on 224 more queries out of 1,600 on average. The encoder, normalization statistics and alignment rule were the same.

**Do shorter windows help CoverHunter?** With the same repeated query, replacing 135-second reference blocks with repeated five-second windows raised R@1 from 5.69% to 22.56%. Local windows also covered parts of recording tails omitted by the original blocking rule.

![Recall at ranks one through ten and the R@1 difference for each of 80 works.](docs/figures/comparison.png)

*Figure 9. Earlier 25-frame comparison. The title-filtered Dense model led the strongest CoverHunter adaptation on 71 works, tied on three and trailed on six. Each work contributes ten excerpts in each direction. The Dense curve averages three runs.*

With full recordings on both sides, CoverHunter ranked the correct performance first in 147 of 160 searches, reaching 91.88% R@1. Our comparison of the two systems applies only to five-second queries.

### 5.3 Scope of the results

The web model ranked the correct version first **920 times**, compared with 846 for the [earlier full-subset C++ refit](results/native/refit_all.csv). It placed the correct version in the top ten 1,199 times, up from 1,136. The 160-recording DuckDB file shrank from 678.5 to 313.8 MiB. The [run record](results/pool5_int4/README.md) separates the database size from the memory used by the vectors. The two runs changed the time resolution, numerical precision and feature preparation together. The comparison measures the combined effect.

We used Covers80 during system design. This experiment measures song retrieval across performances. Establishing how often playback begins at the requested phrase would require annotations of corresponding passages.

## 6. Conclusion and future work

For a listener who remembers only a few seconds, a shortlist of playable passages offers a practical way to check a song. In our cross-version evaluation, the correct recording ranked first on more than half the queries and appeared in the top ten on nearly three out of four. Keeping events in order lets the listener start at the most likely match.

We plan to evaluate humming from memory, instrumental performances and short recordings made on the spot separately. With human annotations of corresponding phrases, we could answer both questions from the introduction. Did the system find the right song? Did it take the listener to the line they wanted to hear?
