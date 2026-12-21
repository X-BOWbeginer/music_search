# Finding a Song from Five Seconds of Melody

**Final Report** · Yiqi Chen (yc7781) · Music Search

**English** · [简体中文](FINAL_REPORT.zh-CN.md) · [Architecture and code guide](#4-system-architecture-and-implementation)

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
| music_search_prepare | [DecodeM4a](modules/training/decode.cc) | Decode SHS100K-A2A audio and extract new five-second blocks |
| music_search_pack | [PackTraining](modules/training/pack.cu) | Estimate normalization parameters and store normalized frames as INT4 |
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

The [build command](apps/search.cc) reads cached Covers80 features. `BuildIndex` compares each feature file with its stored hash and reuses unchanged sequences. The settings table identifies the feature pipeline, encoder and retrieval weights used to create the database.

![Logical schema of the working library. One work has multiple recordings, each with an ordered set of frame vectors. Settings describes the collection.](docs/figures/schema.png)

*Figure 7. Logical relationships in a managed DuckDB file. The seed takes its display title from works. The working copy adds a per-recording title and the seed_files count. The application checks the relationships when loading the gallery.*

**Writing a recording.** Database::WriteFrames stores the ordered frames of one recording in a single DuckDB BLOB, keyed by recording ID. The file path, title, artist and frame count stay in the catalog. The audio remains on disk.

**Restoring chronology.** LoadIndex sums the frame counts to obtain recording boundaries. For recordings with 120 and 180 frames, the offsets are [0, 120, 300]. The second recording always starts at row 120, regardless of the order in which DuckDB returns the records. We check IDs, byte counts, scales and codes before uploading the vectors.

**Keep one runtime view.** An Index temporarily holds the host arrays. The Gallery constructor transfers the frame bank to SearchGpu and retains the catalog in host memory. Subsequent searches reuse this bank. The database is opened for loading or updates. Each query can score the whole collection without running SQL over the embeddings.

### 4.6 Publishing a library update

The release archive contains two model files, the prebuilt index at `data/covers80/music.duckdb` and 160 MP3s in `data/covers80/audio/`. On first launch, the server copies the database and audio to `local/library/`. Later launches reopen that working copy and recover committed changes. A file lock prevents two servers from managing the same directory. Uploads and edits stay in the working copy and are excluded from the release archive.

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

**Concurrency and cost.** A writer lock serializes updates. The GPU lock covers one search or one recording at a time, so a search can run between songs in a batch import. The initial DuckDB file for 160 recordings occupies 314 MiB on disk. Its 600,658 packed frames occupy 311.6 MiB of GPU memory. Adding a track requires encoding only that track, but an update temporarily holds both galleries. Each search scans every frame.

### 4.8 Training and evaluation code

The offline [decoder](modules/training/decode.cc) reads M4A audio directly from SHS100K-A2A Parquet files with [FFmpeg](https://ffmpeg.org/download.html). We estimate the mean and standard deviation of each coordinate from the training frames. Before training, we normalize and pack the inputs as INT4. [LoadWorks](modules/training/shs.cc) groups the recordings by work. [SampleEpoch](modules/training/sampling.cc) draws a five-second query and a different performance as its positive.

[Refit](modules/training/trainer.cu) starts the dense matrix at the identity. Each step compares the positive with the five highest-scoring negatives in a batch of 24 works. We unpack the inputs for mixed-precision matrix multiplication and keep the weights and Adam states in FP32. MERT stays frozen.

[EncodeCovers80](modules/evaluation/encode.cc) stores temporary features during indexing. [BenchmarkCovers80](modules/evaluation/benchmark.cc) encodes the fixed five-second crops directly from the source MP3s or reads the cached crops. We verified that both paths produced identical [per-query rankings and playback intervals](results/pool5_int4/rankings.csv).

**Checks on implementation changes.** The [database tests](modules/database/database_test.cc) exercise shuffled rows and malformed inputs. The [ranking tests](modules/retrieval/retrieval_test.cc) compare the selected prefix with a full stable ordering, including ties. The [CUDA tests](modules/cuda/cuda_test.cc) place a match across a tile boundary. The [library tests](modules/library/library_test.cc) use a temporary collection to check restart, deletion and failed resets. [Browser tests](web/tests) cover the path from selecting a clip to listening to a result.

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

*Figure 9. The proposed method reached 61.88% recall with just two results, exceeding the recall of both baselines at ten results.*

### 5.3 Scope of the results

In addition to learning retrieval weights, the proposed method uses a finer time resolution and estimates normalization parameters from more recordings than the MERT baseline. The comparison measures the combined effect of these changes.

We used Covers80 during development, and the training set may contain other performances of some of its works. These results measure cross-version retrieval on this collection. Evaluating whether the suggested playback intervals contain the requested phrase would require annotations of corresponding passages in different recordings.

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
