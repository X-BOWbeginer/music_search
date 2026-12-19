# Finding a Song from Five Seconds of Melody

*Yiqi Chen (yc7781) · Music Search with MERT Embeddings*

## 1. Motivation and task

Imagine hearing a song in a café. The next day you can still play the opening notes of the chorus on a piano, but you cannot recall the title, the artist, or a single lyric. The song featured a singer, a guitar, and drums. Your phone recording contains a few piano notes and the sound of the room. What could a search engine use to connect the two?

We chose a **five-second audio query** as a practical starting point. A few seconds can capture the rise and fall of a melody and its rhythm. Asking for a whole verse would exclude the listener who remembers only the hook. Someone who remembers a longer passage may also recall enough lyrics to search by text.

Given an audio query, the system ranks recordings in a collection and proposes a playback interval in each one. These outputs answer two different questions. *Which song is it?* asks whether the recording is a performance of the right work. *Where should I start listening?* asks whether the proposed interval contains the phrase the listener remembers. A system can identify the song correctly and still take the listener to the wrong verse.

We use short excerpts from one performance to search for another performance of the same work in Covers80 and a subset of SHS100K. These recordings capture real changes in instrumentation, phrasing, and production. They leave open how well the system handles queries played or sung from memory, where the listener may omit a note or remember an interval incorrectly.

Our design keeps a sequence of musical features for each recording. As Figure 1 shows, we can do most of the encoding before a listener submits a query. At search time, we look for the passage in each recording that best matches the entire query.

![The offline path combines overlapping reference windows. The online path encodes one query. Subsequence DTW compares the two sequences and returns ranked recordings with playback intervals.](figures/retrieval.png)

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

![Groups of 15 consecutive MERT outputs can be combined into a single clip vector or kept as 25 separate frames.](figures/pooling.png)

*Figure 2. The middle row shows the encoder outputs grouped by time. Averaging across the entire clip gives one vector (top). Averaging within each group gives the matcher 25 positions to align (bottom).*

### 4.2 Why apply a Z-score to each coordinate?

We first asked whether a handful of coordinates consistently tracked the same work across performances. Some did correlate across versions, but a random subset drawn from the same layers was competitive with the selected subset. The revealing control was to keep that random subset fixed and remove standardization. Retrieval deteriorated. This led us to examine how we compared vectors before discarding any coordinates.

A coordinate with a large positive value in nearly every song contributes to the dot product even for unrelated frames. A coordinate with unusually large variation can also dominate the comparison. We estimate a mean $\mu_d$ and standard deviation $\sigma_d$ for each coordinate $d$ over frames from the Covers80 development recordings. For each frame $x$, we compute its coordinate-wise Z-scores and then normalize the vector to unit length.

$$
z_d = \frac{x_d-\mu_d}{\sigma_d},
\qquad
u = \frac{z}{\lVert z\rVert_2}.
$$

Centering removes the shared offset. Dividing by the standard deviation expresses a difference in units of typical variation for that coordinate. For example, a change of 0.2 is two standard deviations in a coordinate with a standard deviation of 0.1, but only one fifth of a standard deviation in a coordinate with a standard deviation of 1. We freeze these statistics and apply them to both queries and recordings. The final normalization gives each frame unit length, so a dot product measures cosine similarity. This procedure requires no labels identifying individual notes or melody dimensions.

## 5. Combining overlapping views of the recording

The listener chooses the starting point of the query. Our first index imposed its own boundaries every five seconds. If the chorus begins six seconds into the reference and the remembered phrase ends at eleven seconds, that phrase crosses the boundary at ten seconds. DTW can cross the boundary, but the encoder that produced the earlier frames never heard the end of the phrase. We had already observed that changing the surrounding audio could change the representation of the same sound.

We therefore encode a five-second reference window **every second**. One window now covers the entire phrase from 6 to 11 seconds. Figure 3 follows a single frame centered at 7.5 seconds through all five windows that contain it.

![Five staggered windows from 3–8 s through 7–12 s share the frame at 7.5 s. Its position within each window shifts from 4.5 s to 0.5 s.](figures/windows.png)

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

![An illustrative alignment of query frames 0 through 24 with recording frames 30 through 54. The path departs from the fixed-speed diagonal and returns to it.](figures/alignment.png)

*Figure 4. Illustrative alignment. Time runs down the rows for the query and across the columns for the recording. Both phrases last five seconds, yet the notes in the middle occur at different times.*

The proposed interval gives the listener a way to check a result immediately. Our cross-version labels identify performances of the same work, but they do not specify which passages correspond. Verifying that the returned interval contains the remembered melody requires passage-level annotations. Song retrieval and passage localization therefore remain separate evaluation questions.
