# Music Search with MERT Embeddings   (Since I came up with this topic out of personal interest, I would appreciate the feedback on potential issues with this topic, better ways to implement it using existing methods, and suitable datasets or benchmarks.)

*Self-Proposed Project*
member: Yiqi Chen yc7781

## Overview

A listener may remember the melody of a song but be unable to recall its title or lyrics and have no access to the original recording. I want to build a music search engine that accepts a short audio clip resembling the remembered melody as a query. The system will search an indexed collection of tracks and return candidate songs together with the time intervals where the matching melody occurs.

Queries may range from exact excerpts of the original recording to corresponding passages in studio and live versions, versions played on different instruments, and other variations of the same melody.

## Proposed Approach

1. **Audio preprocessing:** Divide tracks into overlapping segments().
2. **Embedding extraction:** Use the pretrained [MERT model](https://huggingface.co/collections/m-a-p/mert) as  feature extractor.
3. **Indexing and retrieval:** Store each embedding with its track ID and timestamps. Encode queries using the same procedure and rank segments by vector similarity. Start with exact vector search, then compare it with an approximate nearest-neighbor index using FAISS.
4. **Result presentation:** return the track(and position of segment)

## Dataset and Queries

The initial corpus can be  music tracks from the Internet. Test queries will cover several levels of similarity, depending on data availability:

1. **Exact or nearly exact matches:** Excerpts from the indexed recordings, including versions with changes in volume or added noise.
2. **Different performances:** Corresponding passages from studio and live versions of the same song.
3. **Different instrumentation:** The same melody played on different instruments or in a different arrangement.

## Expected Outcome

The expected outcome is a working prototype that retrieves candidate songs from a similar audio snippet and highlights the corresponding passages with timestamps and playable previews. 
## Potential Challenges

1. **Audio preprocessing:** Audio files may need decoding, resampling, and conversion to mono before embedding extraction. Tools such as [FFmpeg](https://ffmpeg.org/ffmpeg.html#Audio-Options)
2. **Benchmark availability:** I still need to identify a suitable dataset with matching-song labels and corresponding segment timestamps. [Covers80](https://www.ee.columbia.edu/~dpwe/LabROSA/projects/coversongs/covers80/)
3. **Index construction:**  [FAISS](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes) provides existing exact and approximate vector indexes, I still need to find a good way to build the index(since each segment has ovelapping , can we save more space)
## Reference

Li et al. [MERT: Acoustic Music Understanding Model with Large-Scale Self-supervised Training](https://arxiv.org/abs/2306.00107). ICLR 2024.
