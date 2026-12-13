# Qwen3-VL-Embedding-2B query instruction (`public-bakeoff-v1`)

Text queries moved from the shared instruction `Represent the user's input.` to
`Retrieve images relevant to the user's query.` Images, pages and videos keep the shared
instruction, so their existing vectors stay valid.

400 queries (100 per kind) rank the mixed corpus of 4,770 items from
[bakeoff_public_v1.md](bakeoff_public_v1.md) by cosine. Corpus vectors are the bakeoff's; queries
were re-encoded. 95% CIs are paired bootstrap (10,000 resamples of queries within each kind).

| Query kind | MRR, shared instruction | MRR, query instruction | Difference |
|---|---:|---:|---:|
| image | 0.826 | 0.906 | +0.080 [+0.041, +0.124] |
| page | 0.696 | 0.826 | +0.130 [+0.080, +0.184] |
| video | 0.766 | 0.755 | -0.010 [-0.036, +0.012] |
| text | 0.832 | 0.826 | -0.005 [-0.033, +0.024] |
| **macro** | **0.780** | **0.828** | **+0.049 [+0.030, +0.068]** |

Embedding the 1,000 stored text documents with the query instruction too changes macro MRR by
+0.0003 [-0.0082, +0.0083], but moves those vectors (mean cosine 0.864 to the originals). Code
that stores text should pass `DOCUMENT_TEXT_INSTRUCTION`.
