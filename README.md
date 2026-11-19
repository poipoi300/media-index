# media-index

A local index of what is inside your files, so other programs can search them
by description and lay them out by meaning.

You pick the folders. The indexer reads pictures, screenshots, PDFs, documents,
audio and video, embeds them in one shared vector space, and keeps the vectors
in a single SQLite file. Other programs ask it questions over a Unix socket.
None of them needs to run anything in the background.

Status: planning. Nothing is implemented yet; the issues hold the design.

## Planned clients

- **[Strata](https://github.com/lgse/strata)**: a "Contents" mode in Ctrl+K
  that finds files by what is in them.
- **[Mixed Media Spatial Renderer](https://github.com/poipoi300/Mixed-Media-Spatial-Renderer)**:
  an `embedding_api` server that lays files out by PCA, chosen principal
  components or text-defined axes, and searches them.

## Design in brief

- **Opt-in folders.** Only the folders you add, with subfolders you can
  leave out. Hidden folders, caches and key or credential files are always
  skipped.
- **Indexing you control.** It indexes in steps that you can pause and
  resume, after estimating how long the first pass will take. Later passes
  only touch files that changed.
- **One vector space.** Images, document pages and video keyframes are
  embedded directly. Audio is transcribed and described (who speaks, how,
  pauses, emotion, sound texture), and that text is embedded, so a search
  in words reaches recordings too.
- **Exact words too.** File names, document text and OCR text are also
  searched word for word, so codes and names match exactly as written.
- **Models are swappable.** Each vector records the model that made it.
  Changing models re-indexes, because vectors from different models can't
  be compared.

Python, managed with [uv](https://docs.astral.sh/uv/).

Prior art: [ShowMe](https://github.com/Simen1331/ShowMe) and
[DigUp](https://github.com/ARahim3/DigUp).
