"""Multi-vector ST-HAC compression (<= 9,472 B/unit), 3-stage CPU retriever,
MUVERA Fixed Dimensional Encoding, and batched right-padding verification."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

DEFAULT_MV_DIM = 64
DEFAULT_MAX_CENTROIDS = 128
MAX_MV_BYTES_64D = 9472  # 64*4 (mean fp32) + 128*8 (1-bit signs) + 128*64 (int8 centroids)

_POPCOUNT_LUT = np.asarray([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    """L2-normalize rows of a 2D float32 array (or a 1D vector)."""
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return (arr / norm).astype(np.float32) if norm > 1e-12 else arr.copy()
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    return (arr / safe).astype(np.float32)


def _ward_cluster_indices_numpy(tokens: np.ndarray, max_k: int) -> list[list[int]]:
    """Pure-NumPy Ward agglomerative clustering fallback when SciPy is unavailable."""
    n = int(tokens.shape[0])
    if n <= max_k:
        return [[i] for i in range(n)]

    # Maintain active cluster centroids, member lists, and exact Ward merge costs.
    centroids = tokens.astype(np.float64, copy=True)
    counts = np.ones(n, dtype=np.float64)
    members: list[list[int]] = [[i] for i in range(n)]
    active = np.ones(n, dtype=bool)

    # Precompute pairwise squared Euclidean distances.
    sq_norms = np.sum(centroids * centroids, axis=1)
    dist_sq = np.maximum(
        0.0, sq_norms[:, None] + sq_norms[None, :] - 2.0 * (centroids @ centroids.T)
    )
    # Ward cost matrix: (n_a * n_b / (n_a + n_b)) * ||c_a - c_b||^2
    ward = 0.5 * dist_sq
    np.fill_diagonal(ward, np.inf)

    n_active = n
    while n_active > max_k:
        flat_idx = int(np.argmin(ward))
        i, j = divmod(flat_idx, n)
        if i > j:
            i, j = j, i
        ni, nj = counts[i], counts[j]
        new_count = ni + nj
        centroids[i] = (ni * centroids[i] + nj * centroids[j]) / new_count
        counts[i] = new_count
        members[i].extend(members[j])
        members[j] = []
        active[j] = False
        ward[j, :] = np.inf
        ward[:, j] = np.inf

        # Recompute Ward distances from updated cluster i to all remaining active clusters.
        active_idx = np.flatnonzero(active)
        diffs = centroids[active_idx] - centroids[i]
        d2 = np.sum(diffs * diffs, axis=1)
        weights = (new_count * counts[active_idx]) / (new_count + counts[active_idx])
        costs = weights * d2
        ward[i, active_idx] = costs
        ward[active_idx, i] = costs
        ward[i, i] = np.inf
        n_active -= 1

    return [members[idx] for idx in np.flatnonzero(active)]


def _ward_cluster_centroids(tokens: np.ndarray, max_k: int) -> np.ndarray:
    """Compress ``(N, d)`` normalized token vectors to ``(K <= max_k, d)`` via Ward ST-HAC."""
    normed = l2_normalize_rows(tokens)
    n = int(normed.shape[0])
    if n <= max_k:
        return normed

    try:
        from scipy.cluster.hierarchy import fcluster, linkage  # type: ignore[import-untyped]
    except ImportError:
        groups = _ward_cluster_indices_numpy(normed, max_k)
        out = np.stack([normed[g].mean(axis=0) for g in groups], axis=0)
        return l2_normalize_rows(out)

    z = linkage(normed.astype(np.float64, copy=False), method="ward")
    labels = fcluster(z, t=max_k, criterion="maxclust")
    unique_labels = np.unique(labels)
    out = np.stack([normed[labels == lbl].mean(axis=0) for lbl in unique_labels], axis=0)
    return l2_normalize_rows(out)


@dataclass(frozen=True, slots=True)
class MultiVectorRecord:
    """Compact multi-vector unit representation fitting within 9,472 B at K <= 128, d = 64.

    Binary layout (zero header overhead; ``dim`` comes from the SQLite column):
      - ``mean_f32``: ``dim * 4`` bytes (L2-normalized 64D float32 mean vector ``mu_avg``)
      - ``signs_packed``: ``K * ceil(dim / 8)`` bytes (1-bit packed centroid sign vectors)
      - ``centroids_i8``: ``K * dim`` bytes (symmetric int8 quantized L2-normalized centroids)
    """

    mean_f32: np.ndarray  # (dim,) float32
    signs_packed: np.ndarray  # (K, ceil(dim/8)) uint8
    centroids_i8: np.ndarray  # (K, dim) int8

    @property
    def dim(self) -> int:
        return int(self.mean_f32.shape[0])

    @property
    def num_centroids(self) -> int:
        return int(self.centroids_i8.shape[0])

    @property
    def byte_size(self) -> int:
        return int(self.mean_f32.nbytes + self.signs_packed.nbytes + self.centroids_i8.nbytes)

    def dequantized_centroids(self) -> np.ndarray:
        """Return dequantized float32 centroids in ``[-1, 1]``."""
        return self.centroids_i8.astype(np.float32) / 127.0

    def to_bytes(self) -> bytes:
        """Serialize into a compact contiguous BLOB."""
        mean = np.ascontiguousarray(self.mean_f32, dtype="<f4")
        signs = np.ascontiguousarray(self.signs_packed, dtype=np.uint8)
        c_i8 = np.ascontiguousarray(self.centroids_i8, dtype=np.int8)
        return mean.tobytes() + signs.tobytes() + c_i8.tobytes()

    @classmethod
    def from_bytes(cls, blob: bytes, *, dim: int = DEFAULT_MV_DIM) -> MultiVectorRecord:
        """Deserialize a BLOB produced by ``to_bytes``."""
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        mean_bytes = dim * 4
        sign_stride = (dim + 7) // 8
        row_stride = sign_stride + dim
        if len(blob) < mean_bytes:
            raise ValueError(f"Multi-vector blob too short ({len(blob)} < {mean_bytes})")
        rem = len(blob) - mean_bytes
        if rem % row_stride != 0:
            raise ValueError(
                f"Corrupt multi-vector blob size {len(blob)} for dim={dim} (rem={rem})"
            )
        k = rem // row_stride
        mean = np.frombuffer(blob[:mean_bytes], dtype="<f4").copy()
        signs_end = mean_bytes + k * sign_stride
        signs = (
            np.frombuffer(blob[mean_bytes:signs_end], dtype=np.uint8).reshape(k, sign_stride).copy()
        )
        centroids = np.frombuffer(blob[signs_end:], dtype=np.int8).reshape(k, dim).copy()
        return cls(mean_f32=mean, signs_packed=signs, centroids_i8=centroids)


def compress_token_vectors(
    tokens: np.ndarray,
    *,
    max_k: int = DEFAULT_MAX_CENTROIDS,
    target_dim: int | None = None,
) -> MultiVectorRecord:
    """Compress ``(N, d)`` token vectors via ST-HAC Ward clustering into a ``MultiVectorRecord``."""
    arr = np.asarray(tokens, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D token matrix, got shape {arr.shape}")
    if target_dim is not None and arr.shape[1] != target_dim:
        if arr.shape[1] > target_dim:
            arr = arr[:, :target_dim]
        else:
            padded = np.zeros((arr.shape[0], target_dim), dtype=np.float32)
            padded[:, : arr.shape[1]] = arr
            arr = padded

    normed = l2_normalize_rows(arr)
    mean_vec = l2_normalize_rows(normed.mean(axis=0))
    centroids = _ward_cluster_centroids(normed, max_k=max(1, int(max_k)))
    signs_packed = np.packbits((centroids >= 0.0).astype(np.uint8), axis=1)
    centroids_i8 = np.rint(np.clip(centroids, -1.0, 1.0) * 127.0).astype(np.int8)
    return MultiVectorRecord(
        mean_f32=mean_vec.astype(np.float32, copy=False),
        signs_packed=signs_packed,
        centroids_i8=centroids_i8,
    )


def record_from_unit_vectors(vectors: np.ndarray) -> MultiVectorRecord:
    """Pack already-pooled ``(K <= 128, d)`` vectors into a record without re-clustering.

    Matches the official OmniEVIE index: int8 codes are ``round(v * 127)``, sign bits are
    ``code > 0``, and ``mu_avg`` is the normalized mean of the unit rows.
    """
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D vector matrix, got shape {arr.shape}")
    if arr.shape[0] > DEFAULT_MAX_CENTROIDS:
        raise ValueError(f"{arr.shape[0]} vectors exceed the {DEFAULT_MAX_CENTROIDS} budget")
    unit = l2_normalize_rows(arr)
    codes = np.clip(np.rint(unit * 127.0), -127, 127).astype(np.int8)
    return MultiVectorRecord(
        mean_f32=l2_normalize_rows(unit.mean(axis=0)),
        signs_packed=np.packbits((codes > 0).astype(np.uint8), axis=1),
        centroids_i8=codes,
    )


# Official OmniEVIE stage-3 noise floor: boosted = s + beta * relu(s - theta).
OMNIEVIE_NOISE_THETA = 0.38
OMNIEVIE_NOISE_BETA = 2.5


def gated_noise_floor_maxsim(
    query_tokens: np.ndarray,
    query_weights: np.ndarray,
    doc_centroids: np.ndarray,
    *,
    theta: float = OMNIEVIE_NOISE_THETA,
    beta: float = OMNIEVIE_NOISE_BETA,
) -> float:
    """Query-gate-weighted noise-floor MaxSim scaled into ``[0, 1]``.

    The official score is ``sum_l w_l * boost(max_k <q_l, d_k>)``. Dividing by its maximum
    ``sum_l w_l * (1 + beta * (1 - theta))`` is a per-query constant, so rankings are the
    same as the official index while scores stay comparable across queries.
    """
    q = l2_normalize_rows(np.atleast_2d(np.asarray(query_tokens, dtype=np.float32)))
    d = np.atleast_2d(np.asarray(doc_centroids, dtype=np.float32))
    w = np.asarray(query_weights, dtype=np.float32)
    if q.shape[0] == 0 or d.shape[0] == 0 or w.shape[0] != q.shape[0]:
        return 0.0
    best = (q @ d.T).max(axis=1)
    boosted = best + beta * np.maximum(best - theta, 0.0)
    scale = float(w.sum()) * (1.0 + beta * (1.0 - theta))
    return float(np.clip(float(w @ boosted) / max(scale, 1e-12), 0.0, 1.0))


def normalized_maxsim(
    query_tokens: np.ndarray,
    doc_centroids: np.ndarray,
    *,
    noise_floor: float = 0.0,
) -> float:
    """Compute query-length-normalized noise-floor MaxSim strictly in ``[0.0, 1.0]``."""
    q = np.asarray(query_tokens, dtype=np.float32)
    d = np.asarray(doc_centroids, dtype=np.float32)
    if q.ndim == 1:
        q = q[None, :]
    if d.ndim == 1:
        d = d[None, :]
    if q.shape[0] == 0 or d.shape[0] == 0:
        return 0.0
    if not (0.0 <= noise_floor < 1.0):
        raise ValueError(f"noise_floor must be in [0, 1), got {noise_floor}")

    qn = l2_normalize_rows(q)
    dn = l2_normalize_rows(d)
    sim = qn @ dn.T  # (L_q, K)
    per_token_max = sim.max(axis=1)
    floored = np.maximum(per_token_max - noise_floor, 0.0) / (1.0 - noise_floor)
    return float(np.clip(np.mean(floored), 0.0, 1.0))


def _binary_maxsim(query_signs: np.ndarray, doc_signs: np.ndarray, dim: int) -> float:
    """Fast 1-bit Hamming MaxSim over packed uint8 sign arrays in ``[0.0, 1.0]``."""
    if query_signs.shape[0] == 0 or doc_signs.shape[0] == 0:
        return 0.0
    # Broadcast XOR: (L_q, K, nbytes) -> popcount sum -> Hamming similarity.
    xor = np.bitwise_xor(query_signs[:, None, :], doc_signs[None, :, :])
    hamming_dist = _POPCOUNT_LUT[xor].sum(axis=2, dtype=np.int32)
    min_dist_per_q = hamming_dist.min(axis=1)
    return float(1.0 - np.mean(min_dist_per_q) / max(1, dim))


class ThreeStageMultiVectorIndex:
    """In-memory three-stage CPU multi-vector retriever (64D mean -> 1-bit -> int8 MaxSim)."""

    def __init__(self, *, dim: int = DEFAULT_MV_DIM) -> None:
        self.dim = dim
        self._unit_ids: list[str] = []
        self._records: list[MultiVectorRecord] = []
        self._id_to_pos: dict[str, int] = {}
        self._means_matrix: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self._unit_ids)

    def add(self, unit_id: str, record: MultiVectorRecord) -> None:
        """Insert or update one compressed multi-vector unit."""
        if record.dim != self.dim:
            raise ValueError(f"Expected dim={self.dim}, got {record.dim}")
        pos = self._id_to_pos.get(unit_id)
        if pos is not None:
            self._records[pos] = record
        else:
            self._id_to_pos[unit_id] = len(self._unit_ids)
            self._unit_ids.append(unit_id)
            self._records.append(record)
        self._means_matrix = None

    def remove(self, unit_id: str) -> None:
        """Remove a unit if present."""
        pos = self._id_to_pos.pop(unit_id, None)
        if pos is None:
            return
        last_idx = len(self._unit_ids) - 1
        if pos != last_idx:
            moved_id = self._unit_ids[last_idx]
            self._unit_ids[pos] = moved_id
            self._records[pos] = self._records[last_idx]
            self._id_to_pos[moved_id] = pos
        self._unit_ids.pop()
        self._records.pop()
        self._means_matrix = None

    def _ensure_means(self) -> np.ndarray:
        if self._means_matrix is None:
            if not self._records:
                self._means_matrix = np.zeros((0, self.dim), dtype=np.float32)
            else:
                self._means_matrix = np.stack([r.mean_f32 for r in self._records], axis=0)
        return self._means_matrix

    def search(
        self,
        query_tokens: np.ndarray,
        *,
        top_k: int = 50,
        shortlist_k: int = 200,
        rerank_k: int = 50,
        noise_floor: float = 0.0,
        allowed_ids: set[str] | None = None,
        query_weights: np.ndarray | None = None,
    ) -> list[tuple[str, float]]:
        """Run Stage 1 (mean) -> Stage 2 (1-bit Hamming) -> Stage 3 (int8 MaxSim).

        With ``query_weights`` (OmniEVIE query gate), stage 3 uses the official gated
        noise-floor MaxSim instead of the plain ``noise_floor`` MaxSim.
        """
        if not self._records:
            return []
        q = np.asarray(query_tokens, dtype=np.float32)
        if q.ndim == 1:
            q = q[None, :]
        if q.shape[0] == 0:
            return []
        qn = l2_normalize_rows(q)
        q_mean = l2_normalize_rows(qn.mean(axis=0))

        means = self._ensure_means()
        if allowed_ids is not None:
            candidate_positions = np.asarray(
                [self._id_to_pos[uid] for uid in allowed_ids if uid in self._id_to_pos],
                dtype=np.int64,
            )
            if candidate_positions.size == 0:
                return []
        else:
            candidate_positions = np.arange(len(self._records), dtype=np.int64)

        # Stage 1: coarse 64D fp32 mean dot-product shortlist.
        s1_scores = means[candidate_positions] @ q_mean
        s1_k = min(int(candidate_positions.size), max(int(shortlist_k), int(top_k)))
        if s1_k < candidate_positions.size:
            top_rel = np.argpartition(s1_scores, -s1_k)[-s1_k:]
            stage1_pos = candidate_positions[top_rel]
        else:
            stage1_pos = candidate_positions

        # Stage 2: 1-bit packed Hamming MaxSim rerank.
        q_signs = np.packbits((qn >= 0.0).astype(np.uint8), axis=1)
        s2_k = min(int(stage1_pos.size), max(int(rerank_k), int(top_k)))
        if s2_k < stage1_pos.size:
            s2_scored = [
                (_binary_maxsim(q_signs, self._records[int(pos)].signs_packed, self.dim), int(pos))
                for pos in stage1_pos
            ]
            s2_scored.sort(key=lambda item: (-item[0], self._unit_ids[item[1]]))
            stage2_pos = [pos for _, pos in s2_scored[:s2_k]]
        else:
            stage2_pos = [int(pos) for pos in stage1_pos]

        # Stage 3: int8 dequantized length-normalized noise-floor MaxSim.
        results: list[tuple[str, float]] = []
        for pos in stage2_pos:
            rec = self._records[pos]
            score = (
                gated_noise_floor_maxsim(qn, query_weights, rec.dequantized_centroids())
                if query_weights is not None
                else normalized_maxsim(qn, rec.dequantized_centroids(), noise_floor=noise_floor)
            )
            results.append((self._unit_ids[pos], score))

        results.sort(key=lambda item: (-item[1], item[0]))
        return results[: max(1, int(top_k))]


def muvera_fde(
    centroids: np.ndarray,
    *,
    num_repetitions: int = 4,
    num_simhash_bits: int = 4,
    seed: int = 42,
) -> np.ndarray:
    """Compute a deterministic MUVERA Fixed Dimensional Encoding (FDE) single vector.

    Projects variable-cardinality multi-vector centroids ``(K, d)`` into one
    L2-normalized fixed-dimensional vector of size ``num_repetitions * (2**num_simhash_bits) * d``
    suitable for 3D PCA layout comparison.
    """
    arr = np.asarray(centroids, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D centroid matrix, got shape {arr.shape}")
    normed = l2_normalize_rows(arr)
    dim = int(normed.shape[1])
    num_buckets = 1 << int(num_simhash_bits)
    rng = np.random.default_rng(seed)
    bit_weights = 1 << np.arange(num_simhash_bits, dtype=np.int64)

    parts: list[np.ndarray] = []
    for _ in range(num_repetitions):
        hyperplanes = rng.standard_normal((dim, num_simhash_bits)).astype(np.float32)
        bits = (normed @ hyperplanes >= 0.0).astype(np.int64)
        bucket_ids = bits @ bit_weights  # (K,) in [0, num_buckets)
        # Partition representative vectors (average inside non-empty bucket; nearest-Hamming fill).
        rep = np.zeros((num_buckets, dim), dtype=np.float32)
        non_empty = np.zeros(num_buckets, dtype=bool)
        for b in range(num_buckets):
            mask = bucket_ids == b
            if np.any(mask):
                rep[b] = normed[mask].mean(axis=0)
                non_empty[b] = True
        if not np.all(non_empty):
            # Fill empty buckets from the centroid whose SimHash code has smallest Hamming distance.
            for b in range(num_buckets):
                if non_empty[b]:
                    continue
                xor = np.bitwise_xor(bucket_ids, b)
                dists = np.asarray([int(x).bit_count() for x in xor.tolist()], dtype=np.int32)
                nearest_idx = int(np.argmin(dists))
                rep[b] = normed[nearest_idx]
        parts.append(rep.reshape(-1))

    concat = np.concatenate(parts, axis=0).astype(np.float32)
    return l2_normalize_rows(concat)


def bucket_by_token_length[T](
    items: Sequence[T],
    length_fn: Callable[[T], int],
    *,
    max_batch_size: int = 16,
) -> list[list[T]]:
    """Group items with identical token length into bit-exact ``batch_size > 1`` batches."""
    limit = max(1, int(max_batch_size))
    by_len: dict[int, list[T]] = defaultdict(list)
    for item in items:
        by_len[int(length_fn(item))].append(item)

    batches: list[list[T]] = []
    for length in sorted(by_len):
        group = by_len[length]
        for idx in range(0, len(group), limit):
            batches.append(group[idx : idx + limit])
    return batches


def verify_right_padding_equivalence(
    encode_batch_fn: Callable[[Sequence[np.ndarray]], list[np.ndarray]],
    sequences: Sequence[np.ndarray],
    *,
    atol: float = 1e-4,
) -> tuple[bool, float]:
    """Compare right-padded batched outputs against ``batch_size=1`` reference outputs.

    Returns ``(passed, max_abs_diff)``.
    """
    if not sequences:
        return True, 0.0
    singles = [encode_batch_fn([seq])[0] for seq in sequences]
    batched = encode_batch_fn(sequences)
    if len(batched) != len(singles):
        raise ValueError(
            f"Batched encoder returned {len(batched)} outputs for {len(singles)} inputs"
        )
    max_diff = 0.0
    for ref, got in zip(singles, batched, strict=True):
        if ref.shape != got.shape:
            raise ValueError(f"Output shape mismatch: ref={ref.shape} vs batched={got.shape}")
        diff = float(
            np.max(np.abs(np.asarray(ref, dtype=np.float64) - np.asarray(got, dtype=np.float64)))
        )
        max_diff = max(max_diff, diff)
    return max_diff < atol, max_diff
