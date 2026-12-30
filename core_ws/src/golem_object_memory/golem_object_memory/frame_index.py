"""
Embed frames on a background thread into a FAISS index and search it by text.

Ported from EmbodiedAgent's memory/embedding.py, EmbeddingWorker
(github.com/robonana/EmbodiedAgent at 5e5819c, with its author's permission). The index
files are EmbodiedAgent's, so either side warm-starts from the other's:

    <index_dir>/index.bin          faiss.IndexFlatIP of unit vectors, written after every frame
    <index_dir>/frame_paths.json   row i of the index -> the frame file it embeds
    <index_dir>/mask_indices.json  one 0 per row (EmbodiedAgent's per-row mask slot)

The vectors come from an embedder (model_server's /embed in the node): an object with
embed_images(list of HxWx3 uint8 RGB arrays) and embed_texts(list of str), each
returning an (N, D) float32 array of unit rows in one space, raising on failure. With
unit rows, the inner product IndexFlatIP maximises is cosine similarity.

Threads: enqueue returns at once; the worker thread embeds and appends. query_text may
run on any thread at any time. One lock keeps the embedder and the index to one thread.
"""

from __future__ import annotations

import json
import os
import queue
import threading
from pathlib import Path

import faiss
import numpy as np


def _unit_rows(vectors) -> np.ndarray:
    """Return `vectors` as a contiguous float32 (N, D) array of unit rows (zero rows stay zero)."""
    v = np.ascontiguousarray(np.asarray(vectors, dtype=np.float32))
    if v.ndim == 1:
        v = v[None, :]
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    return np.ascontiguousarray(v / np.where(norms > 0, norms, 1.0), dtype=np.float32)


class FrameIndex:
    """
    Keep a FAISS IndexFlatIP of frame embeddings, appended on a background thread.

    enqueue(rgb, frame_path, robot_xy, robot_yaw) queues a frame; the worker embeds it,
    appends its row and rewrites the three index files. query_text(text, top_k) embeds
    the text and searches the live index.
    """

    INDEX_BIN = "index.bin"
    PATHS_JSON = "frame_paths.json"
    MIDX_JSON = "mask_indices.json"

    def __init__(self, index_dir: str, embedder, model_name: str = "siglip_base",
                 on_indexed=None):
        """
        Start the worker, which warm-starts from `index_dir`'s files before taking frames.

        on_indexed(frame_path, success), when given, runs on the worker thread after each
        queued frame, once queries can find it or its embedding has failed.
        """
        self._on_indexed = on_indexed
        self.index_dir = Path(index_dir)
        self.model_name = model_name
        self._embedder = embedder
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = str(self.index_dir / self.INDEX_BIN)
        self._paths_path = str(self.index_dir / self.PATHS_JSON)
        self._midx_path = str(self.index_dir / self.MIDX_JSON)

        self._faiss_index = None
        # Parallel to the index's rows: _embed_paths[i] is the frame of row i. Both stay
        # the length of index.ntotal.
        self._embed_paths: list[str] = []
        self._embed_midx: list[int] = []
        self.embedded = 0
        self.failed = 0
        # Set once the warm start is done; queries before then return [].
        self._ready = threading.Event()
        self._query_lock = threading.Lock()
        self._q = queue.Queue()
        self._stop_event = threading.Event()
        # Daemon, so the process can exit while an embed is in flight.
        self._thread = threading.Thread(target=self._worker, daemon=True, name="FrameIndex")
        self._thread.start()

    @property
    def is_ready(self) -> bool:
        """Return True once the warm start is done and queries can run."""
        return self._ready.is_set()

    @property
    def size(self) -> int:
        """Return the number of indexed frames."""
        with self._query_lock:
            return 0 if self._faiss_index is None else int(self._faiss_index.ntotal)

    def enqueue(self, rgb: np.ndarray, frame_path: str,
                robot_xy: np.ndarray, robot_yaw: float) -> None:
        """Queue a frame for embedding and return at once; the arrays are copied."""
        self._q.put((rgb.copy(), frame_path, robot_xy.copy(), float(robot_yaw)))

    def flush(self) -> None:
        """Block until every queued frame has been embedded (or skipped) and saved."""
        self._q.join()

    def stop(self) -> None:
        """Ask the worker to finish its queue and stop; wait up to 30 s for it."""
        self._stop_event.set()
        self._q.put(None)
        self._thread.join(timeout=30.0)

    def query_text(self, text: str, top_k: int = 5) -> list[dict]:
        """
        Return the top_k frames closest to `text`, as {frame_path, score} dicts, best first.

        top_k == -1 returns every frame. [] before the warm start, on an empty index or
        when the embedder fails.
        """
        if not self._ready.is_set():
            print("[FrameIndex] query_text: not ready.")
            return []
        with self._query_lock:
            if self._faiss_index is None or self._faiss_index.ntotal == 0:
                print("[FrameIndex] query_text: empty index.")
                return []
            try:
                q_vec = _unit_rows(self._embedder.embed_texts([text]))[:1]
                return self._search(q_vec, top_k)
            except Exception as e:
                print(f"[FrameIndex] query_text error: {e}")
                return []

    def _search(self, q_vec: np.ndarray, top_k: int) -> list[dict]:
        """Search the index with one query row; the caller holds _query_lock."""
        k = (self._faiss_index.ntotal if top_k == -1
             else min(top_k, self._faiss_index.ntotal))
        scores, indices = self._faiss_index.search(q_vec, k)
        results = []
        for idx, score in zip(indices[0], scores[0]):
            i = int(idx)
            # FAISS pads with -1 when it holds fewer than k rows
            if 0 <= i < len(self._embed_paths):
                results.append({"frame_path": self._embed_paths[i], "score": float(score)})
        return results

    def _load_existing_index(self) -> None:
        """
        Warm-start from index.bin and frame_paths.json when both exist.

        Any failure leaves the index empty: a partly restored index would attribute
        vectors to the wrong frames.
        """
        try:
            if os.path.exists(self._index_path) and os.path.exists(self._paths_path):
                self._faiss_index = faiss.read_index(self._index_path)
                with open(self._paths_path) as f:
                    self._embed_paths = json.load(f)
                if os.path.exists(self._midx_path):
                    with open(self._midx_path) as f:
                        self._embed_midx = json.load(f)
                else:
                    self._embed_midx = [0] * len(self._embed_paths)
                print(f"[FrameIndex] warm-started: {self._faiss_index.ntotal} vectors from disk")
        except Exception as e:
            print(f"[FrameIndex] warm-start failed ({e}), starting fresh.")
            self._faiss_index = None
            self._embed_paths = []
            self._embed_midx = []

    def _embed(self, rgb: np.ndarray, frame_path: str):
        """Return the (1, D) float32 unit embedding of `rgb`, or None when the embedder fails."""
        try:
            return _unit_rows(self._embedder.embed_images([rgb]))[:1]
        except Exception as e:
            print(f"[FrameIndex] embed error for {os.path.basename(frame_path)}: {e}")
            return None

    def _save_index(self) -> None:
        """Write the three index files; called after every appended frame."""
        try:
            faiss.write_index(self._faiss_index, self._index_path)
            with open(self._paths_path, "w") as f:
                json.dump(self._embed_paths, f)
            with open(self._midx_path, "w") as f:
                json.dump(self._embed_midx, f)
        except Exception as e:
            print(f"[FrameIndex] index save error: {e}")

    def _worker(self) -> None:
        """Warm-start, then embed and append queued frames until stopped."""
        with self._query_lock:
            self._load_existing_index()
        self._ready.set()
        while True:
            try:
                # a timeout, so a stop() while the queue is empty is seen within 1 s
                item = self._q.get(timeout=1.0)
            except queue.Empty:
                if self._stop_event.is_set():
                    break
                continue
            if item is None:
                self._q.task_done()
                break
            rgb, frame_path, _robot_xy, _robot_yaw = item
            success = False
            try:
                with self._query_lock:
                    vec = self._embed(rgb, frame_path)
                    if vec is None:
                        self.failed += 1
                        continue
                    if self._faiss_index is None:
                        self._faiss_index = faiss.IndexFlatIP(vec.shape[1])
                    # the three appends stay in lockstep: row i <-> path i <-> mask i
                    self._faiss_index.add(vec)
                    self._embed_paths.append(frame_path)
                    self._embed_midx.append(0)
                    self._save_index()
                    self.embedded += 1
                    success = True
            except Exception as e:
                print(f"[FrameIndex] processing error: {e}")
                self.failed += 1
            finally:
                try:
                    if self._on_indexed is not None:
                        self._on_indexed(frame_path, success)
                except Exception as e:
                    print(f"[FrameIndex] on_indexed error: {e}")
                finally:
                    # on every path, or flush() never returns
                    self._q.task_done()
