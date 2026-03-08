"""
Memory system for AI long-term memory research.

This is the file the agent modifies. The interface (class name, method signatures)
must stay compatible with prepare.py's evaluation harness, but internals are fair game.

Baseline: file-first system storing memories in a markdown file.
"""

import os
import re
import uuid
import time
import tempfile
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


MEMORY_FILE = os.path.join(tempfile.gettempdir(), "autoresearch_memory_{pid}.md")


class MemorySystem:
    def __init__(self):
        """Initialize the memory system with a fresh markdown file."""
        self._filepath = MEMORY_FILE.format(pid=id(self))
        # Start with empty file
        with open(self._filepath, "w") as f:
            f.write("# Memories\n\n")
        self._tfidf_dirty = True
        self._vectorizer = None
        self._tfidf_matrix = None
        self._id_order = []

    def __del__(self):
        try:
            os.unlink(self._filepath)
        except OSError:
            pass

    # ----- file I/O -----

    def _read_entries(self) -> list[dict]:
        """Parse the markdown file into memory entries."""
        if not os.path.exists(self._filepath):
            return []
        with open(self._filepath, "r") as f:
            text = f.read()

        entries = []
        # Each entry is: ## <id>\n<content>\n_<timestamp>_ _<metadata>_
        blocks = re.split(r"\n## ", text)
        for block in blocks[1:]:  # skip header
            lines = block.strip().split("\n")
            if not lines:
                continue
            memory_id = lines[0].strip()
            # Find metadata line (starts with `_`)
            meta_line = ""
            content_lines = []
            for line in lines[1:]:
                if line.startswith("_") and line.endswith("_"):
                    meta_line = line
                else:
                    content_lines.append(line)
            content = "\n".join(content_lines).strip()
            # Parse timestamp from meta line: _ts:1234.56_
            timestamp = 0.0
            ts_match = re.search(r"ts:([\d.]+)", meta_line)
            if ts_match:
                timestamp = float(ts_match.group(1))
            entries.append({
                "id": memory_id,
                "content": content,
                "metadata": {},
                "timestamp": timestamp,
            })
        return entries

    def _write_entries(self, entries: list[dict]):
        """Write all entries back to the markdown file."""
        with open(self._filepath, "w") as f:
            f.write("# Memories\n\n")
            for entry in entries:
                f.write(f"## {entry['id']}\n")
                f.write(f"{entry['content']}\n")
                f.write(f"_ts:{entry['timestamp']}_\n\n")
        self._tfidf_dirty = True

    # ----- TF-IDF index -----

    def _rebuild_index(self):
        """Rebuild TF-IDF index from current file contents."""
        entries = self._read_entries()
        if not entries:
            self._vectorizer = None
            self._tfidf_matrix = None
            self._id_order = []
            self._tfidf_dirty = False
            return
        self._id_order = [e["id"] for e in entries]
        contents = [e["content"] for e in entries]
        self._vectorizer = TfidfVectorizer()
        self._tfidf_matrix = self._vectorizer.fit_transform(contents)
        self._tfidf_dirty = False

    def _ensure_index(self):
        if self._tfidf_dirty:
            self._rebuild_index()

    # ----- public API -----

    def add(self, content: str, metadata: dict = None) -> str:
        """Store a memory. Returns memory ID."""
        memory_id = str(uuid.uuid4())[:8]
        entry = {
            "id": memory_id,
            "content": content,
            "metadata": metadata or {},
            "timestamp": time.time(),
        }
        # Append to file
        with open(self._filepath, "a") as f:
            f.write(f"## {entry['id']}\n")
            f.write(f"{entry['content']}\n")
            f.write(f"_ts:{entry['timestamp']}_\n\n")
        self._tfidf_dirty = True
        return memory_id

    def query(self, question: str, top_k: int = 5) -> list[dict]:
        """Retrieve relevant memories for a question."""
        self._ensure_index()
        if not self._id_order or self._vectorizer is None:
            return []

        entries = self._read_entries()
        entry_map = {e["id"]: e for e in entries}

        try:
            query_vec = self._vectorizer.transform([question])
        except Exception:
            return entries[:top_k]

        similarities = cosine_similarity(query_vec, self._tfidf_matrix).flatten()
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []
        for idx in top_indices:
            mid = self._id_order[idx]
            if mid in entry_map:
                mem = dict(entry_map[mid])
                mem["score"] = float(similarities[idx])
                results.append(mem)
        return results

    def update(self, memory_id: str, new_content: str) -> bool:
        """Update an existing memory."""
        entries = self._read_entries()
        found = False
        for entry in entries:
            if entry["id"] == memory_id:
                entry["content"] = new_content
                entry["timestamp"] = time.time()
                found = True
                break
        if not found:
            return False
        self._write_entries(entries)
        return True

    def delete(self, memory_id: str) -> bool:
        """Delete a memory."""
        entries = self._read_entries()
        new_entries = [e for e in entries if e["id"] != memory_id]
        if len(new_entries) == len(entries):
            return False
        self._write_entries(new_entries)
        return True

    def list_all(self) -> list[dict]:
        """List all stored memories."""
        return self._read_entries()
