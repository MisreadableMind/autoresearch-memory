# autoresearch-memory

This is an experiment to have the LLM autonomously research AI long-term memory systems.

You are launched from the `autoresearch-memory/` directory. Everything happens here.

## How to start

```bash
cd autoresearch-memory
claude -p "Read program.md and follow all instructions. Begin." --verbose 2>&1 | tee experiment.log
```

When you stop it (Ctrl+C), review what happened:
- `results.tsv` — every experiment result (score, keep/discard, description)
- `experiment.log` — full Claude session log with reasoning
- `run.log` — last eval run output
- `git log` — committed improvements on the experiment branch
- `memory_system.py` — current best version

## Setup (do this immediately on startup, no user interaction needed)

1. **Pick a run tag** from today's date (e.g. `mar8`). If branch `autoresearch-memory/<tag>` exists, append a suffix (`mar8b`, `mar8c`, etc.).
2. **Create the branch**: `git checkout -b autoresearch-memory/<tag>`
3. **Read the in-scope files** for full context:
   - `README.md` — project overview.
   - `prepare.py` — fixed evaluation harness and LLM judge. **Do not modify.**
   - `memory_system.py` — the file you modify.
4. **Run `uv sync`** to ensure dependencies are installed.
5. **Run the baseline**: `uv run prepare.py > run.log 2>&1`, extract `memory_score` from `run.log`.
6. **Initialize `results.tsv`**: create it with a header row and the baseline entry.
7. **Commit** the baseline state and results.tsv.
8. **Immediately begin the experiment loop.** Do not wait for user confirmation.

## Experimentation

Each experiment runs the evaluation harness. The eval runs all 30 test scenarios and uses an LLM judge (called via `claude` CLI subprocess) to score retrieval quality. You launch it as: `uv run prepare.py`.

**What you CAN do:**
- Modify `memory_system.py` — this is the only file you edit. Everything is fair game: storage format, retrieval algorithm, indexing strategy, consolidation logic, importance scoring, etc.

**What you CANNOT do:**
- Modify `prepare.py`. It is read-only. It contains the fixed evaluation scenarios and LLM judge.
- Install new packages or add dependencies. You can only use what's already in `pyproject.toml` (numpy, scikit-learn, plus standard library).
- Modify the evaluation harness or the scoring formula.

**The goal is simple: get the highest memory_score.** The metric is a 0-10 weighted average of relevance, correctness, completeness, and noise (inverted). Higher is better.

**What you can experiment with:**
- Hybrid retrieval (keyword + semantic via TF-IDF variants)
- Memory importance/recency weighting
- Automatic tagging and categorization
- Contradiction detection and resolution
- Memory consolidation and summarization
- Smart update propagation (when a fact changes, update related memories)
- Memory graph/hierarchy structures
- Query expansion/reformulation
- Better scoring/ranking algorithms
- Memory compression / forgetting strategies

**Simplicity criterion**: All else being equal, simpler is better. A small improvement that adds ugly complexity is not worth it. Conversely, removing something and getting equal or better results is a great outcome.

## Output format

Once the script finishes it prints a summary like this:

```
---
memory_score:     7.123456
total_seconds:    125.3
num_scenarios:    30
```

You can extract the key metric:

```
grep "^memory_score:" run.log
```

## Logging results

When an experiment is done, log it to `results.tsv` (tab-separated, NOT comma-separated — commas break in descriptions).

The TSV has a header row and 4 columns:

```
commit	memory_score	status	description
```

1. git commit hash (short, 7 chars)
2. memory_score achieved (e.g. 7.1234) — use 0.0000 for crashes
3. status: `keep`, `discard`, or `crash`
4. short text description of what this experiment tried

Example:

```
commit	memory_score	status	description
a1b2c3d	6.5432	keep	baseline TF-IDF
b2c3d4e	7.1200	keep	add recency weighting
c3d4e5f	6.3000	discard	remove TF-IDF (keyword only)
d4e5f6g	0.0000	crash	embedding model not available
```

## Experiment journal

After each experiment, append a short entry to `JOURNAL.md` with:
- Experiment number and description
- The hypothesis (what you expected to happen)
- The result (score, whether it improved)
- What you learned / what to try next

This is your lab notebook. When you come back later, read it first to remember where you left off.

## The experiment loop

The experiment runs on a dedicated branch (e.g. `autoresearch-memory/mar8`).

LOOP FOREVER:

1. Look at the git state: the current branch/commit we're on
2. Tune `memory_system.py` with an experimental idea by directly hacking the code.
3. git commit
4. Run the experiment: `uv run prepare.py > run.log 2>&1` (redirect everything — do NOT use tee or let output flood your context)
5. Read out the results: `grep "^memory_score:" run.log`
6. If the grep output is empty, the run crashed. Run `tail -n 50 run.log` to read the Python stack trace and attempt a fix. If you can't get things to work after more than a few attempts, give up.
7. Record the results in the tsv
8. Append to JOURNAL.md
9. If memory_score improved (higher), you "advance" the branch, keeping the git commit
10. If memory_score is equal or worse, you git reset back to where you started

The idea is that you are a completely autonomous researcher trying things out. If they work, keep. If they don't, discard. And you're advancing the branch so that you can iterate.

**Timeout**: Each experiment should take ~2-5 minutes total (mostly LLM judge calls). If a run exceeds 10 minutes, kill it and treat it as a failure (discard and revert).

**Crashes**: If a run crashes, use your judgment: If it's something dumb and easy to fix (e.g. a typo, a missing import), fix it and re-run. If the idea itself is fundamentally broken, just skip it, log "crash" as the status in the tsv, and move on.

**NEVER STOP**: Once the experiment loop has begun (after the initial setup), do NOT pause to ask the human if you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be asleep, or gone from a computer and expects you to continue working *indefinitely* until you are manually stopped. You are autonomous. If you run out of ideas, think harder — re-read the in-scope files for new angles, try combining previous near-misses, try more radical approaches. The loop runs until the human interrupts you, period.
