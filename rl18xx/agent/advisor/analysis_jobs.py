"""The advisor's analysis jobs (``/api/analysis*``): whole-game analyses and "think longer" searches.

- **Analyses** (``POST /api/analysis``) run one at a time on a FIFO worker thread. A job's id is a
  digest of what the result depends on (the game's id, players, optional rules and actions, the depth,
  the model labels and ``ANALYSIS_VERSION``), so asking again for the same game returns the same job --
  or its result, from memory or from the disk cache (``--analysis-cache-dir``, default
  ``~/.cache/rl18xx-advisor/analysis``; one JSON file per result, written atomically): a restart keeps
  finished work. A failed job is retried when asked for again.
- **Think longer** (``POST /api/analysis/think``) searches run on their own FIFO worker, interactively:
  each holds the advisor's search lock for its whole search, and analyses wait for them between steps
  (``Advisor.background_turn``). Same request, same job (in memory).
- **Eval** (``POST /api/analysis/eval``) is answered in the request: the display value net at every
  position, cached per position, so polling a live all-bot game only evaluates its new positions.
- **Titles**: 1830 games go to ``analysis.Analyser`` (unchanged: the same job ids and results); a game of a title
  given ``titled`` systems (``main.py advisor --title-policy / --title-search``: 1867, 1822) goes to
  ``titled_analysis.TitledAnalyser``, built on first use. A game the advisor has no model for is refused with
  :class:`Unsupported` (its ``reason``: ``unsupported_title`` / ``unsupported_rules`` / ``unsupported_players``);
  eval and think of a policy-only title with :class:`PolicyOnly`.

Nothing here keeps a game beyond its job: a job drops its game once it ends; results hold the players'
site ids and names and the moves (what the site shows anyway).
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import traceback
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from rl18xx.agent.advisor.advisor import SearchJob
from rl18xx.agent.advisor import analysis as _analysis
from rl18xx.agent.advisor.live_game import UnsupportedGame, support_problem
from rl18xx.agent.advisor.analysis import (
    ANALYSIS_VERSION,
    DEPTHS,
    Analyser,
    Cancelled,
    SiteGame,
    check_game_shape,
    game_digest,
)

LOGGER = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = "~/.cache/rl18xx-advisor/analysis"
MAX_QUEUED = 32  # analyses waiting (the site's worker sends one at a time)
MAX_THINK_QUEUED = 8
RESULTS_IN_MEMORY = 16
JOBS_KEPT = 256
THINKS_KEPT = 64
JOB_ID = re.compile(r"^[0-9a-f]{32}$")


class QueueFull(RuntimeError):
    pass


class Unsupported(UnsupportedGame):
    """A game the advisor has no model for; ``reason`` names what (the site's Contract C "Titles")."""

    def __init__(self, message: str, reason: str):
        super().__init__(message)
        self.reason = reason


class PolicyOnly(ValueError):
    """Eval or think of a title whose analysis is policy only (no value network)."""

    reason = "policy_only"


def unsupported_1830(game: dict) -> Optional[Unsupported]:
    """:func:`live_game.support_problem` as an :class:`Unsupported` with its reason (None: supported)."""
    from rl18xx.agent.alphazero.pretraining import ENGINE_OPTIONAL_RULES

    problem = support_problem(game)
    if problem is None:
        return None
    rules = (game.get("settings") or {}).get("optional_rules") or []
    if any(str(rule) not in ENGINE_OPTIONAL_RULES for rule in rules):
        return Unsupported(problem, "unsupported_rules")
    return Unsupported(problem, "unsupported_players")


def unsupported_titled(game: dict) -> Optional[Unsupported]:
    """``titled.titled_problem`` as an :class:`Unsupported` with its reason (None: supported)."""
    from rl18xx.agent.advisor.titled import TITLES, title_rules, titled_problem

    problem = titled_problem(game)
    if problem is None:
        return None
    title = str(game.get("title") or "")
    rules = [str(r) for r in (game.get("settings") or {}).get("optional_rules") or []]
    if title in TITLES and any(r not in title_rules(title) for r in rules):
        return Unsupported(problem, "unsupported_rules")
    return Unsupported(problem, "unsupported_players")


def _usable(job: Optional["Job"]) -> bool:
    """An analysis job a request may be given as it is: queued, running, or done with its result in
    memory. A failed job is run again; a done one whose result left memory is read back from disk (or,
    if its file is gone, run again)."""
    if job is None or job.status == "error":
        return False
    return not (job.status == "done" and job.result is None)


@dataclass
class Job:
    id: str
    kind: str  # analysis / think
    status: str = "queued"  # queued / running / done / error
    progress: float = 0.0
    error: Optional[str] = None
    result: Optional[dict] = None
    created: float = field(default_factory=time.time)
    started: Optional[float] = None
    finished: Optional[float] = None
    # The result is on disk (the disk cache): only then may it leave memory.
    stored: bool = False
    # What the worker needs (dropped when the job ends).
    site_game: Optional[SiteGame] = None
    depth: str = "standard"
    action_id: int = 0
    readouts: int = 0
    # A think's search progress (Advisor._grow_tree sets ``visits``).
    search: Optional[SearchJob] = None
    # The analyser of the game's title (None: the 1830 one).
    analyser: object = None

    def to_dict(self, queue_position: Optional[int] = None) -> dict:
        progress = self.progress
        if self.search is not None and self.status == "running":
            progress = min(0.99, float(self.search.visits) / max(1, self.search.readouts))
        out = {
            "job": self.id,
            "status": self.status,
            "progress": round(1.0 if self.status == "done" else progress, 3),
            "seconds": round((self.finished or time.time()) - (self.started or self.created), 1),
        }
        if queue_position is not None:
            out["queue_position"] = queue_position
        if self.error is not None:
            out["error"] = self.error
        if self.status == "done" and self.result is not None:
            out["result"] = self.result
        return out


class AnalysisService:
    """The analysis and think queues of one advisor (see the module docstring)."""

    def __init__(self, advisor, cache_dir: Optional[str] = DEFAULT_CACHE_DIR, start: bool = True, titled=None):
        self.advisor = advisor
        self.analyser = Analyser(advisor)
        # title -> a titled_analysis.TitledSystem, or a callable making one (loaded on first use)
        self._titled_systems = dict(titled or {})
        self._titled: dict = {}  # title -> TitledAnalyser
        self._titled_lock = threading.Lock()
        self.cache_dir = Path(os.path.expanduser(cache_dir)) if cache_dir else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._lock = threading.Lock()
        self._jobs: OrderedDict = OrderedDict()  # id -> analysis Job
        self._results: OrderedDict = OrderedDict()  # ids whose result is held in memory (LRU)
        self._queue: deque = deque()
        self._thinks: OrderedDict = OrderedDict()  # id -> think Job
        self._think_queue: deque = deque()
        self._wake = threading.Condition(self._lock)
        self._think_wake = threading.Condition(self._lock)
        self._threads = []
        self._closed = False
        if start:
            self.start()

    def close(self, timeout: float = 30.0) -> None:
        """Stop the workers: queued jobs end as errors, a running analysis stops at its next step."""
        with self._lock:
            self._closed = True
            for queue in (self._queue, self._think_queue):
                while queue:
                    job = queue.popleft()
                    job.status, job.error, job.finished = "error", "The advisor is shutting down", time.time()
                    if job.kind == "think":
                        self.advisor.interactive_pending(-1)
            self._wake.notify_all()
            self._think_wake.notify_all()
        for thread in self._threads:
            thread.join(timeout)

    def start(self) -> None:
        for target, name in ((self._analysis_worker, "analysis-worker"), (self._think_worker, "analysis-think")):
            thread = threading.Thread(target=target, name=name, daemon=True)
            thread.start()
            self._threads.append(thread)

    @property
    def labels(self) -> dict:
        return self.analyser.labels

    @property
    def titles(self) -> list:
        return ["1830", *sorted(self._titled_systems)]

    def titled_analyser(self, title: str):
        """The analyser of a title given ``titled`` systems (built on first use), or None."""
        from rl18xx.agent.advisor.titled_analysis import TitledAnalyser

        title = str(title or "")
        if title not in self._titled_systems:
            return None
        with self._titled_lock:
            analyser = self._titled.get(title)
            if analyser is None:
                system = self._titled_systems[title]
                if callable(system) and not hasattr(system, "policy"):
                    system = system()
                    self._titled_systems[title] = system
                analyser = self._titled[title] = TitledAnalyser(self.advisor, system)
                LOGGER.info("analysis: %s with %s", title, analyser.labels)
            return analyser

    def _route(self, game: dict):
        """The analyser of ``game``'s title (None: 1830's), after checking the advisor has a model for its title,
        rules and players (:class:`Unsupported`)."""
        title = str(game.get("title") or "")
        if title == "1830":
            refused = unsupported_1830(game)
            if refused is not None:
                raise refused
            return None
        if title not in self._titled_systems:
            raise Unsupported(
                f"{title or 'This title'} isn't supported: the advisor analyses {', '.join(self.titles)}.",
                "unsupported_title",
            )
        refused = unsupported_titled(game)
        if refused is not None:
            raise refused
        return self.titled_analyser(title)  # (its models load on the title's first game)

    # ------------------------------------------------------------ analyses
    def analysis_id(self, game: dict, depth: str, analyser=None) -> str:
        if analyser is not None:
            return game_digest(game, "analysis", depth, *analyser.identity())[:32]
        return game_digest(game, "analysis", depth, ANALYSIS_VERSION, sorted(self.labels.items()))[:32]

    def submit(self, game: dict, depth: str = "standard") -> tuple:
        """``(job, queue position or None)`` for an analysis of ``game`` at ``depth``: the existing job
        (or cached result) for the same game, or a new queued one. Raises ``BadGame`` /
        ``UnsupportedGame`` for a game the analysis can't read, :class:`QueueFull`."""
        if depth not in DEPTHS:
            raise ValueError(f"depth must be one of: {', '.join(DEPTHS)}")
        check_game_shape(game)
        analyser = self._route(game)
        job_id = self.analysis_id(game, depth, analyser)
        with self._lock:
            job = self._jobs.get(job_id)
            if _usable(job):
                self._jobs.move_to_end(job_id)
                return job, self._position(job)
        cached = self._load(job_id)
        if cached is not None:
            with self._lock:
                job = self._remember_done(job_id, cached)
                return job, None
        # validates (BadGame / UnsupportedGame)
        site_game = SiteGame(game) if analyser is None else analyser.site_game(game)
        with self._lock:
            job = self._jobs.get(job_id)
            if _usable(job):
                return job, self._position(job)
            if self._closed:
                raise QueueFull("The advisor is shutting down")
            if len(self._queue) >= MAX_QUEUED:
                raise QueueFull(f"{len(self._queue)} analyses are waiting; try again later")
            job = Job(job_id, "analysis", site_game=site_game, depth=depth, analyser=analyser)
            self._jobs[job_id] = job
            self._jobs.move_to_end(job_id)
            self._trim_jobs()
            self._queue.append(job)
            self._wake.notify_all()
            return job, self._position(job)

    def get(self, job_id: str) -> tuple:
        """``(job or None, queue position or None)``; a result evicted from memory is read from disk."""
        if not JOB_ID.match(job_id or ""):
            return None, None
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                if job.status == "done" and job.result is None:
                    pass  # evicted: reload below
                else:
                    if job.status == "done":
                        self._touch_result(job_id)
                    return job, self._position(job)
        cached = self._load(job_id)
        if cached is None:
            if job is None:
                return None, None
            with self._lock:
                if job.status == "done" and job.result is None:
                    # Its file is gone or unreadable: lost. As an error, asking again runs it again.
                    LOGGER.warning("analysis %s: the result left memory and its cache file is unreadable", job_id[:12])
                    job.status, job.progress = "error", 0.0
                    job.error = "The advisor lost this result (its cache file is unreadable): ask for it again"
                return job, self._position(job)
        with self._lock:
            return self._remember_done(job_id, cached), None

    def _position(self, job: Job) -> Optional[int]:
        if job.status != "queued":
            return None
        for i, queued in enumerate(self._queue):
            if queued is job:
                return i + 1
        return None

    def _remember_done(self, job_id: str, result: dict) -> Job:
        job = self._jobs.get(job_id)
        if job is None or job.status == "error":
            job = Job(job_id, "analysis", status="done", progress=1.0)
            job.started = job.finished = time.time()
            self._jobs[job_id] = job
        job.status, job.result, job.progress, job.error = "done", result, 1.0, None
        job.stored = True  # read from the disk cache
        self._jobs.move_to_end(job_id)
        self._touch_result(job_id)
        self._trim_jobs()
        return job

    def _touch_result(self, job_id: str) -> None:
        self._results[job_id] = True
        self._results.move_to_end(job_id)
        while len(self._results) > RESULTS_IN_MEMORY:
            old, _ = self._results.popitem(last=False)
            job = self._jobs.get(old)
            # Only a stored result leaves memory (read back from disk when asked for). One the cache
            # couldn't write stays until its job is trimmed (JOBS_KEPT bounds those).
            if job is not None and job.status == "done" and job.stored:
                job.result = None

    def _trim_jobs(self) -> None:
        while len(self._jobs) > JOBS_KEPT:
            for key, job in self._jobs.items():
                if job.status in ("done", "error"):
                    del self._jobs[key]
                    self._results.pop(key, None)
                    break
            else:
                break

    # ------------------------------------------------------------ disk cache
    def _path(self, job_id: str) -> Optional[Path]:
        if self.cache_dir is None or not JOB_ID.match(job_id):
            return None
        return self.cache_dir / f"{job_id}.json"

    def _load(self, job_id: str) -> Optional[dict]:
        path = self._path(job_id)
        if path is None or not path.is_file():
            return None
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError) as e:
            LOGGER.warning("analysis cache %s unreadable: %s", path.name, type(e).__name__)
            return None
        return data.get("result") if isinstance(data, dict) else None

    def _store(self, job: Job) -> bool:
        """Write ``job``'s result to the disk cache (atomically); sets and returns ``job.stored``."""
        path = self._path(job.id)
        if path is None:
            return False
        tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            tmp.write_text(json.dumps({"job": job.id, "saved": time.time(), "result": job.result}))
            os.replace(tmp, path)
        except OSError as e:
            LOGGER.warning("analysis %s: could not write the cache: %s", job.id, e)
            try:
                tmp.unlink()
            except OSError:
                pass
            return False
        job.stored = True
        return True

    # ------------------------------------------------------------ worker
    def _analysis_worker(self) -> None:
        while True:
            with self._lock:
                while not self._queue and not self._closed:
                    self._wake.wait()
                if self._closed:
                    return
                job = self._queue.popleft()
                job.status, job.started, job.progress = "running", time.time(), 0.0
            self._run_analysis(job)

    def _run_analysis(self, job: Job) -> None:
        site_game = job.site_game
        try:

            def progress(value):
                job.progress = float(value)

            analyser = job.analyser or self.analyser
            result = analyser.analyse(site_game, job.depth, progress=progress, cancelled=lambda: self._closed)
            job.result = result
            self._store(job)
            with self._lock:
                job.status, job.progress = "done", 1.0
                self._touch_result(job.id)
            stats = result.get("stats", {})
            counts = {
                k: sum(row[k] for row in result.get("summary") or []) for k in ("inaccuracies", "mistakes", "blunders")
            }
            LOGGER.info(
                "analysis %s (game %s, %s): %d positions, %d searched, %s in %.1f s",
                job.id[:12],
                site_game.game_id,
                job.depth,
                stats.get("positions", 0),
                stats.get("searched", 0),
                counts,
                time.time() - job.started,
            )
        except Cancelled:
            with self._lock:
                job.status, job.error = "error", "The advisor is shutting down"
        except Exception as e:  # reported to the site
            frames = "".join(traceback.format_tb(e.__traceback__))
            LOGGER.error("analysis %s failed: %s\n%s", job.id[:12], type(e).__name__, frames)
            with self._lock:
                job.status, job.error = "error", f"{type(e).__name__}: {e}"[:500]
        finally:
            job.finished = time.time()
            job.site_game = None
            job.analyser = None

    # ------------------------------------------------------------ think longer
    def submit_think(self, game: dict, action_id: int, readouts: int) -> tuple:
        lo, hi = _analysis.THINK_READOUTS
        for name, value in (("action_id", action_id), ("readouts", readouts)):
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"{name} must be an integer")
        if not lo <= readouts <= hi:
            raise ValueError(f"readouts must be between {lo} and {hi}")
        if action_id < 0:
            raise ValueError("action_id must be 0 or more")
        check_game_shape(game)
        analyser = self._route(game)
        if analyser is not None and analyser.system.policy_only:
            raise PolicyOnly(f"{analyser.title}'s analysis is policy only: there is no search to think longer with.")
        if analyser is None:
            job_id = game_digest(
                game, "think", int(action_id), int(readouts), ANALYSIS_VERSION, sorted(self.labels.items())
            )[:32]
        else:
            job_id = game_digest(game, "think", int(action_id), int(readouts), *analyser.identity())[:32]
        with self._lock:
            job = self._thinks.get(job_id)
            if job is not None and job.status != "error":
                self._thinks.move_to_end(job_id)
                return job, self._think_position(job)
        site_game = SiteGame(game) if analyser is None else analyser.site_game(game)
        with self._lock:
            job = self._thinks.get(job_id)
            if job is not None and job.status != "error":
                return job, self._think_position(job)
            if self._closed:
                raise QueueFull("The advisor is shutting down")
            if len(self._think_queue) >= MAX_THINK_QUEUED:
                raise QueueFull(f"{len(self._think_queue)} searches are waiting; try again later")
            job = Job(
                job_id,
                "think",
                site_game=site_game,
                action_id=int(action_id),
                readouts=int(readouts),
                analyser=analyser,
            )
            job.search = SearchJob(job_id[:12], site_game.game_id, None, int(readouts), kind="think-longer")
            self._thinks[job_id] = job
            while len(self._thinks) > THINKS_KEPT:
                for key, old in self._thinks.items():
                    if old.status in ("done", "error"):
                        del self._thinks[key]
                        break
                else:
                    break
            self._think_queue.append(job)
            # Counted as interactive from now: analyses wait while it waits.
            self.advisor.interactive_pending(1)
            self._think_wake.notify_all()
            return job, self._think_position(job)

    def get_think(self, job_id: str) -> tuple:
        if not JOB_ID.match(job_id or ""):
            return None, None
        with self._lock:
            job = self._thinks.get(job_id)
            return job, (self._think_position(job) if job is not None else None)

    def _think_position(self, job: Job) -> Optional[int]:
        if job.status != "queued":
            return None
        for i, queued in enumerate(self._think_queue):
            if queued is job:
                return i + 1
        return None

    def _think_worker(self) -> None:
        while True:
            with self._lock:
                while not self._think_queue and not self._closed:
                    self._think_wake.wait()
                if self._closed:
                    return
                job = self._think_queue.popleft()
            self._run_think(job)

    def _run_think(self, job: Job) -> None:
        try:
            with self.advisor.interactive_search(pending=True):
                job.status, job.started = "running", time.time()
                analyser = job.analyser or self.analyser
                job.result = analyser.think(job.site_game, job.action_id, job.readouts, job.search)
            job.status, job.progress = "done", 1.0
        except Exception as e:  # reported to the site
            if not isinstance(e, ValueError):
                frames = "".join(traceback.format_tb(e.__traceback__))
                LOGGER.error("think %s failed: %s\n%s", job.id[:12], type(e).__name__, frames)
            job.status, job.error = "error", (
                f"{type(e).__name__}: {e}"[:500] if not isinstance(e, ValueError) else str(e)
            )
        finally:
            job.finished = time.time()
            job.site_game = None
            job.analyser = None

    # ------------------------------------------------------------ eval
    def evaluate(self, game: dict) -> dict:
        check_game_shape(game)
        analyser = self._route(game)
        if analyser is None:
            return self.analyser.evaluate(SiteGame(game))
        if analyser.system.policy_only:
            raise PolicyOnly(
                f"{analyser.title}'s analysis is policy only: there is no value network for an eval graph."
            )
        return analyser.evaluate(analyser.site_game(game))

    # ------------------------------------------------------------ health
    def health(self) -> dict:
        with self._lock:
            running = [j for j in self._jobs.values() if j.status == "running"]
            return {
                "version": ANALYSIS_VERSION,
                "models": self.labels,
                "queued": len(self._queue),
                "running": running[0].id if running else None,
                "think_queued": len(self._think_queue),
                "cache_dir": str(self.cache_dir) if self.cache_dir else None,
                "titles": self.titles,
                "titled_models": {t: a.labels for t, a in self._titled.items()},
            }
