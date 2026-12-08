"""Engine-neutral supervised-execution (refinement) loop.

A single deterministic loop that runs a simulation to convergence: execute
the inputs, assess the finished run with the post-run critic, apply the
critic's proposed fixes, and re-run — repeating until the result is
acceptable, a policy stops it, or a cycle budget is exhausted. The loop is
scale- and engine-agnostic: it instantiates the same shape for periodic DFT,
classical MD, and ML-potential MD by swapping the executor, the critic's
active skill, and the policy.

The skeleton is source and deterministic, which is what makes a refinement
run reproducible for benchmarking. The judgments *inside* the loop are
delegated:

* **Execution** is an :class:`Executor` — "materialize these inputs, run
  them, hand back an output directory." The run command and binary name
  arrive as data, so no engine name appears here.
* **Assessment** is the post-run critic (``RunCritic.assess``), grounded in
  the active skill's ``interpretation`` section. Its verdict consolidates
  both the engine-error question (``run_status``) and the physical-quality
  question (``verdict``) into one call.
* **Continuation and interaction** are a :class:`RefinementPolicy`. The
  three autonomy levels are three policies, so "different autonomy → different
  feedback" falls out of policy selection rather than branching in the loop.

The loop reads a normalized list of :class:`Phase` objects, so a single-stage
DFT run and a multi-stage MD run (optimization → equilibration → production)
flow through the same code; the quality check fires per phase.
"""

from __future__ import annotations
from scilink.executors import run_engine  # stoppable, whole-tree kill (#685)

import logging
import os
import shutil
import subprocess
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────
# Verdict ordering
# ──────────────────────────────────────────────────────────────────────────

# Post-run verdicts, best to worst. The loop and the built-in policies reason
# about the ordinal rank rather than any engine-specific number, so no
# universal quality metric is required (DFT cares about forces/energy, MD
# about energy drift; both map onto this ordinal scale via the critic).
_VERDICT_RANK = {"good": 3, "warning": 2, "poor": 1, "needs_fixes": 0}


def _verdict_rank(verdict: Optional[Dict[str, Any]]) -> int:
    """Return the ordinal rank of a critic verdict (higher is better)."""
    if not verdict:
        return 0
    return _VERDICT_RANK.get(verdict.get("verdict", "needs_fixes"), 0)


def _is_acceptable(verdict: Optional[Dict[str, Any]]) -> bool:
    """Whether a verdict is good enough to stop refining a phase."""
    return _verdict_rank(verdict) >= _VERDICT_RANK["warning"]


def _engine_failure(result: Dict[str, Any]) -> Optional[str]:
    """Why the engine run itself failed, from the executor's own facts: it
    could not launch, timed out or was stopped, or exited non-zero. None for a
    clean exit, or when the exit code is unknown (a scheduler that reports none)."""
    if result.get("status") == "error":
        return result.get("error") or "the run did not complete"
    rc = result.get("returncode")
    if isinstance(rc, int) and rc != 0:
        return f"the engine exited with code {rc}"
    return None


def _hold_failed_run(verdict: Dict[str, Any], result: Dict[str, Any],
                     phase_name: str = "") -> Dict[str, Any]:
    """A run whose engine failed carries the reason (``engine_failure``)
    whatever the critic said, and is not accepted on the critic's word: an
    acceptable verdict is held at needs_fixes (its fixes kept), as a measured
    health violation is. A verdict already below acceptable stays the critic's."""
    failure = _engine_failure(result)
    if not failure:
        return verdict
    if _is_acceptable(verdict):
        logger.warning("phase %s held: %s (the critic said %r)",
                       phase_name, failure, verdict.get("verdict"))
        return {**verdict, "verdict": "needs_fixes", "engine_failure": failure}
    return {**verdict, "engine_failure": failure}


class CycleDecision(Enum):
    """Continuation decision after a finished run."""

    STOP = "stop"
    REFINE = "refine"


# ──────────────────────────────────────────────────────────────────────────
# Phase
# ──────────────────────────────────────────────────────────────────────────

@dataclass
class Phase:
    """One executable stage of a simulation.

    A single-stage calculation (e.g. a DFT relaxation) is one phase; a staged
    MD run is several (optimization → equilibration → production). All fields
    are engine-neutral: ``input_files`` and ``run_command`` are produced by
    the foundation agent / skill bundle, never assembled here.

    Attributes:
        name: Short phase label, used for logging and the result record.
        input_files: Mapping of filename to file contents to materialize in
            the run directory before execution.
        run_command: The command the executor runs in the run directory.
        run_dir: Directory the phase executes in (created if absent).
    """

    name: str
    input_files: Dict[str, str]
    run_command: str
    run_dir: str
    entry_file: str = ""   # the deck filename in input_files (for the dry-run gate)
    # Files this phase takes from the previous sequential phase's run folder,
    # as {name in this phase: file the previous phase wrote} -- e.g. a relaxed
    # geometry, {"POSCAR": "CONTCAR"}. Read once, when the phase starts.
    carry: Dict[str, str] = field(default_factory=dict)
    # Output files kept per phase (phase_logs/) when phases share a run folder,
    # besides stdout, which is always kept.
    keep_outputs: List[str] = field(default_factory=list)
    # Where this phase sits in a chained plan, e.g. "step 1 of 2 (relax ->
    # elastic)". Told to the critic, so a relaxation is judged as a relaxation,
    # not against the whole goal (which only the last step answers).
    step: str = ""


@dataclass
class Stage:
    """One stage of a simulation campaign: a group of phases run together.

    A campaign is an ordered list of stages. A stage is one of three shapes,
    all engine-neutral — what a fan-out's members differ by (temperature,
    restraint center, …) lives in each member's ``input_files``, authored by
    the generator, never here:

    * **sequential step** (``parallel=False``): its phases run in order and
      chain through restart files (e.g. optimization → equilibration →
      production). Typically one phase per stage.
    * **parallel fan-out** (``parallel=True``): independent member phases that
      differ only in their inputs — a temperature sweep, or the windows of an
      umbrella-sampling run. Members are refined independently; one member's
      failure does not abort its siblings.
    * **combine** (``kind="combine"``): a single post-processing phase that
      consumes a prior fan-out's outputs (e.g. assembling a free-energy
      profile). Run once and judged, never iterated.

    Attributes:
        name: Short stage label for logging and the result record.
        phases: The phases this stage runs.
        parallel: Whether the phases are independent (fan-out) rather than a
            chained sequence.
        kind: ``"run"`` for a normal stage, ``"combine"`` for a run-once
            post-processing stage.
        min_success: For a fan-out, the minimum number of members that must
            succeed for the stage to succeed. ``None`` requires all of them.
    """

    name: str
    phases: List[Phase]
    parallel: bool = False
    kind: str = "run"
    min_success: Optional[int] = None


# ──────────────────────────────────────────────────────────────────────────
# Critic protocol (duck-typed against RunCritic.assess)
# ──────────────────────────────────────────────────────────────────────────

class _RunCriticLike(Protocol):
    """Structural type for the post-run critic the loop consumes.

    ``RunCritic`` (``critics.py``) satisfies this; tests pass a scripted
    fake. Returning a separate protocol keeps the loop importable without
    pulling in the LLM-backed critic stack.
    """

    def assess(
        self,
        output_dir: str,
        research_goal: str,
        skill: Optional[str] = ...,
        domain: Optional[str] = ...,
        fixes_mode: str = ...,
        input_files: Optional[Dict[str, str]] = ...,
        check_observables: bool = ...,
    ) -> Dict[str, Any]:
        ...


# ──────────────────────────────────────────────────────────────────────────
# Executor contract
# ──────────────────────────────────────────────────────────────────────────

class Executor(ABC):
    """Run a set of inputs and hand back an output directory.

    The one new abstraction the refinement loop needs. Implementations cover
    where a run happens — local subprocess, container, or HPC scheduler —
    without the loop knowing which. An executor never decides whether a run
    *succeeded* by parsing engine logs; that judgment belongs to the post-run
    critic. The executor only reports how the process exited and where its
    output landed.
    """

    @abstractmethod
    def run(
        self, input_files: Dict[str, str], run_command: str, run_dir: str
    ) -> Dict[str, Any]:
        """Materialize ``input_files`` in ``run_dir``, run ``run_command``.

        Args:
            input_files: Mapping of filename to contents to write before the
                run.
            run_command: Command to execute in ``run_dir``.
            run_dir: Working directory for the run (created if absent).

        Returns:
            A dict with at least ``status`` (``"completed"`` if the process
            ran to exit, regardless of exit code; ``"error"`` if it could not
            be launched), ``output_dir``, and ``returncode``.
        """


_MAX_KEPT_OUTPUT = 1_000_000      # per stream of a timed-out run: its end


def _as_text(data: Any) -> str:
    data = (data or "")[-_MAX_KEPT_OUTPUT:]
    return data.decode("utf-8", errors="replace") if isinstance(data, bytes) else data


class LocalExecutor(Executor):
    """Run inputs as a local subprocess in the run directory.

    Writes each input file, runs the command, and persists ``stdout``,
    ``stderr``, and ``returncode`` to files in the run directory so the
    post-run critic's snapshot can read them. It does not interpret the
    output — a non-zero exit code is reported, not judged.

    Attributes:
        timeout: Per-run wall-clock limit in seconds.
    """

    # Files the executor writes alongside the run so the snapshot can surface
    # them to the critic. Engine-neutral names.
    STDOUT_FILE = "run_stdout.log"
    STDERR_FILE = "run_stderr.log"
    RETURNCODE_FILE = "run_returncode.txt"

    def __init__(self, timeout: int = 3600):
        self.timeout = timeout

    def run(
        self, input_files: Dict[str, str], run_command: str, run_dir: str
    ) -> Dict[str, Any]:
        run_path = Path(run_dir)
        run_path.mkdir(parents=True, exist_ok=True)
        # A run that times out or fails to launch writes no stdout: clear the
        # previous run's files so it is never reported as this run's output.
        for name in (self.STDOUT_FILE, self.STDERR_FILE, self.RETURNCODE_FILE):
            (run_path / name).unlink(missing_ok=True)

        for name, contents in (input_files or {}).items():
            (run_path / name).write_text(contents, encoding="utf-8")

        logger.info("LocalExecutor: running %r in %s", run_command, run_dir)
        try:
            proc = run_engine(
                run_command,
                shell=True,
                cwd=str(run_path),
                capture_output=True,
                text=True,
                # engines print whatever they like (a Latin-1 author name): an
                # undecodable byte must not cost the run
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout,
            )
        except subprocess.TimeoutExpired as e:
            # keep what the run had written: for an engine that logs to stdout
            # it is the whole result so far
            wrote = _as_text(e.stdout)
            if wrote:
                (run_path / self.STDOUT_FILE).write_text(wrote, encoding="utf-8")
            (run_path / self.STDERR_FILE).write_text(
                f"{_as_text(e.stderr)}\nTimed out after {self.timeout}s\n{e}".lstrip("\n"),
                encoding="utf-8",
            )
            (run_path / self.RETURNCODE_FILE).write_text("timeout", encoding="utf-8")
            return {
                "status": "error",
                "output_dir": str(run_path),
                "returncode": None,
                "error": f"Run timed out after {self.timeout}s",
            }
        except (OSError, FileNotFoundError) as e:
            (run_path / self.STDERR_FILE).write_text(str(e), encoding="utf-8")
            (run_path / self.RETURNCODE_FILE).write_text("launch_error", encoding="utf-8")
            return {
                "status": "error",
                "output_dir": str(run_path),
                "returncode": None,
                "error": f"Could not launch run command: {e}",
            }
        except BaseException as stop:
            # a Stop or a cancel ended the run: keep what it wrote, then stop
            if hasattr(stop, "stdout") or hasattr(stop, "stderr"):
                (run_path / self.STDOUT_FILE).write_text(getattr(stop, "stdout", None) or "", encoding="utf-8")
                (run_path / self.STDERR_FILE).write_text(
                    (getattr(stop, "stderr", None) or "") + "\n[run stopped: " + str(stop) + "]\n", encoding="utf-8")
                (run_path / self.RETURNCODE_FILE).write_text("stopped", encoding="utf-8")
            raise

        (run_path / self.STDOUT_FILE).write_text(proc.stdout or "", encoding="utf-8")
        (run_path / self.STDERR_FILE).write_text(proc.stderr or "", encoding="utf-8")
        (run_path / self.RETURNCODE_FILE).write_text(str(proc.returncode), encoding="utf-8")
        return {
            "status": "completed",
            "output_dir": str(run_path),
            "returncode": proc.returncode,
        }


# ──────────────────────────────────────────────────────────────────────────
# Refinement context
# ──────────────────────────────────────────────────────────────────────────

# Signature of the human-feedback handle the policies may call. Given a
# prompt and a context payload, it returns the human's response string. The
# orchestrator injects its existing prompt mechanism; headless callers pass
# None and the policies proceed without consulting a human.
InteractFn = Callable[[str, Dict[str, Any]], str]


@dataclass
class RefinementContext:
    """Shared state threaded through a refinement run.

    Carries the routing identity (scale/engine/skill/domain), the research
    goal the critic judges against, the autonomy level, the cycle budget, the
    running history, and the optional human-feedback handle. The policy — not
    the loop — decides whether to call :attr:`interact`, so autonomy lives in
    one place and reuses the caller's existing interaction machinery.

    Attributes:
        research_goal: What the user is trying to compute; passed to the
            critic on every assessment.
        scale: Simulation scale (e.g. ``"molecular_dynamics"``).
        engine: Engine within the scale (e.g. ``"lammps"``).
        skill: Skill bundle name for the critic (defaults to ``engine``).
        domain: Skill subdirectory (defaults to ``scale``).
        autonomy: Autonomy level label (``"co-pilot"`` / ``"autopilot"`` /
            ``"autonomous"``).
        max_cycles: Maximum refine cycles per phase.
        cycle: Refine cycles spent on the current phase (loop-managed).
        max_health_retries: How many times a phase that completes in a
            non-physical state (an out-of-band ``health:`` observable) may be
            re-run — optionally with perturbed initial conditions — before it is
            marked failed. 0 disables the retry (gate still fails a bad run).
        coverage_votes: Independent coverage checks to majority-vote in the
            pre-run gate (1 = single check; >1 damps the stochastic decision).
        required_observables: Optional engine-neutral ``Requirement`` list the
            run must yield; when set, the coverage gate checks this authoritative
            list instead of re-deriving the required set from the goal.
        health_bounds: Optional system-aware ``health:`` bands (raw spec dicts)
            derived from the system; merged OVER the frontmatter fallback in
            :func:`_resolve_health`. None leaves frontmatter bands untouched.
        history: Per-cycle records appended by :meth:`record`.
        interact: Optional human-feedback handle; ``None`` for headless runs.
    """

    research_goal: str
    scale: Optional[str] = None
    engine: Optional[str] = None
    skill: Optional[str] = None
    domain: Optional[str] = None
    autonomy: str = "autonomous"
    max_cycles: int = 3
    cycle: int = 0
    max_health_retries: int = 2
    coverage_votes: int = 1
    required_observables: Optional[List] = None
    health_bounds: Optional[List[Dict[str, Any]]] = None
    history: List[Dict[str, Any]] = field(default_factory=list)
    interact: Optional[InteractFn] = None
    # The current phase's files as submitted and as on disk after its last run,
    # every such pair so far, and whether the one allowed repeat was used
    # (loop-managed, for the stall check).
    submitted: Dict[str, str] = field(default_factory=dict, repr=False)
    deck: Dict[str, str] = field(default_factory=dict, repr=False)
    tried: List[tuple] = field(default_factory=list, repr=False)
    repeated: bool = field(default=False, repr=False)
    # What the loop adds to an approved fix before it runs (the skill's
    # complete_inputs), so the stall check compares the deck that would run.
    complete: Optional[Callable[[Dict[str, str]], Dict[str, str]]] = field(default=None, repr=False)

    def record(
        self,
        phase: Phase,
        result: Dict[str, Any],
        verdict: Dict[str, Any],
    ) -> None:
        """Append a record of one finished cycle to :attr:`history`."""
        self.history.append({
            "phase": phase.name,
            "cycle": self.cycle,
            "run_status": verdict.get("run_status"),
            "verdict": verdict.get("verdict"),
            "returncode": result.get("returncode"),
            "had_fixes": bool(verdict.get("suggested_fixes")),
        })


# ──────────────────────────────────────────────────────────────────────────
# Policies — the autonomy levels
# ──────────────────────────────────────────────────────────────────────────

class RefinementPolicy(ABC):
    """The two decisions a refinement loop delegates to autonomy.

    A refinement run makes exactly two kinds of decision: whether to accept a
    proposed set of inputs (the pre-run inputs and each proposed fix share
    this gate), and whether a finished run should stop or refine. Each
    autonomy level is one concrete policy.
    """

    @abstractmethod
    def approve_change(
        self,
        proposed_inputs: Optional[Dict[str, str]],
        verdict: Optional[Dict[str, Any]],
        ctx: RefinementContext,
    ) -> Optional[Dict[str, str]]:
        """Gate a proposed input set.

        Used at the pre-run gate (``verdict`` from the input validator) and
        after each fix (``verdict`` from the run critic). Returns the inputs
        to run (possibly edited), or ``None`` to abort/stop.
        """

    @abstractmethod
    def after_run(
        self,
        result: Dict[str, Any],
        verdict: Dict[str, Any],
        ctx: RefinementContext,
    ) -> CycleDecision:
        """Given a finished run and its verdict, stop or refine."""


class AutonomousPolicy(RefinementPolicy):
    """Run end to end without consulting a human.

    Refines toward a ``good`` verdict, applying the critic's proposed fixes
    as-is, and never calls ``interact``. The decision to keep refining is
    driven by the critic, not by a fixed verdict threshold: any verdict below
    ``good`` is refined *only* when the critic proposed an actionable fix (its
    ``suggested_fixes`` is its "re-running with this would help" signal) and
    that fix is new. So a fixable warning gets a correction attempt, while a
    benign warning the critic offers no fix for — or a fix that leads back to a
    deck already run — stops. Bounded by fixes-available, the stall check, and the
    cycle budget.
    """

    def approve_change(self, proposed_inputs, verdict, ctx):
        return proposed_inputs

    def after_run(self, result, verdict, ctx):
        # Already good — nothing left to improve.
        if _verdict_rank(verdict) >= _VERDICT_RANK["good"]:
            return CycleDecision.STOP
        # Below good: refine only if the critic flagged something actionable.
        if not verdict.get("suggested_fixes"):
            return CycleDecision.STOP
        # ...and only while it proposes something not yet run.
        if _stalled(ctx, verdict):
            return CycleDecision.STOP
        return CycleDecision.REFINE


class AutopilotPolicy(RefinementPolicy):
    """Lead with reasonable defaults, surfacing only risky changes.

    Applies fixes automatically, but if a human-feedback handle is present it
    surfaces low-confidence pre-run changes for a one-line confirmation.
    Refines while the result is below acceptable and the critic proposes a fix
    not yet run; stops when it converges or stalls.
    """

    def approve_change(self, proposed_inputs, verdict, ctx):
        if proposed_inputs is None:
            return None
        # Surface only genuinely risky pre-run changes, and only when a human
        # is attached. A "fails" pre-run verdict is the risky case.
        if (
            ctx.interact is not None
            and verdict is not None
            and verdict.get("validation_status") == "fails"
        ):
            answer = ctx.interact(
                "Pre-run validation flagged the inputs as failing. Apply the "
                "proposed changes and run anyway?",
                {"verdict": verdict, "proposed_inputs": proposed_inputs},
            )
            if _is_negative(answer):
                return None
        return proposed_inputs

    def after_run(self, result, verdict, ctx):
        if _is_acceptable(verdict):
            return CycleDecision.STOP
        if not verdict.get("suggested_fixes"):
            return CycleDecision.STOP
        # Stop if the fix leads back to a deck already run (stalled).
        if _stalled(ctx, verdict):
            return CycleDecision.STOP
        return CycleDecision.REFINE


class CoPilotPolicy(RefinementPolicy):
    """Human leads; the loop asks before each input change and continuation.

    Requires a human-feedback handle to be useful. Without one (``interact``
    is ``None``) it degrades to applying fixes and stopping as soon as the
    result is acceptable, so a co-pilot policy never blocks a headless run.
    """

    def approve_change(self, proposed_inputs, verdict, ctx):
        if proposed_inputs is None or ctx.interact is None:
            return proposed_inputs
        answer = ctx.interact(
            "Apply these proposed input changes and run?",
            {"verdict": verdict, "proposed_inputs": proposed_inputs},
        )
        return None if _is_negative(answer) else proposed_inputs

    def after_run(self, result, verdict, ctx):
        if ctx.interact is None:
            return (
                CycleDecision.STOP
                if _is_acceptable(verdict) or not verdict.get("suggested_fixes")
                else CycleDecision.REFINE
            )
        if not verdict.get("suggested_fixes"):
            return CycleDecision.STOP
        answer = ctx.interact(
            f"Run finished with verdict={verdict.get('verdict')!r}. "
            "Refine and re-run? (yes to refine, no to stop)",
            {"verdict": verdict, "result": result},
        )
        return CycleDecision.REFINE if _is_affirmative(answer) else CycleDecision.STOP


# Autonomy-label → policy. The loop reads the session's existing autonomy
# level and uses the matching built-in policy rather than reinventing
# autonomy. Labels match SimulationMode values.
_POLICIES = {
    "co-pilot": CoPilotPolicy,
    "autopilot": AutopilotPolicy,
    "autonomous": AutonomousPolicy,
}


def policy_for(autonomy: str) -> RefinementPolicy:
    """Return the built-in policy for an autonomy label (default autonomous)."""
    return _POLICIES.get((autonomy or "").strip().lower(), AutonomousPolicy)()


def _is_negative(answer: Optional[str]) -> bool:
    return (answer or "").strip().lower() in {"n", "no", "abort", "stop", "cancel"}


def _is_affirmative(answer: Optional[str]) -> bool:
    return (answer or "").strip().lower() in {"y", "yes", "ok", "go", "refine"}


def _same_deck(a: Dict[str, str], b: Dict[str, str]) -> bool:
    """Same files, ignoring only whitespace at line ends (a critic re-types whole
    files; blank lines and the final newline can matter to an engine)."""
    def norm(d):
        return {n: [ln.rstrip() for ln in t.split("\n")] for n, t in d.items()}
    return norm(a) == norm(b)


def _stalled(ctx: RefinementContext, verdict: Dict[str, Any]) -> bool:
    """Whether the proposed fix leads back to a deck this phase already ran.

    The verdict label is no measure of progress: a deck with two faults reads
    ``needs_fixes`` twice although the first was fixed. Repeating a deck is what
    cannot help; a new one is bounded by the cycle budget. One repeat is allowed
    after the ENGINE failed (not a timeout), which a node or a licence can cause.

    An acceptable result is polished only while the verdict strictly improves.
    """
    if _is_acceptable(verdict):
        if len(ctx.history) < 2:
            return False
        last, prev = ctx.history[-1], ctx.history[-2]
        rank = _VERDICT_RANK.get
        return (last.get("phase") == prev.get("phase")
                and rank(last.get("verdict"), 0) <= rank(prev.get("verdict"), 0))
    fixes = verdict.get("suggested_fixes") or {}
    if fixes and ctx.complete is not None:
        fixes = ctx.complete(dict(fixes)) or fixes     # e.g. the DIPOL SciLink adds after approval
    if not any(_same_deck({**ctx.deck, **fixes}, disk) or _same_deck({**ctx.submitted, **fixes}, sent)
               for sent, disk in ctx.tried):
        return False
    failure = str(verdict.get("engine_failure") or "")
    if failure and "timed out" not in failure and not ctx.repeated:
        ctx.repeated = True
        return False
    return True


# ──────────────────────────────────────────────────────────────────────────
# Critic replies
# ──────────────────────────────────────────────────────────────────────────

UNASSESSED = "unassessed"


def known_verdict(verdict: Any) -> Optional[str]:
    """The verdict string of a critic reply, normalized, or None if it has none."""
    v = verdict.get("verdict") if isinstance(verdict, dict) else None
    v = v.strip().lower() if isinstance(v, str) else None
    return v if v in (*_VERDICT_RANK, UNASSESSED) else None


def usable_fixes(fixes: Any, run_dir: Any) -> Optional[Dict[str, str]]:
    """The proposed whole-file replacements, keyed by plain file name, or None.
    One entry that cannot be written (not text, not encodable, not directly in the
    run folder) rejects the whole set: half a fix is not the fix proposed."""
    if not isinstance(fixes, dict) or not fixes:
        return None
    root, ok = os.path.realpath(run_dir), {}
    for name, text in fixes.items():
        try:
            folder, plain = os.path.split(os.path.normpath(os.path.join(root, name)))
            (name + text).encode("utf-8")
            good = (os.path.realpath(folder) == root and bool(plain) and plain not in ok
                    and not set(name) & set("\\\x00"))
        except (TypeError, ValueError, AttributeError):      # not text / not encodable
            good = False
        if not good:
            logger.warning("proposed fix dropped: %r is not a file name and text", name)
            return None
        ok[plain] = text
    return ok


def _assess(run_critic: _RunCriticLike, phase_name: str, **kwargs: Any) -> Dict[str, Any]:
    """The critic's verdict on a finished run, or an explicit ``unassessed`` one.

    A critic that raises (a provider error) or gives no usable verdict says
    nothing about the run: it is neither accepted nor blamed on the deck, and
    what earlier cycles and phases recorded is kept. A cause named as the
    structure keeps its routing. A Stop or cancel is a ``BaseException`` and
    passes through.
    """
    try:
        reply = run_critic.assess(**kwargs)
    except Exception as e:  # noqa: BLE001 - any critic failure is the same fact
        reply = {"error": f"{type(e).__name__}: {e}"}
    known = known_verdict(reply)
    if known and known != UNASSESSED:
        return {**reply, "verdict": known, "suggested_fixes":
                usable_fixes(reply.get("suggested_fixes"), kwargs["output_dir"])}
    reply = reply if isinstance(reply, dict) else {}
    why = reply.get("error") or f"no usable verdict: {reply.get('verdict')!r}"
    logger.warning("phase %s could not be assessed: %s", phase_name, why)
    cause = reply.get("failure_class")
    return {**reply, "status": "error", "verdict": UNASSESSED, "run_status": None, "error": why,
            "failure_class": cause if cause == "structure" else None, "suggested_fixes": None}


def _end_status(verdict: Dict[str, Any]) -> str:
    """How a phase that stops on ``verdict`` ended."""
    if _is_acceptable(verdict):
        return "success"
    return UNASSESSED if verdict.get("verdict") == UNASSESSED else "stopped"


# ──────────────────────────────────────────────────────────────────────────
# The loop
# ──────────────────────────────────────────────────────────────────────────

def _phase_goal(ctx: "RefinementContext", phase: Phase) -> str:
    """The goal the critic judges a phase against: the research goal, plus the
    phase's place in a chained plan when it has one."""
    if not phase.step:
        return ctx.research_goal
    m = re.match(r"step (\d+) of (\d+)", phase.step)
    if m and m.group(1) == m.group(2):
        return (f"{ctx.research_goal}\n\n[This run is {phase.step}, the LAST step: it "
                f"must produce what the goal asks; earlier steps prepared its input.]")
    return (f"{ctx.research_goal}\n\n[This run is {phase.step}: judge it as that "
            f"step. Later steps compute what it does not; do not move their work "
            f"into this run.]")


_MAX_SHOWN_INPUT = 200_000        # bytes; a larger file is not re-read


def _on_disk(deck: Dict[str, str], run_dir: str,
             before: Dict[str, Optional[tuple]]) -> Dict[str, str]:
    """``deck`` with each small text file the run touched as it now is on disk.
    Only files whose stamp changed: a cluster run's local copies may be older
    than what was submitted. Shown and compared, never written back."""
    shown = dict(deck)
    for name in deck:
        path = Path(run_dir) / name
        try:
            if _written_since(run_dir, name, before) and path.stat().st_size <= _MAX_SHOWN_INPUT:
                data = path.read_bytes()
                if b"\x00" not in data:
                    shown[name] = data.decode("utf-8", errors="replace")
        except OSError:
            continue
    return shown


def _refine_phase(
    phase: Phase,
    executor: Executor,
    run_critic: _RunCriticLike,
    policy: RefinementPolicy,
    ctx: RefinementContext,
) -> Dict[str, Any]:
    """Run one phase to convergence: run → assess → fix → re-run.

    The per-phase primitive shared by sequential steps and fan-out members:
    runs the executor, assesses the output, and — when the policy says to
    refine — applies the critic's whole-file fixes and re-runs, up to the
    context's cycle budget. The pre-run gate is *not* applied here; the caller
    gates the campaign's first phase once. Appends one history entry per cycle.

    Returns:
        A phase record: ``phase``, ``status`` (``"success"``, ``"stopped"``,
        ``"aborted"``, ``"exhausted"``, or ``"unassessed"`` when the critic gave
        no verdict), ``cycles`` (runs made), ``verdict``, and ``run_status``.
    """
    # ``deck`` is every file of the phase as on disk after the run, what the
    # critic sees; ``inputs`` is what the next run WRITES -- all of it first, then
    # only the fix, so a file the run or its setup step changed in place stays.
    inputs = phase.input_files
    completed: List[str] = []
    deck: Dict[str, str] = dict(phase.input_files or {})
    ctx.cycle = 0
    ctx.submitted, ctx.tried = {}, []
    ctx.repeated = False
    ctx.complete = lambda f: _complete_inputs(f, phase, ctx, quiet=True)
    runs = 0
    last_verdict: Dict[str, Any] = {}
    phase_status = "failed"
    violations = None          # the final cycle's health violations (if any)
    gate_unchecked = False     # gated but no observable could be read

    while ctx.cycle < ctx.max_cycles:
        names = {**deck, **(inputs or {})}
        before = _file_stamps(phase.run_dir, names)
        result, violations, inputs, checked = _run_phase_health_gated(
            inputs, phase, executor, ctx, allow_retry=True)
        runs += 1
        deck = _on_disk({**deck, **(inputs or {})}, result.get("output_dir", phase.run_dir), before)
        ctx.submitted = {**ctx.submitted, **(inputs or {})}
        ctx.deck = deck
        ctx.tried.append((ctx.submitted, deck))
        gate_unchecked = checked is False

        if result.get("status") == "error":
            # Could not launch — still assess (the critic reads the persisted
            # stderr) so a fix can be proposed.
            logger.warning(
                "Executor could not launch phase %s: %s",
                phase.name, result.get("error"),
            )

        # The health gate informs the critic rather than replacing it: a physical
        # violation is handed over as POST-run physical-sanity evidence (the run
        # finished cleanly but is non-physical — fix the deck, do not add
        # outputs), and the run is deterministically held below "acceptable" so a
        # fail-open verdict cannot wave a measured-non-physical run through. The
        # normal repair loop then drives the fix + re-run; only on exhaustion
        # does the phase fail.
        # Pass physical evidence only when there is a violation, so a critic that
        # predates the `physical_findings` argument is unaffected on clean runs.
        extra = {"physical_findings": [v.reason for v in violations]} if violations else {}
        verdict = _assess(
            run_critic, phase.name,
            output_dir=result.get("output_dir", phase.run_dir),
            research_goal=_phase_goal(ctx, phase),
            skill=ctx.skill,
            domain=ctx.domain,
            input_files=deck,
            **extra,
        )
        if violations:
            # The measured violation is the ground truth: it overrides a
            # fail-open verdict (held below "acceptable"). It names the cause
            # only when the critic did not diagnose a more specific, differently
            # routed one — a `structure` or `force_field` call made alongside the
            # violation is kept so the campaign still routes it correctly.
            forced = {**verdict, "verdict": "needs_fixes"}
            if forced.get("failure_class") not in ("structure", "force_field"):
                forced["failure_class"] = "health_gate"
            verdict = forced
        verdict = _hold_failed_run(verdict, result, phase.name)
        last_verdict = verdict
        ctx.record(phase, result, verdict)

        decision = policy.after_run(result, verdict, ctx)
        if decision == CycleDecision.STOP:
            phase_status = _end_status(verdict)
            break

        fixes = verdict.get("suggested_fixes")
        if not fixes:
            phase_status = _end_status(verdict)
            break

        approved = policy.approve_change(fixes, verdict, ctx)
        if approved is None:
            phase_status = "aborted"
            break
        inputs = _complete_inputs(approved, phase, ctx, completed)
        ctx.cycle += 1
    else:
        # Budget spent: an acceptable last verdict stands (the critic wanted to
        # polish it further), otherwise the phase ran out.
        phase_status = "success" if _is_acceptable(last_verdict) else "exhausted"

    rec = {
        "phase": phase.name,
        "status": phase_status,
        "cycles": runs,
        "verdict": last_verdict.get("verdict"),
        "run_status": last_verdict.get("run_status"),
        "failure_class": last_verdict.get("failure_class"),
    }
    if phase_status == UNASSESSED:
        rec["error"] = last_verdict.get("error") or "the critic gave no usable verdict"
    if last_verdict.get("engine_failure"):
        rec["engine_failure"] = last_verdict["engine_failure"]
    if completed:
        rec["completed_inputs"] = completed
    # A phase that ended unresolved on a measured non-physical value carries its
    # reasons; it is labelled health_gate unless the critic named a more specific
    # cause (structure / force_field) with its own campaign routing.
    if phase_status != "success" and violations:
        if rec.get("failure_class") not in ("structure", "force_field"):
            rec["failure_class"] = "health_gate"
        rec["health_violations"] = [v.reason for v in violations]
    # The gate was enabled but couldn't read its observable — record that the
    # pass was unvouched (the deck may not log it / unsupported units / no log).
    if gate_unchecked:
        rec["health_checked"] = False
    return rec


def _run_once_phase(
    phase: Phase,
    executor: Executor,
    run_critic: _RunCriticLike,
    ctx: RefinementContext,
) -> Dict[str, Any]:
    """Run a combine phase exactly once and assess it, with no refine loop.

    The combine stage post-processes a prior fan-out's outputs (e.g. assembling
    a free-energy profile from umbrella windows), so re-running it with a fix is
    not the right recovery — it is judged once, not iterated. The health gate
    still applies (a cleanly-finished but non-physical aggregation is caught),
    but without a retry, since re-running an aggregation cannot change its input.
    """
    result, violations, _, checked = _run_phase_health_gated(
        phase.input_files, phase, executor, ctx, allow_retry=False)
    if violations:
        ctx.record(phase, result, {
            "run_status": "failed", "verdict": "needs_fixes",
            "failure_class": "health_gate",
        })
        return _health_failure_record(phase, 1, violations)
    if result.get("status") == "error":
        logger.warning(
            "Executor could not launch combine phase %s: %s",
            phase.name, result.get("error"),
        )
    verdict = _assess(
        run_critic, phase.name,
        output_dir=result.get("output_dir", phase.run_dir),
        research_goal=_phase_goal(ctx, phase),
        skill=ctx.skill,
        domain=ctx.domain,
        input_files=phase.input_files,
    )
    verdict = _hold_failed_run(verdict, result, phase.name)
    ctx.record(phase, result, verdict)
    rec = {
        "phase": phase.name,
        "status": _end_status(verdict),
        "cycles": 1,
        "verdict": verdict.get("verdict"),
        "run_status": verdict.get("run_status"),
    }
    if rec["status"] == UNASSESSED:
        rec["error"] = verdict.get("error") or "the critic gave no usable verdict"
    if verdict.get("engine_failure"):
        rec["engine_failure"] = verdict["engine_failure"]
    if checked is False:
        rec["health_checked"] = False
    return rec


_MAX_DRYRUN_CYCLES = 5


def _resolve_skill_callable(skill: Optional[str], domain: Optional[str],
                            fn_name: str):
    """Return a named callable from the active skill's module, or None.

    Engine-neutral: imports the skill bundle by convention
    (``scilink.skills.{domain}.{skill}.{skill}``) and looks up ``fn_name``.
    No engine names appear here — an engine that does not provide the callable
    simply yields None.
    """
    if not (skill and domain):
        return None
    import importlib
    try:
        mod = importlib.import_module(f"scilink.skills.{domain}.{skill}.{skill}")
    except Exception:
        return None
    fn = getattr(mod, fn_name, None)
    return fn if callable(fn) else None


# ──────────────────────────────────────────────────────────────────────────
# Health gate — catch a run that completes in a non-physical state
# ──────────────────────────────────────────────────────────────────────────

def _health_specs(skill: Optional[str], domain: Optional[str]) -> List[Dict[str, Any]]:
    """Return the active skill's ``health:`` frontmatter bands, or ``[]``.

    Engine-neutral and best-effort: an engine whose skill declares no ``health:``
    block (or that cannot be loaded) yields an empty list, which leaves the gate
    disabled for that engine — exactly like the convergence / dry-run hooks.
    """
    if not (skill and domain):
        return []
    try:
        from ...skills.loader import load_skill
        meta = load_skill(skill, domain=domain).get("meta") or {}
        specs = meta.get("health") or []
        return specs if isinstance(specs, list) else []
    except Exception as e:  # best-effort: a bad frontmatter never breaks a run
        logger.debug("could not load health specs for %s/%s: %s", domain, skill, e)
        return []


def _read_health_observations(output_dir: str, specs, reader, since=None) -> Dict[str, Any]:
    """Call the per-engine reader hook once per declared observable.

    ``since`` is the wall-clock time just before the run; a reader that accepts
    it should ignore output older than it (a stale log from an earlier phase in
    a shared run directory). Never raises: a reader that fails on one observable
    contributes ``None``, which the pure comparator skips."""
    from .health import observable_names
    obs: Dict[str, Any] = {}
    for name in observable_names(specs):
        try:
            try:
                obs[name] = reader(output_dir=output_dir, observable=name, since=since)
            except TypeError:
                # reader predates the `since` argument — call the old way
                obs[name] = reader(output_dir=output_dir, observable=name)
        except Exception as e:
            logger.debug("health reader failed for %s in %s: %s",
                         name, output_dir, e)
            obs[name] = None
    return obs


def _merge_health_bounds(frontmatter, derived):
    """Per-observable override of frontmatter bands by model-derived bands.
    Derived wins where present; frontmatter observables with no derived band are kept;
    derived observables absent from frontmatter are added. Both are raw spec dicts, so
    parse_health_specs validates them identically.

    Each surviving spec is tagged with its ``source`` (``"frontmatter"`` /
    ``"derived"``) so a violation can say whether the BAND or the RUN is suspect
    (an existing ``source`` is preserved). The no-derived fast path returns the
    frontmatter list unchanged — the default-OFF gate is byte-identical and
    ``parse_health_specs`` defaults an untagged spec to ``"frontmatter"``."""
    if not derived:
        return frontmatter
    by_obs = {}
    for d in frontmatter:
        if isinstance(d, dict) and d.get("observable"):
            by_obs[d["observable"]] = {**d, "source": d.get("source", "frontmatter")}
    for d in derived:
        if isinstance(d, dict) and d.get("observable"):
            by_obs[d["observable"]] = {**d, "source": d.get("source", "derived")}
    return list(by_obs.values())


def _resolve_health(ctx: RefinementContext):
    """Resolve ``(specs, reader, perturb)`` for the active skill, once per context.

    Skill and domain are fixed for the life of a ``RefinementContext``, so the
    skill markdown is loaded and the hooks resolved a single time and cached on
    the context — not re-parsed per phase × cycle × health-retry × member.

    Precedence: frontmatter is the fallback; a system-aware derived band for the
    same observable (``ctx.health_bounds``) replaces it. The merge is applied
    BEFORE reader/perturb resolution so a derived-only band on an engine with no
    frontmatter ``health:`` block still resolves a reader (this ordering is
    load-bearing).
    """
    cached = getattr(ctx, "_health_cache", None)
    if cached is not None:
        return cached
    specs = _health_specs(ctx.skill, ctx.domain)
    specs = _merge_health_bounds(specs, getattr(ctx, "health_bounds", None))
    reader = (_resolve_skill_callable(ctx.skill, ctx.domain, "read_health_observable")
              if specs else None)
    perturb = (_resolve_skill_callable(ctx.skill, ctx.domain, "perturb_for_retry")
               if specs else None)
    resolved = (specs, reader, perturb)
    try:
        ctx._health_cache = resolved
    except Exception:
        pass
    return resolved


def _run_phase_health_gated(
    inputs: Dict[str, str],
    phase: Phase,
    executor: Executor,
    ctx: RefinementContext,
    allow_retry: bool = True,
):
    """Execute a phase and gate a *cleanly finished* run on physical sanity.

    Runs the executor. The gate judges only a run that actually completed with
    ``returncode == 0``: a non-zero exit (or a launch error) is a crash, not a
    non-physical result, so it is handed to the critic to diagnose rather than
    mislabeled. On a clean run whose declared ``health:`` observable is out of
    band, the inputs are re-run — first perturbed through the engine's optional
    ``perturb_for_retry`` hook (e.g. a fresh velocity seed) — up to
    ``ctx.max_health_retries`` times, then the violation is returned. Without a
    perturb hook, re-running the identical deck cannot help, so the gate does
    not retry (the violation goes to the critic, which may propose a deck fix).

    Returns ``(result, violations, run_inputs, checked)`` where ``violations`` is:

    * ``None`` — not gated (no ``health:`` block / no reader hook, a launch
      error, or a non-zero return code);
    * ``[]`` — the run passed the gate (or the gate could not read a value);
    * a non-empty list of :class:`~scilink.agents.sim_agents.health.HealthViolation`
      — a clean run that is physically out of band and retries could not rescue.

    ``checked`` is a tri-state: ``None`` when the gate did not apply, ``True``
    when it read at least one declared observable and actually judged the run,
    and ``False`` when it was gated but every declared observable read ``None``
    (the deck did not log it, an unsupported unit system, a stale log) — a pass
    that the gate could not actually vouch for, so the caller can record it.

    ``run_inputs`` is the deck that actually produced ``result`` (it differs from
    the argument only when a perturb retry changed it), so the caller hands the
    critic the inputs the run was really made from.
    """
    from .health import evaluate_health
    specs, reader, perturb_hook = _resolve_health(ctx)
    gate_on = bool(specs) and reader is not None
    perturb = perturb_hook if (gate_on and allow_retry) else None
    retries = (max(0, ctx.max_health_retries)
               if (allow_retry and perturb is not None) else 0)

    attempt = 0
    while True:
        since = time.time()
        result = executor.run(inputs, phase.run_command, phase.run_dir)
        # Only a clean completion is a candidate for the physical-sanity gate.
        rc = result.get("returncode")
        if (not gate_on or result.get("status") == "error"
                or (rc is not None and rc != 0)):
            return result, None, inputs, None

        out_dir = result.get("output_dir", phase.run_dir)
        obs = _read_health_observations(out_dir, specs, reader, since=since)
        checked = any(v is not None for v in obs.values())
        violations = evaluate_health(obs, specs)
        if not violations:
            if not checked:
                logger.info(
                    "health gate skipped on phase %s: no declared observable "
                    "could be read (not logged, unsupported units, or no log)",
                    phase.name)
            return result, [], inputs, checked

        reasons = "; ".join(v.reason for v in violations)
        if attempt >= retries:
            logger.warning(
                "health gate tripped on phase %s after %d attempt(s): %s",
                phase.name, attempt + 1, reasons)
            return result, violations, inputs, True

        attempt += 1
        logger.warning(
            "health gate tripped on phase %s (%s); retry %d/%d",
            phase.name, reasons, attempt, retries)
        if perturb is not None:
            try:
                new_inputs = perturb(input_files=inputs, attempt=attempt)
                if isinstance(new_inputs, dict) and new_inputs:
                    inputs = new_inputs
            except Exception as e:
                logger.debug("perturb_for_retry failed on %s: %s", phase.name, e)


def _health_failure_record(phase: Phase, cycles: int, violations) -> Dict[str, Any]:
    """The phase record for a run that failed the health gate."""
    return {
        "phase": phase.name,
        "status": "failed",
        "cycles": cycles,
        "verdict": "needs_fixes",
        "run_status": "failed",
        "failure_class": "health_gate",
        "health_violations": [v.reason for v in violations],
    }


def _stage_dry_dir(run_dir: str, dry_dir: str, entry: str) -> None:
    """Recreate ``dry_dir`` with the run's dependency files linked from
    ``run_dir`` — everything except the deck itself and subdirs.

    Symlinks the dependencies rather than copying them: the dry run only reads
    the inputs (the deck is written fresh into ``dry_dir``), so re-copying large
    inputs — e.g. a serialized force-field system — every gate cycle is wasted
    I/O. Engine-neutral: it never inspects filenames, so it makes no assumption
    about which files an engine reads. Falls back to a copy if the filesystem
    refuses the link."""
    if os.path.isdir(dry_dir):
        shutil.rmtree(dry_dir)
    os.makedirs(dry_dir, exist_ok=True)
    for name in os.listdir(run_dir):
        src = os.path.abspath(os.path.join(run_dir, name))
        if name == entry or not os.path.isfile(src):
            continue
        dst = os.path.join(dry_dir, name)
        try:
            os.symlink(src, dst)
        except OSError:
            shutil.copy2(src, dst)


def _dry_run_gate(
    phase: Phase,
    executor: Executor,
    run_critic: _RunCriticLike,
    ctx: RefinementContext,
    max_cycles: int = _MAX_DRYRUN_CYCLES,
) -> Optional[Dict[str, Any]]:
    """Cheap setup-validation pre-flight before the expensive production run.

    Runs a trimmed "dry-run" twin of the deck (engine setup only — see the
    skill's ``prepare_dry_run``) and, while it fails to even start, fixes the
    setup on the REAL deck until it does. This catches syntax/setup errors
    (style/coeff mismatches, command ordering, kspace-vs-triclinic) in seconds
    on the node, instead of one-per-expensive-run.

    Engine-neutral: the active skill supplies ``prepare_dry_run``; an engine
    without it (e.g. VASP, whose single SCF step is not cheap) skips the gate.
    **Fail-open** — any internal error returns without touching the deck, so the
    gate never blocks a run it could not validate.

    The twin runs only to PRODUCE the engine's authoritative error; the critic
    assesses and fixes against the REAL deck (placed in the judged directory), so
    ``suggested_fixes`` patch the full deck — preserving run lengths and fixing
    only setup — rather than the trimmed twin.

    Returns a record dict, or None when the gate is skipped.
    """
    prepare = _resolve_skill_callable(ctx.skill, ctx.domain, "prepare_dry_run")
    if prepare is None:
        return None
    entry = phase.entry_file
    if not entry or entry not in (phase.input_files or {}):
        return None
    try:
        return _run_dry_run_gate(phase, executor, run_critic, ctx, prepare,
                                 entry, max_cycles)
    except Exception as e:  # fail-open: never block a run we cannot validate
        logger.warning("Dry-run gate skipped (internal error): %s", e)
        return {"status": "skipped", "reason": f"gate error: {e}"}


def _run_dry_run_gate(phase, executor, run_critic, ctx, prepare, entry,
                      max_cycles) -> Dict[str, Any]:
    dry_dir = os.path.join(phase.run_dir, "_dryrun")
    history: List[Dict[str, Any]] = []
    prev_det: List[str] = []          # deterministic findings carried to next cycle
    for cycle in range(max_cycles):
        real_deck = phase.input_files[entry]
        twin = prepare(real_deck)
        # Stage deps (e.g. the data file) and run the trimmed twin to surface the
        # engine's setup error.
        _stage_dry_dir(phase.run_dir, dry_dir, entry)
        result = executor.run({entry: twin}, phase.run_command, dry_dir)
        out_dir = result.get("output_dir", dry_dir)
        # Put the REAL deck where the critic judges, so a fix patches the full
        # deck (run lengths preserved), not the run-0 twin.
        with open(os.path.join(out_dir, entry), "w", encoding="utf-8") as fh:
            fh.write(real_deck)
        # Coverage is a static (goal, deck) check independent of setup success:
        # the trimmed twin never exercises observables, so a deck that starts
        # cleanly but omits a required output still fails the gate and is fixed.
        # The coverage decision is stochastic; ctx.coverage_votes>1 majority-votes
        # it to damp the sampling variance (single call when <=1).
        verdict = majority_coverage(
            run_critic, getattr(ctx, "coverage_votes", 1),
            output_dir=out_dir, research_goal=ctx.research_goal,
            skill=ctx.skill, domain=ctx.domain,
            input_files={entry: real_deck},
            required_observables=getattr(ctx, "required_observables", None),
            deterministic_findings=prev_det,
        )
        run_status = verdict.get("run_status")
        # Deterministic layer: where the engine provides a detection tool, check
        # exact signal presence + sampling adequacy (tier 2 — which the LLM layer
        # treats as never-blocking). Block on the UNION: either layer flags.
        det_blocking = _deterministic_coverage(ctx, real_deck)
        prev_det = det_blocking          # next cycle's LLM fixer sees these
        missing = list(verdict.get("missing_observables") or []) + det_blocking
        history.append({"cycle": cycle, "run_status": run_status,
                        "missing_observables": missing,
                        "deterministic_blocking": det_blocking,
                        "coverage_vote": verdict.get("coverage_vote")})
        if run_status == "succeeded" and not missing:
            return {"status": "passed", "cycles": cycle + 1, "history": history}
        deck_fix = _select_deck_fix(verdict.get("suggested_fixes"), entry, real_deck)
        if not deck_fix:
            return {"status": "unfixed", "cycles": cycle + 1, "history": history}
        phase.input_files[entry] = deck_fix
    return {"status": "exhausted", "cycles": max_cycles, "history": history}


def _deterministic_coverage(ctx, deck: str) -> List[str]:
    """Deterministic observable-coverage layer: exact signal presence + cadence.

    Runs the engine-neutral contradiction checkers over the declared observables,
    delegating engine-specific detection to the active engine's conventional
    ``detect_signal_logging`` skill tool (resolved from the active skill bundle;
    absent for an engine that provides none). Returns blocking messages, empty
    when no observables are declared, no engine detector exists, or all are
    satisfied. Fail-open: any error yields no block, leaving the LLM coverage
    layer authoritative.
    """
    reqs = getattr(ctx, "required_observables", None)
    engine = getattr(ctx, "engine", None)
    if not reqs or not engine:
        return []
    try:
        from .contradictions import check_requirements
        detector = None
        try:
            from ...skills._shared._registry import get_tool_function
            detector = get_tool_function(
                "detect_signal_logging", active_skills=[engine])
        except LookupError:
            detector = None
        contradictions = check_requirements(
            reqs,
            artifacts={"deck": deck, "signal_detector": detector},
            active_skills=[engine],
        )
        return [c.message for c in contradictions]
    except Exception as e:
        logger.warning("Deterministic coverage layer skipped: %s", e)
        return []


def majority_coverage(run_critic, n_votes: int, **assess_kwargs):
    """Aggregate the observable-coverage BLOCKING decision over repeated calls.

    The coverage judgment is stochastic — a single call catches the clear cases
    reliably but waffles on borderline ones. This runs
    ``run_critic.assess(check_observables=True, **assess_kwargs)`` ``n_votes``
    times and blocks only on a strict majority, damping the sampling variance
    (it cannot correct a systematic bias — a wrongly-confident majority stays
    wrong). ``n_votes <= 1`` is a single pass-through (no behavior change).

    Returns one verdict dict: a representative blocking vote when the majority
    blocks (``missing_observables`` / ``suggested_fixes`` intact), else a
    non-blocking vote with ``missing_observables`` cleared. A ``coverage_vote``
    summary ``{n_votes, n_blocked, agreement, split}`` is added — ``split`` marks
    disagreement, the case a human-in-the-loop policy should escalate.
    """
    assess_kwargs.setdefault("check_observables", True)
    n = max(1, int(n_votes))
    verdicts = [run_critic.assess(**assess_kwargs) for _ in range(n)]
    blocked = [bool(v.get("missing_observables")) for v in verdicts]
    n_blocked = sum(blocked)
    if n_blocked * 2 > n:                       # strict majority blocks
        rep = dict(next(v for v, b in zip(verdicts, blocked) if b))
    else:
        rep = dict(next((v for v, b in zip(verdicts, blocked) if not b),
                        verdicts[0]))
        rep["missing_observables"] = []
    rep["coverage_vote"] = {
        "n_votes": n, "n_blocked": n_blocked,
        "agreement": max(n_blocked, n - n_blocked) / n,
        "split": 0 < n_blocked < n,
    }
    return rep


def _select_deck_fix(fixes, entry: str, real_deck: str):
    """Pick the corrected entry deck from a critic's ``suggested_fixes``.

    Prefers a fix keyed by the entry filename. As a backstop for a critic
    that keyed a full rewrite under a near-miss name (e.g. ``run.lammps`` ->
    ``run.lammps_header_patch``), accepts a mis-keyed fix only when it is a
    COMPLETE file — at least as long as the current deck. A short header or
    patch fragment is rejected (applying it would drop the run commands),
    leaving the gate to report ``unfixed``. Length is the only engine-neutral
    signal available at this layer.
    """
    if not isinstance(fixes, dict):
        return None
    direct = fixes.get(entry)
    if direct:
        return direct
    candidates = [
        v for k, v in fixes.items()
        if k != entry and isinstance(v, str) and len(v) >= len(real_deck)
    ]
    return max(candidates, key=len) if candidates else None


def _member_context(ctx: RefinementContext) -> RefinementContext:
    """A fresh refinement context for one fan-out member.

    Shares the campaign's configuration (goal, routing, budget, autonomy,
    required observables, interaction handle) but starts its own ``cycle`` and
    a new ``history`` list, so each member's cycle budget and stall check are
    independent of its siblings'. The caller merges the per-member histories
    back into the shared context in member order after the stage settles.
    """
    return replace(ctx, cycle=0, history=[])


def single_entry(input_files: Any, entry_file: Optional[str] = None) -> str:
    """The file a run executes: the declared ``entry_file``, else the only
    input file, else ``""`` (an empty ``entry_file`` counts as undeclared)."""
    if entry_file:
        return entry_file
    if isinstance(input_files, dict) and len(input_files) == 1:
        return next(iter(input_files))
    return ""


# Per-phase stdout copies live in a subfolder of the run directory, where the
# engine readers (which list the run directory's own files) never see them.
PHASE_LOG_DIR = "phase_logs"


def _file_stamps(run_dir: str, names) -> Dict[str, Optional[tuple]]:
    """``{name: (mtime_ns, size)}`` (None when absent) for files in a run
    folder. Taken just before a phase runs, it tells which files the phase then
    wrote by comparing each file with ITSELF: no clocks are compared, so a
    cluster node's clock lagging the submitting host's cannot misjudge it."""
    out: Dict[str, Optional[tuple]] = {}
    for name in names:
        try:
            st = (Path(run_dir) / name).stat()
            out[name] = (st.st_mtime_ns, st.st_size)
        except OSError:
            out[name] = None
    return out


def _written_since(run_dir: str, name: str, before: Optional[Dict[str, Optional[tuple]]]) -> bool:
    """Whether ``name`` exists and changed since the ``before`` stamps (a file
    with no recorded stamp counts as changed)."""
    now = _file_stamps(run_dir, [name])[name]
    if now is None:
        return False
    return before is None or before.get(name) is None or before[name] != now


def _shared_run_dirs(stages: List["Stage"]) -> set:
    """Run directories that more than one sequential phase of the campaign
    uses: a legacy multi-phase stage, or staged steps that are each their own
    one-phase stage in the same directory."""
    counts: Dict[str, int] = {}
    for stage in stages:
        if stage.parallel or stage.kind == "combine":
            continue
        for ph in stage.phases:
            counts[ph.run_dir] = counts.get(ph.run_dir, 0) + 1
    return {d for d, n in counts.items() if n > 1}


def _keep_phase_log(phase: Phase, index: int,
                    before: Optional[Dict[str, Optional[tuple]]] = None) -> None:
    """Copy a phase's stdout log to ``phase_logs/<NN>_<phase>.run_stdout.log``,
    and each of its ``keep_outputs`` to ``phase_logs/<NN>_<phase>.<name>``.

    Phases that share a run directory each rewrite ``run_stdout.log``, so
    without a copy only the last phase's output is left (for an engine like
    NWChem, stdout is the whole output; for VASP, OUTCAR). The executor clears
    ``run_stdout.log`` before each run, so a phase that produced no output
    leaves nothing to copy. Other outputs are not cleared: one is kept only if
    it changed since ``before`` (its stamps just before the phase ran), so an
    earlier phase's file is never filed under this one.
    """
    names = [LocalExecutor.STDOUT_FILE] + [n for n in phase.keep_outputs
                                           if n != LocalExecutor.STDOUT_FILE]
    for name in names:
        src = Path(phase.run_dir) / name
        if not src.is_file():
            continue
        if name != LocalExecutor.STDOUT_FILE and not _written_since(
                phase.run_dir, name, before):
            continue
        dst = (Path(phase.run_dir) / PHASE_LOG_DIR
               / f"{index:02d}_{Path(phase.name).name}.{name}")
        try:
            dst.parent.mkdir(exist_ok=True)
            shutil.copyfile(src, dst)
        except OSError as e:
            logger.warning("could not keep %s of phase %s: %s", name, phase.name, e)


def _carry_into(phase: Phase,
                before_previous: Optional[Dict[str, Optional[tuple]]]) -> Optional[str]:
    """Fill ``phase.input_files`` from the files the previous sequential phase
    wrote (``phase.carry``). Returns why it could not, or None.

    A source must exist, be non-empty, and have CHANGED since
    ``before_previous`` (its stamps just before the previous phase ran): an
    unchanged file was not written by that phase -- it is left from an even
    earlier phase, or from an earlier attempt in the same (reused) folder.
    """
    for dest, src_name in (phase.carry or {}).items():
        if dest == src_name:      # already in place in the shared folder
            continue
        src = Path(phase.run_dir) / src_name
        if not src.is_file() or src.stat().st_size == 0:
            return f"the previous phase wrote no {src_name} for {dest}"
        if not _written_since(phase.run_dir, src_name, before_previous):
            return (f"{src_name} was not rewritten by the previous phase (stale) "
                    f"-- not carried into {dest}")
        # A new dict: the phase shares its input_files with the generation
        # result, which must keep showing what was generated.
        phase.input_files = {**phase.input_files,
                             dest: src.read_text(encoding="utf-8", errors="replace")}
    return None


def _propagate_fixes(prev: Phase, nxt: Phase, ctx: "RefinementContext") -> Optional[str]:
    """Carry the critic's fixes to ``prev`` into ``nxt`` (all phases are generated
    up front, so a fix to the relaxation would otherwise not reach the property
    run). The engine skill's ``carry_phase_fixes`` hook decides what is shared;
    without one the change is only reported. Returns a note, or None."""
    ran = {}
    for name in prev.input_files or {}:
        p = Path(prev.run_dir) / name
        if p.is_file():
            ran[name] = p.read_text(encoding="utf-8", errors="replace")
    changed = sorted(n for n in ran if ran[n] != (prev.input_files or {}).get(n))
    if not changed:
        return None
    hook = None
    if ctx.skill:
        try:
            from ...skills._shared._registry import get_tool_function
            hook = get_tool_function("carry_phase_fixes", active_skills=[ctx.skill])
        except Exception:
            hook = None
    if hook is None:
        return (f"{prev.name} was changed during refinement ({', '.join(changed)}); "
                f"{nxt.name} runs its generated deck")
    try:
        out = hook(generated=dict(prev.input_files or {}), ran=ran,
                   next_inputs=dict(nxt.input_files or {}))
    except Exception as e:
        logger.warning("carry_phase_fixes failed for %s -> %s: %s", prev.name, nxt.name, e)
        return f"{prev.name} was changed during refinement; carrying it to {nxt.name} failed: {e}"
    nxt.input_files = dict(out.get("input_files") or nxt.input_files)
    carried, kept = out.get("carried") or [], out.get("kept") or []
    note = (f"{prev.name} -> {nxt.name}: carried {', '.join(carried)}" if carried
            else f"{prev.name} was changed during refinement; nothing shared with {nxt.name}")
    return note + (f"; not carried: {', '.join(kept)}" if kept else "")


def _set_aside_outputs(prev: Phase, nxt: Phase, index: int,
                       before_prev: Optional[Dict[str, Optional[tuple]]] = None) -> None:
    """Before ``nxt`` runs in the folder ``prev`` used, move ``prev``'s kept
    outputs (not its input files) into ``phase_logs/`` (deleted when
    the copy is already there). Otherwise a run that writes nothing leaves the
    previous phase's OUTCAR / vasprun.xml to be judged as its own. Files outside
    ``keep_outputs`` (CHGCAR, WAVECAR) stay for later phases to read. A file
    ``prev`` did not write (unchanged since ``before_prev``) is older still and
    is deleted, never filed under ``prev``."""
    for name in prev.keep_outputs:
        # inputs stay: a later phase that leaves out e.g. KPOINTS runs on the one in
        # place, as before; only results can be mistaken for the next phase's own
        if (name in (nxt.input_files or {}) or name in (prev.input_files or {})
                or name == LocalExecutor.STDOUT_FILE):
            continue
        src = Path(prev.run_dir) / name
        if not src.is_file():
            continue
        dst = Path(prev.run_dir) / PHASE_LOG_DIR / f"{index:02d}_{Path(prev.name).name}.{name}"
        try:
            if dst.is_file() or not _written_since(prev.run_dir, name, before_prev):
                src.unlink()
            else:
                dst.parent.mkdir(exist_ok=True)
                shutil.move(str(src), str(dst))
        except OSError as e:
            logger.warning("could not set aside %s of phase %s: %s", name, prev.name, e)


def _complete_inputs(inputs: Optional[Dict[str, str]], phase: Phase,
                     ctx: "RefinementContext", added: Optional[List[str]] = None,
                     quiet: bool = False) -> Optional[Dict[str, str]]:
    """Let the engine skill fill in what a deck needs and can be computed exactly
    (VASP: the dipole centre) on a deck the critic or validator changed, as
    generation does. Each addition is appended to ``added`` (it is made after any
    approval, so it is recorded on the result). Never raises; a skill without the
    hook changes nothing."""
    if not inputs or not ctx.skill:
        return inputs
    try:
        from ...skills._shared._registry import get_tool_function
        complete = get_tool_function("complete_inputs", active_skills=[ctx.skill])
    except Exception:
        return inputs
    try:
        structure = None
        on_disk = Path(phase.run_dir) / "POSCAR"
        if "POSCAR" not in inputs:
            structure = ((phase.input_files or {}).get("POSCAR")
                         or (on_disk.read_text(encoding="utf-8", errors="replace")
                             if on_disk.is_file() else None))
        done, new = complete(input_files=dict(inputs), structure=structure)
        for a in ([] if quiet else new):
            logger.warning("%s: %s", phase.name, a)
            if added is not None:
                added.append(f"{phase.name}: {a}")
        return done
    except Exception as e:
        logger.warning("completing the inputs of %s failed: %s", phase.name, e)
        return inputs


def run_campaign(
    stages: List[Stage],
    executor: Executor,
    run_critic: _RunCriticLike,
    policy: RefinementPolicy,
    ctx: RefinementContext,
    pre_run_verdict: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Drive a staged MD campaign of sequential and parallel phases.

    Generalizes the single-chain refinement loop to the shapes a real MD study
    needs: sequential steps (optimization → equilibration → production, chained
    through restart files), a parallel fan-out (independent runs differing only
    in their inputs — a temperature sweep or umbrella-sampling windows), and an
    optional combine step that post-processes a fan-out's outputs. Each phase
    is still refined by the same run → assess → fix loop; fan-out members are
    refined independently, so one member's failure does not abort its siblings.

    Stages run in order; a stage that does not succeed stops the campaign
    (later stages depend on its output). Whether a fan-out's members actually
    run concurrently is the executor's concern — the campaign only expresses
    that they are independent. The pre-run gate runs once on the first phase's
    inputs, reusing ``pre_run_verdict`` so no second validation call is made.

    Args:
        stages: Ordered stages to execute.
        executor: How to run a phase's inputs.
        run_critic: Post-run critic exposing ``assess(...)``.
        policy: Autonomy policy gating changes and continuation.
        ctx: Shared refinement state (goal, routing, budget, history).
        pre_run_verdict: Optional input-validator report for the pre-run gate.

    Returns:
        A dict with ``status`` (``"success"``, ``"aborted"``, ``"failed"``, or
        ``"unassessed"`` when a run's critic gave no verdict),
        ``stages`` (per-stage status + member records), ``phases`` (every phase
        record, flattened in execution order — back-compatible with the
        single-chain result), and the full ``history``.
    """
    runnable = [s for s in stages if s.phases]
    # Phase logs from an earlier attempt in a reused directory are not this
    # campaign's.
    for stage in runnable:
        if not stage.parallel and stage.kind != "combine":
            for rdir in {ph.run_dir for ph in stage.phases}:
                shutil.rmtree(Path(rdir) / PHASE_LOG_DIR, ignore_errors=True)
    shared_dirs = _shared_run_dirs(runnable)
    log_index: Dict[str, int] = {}
    # run folder -> file stamps taken just before its latest phase ran
    prev_before: Dict[str, Dict[str, Optional[tuple]]] = {}
    prev_phase: Dict[str, Phase] = {}    # run folder -> its last sequential phase
    # run folder -> {id(phase): the sequential phases after it in that folder}
    seq = [p for st in runnable if not st.parallel and st.kind != "combine" for p in st.phases]
    later_in_dir: Dict[str, Dict[int, List[Phase]]] = {}
    for i, p in enumerate(seq):
        later_in_dir.setdefault(p.run_dir, {})[id(p)] = [q for q in seq[i + 1:] if q.run_dir == p.run_dir]
    phase_notes: List[str] = []
    carry_failures: List[str] = []
    carry_sources = {src for st in runnable for p in st.phases
                     for src in (p.carry or {}).values()}
    # Baseline per folder, before anything runs: a carry phase with no earlier
    # phase in its folder still refuses a file left by an earlier attempt.
    for st in runnable:
        for p in st.phases:
            prev_before.setdefault(p.run_dir, _file_stamps(p.run_dir, carry_sources))
    if not runnable:
        return {"status": "failed", "error": "no phases to run",
                "stages": [], "phases": [], "history": ctx.history}

    # ── Pre-run gate (1): accept the first phase's inputs before any run ──
    first_phase = runnable[0].phases[0]
    gated = policy.approve_change(first_phase.input_files, pre_run_verdict, ctx)
    if gated is None:
        return {"status": "aborted", "reason": "pre-run inputs rejected",
                "stages": [], "phases": [], "history": ctx.history}
    gate_added: List[str] = []
    first_phase.input_files = _complete_inputs(gated, first_phase, ctx, gate_added)
    phase_notes.extend(gate_added)

    # ── Pre-run gate (2): cheap engine dry-run — converge the deck to a clean
    #    setup before the expensive run. Engine-neutral (skipped when the active
    #    skill provides no prepare_dry_run) and fail-open. Validates the first
    #    phase's setup, which staged phases share.
    dry_run_record = _dry_run_gate(first_phase, executor, run_critic, ctx)

    flat: List[Dict[str, Any]] = []
    stage_records: List[Dict[str, Any]] = []
    overall = "success"

    for stage in runnable:
        if stage.kind == "combine":
            rec = _run_once_phase(stage.phases[0], executor, run_critic, ctx)
            flat.append(rec)
            status = (rec["status"] if rec["status"] in ("success", UNASSESSED)
                      else "failed")
            stage_records.append({
                "name": stage.name, "parallel": False, "kind": "combine",
                "status": status, "members": [rec],
            })

        elif not stage.parallel:
            members: List[Dict[str, Any]] = []
            status = "success"
            for ph in stage.phases:
                if ph.carry:
                    why = _carry_into(ph, prev_before.get(ph.run_dir))
                    if why:
                        logger.warning("phase %s not run: %s", ph.name, why)
                        carry_failures.append(f"{ph.name}: {why}")
                        rec = {"phase": ph.name, "status": "failed", "cycles": 0,
                               "verdict": None, "run_status": "not_run",
                               "failure_class": "carry", "error": why}
                        flat.append(rec)
                        members.append(rec)
                        status = "failed"
                        break
                if ph.run_dir in shared_dirs and ph.run_dir in prev_phase:
                    _set_aside_outputs(prev_phase[ph.run_dir], ph, log_index.get(ph.run_dir, 0),
                                      prev_before.get(ph.run_dir))
                before = _file_stamps(ph.run_dir, carry_sources | set(ph.keep_outputs))
                rec = _refine_phase(ph, executor, run_critic, policy, ctx)
                prev_before[ph.run_dir] = before
                prev_phase[ph.run_dir] = ph
                # A critic fix to this phase reaches EVERY later phase in its folder
                # (relax -> scf -> bands: the bands run too), each judged by the hook
                # against what this phase was generated with.
                if rec.get("status") == "success":
                    for later in later_in_dir.get(ph.run_dir, {}).get(id(ph), []):
                        note = _propagate_fixes(ph, later, ctx)
                        if note:
                            phase_notes.append(note)
                if ph.run_dir in shared_dirs:
                    log_index[ph.run_dir] = log_index.get(ph.run_dir, 0) + 1
                    _keep_phase_log(ph, log_index[ph.run_dir], before=before)
                flat.append(rec)
                members.append(rec)
                if rec["status"] != "success":
                    status = (rec["status"] if rec["status"] in ("aborted", UNASSESSED)
                              else "failed")
                    break
            stage_records.append({
                "name": stage.name, "parallel": False, "kind": "run",
                "status": status, "members": members,
            })

        else:
            # Fan-out: every member is refined independently. A failing member
            # does not abort its siblings — collect them all, then judge the
            # stage against its success quorum.
            #
            # Each member refines in its OWN context (fresh cycle + history) so
            # a member's cycle budget and stall check are not entangled with its
            # siblings'; the histories are merged back into the shared context in
            # member order after the stage settles. With serial dispatch this is
            # identical to refining on the shared context (the members' records
            # already landed in that order), and it is the precondition for
            # dispatching members concurrently later (see #745).
            members = []
            n_success = 0
            any_aborted = False
            member_histories: List[List[Dict[str, Any]]] = []
            for ph in stage.phases:
                member_ctx = _member_context(ctx)
                rec = _refine_phase(ph, executor, run_critic, policy, member_ctx)
                member_histories.append(member_ctx.history)
                flat.append(rec)
                members.append(rec)
                if rec["status"] == "success":
                    n_success += 1
                elif rec["status"] == "aborted":
                    any_aborted = True
            for member_history in member_histories:
                ctx.history.extend(member_history)
            required = (stage.min_success if stage.min_success is not None
                        else len(stage.phases))
            if n_success >= required:
                status = "success"
            elif any_aborted and n_success == 0:
                status = "aborted"
            elif (n_success + sum(m["status"] == UNASSESSED for m in members)) >= required:
                status = UNASSESSED      # nothing but the missing verdicts is short
            else:
                status = "failed"
            stage_records.append({
                "name": stage.name, "parallel": True, "kind": "run",
                "status": status, "members": members,
                "n_success": n_success, "required": required,
            })

        if status != "success":
            overall = status if status in ("aborted", UNASSESSED) else "failed"
            break

    result = {"status": overall, "stages": stage_records, "phases": flat,
              "history": ctx.history}
    # Surface a structure-caused failure so the caller can regenerate the
    # structure rather than re-editing a deck that cannot fix a broken pack.
    if overall != "success" and any(
        p.get("failure_class") == "structure" for p in flat
    ):
        result["failure_class"] = "structure"
    # A force-field cause can arise on a run that CONVERGED (verdict "poor",
    # not a crash), so surface it regardless of overall status. Like structure,
    # the deck loop cannot fix it — it needs reparameterization upstream.
    elif any(p.get("failure_class") == "force_field" for p in flat):
        result["failure_class"] = "force_field"
    # A health-gate failure is a run that finished cleanly but non-physical (e.g.
    # a barostat-blown box) which the repair loop could not rescue. Surface it —
    # with the measured reasons — so the orchestrator can tell it apart from an
    # ordinary refinement failure and act on it.
    elif any(p.get("failure_class") == "health_gate" for p in flat):
        result["failure_class"] = "health_gate"
        result["health_violations"] = [
            r for p in flat if p.get("failure_class") == "health_gate"
            for r in p.get("health_violations", [])
        ]
    # A phase whose health gate could not read its observable passed WITHOUT a
    # physical-sanity check; surface that on the campaign result so the pipeline
    # (and the user) know the pass was unvouched — even when the run succeeded.
    if any(p.get("health_checked") is False for p in flat):
        result["health_checked"] = False
    # A phase that ended with its engine failing (crash, timeout, launch error)
    # names why, so a refinement failure is not left without a reason.
    engine_failures = [f"{p['phase']}: {p['engine_failure']}"
                       for p in flat if p.get("engine_failure")]
    if engine_failures:
        result["engine_failures"] = engine_failures
    unassessed = [f"{p['phase']}: {p.get('error')}" for p in flat if p.get("status") == UNASSESSED]
    if unassessed:
        result["unassessed"] = unassessed
    if dry_run_record is not None:
        result["dry_run"] = dry_run_record
    if carry_failures:     # a later phase that could not start says why
        result["carry_failures"] = carry_failures
    if phase_notes:
        result["phase_notes"] = phase_notes
    return result


def run_refinement(
    phases: List[Phase],
    executor: Executor,
    run_critic: _RunCriticLike,
    policy: RefinementPolicy,
    ctx: RefinementContext,
    pre_run_verdict: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Drive a single sequential phase chain to convergence.

    A thin wrapper over :func:`run_campaign` for the common single-chain case
    (one phase for DFT, a restart-chained optimization → equilibration →
    production for MD). Equivalent to one sequential stage; the result keeps
    the same ``status`` / ``phases`` / ``history`` shape it has always had.

    Args:
        phases: Ordered phases to execute (one for DFT, several for staged MD).
        executor: How to run a phase's inputs.
        run_critic: Post-run critic exposing ``assess(...)``.
        policy: Autonomy policy gating changes and continuation.
        ctx: Shared refinement state (goal, routing, budget, history).
        pre_run_verdict: Optional input-validator report for the pre-run gate.

    Returns:
        A dict with ``status``, ``phases`` (per-phase final verdict + cycles),
        and the full ``history``.
    """
    stage = Stage(name="run", phases=list(phases), parallel=False)
    return run_campaign([stage], executor, run_critic, policy, ctx,
                        pre_run_verdict)
