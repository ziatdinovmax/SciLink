"""Scale-agnostic deterministic simulation pipeline.

A single one-shot pipeline that turns a natural-language request into a
validated structure plus ready-to-run inputs, for any simulation scale.
One scale-agnostic entry point (``run_complete_workflow``) serves every
engine; the scale selects the foundation agent and the engine selects the
skill bundle.

The pipeline is deterministic — it runs a fixed step sequence rather than
letting an orchestration LLM choose steps — which is what makes its output
reproducible for benchmarking. The chat / LLM-driven path lives on
``SimulationOrchestratorAgent`` (``chat`` / ``run_task``); this is the
headless sequence both that orchestrator and analyze-mode call.

Steps:
    1. Structure   — StructurePipeline (scale-agnostic) builds and
                     validates the atomic structure.
    2. Inputs      — the routed scale's foundation agent generates inputs,
                     returning a normalized ``input_files`` map (engine
                     selected by ``software``; an optional named ``method``
                     selects a deterministic generation backend registered
                     in the engine's skill bundle).
    3. Validation  — InputValidator reviews the generated inputs (skill
                     guidance + deterministic syntax check + literature
                     grounding when an Edison Scientific key is present).

Adding a new scale (e.g. molecular DFT) is a new foundation agent plus a
skill bundle and one dispatch branch in ``_generate_inputs`` — no new
orchestrator class, and no hardcoded engine filenames anywhere.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


# Default engine per scale, used when the caller does not name one. Each
# scale's foundation agent resolves the engine to a skill bundle.
_DEFAULT_ENGINE = {
    "periodic_dft": "vasp",
    "molecular_qc": "nwchem",
    "molecular_dynamics": "lammps",
    # Retained only for the deprecated ``machine_learning_potentials`` scale
    # (issue #429): an MLIP is a potential source selected downstream of a
    # ``molecular_dynamics`` task, not a scale of its own.
    "machine_learning_potentials": "mace",
}


# Default structure class per scale, used when the caller does not specify one.
# For MD, ``condensed`` is the *liquids / solutions* default: a solvated box built
# and validated under the crystal rubric gets the wrong packing guidance and
# validation criteria (issue #474). It is only a default — since #432 the MD scale
# also absorbs crystalline solids, melts-from-crystal, and slab interfaces, and
# those must be built as ``crystal``; the caller (an LLM reading the
# ``structure_class`` description) sets it explicitly for those. Periodic DFT is
# crystalline; molecular QC is a finite molecule. Explicit callers always win
# (None sentinel). ``machine_learning_potentials`` is a deprecated MLIP-as-scale
# shim that this module treats as an MD task, so it shares MD's ``condensed``
# default deliberately (rather than falling through to ``crystal``); a crystalline
# MLIP-MD run passes ``structure_class="crystal"`` the same way classical MD does.
_SCALE_STRUCTURE_CLASS = {
    "periodic_dft": "crystal",
    "molecular_qc": "molecular",
    "molecular_dynamics": "condensed",
    "machine_learning_potentials": "condensed",
}


def _generate_classical_md_inputs(
    *, software, structure_file, request, output_dir, api_key, base_url,
    model_name, force_field_files, staged, required_observables,
) -> Dict[str, Any]:
    """Classical-force-field MD inputs via ``MDSimulationAgent``."""
    from .md_simulation_agent import MDSimulationAgent
    agent = MDSimulationAgent(
        working_dir=output_dir,
        api_key=api_key, base_url=base_url, model_name=model_name,
    )
    # Staged generation emits an optimization → equilibration → production
    # chain as a normalized sequential campaign; one-shot generation emits a
    # single phase (or a parallel sweep when the plan calls for one). Both
    # return the same normalized result shape the pipeline consumes.
    gen = (agent.generate_staged_simulation if staged
           else agent.generate_simulation)
    result = gen(
        structure_file=structure_file, research_goal=request, runner=software,
        force_field_files=force_field_files,
        required_observables=required_observables,
    )
    # Normalize the MD agent's single script_path into the common input_files
    # map so the pipeline stays engine-neutral downstream, and record the
    # entry script so the refinement loop knows what to run.
    script_path = result.get("script_path")
    if "input_files" not in result and script_path and Path(script_path).exists():
        result["input_files"] = {
            Path(script_path).name: Path(script_path).read_text()
        }
    if script_path:
        result["entry_file"] = Path(script_path).name
    result.setdefault("status", "success")
    return result


def _generate_mlip_inputs(
    *, backend, structure_file, request, output_dir, api_key, base_url,
    model_name, executor=None,
) -> Dict[str, Any]:
    """MLIP MD inputs via ``MLIPAgent.deploy_pretrained`` (ASE runner).

    ``backend`` names a specific MLIP (mace, chgnet, …) or is ``None`` to let
    ``MLIPAgent`` choose from the goal + system using its own skills.
    """
    from .mlip_agent import MLIPAgent
    agent = MLIPAgent(
        working_dir=output_dir,
        api_key=api_key, base_url=base_url, model_name=model_name,
    )
    # Handles LAMMPS data files too (ase.io.read cannot detect them);
    # [] means unknown, and deploy_pretrained refuses to pick blind.
    from ...skills._shared.structure_io import structure_elements
    elements, n_atoms = structure_elements(structure_file)
    system_info = {"elements": {e: None for e in elements}, "n_atoms": n_atoms}
    # The request's conditions (temperature, pressure, lengths, MD vs relaxation)
    # become the run's settings; without this every run is the runner's default.
    plan = agent.plan_run_settings(request, structure_file, executor=executor)
    result = agent.deploy_pretrained(
        system_info=system_info,
        research_goal=request,
        structure_file=structure_file,
        backend=backend,
        runner="ase",
        simulation_params=plan["params"],
    )
    result["run_settings"] = plan
    if plan.get("not_covered"):
        result["not_covered"] = plan["not_covered"]
    if plan["warnings"]:
        result["warnings"] = list(result.get("warnings") or []) + plan["warnings"]
    # Normalize to the common input_files shape: the generated run script is
    # the single input artifact. Store its CONTENTS (not its path) — the
    # classical branch does the same (``_generate_classical_md_inputs``), and
    # the execution path (``_collect_phases`` -> ``LocalExecutor.run``) writes
    # each ``input_files`` value verbatim into the run directory. A path string
    # left here would be written out as the script body, so the ASE run never
    # executed (MLIP-execution-in-loop, Blocker 1).
    run_path = result.get("run_path") or result.get("script_path")
    if run_path and Path(run_path).exists():
        result.setdefault("input_files",
                          {Path(run_path).name: Path(run_path).read_text()})
        result.setdefault("entry_file", Path(run_path).name)
    # Stage the structure into the run dir under its basename, next to the run
    # script — the generated ASE driver reads it by basename (see
    # _ase_runner.generate_ase_script), and the executor writes every
    # input_files entry verbatim into the run dir. This makes the run dir
    # self-contained (the same shape as the classical path, which ships its
    # data file by name), so the script finds the structure regardless of cwd
    # or local-vs-remote execution. Structure files here are text
    # (POSCAR/cif/xyz/lammps-data), so embed the contents, not the path.
    staged_structure = result.get("structure_file") or structure_file
    if staged_structure and Path(staged_structure).exists():
        inputs = result.setdefault("input_files", {})
        basename = Path(staged_structure).name
        if basename not in inputs:
            try:
                inputs[basename] = Path(staged_structure).read_text()
            except (OSError, UnicodeDecodeError) as exc:
                logger.debug("could not stage structure %s into run dir: %r",
                             staged_structure, exc)
    result.setdefault("status", "success")
    return result


def _generate_inputs(
    *,
    scale: str,
    software: str,
    method: str,
    structure_file: str,
    request: str,
    output_dir: str,
    api_key: Optional[str],
    base_url: Optional[str],
    model_name: str,
    force_field_files: Optional[Dict[str, str]] = None,
    staged: bool = False,
    required_observables: Optional[list] = None,
    potential_selection: Optional[Dict[str, Any]] = None,
    pseudopotential_overrides: Optional[Dict[str, str]] = None,
    allow_phases: bool = False,
    executor: "Executor | None" = None,
) -> Dict[str, Any]:
    """Generate inputs for ``scale``, returning a normalized result.

    ``allow_phases`` lets the periodic-DFT agent answer with several chained
    runs (relax -> property); pass it only when every phase will be run.
    ``executor`` only tells MLIP run planning how long one run may take.

    Every branch returns a result dict carrying an ``input_files`` mapping
    (filename → contents), so downstream steps never guess engine
    filenames. When ``method`` names a deterministic backend (anything
    other than ``"llm"``), inputs come from a ``generate_inputs_<method>``
    tool in the engine's skill bundle; otherwise the routed scale's
    foundation agent produces them with its default LLM path.

    Args:
        scale: Simulation scale (e.g. ``"periodic_dft"``).
        software: Engine name within the scale (e.g. ``"vasp"``).
        method: ``"llm"`` for the agent's baseline generation, or a named
            backend resolved from the skill bundle.
        structure_file: Path to the built structure.
        request: The scientific request driving parameter choices.
        output_dir: Where inputs should be written.
        api_key, base_url, model_name: LLM credentials forwarded to the
            foundation agent.

    Returns:
        A dict with at least ``status`` and, on success, an ``input_files``
        mapping (filename → contents).

    Raises:
        ValueError: If the scale is not supported by the pipeline.
    """
    # Named deterministic backend: a skill-bundle generation tool. The tool
    # is responsible for returning a normalized input_files map.
    if method and method != "llm":
        from ...skills._shared._registry import get_tool_function
        gen = get_tool_function(f"generate_inputs_{method}", active_skills=[software])
        return gen(structure_file=structure_file, request=request,
                   output_dir=output_dir)

    if scale == "periodic_dft":
        from .periodic_dft_agent import PeriodicDFTAgent
        agent = PeriodicDFTAgent(
            api_key=api_key, base_url=base_url, model_name=model_name,
        )
        result = agent.generate_inputs(
            structure_file=structure_file, request=request, software=software,
            required_observables=required_observables,
            pseudopotential_overrides=pseudopotential_overrides,
            allow_phases=allow_phases,
        )
        # PeriodicDFTAgent already returns input_files as {filename: contents}.
        if result.get("status") == "success":
            agent.save_inputs(result, output_dir)
            _save_phase_decks(result, output_dir)
        return result

    if scale == "molecular_qc":
        from .molecular_qc_agent import MolecularQCAgent
        agent = MolecularQCAgent(
            api_key=api_key, base_url=base_url, model_name=model_name,
        )
        result = agent.generate_inputs(
            structure_file=structure_file, request=request, software=software,
        )
        # MolecularQCAgent returns input_files as {filename: contents} and,
        # for single-deck engines, an entry_file the refinement loop runs.
        if result.get("status") == "success":
            agent.save_inputs(result, output_dir)
        return result

    if scale == "molecular_dynamics":
        # Potential selection (issue #429): now that the structure exists and
        # the species are known, decide whether the interatomic potential
        # comes from a classical force field or an MLIP, then dispatch. The
        # router no longer makes this choice — it only picks the MD scale.
        # A caller that already selected (the workflow does, before any
        # classical parameterization) passes its decision through.
        selection = potential_selection
        if selection is None:
            from .potential_selection import select_potential_family
            selection = select_potential_family(
                structure_file=structure_file, research_goal=request,
                model_name=model_name, api_key=api_key, base_url=base_url,
                force_field_files=force_field_files,
            )
            logger.info(
                "potential selection: family=%s source=%s (%s)",
                selection.get("family"), selection.get("source"),
                selection.get("reasoning", ""),
            )
        if selection.get("family") == "mlip":
            result = _generate_mlip_inputs(
                backend=None, structure_file=structure_file, request=request,
                output_dir=output_dir, api_key=api_key, base_url=base_url,
                model_name=model_name, executor=executor,
            )
        else:
            result = _generate_classical_md_inputs(
                software=software, structure_file=structure_file, request=request,
                output_dir=output_dir, api_key=api_key, base_url=base_url,
                model_name=model_name, force_field_files=force_field_files,
                staged=staged, required_observables=required_observables,
            )
        result.setdefault("potential_selection", selection)
        return result

    if scale == "machine_learning_potentials":
        # Deprecated scale (issue #429): an MLIP is a potential source, not a
        # scale. Treat an explicit request as a molecular_dynamics task with a
        # forced MLIP potential; ``software`` is the MLIP backend name here.
        logger.warning(
            "scale='machine_learning_potentials' is deprecated: an MLIP is a "
            "potential source, not a scale. Treating as a molecular_dynamics "
            "task with a forced MLIP potential. Route to 'molecular_dynamics' "
            "and let potential selection choose the family."
        )
        backend = (software
                   if software != _DEFAULT_ENGINE["machine_learning_potentials"]
                   else None)
        return _generate_mlip_inputs(
            backend=backend, structure_file=structure_file, request=request,
            output_dir=output_dir, api_key=api_key, base_url=base_url,
            model_name=model_name, executor=executor,
        )

    raise ValueError(
        f"Unsupported simulation scale: {scale!r}. "
        f"Supported: {sorted(_DEFAULT_ENGINE)}. Adding a scale means a new "
        "foundation agent + skill bundle and one branch here."
    )


def _load_components_manifest(structure_path: str) -> Optional[Dict[str, Any]]:
    """Load a ``components.json`` manifest sitting next to a generated structure.

    Condensed structure generation writes this alongside the coordinate file:
    ``{"components": [{"name", "smiles", "count"}, ...]}`` in coordinate order.
    It is the force-field step's bridge from a packed box to per-species
    chemistry. Returns the manifest dict, or None when absent / unreadable (a
    crystal/molecular structure, an MLIP-MD run, or a caller-supplied data file
    has none — the FF step is then skipped).
    """
    if not structure_path:
        return None
    manifest = os.path.join(os.path.dirname(os.path.abspath(structure_path)),
                            "components.json")
    if not os.path.isfile(manifest):
        return None
    try:
        with open(manifest) as fh:
            data = json.load(fh)
        return data if data.get("components") else None
    except Exception:
        return None


# The live measurement + FF-search seams below are not yet implemented (they
# return None). Until they are, the reference check can only fail open, so the
# pipeline short-circuits it rather than spend per-component packing on a no-op.
# Flip to True when both seams are wired.
_LIVE_MEASUREMENT_IMPLEMENTED = False


def _measure_property_via_short_run(psystem, property, working_dir, engine,
                                    executor, run_command):
    """Measure a pure component's reference ``property`` with a short run.

    Returns ``{"value": float, "units": str}`` or None. Property-general: the
    property is a goal, not a hardcoded routine — a density is a short NPT, a
    lattice constant is a relaxation, etc.

    LIVE-ENV SEAM (not yet implemented): write engine inputs via
    ``write_md_inputs``, generate a short run to measure ``property`` through the
    normal input-generation path (so it works for any property/engine — no
    per-property code), run it through ``executor`` with ``run_command``, and
    read the value from the run snapshot. Until implemented it returns None, so
    the measurement is recorded as unmeasured and the gate fails open.
    """
    _ = (psystem, property, working_dir, engine, executor, run_command)
    return None


def _reference_check(components, system_description, psystem, ff_agent, *,
                     api_key, base_url, model_name, executor, run_command,
                     engine, working_dir, ff_kwargs=None):
    """Run the pre-run reference-property validation; return its result dict.

    Builds the selector + critic and a density measurer bound to the SAME
    force-field backend the production run uses (through ``ff_agent``), then runs
    the composed :func:`reference_validation.run_reference_check`. Module-level so
    tests and callers can substitute it. ``ff_kwargs`` are extra parameterization
    arguments (e.g. ``extra_force_fields``) applied to the pure-component
    parameterization too — so re-checking a candidate fix actually measures it.
    """
    from .critics import ReferencePropertyCritic, ReferencePropertySelector
    from .reference_measurement import measure_pure_component_property
    from .reference_validation import run_reference_check

    selector = ReferencePropertySelector(api_key=api_key, base_url=base_url,
                                         model_name=model_name)
    critic = ReferencePropertyCritic(api_key=api_key, base_url=base_url,
                                     model_name=model_name)

    def _measure(component, prop):
        name = component.get("name") or component.get("smiles") or "component"
        slug = "".join(c if c.isalnum() else "_" for c in str(name))
        wd = os.path.join(working_dir, "reference_check", slug)
        return measure_pure_component_property(
            component, prop or "density", wd,
            parameterize_fn=lambda comps, coords, w: ff_agent.parameterize(
                components=comps, coordinates_file=coords, working_dir=w,
                **(ff_kwargs or {})),
            run_measure_fn=lambda ps, p, w: _measure_property_via_short_run(
                ps, p, w, engine, executor, run_command),
        )

    return run_reference_check(
        components, system_description,
        select_fn=lambda comps, sd: selector.select(comps, system_description=sd),
        measure_fn=_measure,
        judge_fn=lambda meas, sd: critic.assess(meas, system_description=sd),
    )


def _search_force_field_parameters(recommendation, tried):
    """Find a candidate force-field correction for a flagged component.

    LIVE-ENV SEAM (not yet implemented): search the literature (SciLink's
    literature agents) for validated parameters for the offending chemistry and
    return them as parameterization kwargs (e.g.
    ``{"extra_force_fields": [<path>]}``), skipping anything in ``tried``. Until
    implemented it returns None, so the fixer loop reports ``no_candidate`` and
    escalates to the human rather than inventing parameters.
    """
    _ = (recommendation, tried)
    return None


def _reparameterize(flagged, system_description, backend, components,
                    coordinates_file, ff_agent, engine, working_dir, *,
                    api_key, base_url, model_name, executor, run_command,
                    confirm_fn=None):
    """Drive the autonomous fix: advise -> search -> apply candidate + re-check.

    SciLink sources the fix and the pure-component re-check validates it; the
    human only approves (``confirm_fn``). Module-level so tests can substitute
    it. Returns :func:`reference_validation.run_reparameterization`'s dict.
    """
    from .critics import ReparameterizationAdvisor
    from .reference_validation import run_reparameterization

    advisor = ReparameterizationAdvisor(api_key=api_key, base_url=base_url,
                                        model_name=model_name)

    def _apply_and_recheck(candidate):
        return _reference_check(
            components, system_description, None, ff_agent,
            api_key=api_key, base_url=base_url, model_name=model_name,
            executor=executor, run_command=run_command, engine=engine,
            working_dir=working_dir, ff_kwargs=(candidate or {}))

    return run_reparameterization(
        flagged, system_description, backend,
        advise_fn=lambda fl, sd, bk: advisor.advise(
            fl, system_description=sd, backend=bk),
        search_fn=_search_force_field_parameters,
        apply_and_recheck_fn=_apply_and_recheck,
        confirm_fn=confirm_fn or (lambda candidate: True),
    )


def _convergence_specs(software: str, scale: str) -> list:
    """Return the engine skill's ``convergence:`` frontmatter block, or []."""
    try:
        from ...skills.loader import load_skill
        meta = load_skill(software, domain=scale).get("meta") or {}
        specs = meta.get("convergence") or []
        return specs if isinstance(specs, list) else []
    except Exception as e:  # a missing/malformed block must never break a run
        logger.debug("no convergence specs for %s/%s: %r", software, scale, e)
        return []


def _run_workflow_once(
    user_request: str,
    *,
    scale: str = "periodic_dft",
    software: Optional[str] = None,
    method: str = "llm",
    structure_class: Optional[str] = None,
    output_dir: str = "simulation_workflow_output",
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model_name: str = "claude-opus-5-5",
    futurehouse_api_key: Optional[str] = None,
    mp_api_key: Optional[str] = None,
    max_refinement_cycles: int = 4,
    script_timeout: int = 300,
    validate: bool = True,
    executor: "Executor | None" = None,
    run_command: Optional[str] = None,
    run_command_source: Optional[str] = None,
    autonomy: str = "autonomous",
    max_run_cycles: int = 3,
    coverage_votes: int = 1,
    structure_file: Optional[str] = None,
    force_field_files: Optional[Dict[str, str]] = None,
    staged: bool = False,
    reference_check: bool = False,
    auto_fix: bool = True,
    required_observables: Optional[list] = None,
    derive_observables: bool = False,
    derive_health_bounds: bool = False,
    health_slack_factor: float = 5.0,
    converge_parameters: bool = False,
    pseudopotential_overrides: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Run the full structure → inputs → validation pipeline for any scale.

    Args:
        user_request: Natural-language description of the calculation.
        scale: Simulation scale (``"periodic_dft"``, ``"molecular_dynamics"``,
            …). Selects the foundation agent.
        software: Engine within the scale (e.g. ``"vasp"``, ``"lammps"``).
            Defaults to the scale's conventional engine.
        method: Input-generation backend. ``"llm"`` (default) uses the
            foundation agent's generation; a named backend (e.g.
            ``"atomate2"``) resolves to a skill-bundle generation tool.
        structure_class: Structure-class hint forwarded to structure
            generation. When ``None`` (the default) it is derived from ``scale``
            (``periodic_dft`` -> ``crystal``, ``molecular_qc`` -> ``molecular``,
            ``molecular_dynamics`` -> ``condensed``). The MD default of
            ``condensed`` is the *liquids / solutions* case; pass an explicit
            value for the others the MD scale now covers (since #432):
            ``"crystal"`` for a crystalline solid, a melt-from-crystal, or a
            slab interface, and ``"biomolecular"`` for a protein. An explicit
            value always wins.
        output_dir: Directory for all generated files.
        api_key, base_url, model_name: LLM credentials.
        futurehouse_api_key: Optional Edison Scientific key enabling
            literature-grounded validation.
        mp_api_key: Optional Materials Project key for structure lookups.
        max_refinement_cycles: Structure validator-guided refinement cap.
        script_timeout: Timeout for executing generated structure scripts.
        validate: When True, run the pre-run InputValidator on the generated
            inputs (skipped for non-LLM methods, which are expert-defined).
        executor: Optional execution backend. When provided, the workflow runs
            the generated inputs and refines them to convergence via the
            engine-neutral refinement loop. ``LocalExecutor`` runs a local
            subprocess; ``ClusterExecutor`` (or ``ClusterExecutor.connect(...)``)
            submits to an HPC scheduler — the loop drives either through the same
            ``Executor`` contract. When ``None`` (the default, used for DFT), the
            workflow stops after generation + validation and the user runs the
            calculation externally.
        run_command: Command template the executor runs, with ``{script}``
            filled from each phase's entry file (e.g. ``"lmp -in {script}"``).
            User/config — required when ``executor`` is provided. The engine
            binary lives here, never in this module.
        run_command_source: Provenance of ``run_command`` — ``"user"`` (the
            caller passed it explicitly), ``"skill"`` (it is the routed engine
            skill's declared default), or ``None`` (absent). The ASE seam uses
            this instead of guessing from the command text: for an MLIP/ASE run
            a non-``"user"`` command is the wrong (classical) engine's default
            and is re-resolved from the ase bundle, while a ``"user"`` command —
            including an HPC launcher like ``srun {script}`` — is preserved.
        autonomy: Autonomy level for the refinement loop (``"co-pilot"`` /
            ``"autopilot"`` / ``"autonomous"``); selects the built-in policy.
        max_run_cycles: Maximum run → assess → fix cycles per phase.
        coverage_votes: Number of independent observable-coverage checks the
            pre-run gate majority-votes before blocking a deck that omits a
            required output (e.g. the stress log a viscosity goal needs). ``1``
            is a single check; larger values damp the stochastic coverage
            decision on borderline transport-property cases.
        structure_file: Optional path to an already-built structure. When
            provided, structure generation is skipped and this file is used
            directly — for callers that already have a structure and only want
            input generation + (optional) execution.
        force_field_files: Optional mapping of force-field filename to contents,
            forwarded to MD input generation.
        staged: When True, MD generation emits a multi-phase (optimization →
            equilibration → production) sequential campaign instead of a single
            run, so the refinement loop runs the per-phase loop over a restart-
            chained sequence. MD only; ignored by other scales.
        pseudopotential_overrides: ``{element: variant}`` that wins over the
            agent's pseudopotential choice and the engine skill's default, for
            engines whose skill declares a ``pseudopotentials:`` block (VASP).
            The choice, its sources, and (after a run) the pseudopotentials
            actually used are reported under ``result["pseudopotentials"]``.

    Returns:
        A workflow-result dict with ``final_status``, ``scale``, ``engine``,
        ``steps_completed``, ``output_directory``, and the per-step results
        (``structure_generation``, ``input_generation``, ``input_validation``).
    """
    software = software or _DEFAULT_ENGINE.get(scale)
    os.makedirs(output_dir, exist_ok=True)
    # Derive the structure class from the scale when the caller didn't set one,
    # so a classical-MD run builds/validates as a condensed system rather than a
    # crystal (issue #474). This is only the default for the scale's typical case
    # (liquids for MD); crystalline-solid / slab MD and biomolecular MD rely on
    # the caller passing structure_class explicitly. An explicit value always wins.
    if structure_class is None:
        structure_class = _SCALE_STRUCTURE_CLASS.get(scale, "crystal")

    result: Dict[str, Any] = {
        "user_request": user_request,
        "scale": scale,
        "engine": software,
        "steps_completed": [],
        "final_status": "started",
        "output_directory": output_dir,
    }

    # ── Step 1: structure generation + validation (scale-agnostic) ──
    # Skipped when the caller supplies an already-built structure.
    if structure_file is not None:
        structure_path = structure_file
        result["structure_generation"] = {
            "status": "skipped",
            "message": "caller-supplied structure",
            "final_structure_path": structure_file,
        }
    else:
        from .structure_pipeline import StructurePipeline
        structure = StructurePipeline(
            api_key=api_key, base_url=base_url, mp_api_key=mp_api_key,
            generator_model=model_name, validator_model=model_name,
            output_dir=output_dir, max_refinement_cycles=max_refinement_cycles,
            script_timeout=script_timeout,
        )
        # Reuse the structure pipeline's resolved credentials downstream.
        api_key = structure.api_key
        base_url = structure.base_url

        structure_result = structure.generate_and_validate(
            user_request, structure_class=structure_class,
        )
        result["structure_generation"] = structure_result
        if structure_result.get("status") != "success":
            result["final_status"] = "failed_structure_generation"
            return result
        result["steps_completed"].append("structure_generation")
        structure_path = structure_result["final_structure_path"]

    # ── Step 1.5: force-field parameterization (MD, force-field-based only) ──
    # Turn a packed box of coordinates into an engine-native, parameterized
    # input (e.g. a typed LAMMPS data file) via the engine-neutral FF stack:
    # ForceFieldAgent.parameterize -> ParameterizedSystem -> write_md_inputs.
    # The potential family is chosen first (issue #666): a packed-box manifest
    # exists whether the run ends up on a force field or an MLIP, and a
    # classical FF cannot parameterize e.g. a metal slab, so parameterizing
    # before selecting would fail (or force the classical choice) before the
    # selector ever ran. Pre-built data files and non-MD scales are untouched.
    # When the caller already supplied force_field_files, respect them.
    potential_selection = None
    manifest = None
    if (scale == "molecular_dynamics" and force_field_files is None):
        from .potential_selection import select_potential_family
        potential_selection = select_potential_family(
            structure_file=structure_path, research_goal=user_request,
            model_name=model_name, api_key=api_key, base_url=base_url,
        )
        result["potential_selection"] = potential_selection
        logger.info(
            "potential selection: family=%s source=%s (%s)",
            potential_selection.get("family"),
            potential_selection.get("source"),
            potential_selection.get("reasoning", ""),
        )
        manifest = _load_components_manifest(structure_path)
        if potential_selection.get("family") == "mlip":
            logger.info("MLIP selected; skipping classical force-field "
                        "parameterization.")
        elif manifest:
            try:
                from .force_field_agent import ForceFieldAgent
                from ._engine_inputs import write_md_inputs
                ff_agent = ForceFieldAgent(
                    working_dir=output_dir, api_key=api_key,
                    base_url=base_url, model_name=model_name,
                )
                # Keep the packed coordinates — write_md_inputs overwrites
                # structure_path with the engine data file, but a fix has to
                # re-parameterize the mixture from the original coordinates.
                orig_coordinates = structure_path
                psystem = ff_agent.parameterize(
                    components=manifest["components"],
                    coordinates_file=structure_path,
                    working_dir=output_dir,
                )
                written = write_md_inputs(psystem, software, output_dir)
                structure_path = written["structure_file"]
                force_field_files = written["force_field_files"] or None
                result["force_field"] = {
                    "status": "success", "backend": psystem.backend,
                    "n_atoms": psystem.n_atoms,
                    "total_charge": psystem.total_charge,
                }
                result["steps_completed"].append("force_field")
                ff_warnings = getattr(psystem, "warnings", None)
                if ff_warnings:
                    result.setdefault("warnings", []).extend(ff_warnings)

                # Pre-run reference-property validation — the pre-PRODUCTION
                # catch. Validate the force field against known constituent
                # properties now, before spending production compute. A 'poor'
                # verdict means the model is untrustworthy, so stop here rather
                # than run (and later discard) an expensive campaign.
                if reference_check and not _LIVE_MEASUREMENT_IMPLEMENTED:
                    # Seam not wired: the check would only fail open, so skip it
                    # before spending per-component packing/parameterization.
                    logger.info("Reference-property check skipped: live "
                                "measurement seam not implemented yet.")
                    result["reference_validation"] = {
                        "status": "skipped",
                        "reason": "live measurement seam not implemented"}
                    result["steps_completed"].append("reference_validation")
                elif reference_check:
                    ref = _reference_check(
                        manifest["components"], user_request, psystem, ff_agent,
                        api_key=api_key, base_url=base_url, model_name=model_name,
                        executor=executor, run_command=run_command,
                        engine=software, working_dir=output_dir,
                    )
                    result["reference_validation"] = ref
                    result["steps_completed"].append("reference_validation")
                    verdict = (ref.get("verdict") or {})
                    if verdict.get("verdict") == "poor":
                        cause = (verdict.get("failure_class")
                                 or "force_field").replace("_", " ")
                        flagged = [m for m in verdict.get("per_measurement", [])
                                   if m.get("consistent") is False]

                        # Catch -> FIX: SciLink sources a correction and the
                        # pure-component re-check validates it; the human only
                        # approves. On success, re-parameterize the mixture with
                        # the corrected model and proceed to production.
                        fix = None
                        if auto_fix:
                            fix = _reparameterize(
                                flagged, user_request, psystem.backend,
                                manifest["components"], orig_coordinates,
                                ff_agent, software, output_dir,
                                api_key=api_key, base_url=base_url,
                                model_name=model_name, executor=executor,
                                run_command=run_command,
                            )
                            result["reparameterization"] = fix
                            result["steps_completed"].append("reparameterization")

                        if fix and fix.get("status") == "fixed":
                            psystem = ff_agent.parameterize(
                                components=manifest["components"],
                                coordinates_file=orig_coordinates,
                                working_dir=output_dir,
                                **(fix.get("candidate") or {}),
                            )
                            written = write_md_inputs(psystem, software, output_dir)
                            structure_path = written["structure_file"]
                            force_field_files = written["force_field_files"] or None
                            result["force_field"]["reparameterized"] = True
                            # the corrected model's own warnings replace the first one's
                            kept = [w for w in result.get("warnings") or []
                                    if w not in (ff_warnings or [])]
                            result["warnings"] = kept + list(
                                getattr(psystem, "warnings", None) or [])
                            result.setdefault("warnings", []).append(
                                "Pre-run validation flagged the force field; it was "
                                "reparameterized and re-validated. Production uses "
                                "the corrected model."
                            )
                            # fall through to production with the corrected FF
                        else:
                            result["force_field_flagged"] = True
                            result.setdefault("warnings", []).append(
                                f"Pre-run reference-property validation flagged the "
                                f"{cause}: a pure-component property contradicts "
                                "known behaviour, and no validated fix was applied. "
                                "Production was NOT run — the model needs "
                                "reparameterization first."
                            )
                            result["final_status"] = "reference_validation_failed"
                            return result
            except Exception as e:
                result["final_status"] = "failed_force_field"
                result["force_field"] = {"status": "error", "message": str(e)}
                return result
        elif str(structure_path).lower().endswith(".pdb") or \
                structure_class == "biomolecular":
            # Biomolecular MD: a PDB (no packed-box manifest) parameterizes
            # through the engine-neutral AMBER backend chosen by
            # ForceFieldAgent.parameterize. write_md_inputs bridges the
            # resulting prmtop/inpcrd to whatever engine ``software`` names.
            try:
                from .force_field_agent import ForceFieldAgent
                from ._engine_inputs import write_md_inputs
                ff_agent = ForceFieldAgent(
                    working_dir=output_dir, api_key=api_key,
                    base_url=base_url, model_name=model_name,
                )
                psystem = ff_agent.parameterize(
                    pdb_file=structure_path, research_goal=user_request,
                    working_dir=output_dir,
                )
                written = write_md_inputs(psystem, software, output_dir)
                structure_path = written["structure_file"]
                force_field_files = written["force_field_files"] or None
                result["force_field"] = {
                    "status": "success", "backend": psystem.backend,
                    "n_atoms": psystem.n_atoms,
                    "total_charge": psystem.total_charge,
                }
                result["steps_completed"].append("force_field")
            except Exception as e:
                result["final_status"] = "failed_force_field"
                result["force_field"] = {"status": "error", "message": str(e)}
                return result
        else:
            result.setdefault("warnings", []).append(
                "molecular_dynamics run with no components.json manifest next to "
                "the structure and no force_field_files supplied — skipping "
                "force-field parameterization; the deck may read raw coordinates "
                "and fail to run."
            )

    # ── Produce the observable-requirements contract when not supplied ──
    # parameters = f(system, observables): derive the observable set from the
    # goal (guided by the engine skill) so it is authored upstream and carried
    # into Generate and the pre-run gate. An explicit required_observables wins;
    # opt-in via derive_observables so existing runs are unchanged.
    if derive_observables and required_observables is None:
        try:
            from .observable_requirements import ObservableRequirementsDeriver
            deriver = ObservableRequirementsDeriver(
                api_key=api_key, base_url=base_url, model_name=model_name)
            derived = deriver.derive(user_request, skill=software, domain=scale)
            required_observables = derived or None
            if derived:
                logger.info("Derived %d observable requirement(s) from the goal.",
                            len(derived))
        except Exception as e:
            logger.warning("Observable derivation skipped: %s", e)

    # ── Step 2: input generation (routed to the scale's foundation agent) ──
    try:
        gen_result = _generate_inputs(
            scale=scale, software=software, method=method,
            structure_file=structure_path, request=user_request,
            output_dir=output_dir, api_key=api_key, base_url=base_url,
            model_name=model_name, force_field_files=force_field_files,
            staged=staged, required_observables=required_observables,
            potential_selection=potential_selection,
            pseudopotential_overrides=pseudopotential_overrides,
            allow_phases=True,     # the campaign runs every phase
            executor=executor,
        )
    except Exception as e:
        result["final_status"] = "failed_input_generation"
        result["input_generation"] = {"status": "error", "message": str(e)}
        return result
    result["input_generation"] = gen_result
    # Caveats from generation (e.g. files left unrun) belong with the run's
    # other warnings, where the user and the model see them.
    gen_warnings = list(gen_result.get("warnings") or [])
    repair = gen_result.get("run_order_repair") or {}
    if repair.get("outcome") == "fixed":
        gen_warnings.append("the first reply did not say which input file "
                            "runs; the run order came from one follow-up "
                            f"request ({', '.join(repair.get('run_order', []))})")
    if gen_warnings:
        result.setdefault("warnings", []).extend(gen_warnings)
    if gen_result.get("status") not in (None, "success"):
        result["final_status"] = "failed_input_generation"
        return result
    result["steps_completed"].append("input_generation")

    # classical-vs-ASE is decided by potential_selection INSIDE input
    # generation, after the router picked the engine, so the routed classical
    # engine's skill/domain are wrong for an MLIP run. When generation ran the
    # ASE path, re-point the effective skill/domain at the ``ase`` bundle once,
    # here — so the step-3 pre-run validator, the step-4 health gate and the
    # RunCritic all ground on ase rather than on the routed classical engine.
    run_skill, run_domain = software, scale
    run_engine = software
    if gen_result.get("runner") == "ase":
        run_skill, run_domain = "ase", "molecular_dynamics"
        # The executed engine is ase, not the routed classical software. This is
        # what the delegation ledger and RefinementContext.engine must record,
        # so overwrite the result's engine (set to `software` at step 0) too.
        run_engine = "ase"
        result["engine"] = run_engine

    # ── Produce system-aware health bands when opted in (issue #783) ──
    # Derive the physical-sanity bands from the actual system (the model gives
    # the expected CENTER; code owns the K-slack width) and merge them OVER the
    # static frontmatter fallback in the gate. Same family as derive_observables:
    # opt-in, engine-neutral, fail-open — default OFF leaves existing runs alone.
    #
    # This runs AFTER input generation and the #784 re-grounding, on the
    # EFFECTIVE engine (run_skill/run_domain): for an MLIP run those are the
    # ``ase`` bundle, so the deriver grounds on the engine the gate actually
    # judges (ase's `validation`/`health:`) rather than the routed classical
    # engine, whose observables the ASE reader does not even serve. It also sees
    # the generated deck, so it reasons about the exact run — goal + deck.
    health_bounds = None
    if derive_health_bounds:
        try:
            from .health_bounds import HealthBoundsDeriver
            hbd = HealthBoundsDeriver(
                api_key=api_key, base_url=base_url, model_name=model_name)
            components = manifest["components"] if manifest else None
            health_bounds = hbd.derive(
                user_request, system_description=user_request,
                components=components, skill=run_skill, domain=run_domain,
                input_files=_collect_input_files(gen_result),
                slack_factor=health_slack_factor) or None
            if health_bounds:
                logger.info("Derived %d system-aware health band(s).",
                            len(health_bounds))
        except Exception as e:
            logger.warning("Health-bounds derivation skipped: %s", e)

    # ── Step 3: pre-run input validation (engine-neutral critic) ──
    # Skipped for named (deterministic, expert-defined) backends and when
    # the caller opts out.
    if validate and method == "llm":
        input_files = _validation_files(gen_result)
        if input_files:
            from .critics import InputValidator
            validator = InputValidator(
                api_key=api_key, base_url=base_url, model_name=model_name,
                futurehouse_api_key=futurehouse_api_key,
            )
            result["input_validation"] = validator.validate(
                input_files=input_files, system_description=user_request,
                skill=run_skill, domain=run_domain,
            )
            result["steps_completed"].append("input_validation")
    else:
        reason = ("non-LLM method uses expert-defined inputs"
                  if method != "llm" else "validation disabled by caller")
        result["input_validation"] = {"status": "skipped", "message": reason}

    # ── Step 3.5: numeric parameter convergence (opt-in; static scales) ──
    # For a static calc whose engine skill declares a `convergence:` block, run
    # each parameter's ladder to a plateau and adopt the converged settings into
    # the deck before the production run. Same family as reference_check /
    # derive_observables: opt-in, engine-neutral, skill-declared. Needs an
    # executor + run_command since the ladder members are executed.
    # An engine skill may need a setup step on the execution host before the
    # engine runs (e.g. assembling POTCAR from the pseudopotential choice, #786).
    run_command = _with_pre_run(run_command, gen_result)
    if (converge_parameters and scale in ("periodic_dft", "molecular_qc")
            and executor is not None and run_command):
        specs = _convergence_specs(software, scale)
        base_inputs = _collect_input_files(gen_result)
        if specs and base_inputs:
            try:
                from .refinement import single_entry
                entry = single_entry(base_inputs, gen_result.get("entry_file"))
                if gen_result.get("phases"):
                    raise _ConvergenceSkipped(
                        "the run has several decks (phases) and no single "
                        "deck to sweep")
                if not entry and "{script}" in run_command:
                    raise _ConvergenceSkipped(
                        "the input generation did not say which file runs")
                from .convergence import converge_parameters as _run_convergence
                from ...skills._shared._registry import get_tool_function
                _set = get_tool_function("set_convergence_param",
                                         active_skills=[software])
                _read = get_tool_function("read_convergence_observable",
                                          active_skills=[software])
                try:
                    _get = get_tool_function("get_convergence_param",
                                             active_skills=[software])
                except Exception:
                    _get = None  # engine without a getter: no ladder floor

                def _run_ladder(param, members, _entry=entry):
                    dirs: Dict[Any, str] = {}
                    root = os.path.join(output_dir, "convergence", str(param))
                    for setting, member_inputs in members.items():
                        rdir = os.path.join(root, str(setting))
                        # Clear the step folder first: it is reused across a
                        # structure retry (run_complete_workflow -> same
                        # output_dir), and the observable reader only checks that
                        # vasprun.xml exists. A step that fails before the engine
                        # writes output would otherwise read the previous
                        # attempt's output (a different structure) as valid.
                        if os.path.isdir(rdir):
                            shutil.rmtree(rdir, ignore_errors=True)
                        os.makedirs(rdir, exist_ok=True)
                        cmd = _fill_script(run_command, _entry,
                                           "parameter convergence")
                        executor.run(member_inputs, cmd, rdir)
                        dirs[setting] = rdir
                    return dirs

                pc = _run_convergence(
                    base_inputs=base_inputs, specs=specs,
                    set_param=lambda i, p, v: _set(input_files=i, param=p, value=v),
                    read_observable=lambda d, o: _read(output_dir=d, observable=o),
                    run_ladder=_run_ladder,
                    get_param=((lambda i, p: _get(input_files=i, param=p))
                               if _get is not None else None),
                )
                # Adopt converged settings into the deck the production run uses.
                gen_result["input_files"] = pc.final_inputs
                for name, contents in pc.final_inputs.items():
                    (Path(output_dir) / name).write_text(contents, encoding="utf-8")
                # Remove base-deck files the converged settings dropped (e.g. a
                # KPOINTS file superseded by INCAR KSPACING). The executor writes
                # the files it is given but never deletes, and the production run
                # executes in output_dir, so a stale file left on disk would
                # silently override the converged setting.
                for name in set(base_inputs) - set(pc.final_inputs):
                    try:
                        (Path(output_dir) / name).unlink()
                    except FileNotFoundError:
                        pass
                result["parameter_convergence"] = {
                    "all_converged": pc.all_converged,
                    "parameters": {
                        s.param_name: {
                            "converged": s.convergence.converged,
                            "setting": s.convergence.setting,
                            "value": s.convergence.value,
                            "observations": s.observations,
                            "reason": s.convergence.reason,
                        } for s in pc.sweeps
                    },
                    # parameters whose ladder was floored at the base deck's
                    # validated value (sweep could not adopt below it).
                    "floored_at_base": pc.floors,
                }
                if pc.floors:
                    logger.info("Convergence ladders floored at base deck values: %s",
                                pc.floors)
                result["steps_completed"].append("parameter_convergence")
            except _ConvergenceSkipped as e:
                # Requested but not applicable: say so where the user and the
                # model see it, not as an error.
                logger.warning("Parameter convergence skipped: %s", e)
                result["parameter_convergence"] = {
                    "status": "skipped", "message": str(e)}
                result.setdefault("warnings", []).append(
                    f"Parameter convergence was requested but skipped: {e}.")
            except Exception as e:  # convergence is best-effort; never break the run
                logger.warning("Parameter convergence skipped: %s", e)
                result["parameter_convergence"] = {
                    "status": "error", "message": str(e)}

    # ── Step 4: supervised execution + refinement (only when an executor is
    # supplied; DFT's default executor=None stops here and runs externally) ──
    if executor is None:
        note = _phase_run_note(gen_result)
        if note:
            result.setdefault("warnings", []).append(note)
        result["final_status"] = "success"
        return result

    # ── MLIP/ASE execution seam (MLIP-execution-in-loop, Blocker 2) ──
    # run_skill/run_domain were already re-pointed to the ``ase`` bundle above
    # (right after input generation). Here, re-resolve the run_command using its
    # PROVENANCE, not a guess from its text: for an MLIP/ASE run a command that
    # is absent or was the routed classical engine's skill default
    # (``run_command_source != "user"``) would feed the Python driver to the
    # wrong binary, so re-resolve it from the ase bundle. A command the caller
    # passed explicitly (``run_command_source == "user"``) is preserved verbatim
    # — including an HPC launcher like ``srun {script}`` or ``mpirun -n 4
    # {script}``, which a text heuristic would have wrongly rewritten.
    if run_skill == "ase" and run_command_source != "user":
        try:
            from ...skills._shared._registry import get_tool_function
            ase_rc = get_tool_function(
                "default_run_command", active_skills=["ase"])()
        except Exception as e:
            logger.debug("could not resolve ase run_command: %r", e)
            ase_rc = None
        if ase_rc:
            run_command = ase_rc

    if not run_command:
        result["refinement"] = {
            "status": "skipped",
            "message": "executor provided without a run_command template",
        }
        result["final_status"] = "success"
        return result

    from .refinement import RefinementContext, policy_for, run_campaign
    from .critics import RunCritic

    try:
        stages = _collect_stages(gen_result, output_dir, run_command)
    except ValueError as e:
        logger.error("cannot build the run: %s", e)
        result["refinement"] = {"status": "failed", "error": str(e)}
        result["final_status"] = "refinement_failed"
        return result
    ctx = RefinementContext(
        research_goal=user_request, scale=scale, engine=run_engine,
        skill=run_skill, domain=run_domain, autonomy=autonomy,
        max_cycles=max_run_cycles, coverage_votes=coverage_votes,
        required_observables=required_observables,
        health_bounds=health_bounds,
    )
    run_critic = RunCritic(
        api_key=api_key, base_url=base_url, model_name=model_name,
    )
    refinement = run_campaign(
        stages, executor, run_critic, policy_for(autonomy), ctx,
        pre_run_verdict=result.get("input_validation"),
    )
    result["refinement"] = refinement
    result["steps_completed"].append("refinement")
    for why in refinement.get("carry_failures") or []:
        result.setdefault("warnings", []).append(
            f"A later phase did not run: {why}. Its result is missing; the earlier "
            f"phase's outputs are in the run folder and phase_logs/.")
    for note in refinement.get("phase_notes") or []:
        result.setdefault("warnings", []).append(note)
    _record_pseudopotential_provenance(result, gen_result, output_dir, software)
    # Detection is wired; the automated reparameterization fix is not. When the
    # critic attributes a converged-but-wrong result to the force field, surface
    # it plainly so the result is not read as trustworthy.
    if refinement.get("failure_class") == "force_field":
        result["force_field_flagged"] = True
        result.setdefault("warnings", []).append(
            "A computed property contradicts the known physical behaviour of the "
            "system — the force field appears miscalibrated. No input-deck change "
            "can fix this; the force field needs reparameterization (not yet "
            "automated). Treat this result as unreliable."
        )
        logger.warning(
            "Run flagged force-field-limited (failure_class='force_field'); "
            "reparameterization needed — not yet automated."
        )
    # A health-gate failure is a run that finished cleanly but non-physical (a
    # measured observable out of its plausible band) which the repair loop could
    # not rescue. Surface it to the user with the measured reasons, like the
    # force-field case, rather than leaving it as a bare refinement failure.
    elif refinement.get("failure_class") == "health_gate":
        reasons = refinement.get("health_violations") or []
        result["health_gate_flagged"] = True
        result.setdefault("warnings", []).append(
            "A run completed cleanly but a measured physical observable is "
            "outside its plausible range (a non-physical result): "
            + ("; ".join(reasons) if reasons else "see refinement details")
            + ". The automatic repair loop could not resolve it; treat this "
            "result as unreliable."
        )
        logger.warning(
            "Run flagged health-gate (non-physical result): %s",
            "; ".join(reasons) if reasons else "(no reasons recorded)",
        )
    # Independent of pass/fail: the health gate could not read its declared
    # observable for at least one run, so that run was not physically checked.
    # Surface it so a clean-looking result is not mistaken for a vouched one.
    if refinement.get("health_checked") is False:
        result.setdefault("warnings", []).append(
            "The physical-sanity (health) gate could not read its declared "
            "observable for at least one run — the deck may not log it, the unit "
            "system is not covered, or no log was written. That run passed "
            "WITHOUT a physical-sanity check."
        )
        logger.warning("Health gate could not read its observable; a run passed "
                       "without a physical-sanity check.")
    if refinement.get("engine_failures"):
        result.setdefault("warnings", []).append(
            "The engine did not finish cleanly for: "
            + "; ".join(refinement["engine_failures"])
            + ". Those runs were not accepted.")
    if refinement.get("unassessed"):
        result.setdefault("warnings", []).append(
            "The run critic gave no usable verdict for: "
            + "; ".join(refinement["unassessed"])
            + ". Those runs were not judged, so they are neither accepted nor "
            "counted as input failures; their outputs are in the run folder.")
    result["final_status"] = (
        "success" if refinement.get("status") == "success"
        else f"refinement_{refinement.get('status', 'failed')}"
    )
    return result


def run_complete_workflow(
    user_request: str,
    *,
    max_structure_retries: int = 0,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Run the full pipeline, regenerating the structure on a structure-caused failure.

    Thin wrapper over :func:`_run_workflow_once`. The refinement loop can only
    rewrite the run inputs, so it cannot recover from a broken *initial
    structure* (a bad packmol pack that blows up at step 0 — the critic marks it
    ``failure_class="structure"``), nor from structure generation failing
    outright. When either happens and ``max_structure_retries`` remain, the
    structure is regenerated (a fresh stochastic pack) and the whole workflow is
    retried, since no deck edit can fix a broken configuration. ``0`` (default)
    preserves the single-attempt behavior. All other arguments are forwarded
    unchanged — see :func:`_run_workflow_once`.
    """
    caller_supplied_structure = kwargs.get("structure_file") is not None
    result: Dict[str, Any] = {}
    for attempt in range(max(0, max_structure_retries) + 1):
        result = _run_workflow_once(user_request, **kwargs)
        structure_caused = (
            result.get("final_status") == "failed_structure_generation"
            or (result.get("refinement") or {}).get("failure_class") == "structure"
        )
        if (structure_caused and not caller_supplied_structure
                and attempt < max_structure_retries):
            logger.info(
                "structure-caused failure (%s); regenerating structure and "
                "retrying (%d/%d)",
                result.get("final_status"), attempt + 1, max_structure_retries,
            )
            continue
        return result
    return result


def _with_pre_run(run_command: Optional[str], gen_result: Dict[str, Any]) -> Optional[str]:
    """Prefix the generation result's ``pre_run_command`` (an engine-skill setup
    step run in the run directory, e.g. POTCAR assembly) to ``run_command``."""
    pre = (gen_result or {}).get("pre_run_command")
    if not run_command or not pre or run_command.startswith(f"{pre} && "):
        return run_command
    return f"{pre} && {run_command}"


def _record_pseudopotential_provenance(result: Dict[str, Any],
                                       gen_result: Dict[str, Any],
                                       output_dir: str, software: str) -> None:
    """Attach the pseudopotentials a run actually used (written by the prep
    script) to ``result["pseudopotentials"]``. No-op for engines without the
    contract."""
    record = (gen_result or {}).get("pseudopotentials")
    if not record:
        return
    try:
        from ...skills._shared._registry import get_tool_function
        describe = get_tool_function("describe_pseudopotentials", active_skills=[software])
        used = describe(run_dir=output_dir)
    except Exception as e:
        logger.debug("pseudopotential provenance unavailable: %r", e)
        used = {}
    result["pseudopotentials"] = {**record, "used": used}


class _ConvergenceSkipped(Exception):
    """Parameter convergence does not apply to this run (reason in the message)."""


def _fill_script(template: str, entry: str, phase_name: str) -> str:
    """``template`` with ``{script}`` replaced by the phase's entry file.

    Raises ValueError when the template needs a file name and the phase has
    none: the engine would otherwise be launched with no input file.
    """
    if "{script}" not in template:
        return template
    if not entry:
        raise ValueError(
            f"phase {phase_name!r} has no entry file for the run command "
            f"{template!r}; the input generation must say which file runs")
    return template.format(script=entry)


def _collect_phases(
    gen_result: Dict[str, Any], run_dir: str, run_command_template: str
) -> list:
    """Build refinement ``Phase`` objects from a generation result.

    Reads only the normalized phase fields a foundation agent emits
    (``phases``, or an ``entry_file`` + ``input_files`` for single-phase
    engines), so no engine-specific keys appear here. The run command is the
    caller-provided template with ``{script}`` filled from each phase's entry
    file, so the engine binary is never assembled in this module.

    Args:
        gen_result: The input-generation result.
        run_dir: Directory the phases execute in (shared across phases so
            staged runs can read each other's restart files).
        run_command_template: Command template with an optional ``{script}``
            placeholder for the per-phase entry file.

    Returns:
        A list of ``Phase`` objects in execution order.
    """
    from .refinement import Phase

    from .refinement import single_entry

    phases_spec = gen_result.get("phases")
    if not phases_spec:
        input_files = gen_result.get("input_files") or {}
        entry = single_entry(input_files, gen_result.get("entry_file"))
        phases_spec = [{
            "name": "production",
            "input_files": input_files,
            "entry_file": entry,
        }]

    phases = []
    names = [str(s.get("name", "run")) for s in phases_spec]
    for i, spec in enumerate(phases_spec):
        entry = spec.get("entry_file") or ""
        cmd = _fill_script(run_command_template, entry, spec.get("name", "run"))
        phases.append(Phase(
            name=spec.get("name", "run"),
            input_files=spec.get("input_files") or {},
            run_command=cmd,
            run_dir=str(run_dir),
            entry_file=entry or "",
            carry=dict(spec.get("carry") or {}),
            keep_outputs=list(spec.get("keep_outputs") or []),
            step=(f"step {i + 1} of {len(names)} ({' -> '.join(names)})"
                  if len(names) > 1 else ""),
        ))
    return phases


def _collect_stages(
    gen_result: Dict[str, Any], run_dir: str, run_command_template: str
) -> list:
    """Build refinement ``Stage`` objects from a generation result.

    Reads only normalized, engine-neutral campaign fields. A generation result
    may carry a ``stages`` list describing a staged/parallel campaign; each
    entry is one of:

    * a **sequential step** — ``{name, input_files, entry_file}``. Steps share
      ``run_dir`` so restart files chain.
    * a **parallel fan-out** — ``{name, parallel: true, members: [...],
      min_success?}`` where each member is ``{name, input_files, entry_file}``.
      Members run in their own ``run_dir/<stage>/<member>`` directory.
    * a **combine** step — ``{name, kind: "combine", input_files, entry_file,
      run_command?}`` in ``run_dir/<stage>``; ``run_command`` may override the
      template (e.g. a Python post-processing script).

    When no ``stages`` field is present, the legacy single-chain shape is read
    via :func:`_collect_phases` and wrapped as one sequential stage, so older
    generation results behave exactly as before.

    Args:
        gen_result: The input-generation result.
        run_dir: Base directory the campaign executes in.
        run_command_template: Command template with an optional ``{script}``
            placeholder for a phase's entry file.

    Returns:
        A list of ``Stage`` objects in execution order.
    """
    import os

    from .refinement import Phase, Stage

    stages_spec = gen_result.get("stages")
    if not stages_spec:
        phases = _collect_phases(gen_result, run_dir, run_command_template)
        return [Stage(name="run", phases=phases, parallel=False)]

    from .refinement import single_entry

    def _phase(spec: Dict[str, Any], rdir: str) -> "Phase":
        entry = single_entry(spec.get("input_files") or {}, spec.get("entry_file"))
        name = spec.get("name", "run")
        return Phase(
            name=name,
            input_files=spec.get("input_files") or {},
            run_command=_fill_script(
                spec.get("run_command") or run_command_template, entry, name),
            run_dir=str(rdir),
            entry_file=entry or "",
            carry=dict(spec.get("carry") or {}),
            keep_outputs=list(spec.get("keep_outputs") or []),
        )

    stages = []
    for spec in stages_spec:
        name = spec.get("name", "run")
        if spec.get("kind") == "combine":
            stages.append(Stage(
                name=name, kind="combine", parallel=False,
                phases=[_phase(spec, os.path.join(str(run_dir), name))],
            ))
        elif spec.get("parallel") or spec.get("members"):
            members = [
                _phase(m, os.path.join(str(run_dir), name,
                                       m.get("name", "member")))
                for m in (spec.get("members") or [])
            ]
            stages.append(Stage(
                name=name, parallel=True, phases=members,
                min_success=spec.get("min_success"),
            ))
        else:
            # Sequential step: share the base run_dir so restart files chain.
            stages.append(Stage(
                name=name, parallel=False, phases=[_phase(spec, run_dir)],
            ))
    return stages


def _save_phase_decks(gen_result: Dict[str, Any], output_dir: str) -> None:
    """Write every phase's deck to ``<output_dir>/phase_decks/NN_<name>/`` and
    list them, in run order, as ``gen_result["phase_decks"]`` -- so a run that
    stops after generation (no executor) leaves every deck on disk, not only the
    first, for a person or a batch job to run in order."""
    stale = Path(output_dir) / "phase_decks"      # a structure retry reuses output_dir
    if stale.is_dir():
        shutil.rmtree(stale, ignore_errors=True)
    phases = gen_result.get("phases") or []
    if len(phases) < 2:
        return
    listed = []
    for i, ph in enumerate(phases, start=1):
        name = Path(str(ph.get("name") or f"phase_{i}")).name
        d = Path(output_dir) / "phase_decks" / f"{i:02d}_{name}"
        d.mkdir(parents=True, exist_ok=True)
        for fname, contents in (ph.get("input_files") or {}).items():
            if isinstance(contents, str):
                (d / Path(fname).name).write_text(contents, encoding="utf-8")
        listed.append({"name": name, "dir": str(d), "carry": ph.get("carry") or {}})
    gen_result["phase_decks"] = listed


def _phase_run_note(gen_result: Dict[str, Any]) -> Optional[str]:
    """How to run a multi-phase deck by hand (no executor ran it)."""
    decks = gen_result.get("phase_decks") or []
    if len(decks) < 2:
        return None
    steps = []
    for d in decks:
        carry = ", ".join(f"{src} -> {dst}" for dst, src in (d.get("carry") or {}).items())
        steps.append(f"{Path(d['dir']).name}" + (f" (first copy the previous run's {carry})" if carry else ""))
    return (f"This calculation is {len(decks)} runs that must run in order, in one folder: "
            + "; ".join(steps) + ". Every deck is under phase_decks/; only the first is in "
            "the run folder.")


def _validation_files(gen_result: Dict[str, Any]) -> Dict[str, str]:
    """The files the pre-run validator reviews: the run's ``input_files`` plus,
    for a multi-phase run, every later phase's files that differ from them,
    named ``<phase>/<file>`` (DFT phases reuse filenames such as INCAR, so a
    later deck cannot share the first deck's names). Files identical to the
    first deck's are not repeated, so engines whose ``input_files`` already
    hold every phase (molecular QC) are unchanged."""
    files = _collect_input_files(gen_result)
    phases = gen_result.get("phases") or []
    for ph in phases[1:]:
        for name, content in (ph.get("input_files") or {}).items():
            if isinstance(content, str) and files.get(name) != content:
                key = name if name not in files else f"{ph.get('name', 'phase')}/{name}"
                n = 2
                while key in files and files[key] != content:
                    key = f"{ph.get('name', 'phase')}_{n}/{name}"
                    n += 1
                files[key] = content
    return files


def _collect_input_files(gen_result: Dict[str, Any]) -> Dict[str, str]:
    """Return ``{filename: contents}`` from a generation result.

    Reads the normalized ``input_files`` map every ``_generate_inputs``
    branch produces. Values may be inlined contents or paths; paths are
    read so the InputValidator always receives contents. No engine-specific
    filenames are assumed.
    """
    contents: Dict[str, str] = {}
    files = gen_result.get("input_files")
    if not isinstance(files, dict):
        return contents
    for name, val in files.items():
        if not isinstance(val, str):
            continue
        try:
            p = Path(val)
            if p.exists():
                contents[name] = p.read_text()
                continue
        except (OSError, ValueError):
            pass
        contents[name] = val
    return contents
