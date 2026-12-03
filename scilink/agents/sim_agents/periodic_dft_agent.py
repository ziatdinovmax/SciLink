# scilink/agents/sim_agents/periodic_dft_agent.py
"""
Periodic-DFT simulation agent. Handles planewave / pseudopotential
DFT codes (VASP, QE, ABINIT, CP2K, ...) via skill bundles.

Software-specific behavior (INCAR vs &control namelist vs ABINIT input,
PAW pseudopotentials vs norm-conserving, etc.) lives in the per-engine
skill bundles at scilink/skills/periodic_dft/<engine>/<engine>.md and
the sibling tools modules. The agent class is scale-aware (periodic
DFT) and software-agnostic.

Today VASP is the only fully wired engine. Adding QE / ABINIT / CP2K
is a sibling skill bundle drop-in.
"""

import os
import re
import json
import logging
from typing import Optional
from ...auth import (
    get_internal_proxy_key,
    require_vendor_credentials,
)
from ...wrappers.openai_wrapper import OpenAIAsGenerativeModel
from ...wrappers.litellm_wrapper import LiteLLMGenerativeModel
from ._deprecation import normalize_params


class PeriodicDFTAgent:
    """Periodic / pseudopotential DFT agent.

    Scale-aware (periodic DFT), software-agnostic. Engine-specific
    behavior lives in skill bundles at
    ``scilink/skills/periodic_dft/<engine>/<engine>.md``.

    Currently supports VASP via the ``vasp`` skill bundle; QE / ABINIT /
    CP2K are extension points (drop in a sibling bundle).
    """

    SKILL_DOMAIN = "periodic_dft"

    @classmethod
    def supported_software(cls) -> list:
        """
        Auto-discover engine names this agent can currently handle.

        Returns every skill bundle name found for the agent's
        ``SKILL_DOMAIN`` across both built-in skills and any user-
        provided roots from ``$SCILINK_SKILLS_PATH``. A user dropping
        in their own ``periodic_dft/cp2k/cp2k.md`` will see ``cp2k``
        appear in the list with no source-code changes.

        Re-evaluated on each call so adding bundles or env-var entries
        mid-process takes effect immediately. Used by the orchestrator's
        routing layer to decide which engines are reachable.
        """
        from ...skills.loader import list_skills
        return list_skills(domain=cls.SKILL_DOMAIN)

    def __init__(self, api_key: str = None,
                 model_name: str = "claude-opus-5-5",
                 base_url: Optional[str] = None,
                 # Legacy params
                 local_model: str = None,
                 google_api_key: str = None):
        """
        Initialize PeriodicDFTAgent.

        Parameters
        ----------
        api_key : str, optional
            API key for the LLM provider.
        model_name : str, optional
            Model name to use.
        base_url : str, optional
            Base URL for internal proxy.

        Software-specific project-config / deterministic-enforcement
        layers (e.g. ``VASPProjectConfig``) come from the engine's skill
        bundle, selected by ``software``, so this agent stays
        software-agnostic.
        """
        self.logger = logging.getLogger(__name__)
        api_key, base_url = normalize_params(
            api_key=api_key,
            google_api_key=google_api_key,
            base_url=base_url,
            local_model=local_model,
            source="PeriodicDFTAgent"
        )

        if base_url:
            if api_key is None:
                api_key = get_internal_proxy_key()
            self.model = OpenAIAsGenerativeModel(
                model=model_name,
                api_key=api_key,
                base_url=base_url
            )
        else:
            if api_key is None:
                require_vendor_credentials(model_name)
            self.model = LiteLLMGenerativeModel(
                model=model_name,
                api_key=api_key
            )

        self.generation_config = None

    # Backward-compat: previous skill name was "vasp_input_generation" living
    # under the old skills/vasp/ tree. After the periodic-DFT refactor it's
    # just "vasp" under skills/periodic_dft/.
    _LEGACY_SKILL_ALIASES = {"vasp_input_generation": "vasp"}

    def _load_skill(self, skill: str) -> dict:
        """
        Load a periodic-DFT skill bundle (default: ``vasp``).

        Parameters
        ----------
        skill : str
            Skill name (resolved from ``scilink/skills/periodic_dft/``)
            or path to a .md file.

        Returns
        -------
        dict with skill_name and skill_sections, or empty skill state
        on failure.
        """
        resolved = self._LEGACY_SKILL_ALIASES.get(skill, skill)
        try:
            from ...skills.loader import load_skill
            parsed = load_skill(resolved, domain=self.SKILL_DOMAIN)
            self.logger.info(
                f"Loaded {self.SKILL_DOMAIN} skill: {parsed.get('name', resolved)}"
            )
            return {
                "skill_name": parsed.get("name", resolved),
                "skill_sections": parsed,
            }
        except FileNotFoundError:
            self.logger.warning(
                f"Skill '{resolved}' not found under '{self.SKILL_DOMAIN}' — "
                f"proceeding without domain skill"
            )
            return {"skill_name": None, "skill_sections": None}
        except Exception as e:
            self.logger.warning(f"Failed to load skill '{resolved}': {e}")
            return {"skill_name": None, "skill_sections": None}

    def _build_prompt(self, structure_content: str, request: str,
                      software: str,
                      skill_sections: Optional[dict] = None,
                      native_structure_file: Optional[str] = None,
                      required_observables: Optional[list] = None,
                      pseudo_block: str = "",
                      order_block: str = "",
                      final_structure_file: Optional[str] = None) -> str:
        """
        Build the full prompt, injecting skill content if available.

        Scaffold is software-agnostic — engine-specific guidance comes
        entirely from the loaded skill bundle's planning / implementation
        / validation sections. The ``software`` argument is interpolated
        into the scaffold so the LLM knows which engine's canonical
        filenames to emit (e.g. INCAR + KPOINTS for VASP, qe.in for QE).

        Parameters
        ----------
        structure_content : str
            Raw text of the structure file (e.g. POSCAR for VASP,
            <name>.xyz / CIF for others). Passed verbatim to the LLM.
        request : str
            User's natural-language description of the calculation.
        software : str
            Which engine's inputs to generate (lowercased keyword the
            skill bundle was indexed by, e.g. ``"vasp"``, ``"qe"``).
        skill_sections : dict, optional
            Parsed skill sections from ``load_skill()``. Each present
            section is prepended as its own labelled block.
        final_structure_file : str, optional
            Where the engine writes a run's final geometry (skill frontmatter
            ``final_structure_file``). When it and ``native_structure_file``
            are both declared, the prompt offers a multi-phase answer: later
            phases start from the previous phase's final geometry.
        """
        skill_parts = []
        if skill_sections:
            for section_name in ("planning", "implementation", "validation"):
                content = skill_sections.get(section_name)
                if content:
                    # Guidance a skill marks <!-- phases --> ... <!-- /phases -->
                    # applies only when several runs are offered: a caller that
                    # runs one deck must not be told to return phases.
                    if native_structure_file and final_structure_file:
                        content = re.sub(r"<!--\s*/?phases\s*-->\n?", "", content)
                    else:
                        content = re.sub(r"<!--\s*phases\s*-->.*?<!--\s*/phases\s*-->\n?",
                                         "", content, flags=re.S)
                    skill_parts.append(
                        f"## {section_name.title()}\n{content}"
                    )

        # Target observables are a first-class co-input: convergence targets,
        # functional, k-point density, smearing, and output flags are chosen to
        # yield them, not inferred from the request prose alone.
        from .contradictions import format_requirements_for_prompt
        obs_lines = format_requirements_for_prompt(required_observables or [])
        obs_block = (
            "**Target observables** — choose settings (functional, k-point "
            "density, smearing, convergence, output flags) so each of these is "
            f"obtainable from the calculation:\n{obs_lines}\n\n"
        ) if obs_lines else ""

        base = (
            f"You are an expert in periodic / pseudopotential DFT "
            f"calculations using {software.upper()}.\n\n"
            f"Your task is to generate the input file(s) needed for "
            f"the requested calculation, following the guidance above.\n\n"
            f"**Structure file content** (use as-is, do not modify):\n"
            f"```\n{structure_content}\n```\n\n"
            f"**User request:**\n{request}\n\n"
            f"{obs_block}"
            f"{order_block}"
            f"{pseudo_block}"
            f"**Output format:** Return ONLY a JSON object with this "
            f"structure:\n"
            f"```json\n"
            f"{{\n"
            f'  "input_files": {{\n'
            f'    "<filename>": "<full file content>"\n'
            f"    ...\n"
            f"  }},\n"
            f'  "notes": "<any caveats, assumptions, or recommendations>"\n'
            f"}}\n"
            f"```\n\n"
            f"Pick the canonical filenames the {software.upper()} engine "
            f"expects (e.g. INCAR + KPOINTS for VASP, qe.in for QE, "
            f"<name>.abi for ABINIT). Filenames are case-sensitive."
        )
        if native_structure_file and final_structure_file:
            base += (
                f"\n\n**Several runs:** if one {software.upper()} run cannot "
                f"answer the request (see the skill's guidance on phases), return "
                f"`phases` INSTEAD of `input_files`:\n"
                f"```json\n"
                f"{{\n"
                f'  "phases": [\n'
                f'    {{"name": "<short name>", "input_files": {{"<filename>": "<content>", ...}}}},\n'
                f"    ...\n"
                f"  ],\n"
                f'  "notes": "..."\n'
                f"}}\n"
                f"```\n"
                f"The phases run in order in one folder. Each phase after the "
                f"first starts from the previous phase's final structure "
                f"(`{final_structure_file}` becomes its `{native_structure_file}`), "
                f"so write `{native_structure_file}` for none of them. Use a "
                f"single deck whenever one run is enough."
            )
        elif native_structure_file:
            base += (
                f"\n\n**One run:** this request is run as a single deck. Return "
                f"`input_files` only, never `phases`, even where the guidance "
                f"describes a multi-step calculation; compute the requested "
                f"quantity in one run as well as one run allows."
            )
        if native_structure_file:
            base += (
                f"\n\nThe structure/coordinate file (`{native_structure_file}`) is "
                f"written automatically from the structure above — do NOT emit "
                f"`{native_structure_file}` yourself; generate only the remaining "
                f"input files (calculation settings, k-points, etc.). The structure "
                f"above is provided so you can choose those settings appropriately."
            )
        if skill_parts:
            return "\n\n".join(skill_parts) + "\n\n---\n\n" + base
        return base

    def _parse_response(self, response_text: str) -> dict:
        """
        Robustly parse LLM response, handling common formatting issues.
        """
        text = response_text.strip()

        # Try direct JSON parse
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Try extracting from markdown code block
        code_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL)
        if code_match:
            try:
                return json.loads(code_match.group(1))
            except json.JSONDecodeError:
                pass

        # Try finding JSON object boundaries
        start = text.find('{')
        end = text.rfind('}')
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                pass

        raise ValueError(f"Could not parse JSON from LLM response: {text[:200]}...")

    @staticmethod
    def _phase_spec(skill_state) -> tuple:
        """(final_structure_file, phase_outputs) from the skill frontmatter.
        An engine can chain phases only when it declares where a run writes its
        final geometry; ``phase_outputs`` are the files kept per phase."""
        meta = ((skill_state or {}).get("skill_sections") or {}).get("meta") or {}
        outputs = meta.get("phase_outputs") or []
        return meta.get("final_structure_file"), list(outputs) if isinstance(outputs, list) else []

    @staticmethod
    def _native_structure_spec(skill_state) -> tuple:
        """(filename, ASE format) for the engine's separate coordinate file, as
        declared in the skill frontmatter, or (None, None). Engines that embed
        coordinates in their main input (e.g. QE) declare neither."""
        meta = ((skill_state or {}).get("skill_sections") or {}).get("meta") or {}
        return meta.get("structure_file"), meta.get("structure_format")

    def _inject_native_structure(self, result: dict, structure_file: str,
                                 skill_state) -> None:
        """Write the engine-native coordinate file deterministically from the
        generated structure (via ASE), overwriting any LLM-authored copy.

        Structure generation emits portable coordinates (extended XYZ); the
        engine's coordinate input (e.g. a VASP POSCAR) is produced here, exactly,
        rather than relying on the LLM to transcribe positions. No-op for engines
        whose skill declares no separate coordinate file (e.g. QE embeds the
        geometry in its main input)."""
        if not isinstance(result.get("input_files"), dict):
            return
        rendered = self._render_native_structure(structure_file, skill_state)
        if rendered:
            fname, text = rendered
            result["input_files"][fname] = text
            self.logger.info(
                f"Wrote deterministic {fname} from "
                f"{os.path.basename(structure_file)}"
            )

    def _render_native_structure(self, structure_file: str,
                                 skill_state) -> Optional[tuple]:
        """(filename, contents) of the engine-native coordinate file, or None."""
        fname, fmt = self._native_structure_spec(skill_state)
        if not (fname and fmt):
            return None
        try:
            import io
            from ase.io import read as _ase_read, write as _ase_write
            atoms = _ase_read(structure_file)
            buf = io.StringIO()
            # VASP requires atoms grouped by species (one count per element on
            # the POSCAR element line). A packmol-generated box is interleaved
            # by molecule (e.g. O H O H ... Mg Na ...), which VASP rejects and
            # which breaks any element-ordered POTCAR assembly. ASE's VASP
            # writer sorts atoms by symbol when sort=True. Restricted to the
            # vasp format so other engines' writers (which may not accept the
            # kwarg) are unaffected.
            write_kwargs = {"sort": True} if fmt == "vasp" else {}
            _ase_write(buf, atoms, format=fmt, **write_kwargs)
            return fname, buf.getvalue()
        except Exception as e:
            self.logger.warning(f"Could not write deterministic {fname}: {e}")
            return None

    def _atom_order_block(self, structure_file: str, skill_state) -> str:
        """Prompt note giving the atom order of the engine-native coordinate
        file, which can differ from the structure file shown to the model (the
        VASP POSCAR is grouped by species), so per-atom tags follow it."""
        rendered = self._render_native_structure(structure_file, skill_state)
        if not rendered:
            return ""
        fname, text = rendered
        try:
            import io
            from ase.io import read as _ase_read
            _, fmt = self._native_structure_spec(skill_state)
            symbols = _ase_read(io.StringIO(text), format=fmt).get_chemical_symbols()
        except Exception as e:
            self.logger.debug(f"atom order unavailable: {e}")
            return ""
        runs: list = []
        for sym in symbols:
            if runs and runs[-1][0] == sym:
                runs[-1][1] += 1
            else:
                runs.append([sym, 1])
        order = ", ".join(f"{sym} {n}" for sym, n in runs)
        return (
            f"**Atom order in {fname}** (written for you; may differ from the "
            f"structure file above): {order}. Write every per-atom tag "
            f"(e.g. MAGMOM) in this order.\n\n"
        )

    # ── pseudopotentials (engine-neutral contract, #786) ──────────────
    # The LLM picks a variant per element; the engine skill's hooks supply the
    # recommended defaults and the local inventory, render the spec + prep
    # script, and the pipeline runs the prep script before the engine.

    @staticmethod
    def _pseudo_meta(skill_state) -> dict:
        meta = ((skill_state or {}).get("skill_sections") or {}).get("meta") or {}
        block = meta.get("pseudopotentials")
        return block if isinstance(block, dict) else {}

    def _pseudopotential_context(self, structure_file: str, skill_state,
                                 software: str) -> Optional[dict]:
        """Defaults + local inventory for the structure's elements, or None
        when the engine skill does not declare the contract."""
        if not self._pseudo_meta(skill_state):
            return None
        try:
            from ase.io import read as _ase_read
            from ...skills._shared._registry import get_tool_function
            elements = list(dict.fromkeys(_ase_read(structure_file).get_chemical_symbols()))
            defaults = get_tool_function(
                "default_pseudopotentials", active_skills=[software])(elements=elements)
            try:
                listing = get_tool_function(
                    "list_pseudopotentials", active_skills=[software])(elements=elements)
            except LookupError:
                listing = None
            return {"elements": elements, "defaults": defaults, "listing": listing}
        except Exception as e:
            self.logger.warning(f"Pseudopotential context unavailable: {e}")
            return None

    @staticmethod
    def _pseudo_prompt_block(ctx: Optional[dict]) -> str:
        if not ctx:
            return ""
        lines = []
        for el in ctx["elements"]:
            line = f"- {el}: recommended `{ctx['defaults'].get(el, el)}`"
            avail = (ctx.get("listing") or {}).get(el)
            if avail:
                opts = ", ".join(
                    f"`{a['variant']}`"
                    + (f" (ZVAL {a['zval']:g}, ENMAX {a['enmax']:g} eV)"
                       if a.get("zval") is not None and a.get("enmax") is not None else "")
                    for a in avail)
                line += f"; installed: {opts}"
            lines.append(line)
        note = ("" if ctx.get("listing") is not None else
                " (the library is not readable here; the choice is checked when the run starts)")
        return (
            f"**Pseudopotentials**{note}:\n" + "\n".join(lines) + "\n"
            "Keep the recommended variant unless the physics calls for another. "
            "To deviate, add a top-level `\"pseudopotentials\"` object to the JSON: "
            "`{\"<El>\": {\"variant\": \"<name>\", \"reason\": \"<why>\"}}` "
            "(list only elements you change). Set ENCUT from the ENMAX of the "
            "variants used. Do not emit POTCAR or POTCAR.spec.\n\n"
        )

    def _inject_pseudopotentials(self, result: dict, ctx: Optional[dict],
                                 software: str, agent_choice=None,
                                 overrides: Optional[dict] = None) -> None:
        """Resolve the choice and add the spec + prep script to ``input_files``;
        record the choice, its sources, and any warnings under
        ``result["pseudopotentials"]`` and the prep step as
        ``result["pre_run_command"]``."""
        if not ctx or not isinstance(result.get("input_files"), dict):
            return
        try:
            from ...skills._shared._registry import get_tool_function
            from ...skills._shared.pseudopotentials import resolve_pseudopotentials

            def hook(name):
                return get_tool_function(name, active_skills=[software])

            files = result["input_files"]
            listing = ctx.get("listing")
            # The prompt showed the default (PBE) set; if the generated inputs
            # select another functional set, ground the choice in that one.
            try:
                pp_set = hook("pseudopotential_set")(input_files=files)
            except LookupError:
                pp_set = None
            if pp_set and listing is not None:
                listing = hook("list_pseudopotentials")(
                    elements=ctx["elements"], gga=pp_set)
            inventory = (None if listing is None else
                         {el: [a["variant"] for a in v] for el, v in listing.items()})
            choice, warnings = resolve_pseudopotentials(
                ctx["elements"], ctx["defaults"],
                agent_choice=agent_choice if isinstance(agent_choice, dict) else None,
                user_map=overrides, inventory=inventory)
            species = []
            try:
                species = hook("poscar_species")(poscar_text=files.get("POSCAR", ""))
            except LookupError:
                pass
            files.update(hook("render_pseudopotential_prep")(choice=choice, species=species))
            files.pop("POTCAR", None)  # never an LLM-authored POTCAR
            record = {"choice": choice, "warnings": warnings}
            if listing is not None:
                enmax = {el: next((a.get("enmax") for a in listing.get(el, [])
                                   if a["variant"] == c["variant"]), None)
                         for el, c in choice.items()}
                record["enmax"] = enmax
                try:
                    finding = hook("check_encut_floor")(
                        incar_text=files.get("INCAR", ""), enmax=enmax)
                except LookupError:
                    finding = None
                if finding:
                    record["warnings"].append(finding)
            result["pseudopotentials"] = record
            result["pre_run_command"] = hook("pre_run_command")()
            for w in record["warnings"]:
                self.logger.warning(f"pseudopotentials: {w}")
        except Exception as e:
            self.logger.warning(f"Could not resolve pseudopotentials: {e}")

    def generate_inputs(self, structure_file: str,
                        request: str,
                        software: str = "vasp",
                        skill: Optional[str] = None,
                        required_observables: Optional[list] = None,
                        pseudopotential_overrides: Optional[dict] = None,
                        allow_phases: bool = False) -> dict:
        """
        Generate input files for a periodic-DFT calculation.

        Scale-aware, software-agnostic entry point. The ``software``
        argument names the engine (which must have a matching skill
        bundle at ``scilink/skills/periodic_dft/<software>/``); the
        skill bundle's content drives all engine-specific behavior.

        Parameters
        ----------
        structure_file : str
            Path to the structure file (POSCAR / CIF / XYZ / engine-
            specific). Read as raw text and passed verbatim to the LLM
            (the skill bundle tells the LLM how to interpret it).
        request : str
            Natural-language description of the calculation.
        software : str, optional
            Which engine's inputs to generate. Default ``"vasp"``.
        skill : str, optional
            Skill bundle name to load. Defaults to ``software`` (so
            ``software="vasp"`` loads the ``vasp`` skill bundle). Pass
            an explicit name (or full path to a .md file) to override.
            Set to None to skip skill loading.

        pseudopotential_overrides : dict, optional
            ``{element: variant}`` that always wins over the agent's choice and
            the skill default (e.g. a project's ``VASPConfig.potcar_map``).
            Used only when the engine skill declares a ``pseudopotentials:``
            block.
        allow_phases : bool
            Offer a multi-phase answer (relax, then a property on the relaxed
            geometry) when the engine skill can chain runs. Only a caller that
            runs every phase (the workflow's campaign) should pass True; others
            get a single deck, so no phase is silently dropped.

        Returns
        -------
        dict with keys:
            status      : "success" or "error"
            software    : echo of the software argument
            input_files : {filename: content} dict for every input file
                          the agent generated (e.g. {"INCAR": "...",
                          "KPOINTS": "..."} for VASP)
            notes       : optional caveats / recommendations from the LLM
            message     : present on error only
        """
        try:
            with open(structure_file, 'r') as f:
                structure_content = f.read()
        except Exception as e:
            return {
                "status": "error",
                "message": f"Failed to read structure file: {e}",
            }

        skill_sections = None
        skill_state = None
        chosen_skill = skill if skill is not None else software
        if chosen_skill:
            skill_state = self._load_skill(chosen_skill)
            skill_sections = skill_state.get("skill_sections")

        native_file, _ = self._native_structure_spec(skill_state)
        pseudo_ctx = self._pseudopotential_context(structure_file, skill_state, software)
        prompt = self._build_prompt(
            structure_content=structure_content,
            request=request,
            software=software,
            skill_sections=skill_sections,
            native_structure_file=native_file,
            required_observables=required_observables,
            pseudo_block=self._pseudo_prompt_block(pseudo_ctx),
            order_block=self._atom_order_block(structure_file, skill_state),
            final_structure_file=(self._phase_spec(skill_state)[0]
                                  if allow_phases else None),
        )

        try:
            response = self.model.generate_content(
                prompt, generation_config=self.generation_config
            )
            result = self._parse_response(response.text)
        except Exception as e:
            return {
                "status": "error",
                "message": f"Generation failed: {e}",
            }

        # Backward-compat: if the LLM returns the legacy VASP-flat shape
        # (top-level "incar" / "kpoints"), collapse it into input_files.
        if "input_files" not in result:
            legacy_files = {}
            for legacy_key, canonical_name in (
                ("incar", "INCAR"),
                ("kpoints", "KPOINTS"),
                ("poscar", "POSCAR"),
            ):
                if legacy_key in result:
                    legacy_files[canonical_name] = result.pop(legacy_key)
            if legacy_files:
                result["input_files"] = legacy_files

        # Multi-phase answer: the first phase becomes `input_files` (so every
        # single-deck consumer sees a normal deck); later phases are finished
        # after the first one below.
        later_phases, phase_error = self._split_phases(result, skill_state, allow_phases)
        if phase_error:
            return {"status": "error", "message": phase_error, "raw_result": result}

        if not isinstance(result.get("input_files"), dict):
            return {
                "status": "error",
                "message": (
                    "LLM response did not include an 'input_files' object"
                ),
                "raw_result": result,
            }

        # ── pre-submit syntax pass ────────────────────────────────────
        # Engine-neutral: ask the active engine's skill bundle for its
        # syntax checker/fixer via the registry. The agent never names an
        # engine or imports a bundle by path — an engine with no such
        # tools simply skips this advisory pass. See CLAUDE.md
        # "Engine-neutral contracts" and the skill-bundle callables pattern.
        result["input_files"], check = self._syntax_pass(result["input_files"], software)
        if check is not None:
            result["syntax_check"] = check

        # Deterministic engine-native coordinate file (exact coordinates).
        self._inject_native_structure(result, structure_file, skill_state)
        result["input_files"] = self._complete_deck(result, result["input_files"], software)
        # Pseudopotentials: resolve the LLM's choice and add the spec + prep script.
        self._inject_pseudopotentials(
            result, pseudo_ctx, software,
            agent_choice=result.pop("pseudopotentials", None),
            overrides=pseudopotential_overrides)

        if later_phases:
            self._finish_phases(result, later_phases, skill_state, software)

        result["status"] = "success"
        result["software"] = software
        return result

    def _syntax_pass(self, files: dict, software: str) -> tuple:
        """Run the engine skill's advisory syntax checker / fixer on one deck.
        Returns ``(files, record)``; ``record`` is None when there was nothing
        to report. Never raises: the check must not block generation."""
        try:
            from ...skills._shared._registry import get_tool_function
            try:
                checker = get_tool_function("check_input_syntax", active_skills=[software])
            except LookupError:
                return files, None
            issues = checker(input_files=files)
            if not issues:
                return files, None
            applied: list = []
            try:
                fixer = get_tool_function("apply_input_syntax_fixes", active_skills=[software])
            except LookupError:
                fixer = None
            if fixer is not None:
                files, applied = fixer(input_files=files, issues=issues)
                for a in applied:
                    self.logger.info("pre-submit syntax fix: %s → %s",
                                     a.get("renamed_from"), a.get("renamed_to"))
            return files, {"issues": issues, "applied_fixes": applied}
        except Exception as exc:
            self.logger.warning("input syntax check failed: %s", exc)
            return files, None

    def _complete_deck(self, result: dict, files: dict, software: str,
                       structure: Optional[str] = None, phase: str = "") -> dict:
        """Let the engine skill fill in settings computed from the structure (VASP:
        the dipole centre). Recorded under ``syntax_check``; never raises."""
        try:
            from ...skills._shared._registry import get_tool_function
            try:
                complete = get_tool_function("complete_inputs", active_skills=[software])
            except LookupError:
                return files
            files, added = complete(input_files=files, structure=structure)
            if added:
                lines = [f"{phase}: {a}" if phase else a for a in added]
                if not isinstance(result.get("syntax_check"), dict):
                    result["syntax_check"] = {}
                result["syntax_check"].setdefault("completed", []).extend(lines)
                result["warnings"] = list(result.get("warnings") or []) + lines
                self.logger.info("deck completed: %s", "; ".join(added))
        except Exception as exc:
            self.logger.warning("deck completion failed: %s", exc)
        return files

    def _split_phases(self, result: dict, skill_state, allow_phases: bool = True) -> tuple:
        """Normalize a ``phases`` answer. Returns ``(later_phases, error)``: the
        first phase's files move to ``result["input_files"]``; the later phases
        (``[{name, input_files}]``) are returned to be finished after the first.
        A one-phase answer is just a single deck."""
        phases = result.pop("phases", None)
        if phases is None or (phases == [] and isinstance(result.get("input_files"), dict)):
            return [], None            # absent, or empty beside a complete deck
        if not isinstance(phases, list) or not phases or not all(
                isinstance(p, dict) and isinstance(p.get("input_files"), dict) for p in phases):
            result["phases"] = phases  # kept for raw_result
            return [], "LLM 'phases' must be a non-empty list of {name, input_files}"
        final_file, _ = self._phase_spec(skill_state)
        native_file, _ = self._native_structure_spec(skill_state)
        if len(phases) > 1 and not allow_phases:
            result["phases"] = phases
            return [], ("several runs (phases) were returned, but this caller runs "
                        "a single deck")
        if len(phases) > 1 and not (final_file and native_file):
            result["phases"] = phases
            return [], ("the engine skill declares no final_structure_file, so its "
                        "runs cannot be chained into phases")
        if "input_files" in result:
            self.logger.warning("reply had both 'phases' and 'input_files'; using 'phases'")
        result["input_files"] = dict(phases[0]["input_files"])
        if len(phases) == 1:
            return [], None
        result["phase_names"] = [str(p.get("name") or f"phase_{i + 1}")
                                 for i, p in enumerate(phases)]
        return [{"name": result["phase_names"][i], "input_files": dict(p["input_files"])}
                for i, p in enumerate(phases) if i > 0], None

    def _finish_phases(self, result: dict, later: list, skill_state, software: str) -> None:
        """Build ``result["phases"]`` once the first deck is complete. Every
        later phase gets the syntax pass and the first deck's generated support
        files (pseudopotential spec + prep script), never its own structure
        file, and carries the previous phase's final structure into it."""
        native_file, _ = self._native_structure_spec(skill_state)
        final_file, keep = self._phase_spec(skill_state)
        first = result["input_files"]
        support = {}
        pseudo = (((skill_state or {}).get("skill_sections") or {}).get("meta") or {}
                  ).get("pseudopotentials") or {}
        for key in ("spec_file", "prep_script"):
            name = pseudo.get(key)
            if name and name in first:
                support[name] = first[name]
        phases = [{"name": result["phase_names"][0], "input_files": dict(first),
                   "keep_outputs": keep}]
        checks = []
        assembled = pseudo.get("assembled_file")     # e.g. POTCAR: written on the host, never by the LLM
        for ph in later:
            files = {k: v for k, v in ph["input_files"].items()
                     if k != native_file and k != assembled}
            files, check = self._syntax_pass(files, software)
            if check is not None:
                checks.append({"phase": ph["name"], **check})
            files = self._complete_deck(result, files, software, first.get(native_file), ph["name"])
            files.update(support)
            phases.append({"name": ph["name"], "input_files": files,
                           "carry": {native_file: final_file}, "keep_outputs": keep})
        result["phases"] = phases
        if checks:
            result.setdefault("syntax_check", {})["later_phases"] = checks
        self.logger.info("Generated %d phases: %s", len(phases),
                         " -> ".join(p["name"] for p in phases))

    def save_inputs(self, result: dict, output_dir: str = ".") -> dict:
        """
        Save every entry in ``result["input_files"]`` to ``output_dir``
        using the dict key as the literal filename. Software-agnostic.

        Returns a dict mapping each filename to the absolute path it
        was written to, plus ``"error"`` on failure.
        """
        if result.get("status") != "success":
            return {"error": "Generation was not successful"}

        input_files = result.get("input_files")
        if not isinstance(input_files, dict) or not input_files:
            return {"error": "No input_files to save"}

        os.makedirs(output_dir, exist_ok=True)
        saved: dict = {}
        try:
            for filename, content in input_files.items():
                path = os.path.join(output_dir, filename)
                with open(path, 'w', encoding="utf-8") as f:
                    f.write(content)
                saved[filename] = path
            return saved
        except Exception as e:
            return {"error": f"Save failed: {e}"}

    def apply_improvements(self, original_inputs: dict, validation_result: dict,
                           structure_file: str, request: str,
                           output_dir: str = ".",
                           software: str = "vasp",
                           skill: Optional[str] = None) -> dict:
        """
        Regenerate input files incorporating validation-suggested fixes.

        Software-agnostic. ``original_inputs`` is the same shape as
        ``generate_inputs()`` returns: ``{filename: content}``. The
        validation_result's ``suggested_adjustments`` are passed to the
        LLM verbatim — adjustment vocabulary (parameter names, etc.)
        is engine-specific and lives in the skill bundle.

        Parameters
        ----------
        original_inputs : dict
            Mapping {filename: content} of the inputs to improve.
        validation_result : dict
            Validation result. Expected keys: ``validation_status``
            (``"needs_adjustment"`` triggers regeneration), and
            ``suggested_adjustments`` (a list of {parameter, current,
            suggested, reason} entries).
        structure_file : str
            Path to the structure file (re-read so the LLM has full
            context for the regeneration).
        request : str
            Original natural-language request.
        output_dir : str
            Directory where improved files are written.
        software : str
            Engine name (default ``"vasp"``).
        skill : str, optional
            Skill name. Defaults to ``software``.
        """
        if validation_result.get("validation_status") != "needs_adjustment":
            return {
                "status": "no_changes",
                "message": "No improvements needed",
            }

        adjustments = validation_result.get("suggested_adjustments", [])
        if not adjustments:
            return {"status": "error", "message": "No adjustments available"}

        try:
            with open(structure_file, 'r') as f:
                structure_content = f.read()
        except Exception as e:
            return {
                "status": "error",
                "message": f"Failed to read structure file: {e}",
            }

        improvement_lines = [
            "IMPROVEMENT INSTRUCTIONS:",
            "Modify the provided input file(s) according to these "
            "literature-validated suggestions:",
            "",
        ]
        for adj in adjustments:
            improvement_lines.append(
                f"• {adj.get('parameter')}: "
                f"{adj.get('current_value')} → {adj.get('suggested_value')}"
            )
            improvement_lines.append(
                f"  Reason: {adj.get('reason')}"
            )
            improvement_lines.append("")
        improvement_lines.append(
            f"Literature assessment: "
            f"{validation_result.get('overall_assessment', '')}"
        )
        improvement_lines.append(
            "Regenerate the input file(s) with these changes applied."
        )
        improvement_instructions = "\n".join(improvement_lines)

        skill_sections = None
        skill_state = None
        chosen_skill = skill if skill is not None else software
        if chosen_skill:
            skill_state = self._load_skill(chosen_skill)
            skill_sections = skill_state.get("skill_sections")

        native_file, _ = self._native_structure_spec(skill_state)
        base_prompt = self._build_prompt(
            structure_content=structure_content,
            request=request,
            software=software,
            skill_sections=skill_sections,
            native_structure_file=native_file,
        )

        original_block = "\n\n".join(
            f"## ORIGINAL {filename} TO IMPROVE:\n{content}"
            for filename, content in original_inputs.items()
        )

        prompt = (
            f"{base_prompt}\n\n"
            f"{original_block}\n\n"
            f"{improvement_instructions}"
        )

        try:
            response = self.model.generate_content(
                prompt, generation_config=self.generation_config
            )
            result = self._parse_response(response.text)
        except Exception as e:
            self.logger.error(f"Failed to generate improved inputs: {e}")
            return {
                "status": "error",
                "message": f"Failed to generate improved inputs: {e}",
            }

        # Same legacy-shape rescue as generate_inputs
        if "input_files" not in result:
            legacy_files = {}
            for legacy_key, canonical in (
                ("incar", "INCAR"), ("kpoints", "KPOINTS"),
                ("poscar", "POSCAR"),
            ):
                if legacy_key in result:
                    legacy_files[canonical] = result.pop(legacy_key)
            if legacy_files:
                result["input_files"] = legacy_files

        if not isinstance(result.get("input_files"), dict):
            return {
                "status": "error",
                "message": "No input_files in LLM response",
                "raw_result": result,
            }

        # Keep the engine-native coordinate file exact (overwrite any LLM copy)
        # before writing the improved set to disk.
        self._inject_native_structure(result, structure_file, skill_state)
        result["input_files"] = self._complete_deck(result, result["input_files"], software)
        # Carry the pseudopotential spec + prep script over unchanged: the
        # improvement pass edits settings, not the pseudopotential choice.
        pmeta = self._pseudo_meta(skill_state)
        spec_name = pmeta.get("spec_file")
        if spec_name and spec_name in original_inputs:
            result["input_files"].pop("POTCAR", None)
            carried = {spec_name, pmeta.get("prep_script")}
            for name, content in original_inputs.items():
                if name in carried:
                    result["input_files"].setdefault(name, content)

        os.makedirs(output_dir, exist_ok=True)
        improved_paths = {}
        for filename, content in result["input_files"].items():
            path = os.path.join(output_dir, f"{filename}_improved")
            with open(path, 'w', encoding="utf-8") as f:
                f.write(content)
            improved_paths[filename] = path

        result.update({
            "status": "success",
            "software": software,
            "improvements_applied": True,
            "adjustments_count": len(adjustments),
            "improved_paths": improved_paths,
        })

        self.logger.info(
            f"Generated improved {software} inputs with "
            f"{len(adjustments)} literature-based corrections"
        )
        return result
