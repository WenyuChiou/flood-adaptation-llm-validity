"""Command line entry point for the floodllm paper workflow."""

from __future__ import annotations

import argparse
import importlib
import os
import subprocess
import sys
from pathlib import Path

from . import config, paths


PAPER_ARM_ORDER = ("think", "nothink")
ANALYSIS_ORDER = ("reliability", "invariance", "determinism", "sc_check", "fidelity")
ANALYSIS_MODULES = {
    "invariance": "floodllm.analysis.invariance",
    "determinism": "floodllm.analysis.determinism",
    "sc_check": "floodllm.analysis.sc_check",
    "fidelity": "floodllm.analysis.fidelity",
}
_SURVEY = config.SURVEY_CSV  # resolves to data/survey/... when present, else legacy root path
FIGURE_INPUTS = {
    "levels_spread": (_SURVEY, "singlerun_csv"),
    "structure": (_SURVEY, "singlerun_csv"),
    "dumbbell": (_SURVEY, "singlerun_csv"),
    "equity": (_SURVEY, "singlerun_csv"),
    "equity_dumbbell": (_SURVEY, "singlerun_csv"),
}


class CliError(RuntimeError):
    pass


def _resolve_elicitation_model(args, arm_cfg):
    """Resolve the model without letting a named arm silently run another model.

    New controlled-comparison arms lock their model in ``paths.ARMS``.  Older
    arms predate that contract and still require ``--model``.  A CLI override
    that disagrees with a locked arm is an error because it would write the
    wrong model's paid responses into that arm's checkpoint.
    """
    if args.mock:
        return "mock"
    locked = arm_cfg.get("model")
    if locked and args.model and args.model != locked:
        raise CliError(
            f"arm {args.arm!r} locks model={locked!r}; refusing --model {args.model!r}"
        )
    return locked or args.model or config.MODELS[0]


def _thinking_mode_for_prompt_variant(prompt_variant):
    """Keep the backend's reasoning mode aligned with the rendered response contract.

    Arm names are labels, not protocol definitions.  In particular, the full-37
    cue-ablation arms use the score-only ``itemwise_nothink_fullscale`` prompt but
    do not contain ``nothink`` in their names.  Reasoning-tuned local models can
    otherwise return reasoning with an empty answer field, leaving nothing for
    the strict score parser to read.
    """
    return "disabled" if "nothink" in (prompt_variant or "") else "auto"


def _abs_path(path):
    p = Path(path)
    return p if p.is_absolute() else paths.ROOT / p


def _display_path(path):
    p = Path(path)
    try:
        return p.resolve().relative_to(paths.ROOT).as_posix()
    except ValueError:
        return str(p)


def _arm_names(value):
    if value == "all":
        return [arm for arm in PAPER_ARM_ORDER if arm in paths.ARMS]
    names = [part.strip() for part in value.split(",") if part.strip()]
    if not names:
        raise CliError("no arms specified")
    unknown = [name for name in names if name not in paths.ARMS]
    if unknown:
        raise CliError(f"unknown arm(s): {', '.join(unknown)}")
    return names


def _normalize_list(value, default, allowed):
    if not value or value == "all":
        return list(default)
    names = [part.strip().replace("-", "_") for part in value.split(",") if part.strip()]
    unknown = [name for name in names if name not in allowed]
    if unknown:
        raise CliError(f"unknown item(s): {', '.join(unknown)}")
    return names


def _figure_targets(name):
    from .figures import FIGURE_REGISTRY

    if name == "all":
        return list(FIGURE_REGISTRY)
    normalized = name.replace("-", "_")
    if normalized not in FIGURE_REGISTRY:
        raise CliError(f"unknown figure: {name}")
    return [normalized]


def _run_reliability_table(write_table=False):
    script = paths.ROOT / "src" / "reliability_table.py"
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=paths.ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        check=False,
    )
    if proc.stdout:
        print(proc.stdout, end="")
    if proc.stderr:
        print(proc.stderr, end="", file=sys.stderr)
    if proc.returncode:
        raise CliError(f"reliability table failed with exit code {proc.returncode}")
    if write_table:
        out = paths.ROOT / "outputs" / "paper_tables" / "T4.1_measurement_CFA.txt"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(proc.stdout, encoding="utf-8")
        print(f"saved -> {_display_path(out)}")
    return proc.stdout


def _build_dataset(arm, run_id=1):
    from .datasets import aggregate_responses, extract_single_run, prepare_sem_dataset
    from .io import load_checkpoint

    cfg = paths.ARMS[arm]
    checkpoint = _abs_path(cfg["checkpoint"])
    responses, _done = load_checkpoint(str(checkpoint))
    if not responses:
        raise CliError(f"no responses loaded from {checkpoint}")
    n_runs = max(int(resp.run_id) for resp in responses)
    aggregated = aggregate_responses(responses, n_runs)
    if not aggregated:
        raise CliError(f"no complete profiles survived aggregation for arm {arm}")
    sem_df = prepare_sem_dataset(aggregated, items_by_con=items_by_con)
    # Extract the single-run CSV FIRST: it raises early on a bad checkpoint, so we
    # never overwrite the run-averaged build artifact before the single-run extraction
    # succeeds, keeping the two derived files in sync. Analysis reads single-run only;
    # the run-averaged CSV is kept as an optional robustness artifact.
    extract_single_run(arm, run_id=run_id)
    out = _abs_path(cfg["runavg_csv"])
    out.parent.mkdir(parents=True, exist_ok=True)
    sem_df.to_csv(out, index=False)
    print(f"[run-averaged] arm={arm} n={len(sem_df)} -> {_display_path(out)}")


def _run_analysis(name, arm):
    if name == "reliability":
        return _run_reliability_table(write_table=False)
    module_name = ANALYSIS_MODULES[name]
    module = importlib.import_module(module_name)
    return module.main(arm=arm)


def _run_figures(name, arm):
    from .figures import FIGURE_REGISTRY

    for target in _figure_targets(name):
        print(f"[figure] {target} arm={arm}")
        FIGURE_REGISTRY[target](arm=arm)


def _dry_run_figures(name, arm):
    missing = []
    cfg = paths.ARMS[arm]
    for target in _figure_targets(name):
        print(f"[figure:dry-run] {target} arm={arm}")
        inputs = FIGURE_INPUTS.get(target, ())
        if not inputs:
            print("  no file inputs")
            continue
        for item in inputs:
            rel = cfg[item] if item in cfg else item
            path = _abs_path(rel)
            print(f"  {_display_path(path)}")
            if not path.exists():
                missing.append(_display_path(path))
    if missing:
        raise CliError("missing figure input(s): " + ", ".join(missing))


def _run_tables(name, arm):
    from .tables import TABLE_REGISTRY

    targets = tuple(TABLE_REGISTRY) if name == "all" else (name,)
    for target in targets:
        print(f"[table] {target} arm={arm}")
        TABLE_REGISTRY[target](arm=arm)


def _save_usage(cfg, backend, model, resume=False, wall_s=None):
    """Persist cumulative token + time usage to the arm's usage_json (a drift-proof source for a
    cross-model compute table; it is read by floodllm/tables/to_docx.py::add_compute_table, and it
    is the recorded source the compute figures in the SI model-configuration and elicitation-
    protocol table -- si_numbering key "config" -- were transcribed from, though that table does
    not read this file programmatically). `wall_s` = this process's
    wall-clock seconds (the compute table's "elapsed time"; the backend only meters the model's own
    eval/total time). The in-memory backend counter resets each process, so a run split across
    several --resume invocations ACCUMULATES onto the prior JSON; a fresh (non-resume) run overwrites.
    Caveat: only gracefully-finished segments are recorded (a hard-killed process never reaches this
    dump) -- for exact totals across hard kills, derive per-run cost from the checkpoint call count,
    as the "config" table does for the 7-of-10 case.

    SI tables are named by KEY here, never by number: paper/si_numbering.py owns the numbering, so
    reordering the supplement cannot leave a stale "Table Sn" behind in this docstring."""
    import json
    path = cfg.get("usage_json")
    if not path or not hasattr(backend, "usage_summary"):
        return
    p = _abs_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    cur = backend.usage_summary()
    cur["model"] = model
    if wall_s is not None:
        cur["wall_clock_s"] = round(wall_s, 1)
    if resume and p.exists():
        prev = json.loads(p.read_text(encoding="utf-8"))
        for k in ("calls", "input_tokens", "output_tokens", "eval_ns", "total_ns"):
            cur[k] = int(prev.get(k, 0)) + int(cur.get(k, 0))
        cur["eval_duration_s"] = round(cur["eval_ns"] / 1e9, 1)
        cur["model_total_s"] = round(cur["total_ns"] / 1e9, 1)
        if wall_s is not None:
            cur["wall_clock_s"] = round(float(prev.get("wall_clock_s", 0)) + wall_s, 1)
    p.write_text(json.dumps(cur, indent=2), encoding="utf-8")
    print(f"[usage] saved -> {_display_path(p)} (cumulative calls={cur['calls']})")


def cmd_elicit(args):
    cfg = paths.ARMS.get(args.arm)
    if cfg is None:
        raise CliError(f"unknown arm: {args.arm}")
    if cfg.get("frozen"):
        raise CliError(f"Refusing to elicit frozen arm {args.arm!r}; use frozen checkpoints instead.")

    from . import config
    from .backends import get_backend
    from .datasets import aggregate_responses, prepare_sem_dataset
    from .elicit import _print_usage, run_experiment
    from .personas import load_survey

    import time
    _t0 = time.time()                 # wall-clock for this elicitation process -> usage_json
    survey = load_survey()
    model = _resolve_elicitation_model(args, cfg)
    cap = args.cap if args.cap is not None else (config.SMOKE_N_PROFILES if args.smoke else None)
    runs = args.runs or (config.SMOKE_N_RUNS if args.smoke else config.N_RUNS)
    prompt_variant = cfg.get(
        "prompt_variant",
        "itemwise_nothink" if "nothink" in args.arm else "itemwise",
    )
    # Score-only prompt variants MUST disable thinking: some Ollama models (e.g. the current
    # gemma4:12b, gemma4:e4b)
    # are reasoning-tuned and, left on "auto", emit reasoning-only output with EMPTY content -> the
    # score parser sees nothing and every construct fails. think=False forces direct scores.
    # Derive this from the actual prompt protocol, never from the arm's display name.
    # AnthropicBackend ignores `thinking` (sonnet never gets extended thinking anyway).
    thinking = _thinking_mode_for_prompt_variant(prompt_variant)
    # Everything that DEFINES the run comes from the arm, not from flags at the call site, so
    # `elicit --arm X` is fixed by one protocol and two arms differing only in model are comparable.
    full_instrument = bool(cfg.get("full_instrument"))
    # A brand-new arm has no directory yet, and _append_checkpoint does not create one: without
    # this the first record write fails -- AFTER the first household has already been elicited
    # and, on a paid backend, already been billed.
    _abs_path(cfg["checkpoint"]).parent.mkdir(parents=True, exist_ok=True)
    bk = {"thinking": thinking}
    if cfg.get("num_predict"):
        bk["num_predict"] = cfg["num_predict"]
    # Sampling controls belong to the arm for the same reason the model does:
    # the checkpoint must describe one fixed protocol.  In particular,
    # sonnet_full37 locks temperature=0.7 and top_k=64 to match Gemma on the
    # two controls Sonnet 4.6 accepts.
    bk["temperature"] = cfg.get("temperature", config.TEMPERATURE)
    for key in ("top_p", "top_k"):
        if cfg.get(key) is not None:
            bk[key] = cfg[key]
    if full_instrument and str(model).startswith("claude"):
        # The survey-faithful prompts are line-format and bare-integer, not JSON; the default
        # system instruction would contradict them on every call and buy a PAID retry.
        from .backends import _FORMAT_SYSTEM
        bk["system_prompt"] = _FORMAT_SYSTEM
    backend = get_backend(model, use_mock=args.mock, **bk)

    # Per-run provenance (analysis/RUN_METADATA_SPEC.md): tokens, model time and wall clock per
    # run, plus the routing coverage. It matters more here than on the local arms -- a paid API
    # run whose cost is only known as one lump sum at the end cannot be stopped early on a bad
    # trend, and cannot be reported per run afterwards.
    meta = None
    if full_instrument:
        from .runmeta import MeteredBackend, RunMetadata
        backend = MeteredBackend(backend)
        meta = RunMetadata(
            arm=args.arm, backend=backend, model=model,
            out_dir=str(_abs_path(cfg["checkpoint"]).parent),
            prompt_variant=prompt_variant, item_set="CONSTRUCT_ITEMS_FULL",
            items_by_con=config.CONSTRUCT_ITEMS_FULL, adaptation_routing="tenure",
            n_runs=runs, seed=args.seed,
            item_text=config.administered_item_text(),
            full_instrument=True, thinking=thinking,
            num_predict=cfg.get("num_predict", config.NUM_PREDICT),
            temperature=bk["temperature"])
    responses = run_experiment(
        survey,
        backend,
        cap,
        runs,
        seed=args.seed,
        checkpoint_path=str(_abs_path(cfg["checkpoint"])),
        prompt_variant=prompt_variant,
        overwrite=not args.resume,
        ablation=cfg.get("ablation"),   # None=main arm; "no_persona"/"no_flood"=Discussion ablations
        full_instrument=full_instrument,
        run_major=bool(cfg.get("run_major")),
        meta=meta,
    )
    if meta is not None:
        meta.write()
    items_by_con = config.CONSTRUCT_ITEMS_FULL if full_instrument else None
    aggregated = aggregate_responses(responses, runs, items_by_con=items_by_con)
    if not aggregated:
        raise CliError(f"no profiles survived parsing for arm {args.arm}")
    sem_df = prepare_sem_dataset(aggregated, items_by_con=items_by_con)
    out = _abs_path(cfg["runavg_csv"])
    out.parent.mkdir(parents=True, exist_ok=True)
    sem_df.to_csv(out, index=False)
    print(f"Done: arm={args.arm} n_obs={len(sem_df)} -> {_display_path(out)}")
    _print_usage(backend)
    _save_usage(cfg, backend, model, resume=args.resume, wall_s=time.time() - _t0)


def cmd_build_datasets(args):
    for arm in _arm_names(args.arm):
        print(f"== build-datasets: {arm} ==")
        _build_dataset(arm)


def cmd_analyze(args):
    names = _normalize_list(args.only, ANALYSIS_ORDER, set(ANALYSIS_ORDER))
    for name in names:
        print(f"== analyze: {name} arm={args.arm} ==")
        _run_analysis(name, args.arm)


def cmd_figures(args):
    if args.dry_run:
        _dry_run_figures(args.name, args.arm)
    else:
        _run_figures(args.name, args.arm)


def cmd_tables(args):
    _run_tables(args.name, args.arm)


def cmd_show_prompts(args):
    from . import config
    from .personas import build_profile, load_survey
    from .prompts import build_measurement_prompt, build_persona_prompt

    df = load_survey()
    groups = [args.group] if args.group else ["MG", "NMG"]
    first_persona = None
    for group in groups:
        matches = df.index[df["_group"] == group]
        if len(matches) == 0:
            raise CliError(f"no survey rows for group {group}")
        idx = int(matches[0])
        profile = build_profile(df.loc[idx], group, idx)
        persona = build_persona_prompt(profile)
        if first_persona is None:
            first_persona = persona
        print("=" * 78)
        print(f"PERSONA EXAMPLE ({group}, source row {idx})")
        print("=" * 78)
        print(persona)
        print()

    items = [(col, config.ITEM_TEXT[col]) for col in config.CONSTRUCT_ITEMS["TP"]]
    prompt = build_measurement_prompt(
        first_persona,
        items,
        variant=args.variant,
        construct="TP",
    )
    print("=" * 78)
    print(f"ITEMWISE MEASUREMENT PROMPT (construct = TP, variant = {args.variant})")
    print("=" * 78)
    print(prompt)


def cmd_verify_frozen(_args):
    from .io import verify_frozen

    records = verify_frozen()
    bad = [record for record in records if not record["ok"]]
    for record in records:
        status = "OK" if record["ok"] else "FAIL"
        print(f"[{status}] {record['path']}")
        if not record["ok"]:
            print(f"  expected: {record['expected']}")
            print(f"  actual:   {record['actual'] or record['error']}")
    return 1 if bad else 0


def cmd_reproduce_paper(args):
    from .io import append_provenance

    arms = _arm_names(args.arms)
    if cmd_verify_frozen(args) != 0:
        return 1

    for arm in arms:
        print(f"\n== reproduce: build-datasets {arm} ==")
        _build_dataset(arm)

    for arm in arms:
        for name in ANALYSIS_ORDER:
            print(f"\n== reproduce: analyze {name} {arm} ==")
            _run_analysis(name, arm)

    if not args.skip_figures:
        for arm in arms:
            print(f"\n== reproduce: figures all {arm} ==")
            _run_figures("all", arm)

    table_arm = "nothink" if "nothink" in arms else arms[0]
    print(f"\n== reproduce: tables all {table_arm} ==")
    _run_tables("all", table_arm)

    line = append_provenance(arms)
    print(f"[provenance] {line}")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m floodllm")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("elicit", help="run a non-frozen elicitation arm")
    p.add_argument("--arm", required=True)
    p.add_argument("--mock", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--model", default=None)
    p.add_argument("--runs", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cap", type=int, default=None)
    p.set_defaults(func=cmd_elicit)

    p = sub.add_parser("build-datasets", help="regenerate derived CSVs from frozen checkpoints")
    p.add_argument("--arm", choices=["all", *PAPER_ARM_ORDER], default="all")
    p.set_defaults(func=cmd_build_datasets)

    p = sub.add_parser("analyze", help="run SEM and analysis scripts")
    p.add_argument("--only", default="all")
    p.add_argument("--arm", choices=sorted(paths.ARMS), default="nothink")
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("figures", help="generate or dry-run paper figures")
    p.add_argument("name", nargs="?", default="all")
    p.add_argument("--arm", choices=sorted(paths.ARMS), default="nothink")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_figures)

    p = sub.add_parser("tables", help="generate paper tables")
    p.add_argument("name", nargs="?", choices=["all", "t1", "t2", "t3", "t4"], default="all")
    p.add_argument("--arm", choices=sorted(paths.ARMS), default="nothink")
    p.set_defaults(func=cmd_tables)

    p = sub.add_parser("show-prompts", help="print production persona and item prompts")
    p.add_argument("--group", choices=["MG", "NMG"], default=None)
    p.add_argument("--variant", choices=["itemwise", "itemwise_nothink"], default="itemwise")
    p.set_defaults(func=cmd_show_prompts)

    p = sub.add_parser("verify-frozen", help="verify frozen input hashes")
    p.set_defaults(func=cmd_verify_frozen)

    p = sub.add_parser("reproduce-paper", help="rebuild paper artifacts from frozen inputs")
    p.add_argument("--arms", default="think,nothink")
    p.add_argument("--skip-figures", action="store_true")
    p.set_defaults(func=cmd_reproduce_paper)

    return parser


def run(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = args.func(args)
    except (CliError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return int(result or 0)


def main(argv=None):
    raise SystemExit(run(argv))
