"""Command line for llmport."""

import json
from pathlib import Path

import typer

from llmport.adapt import default_strategies, migrate
from llmport.adapters import build_adapter, generation_params
from llmport.compare import compare
from llmport.dashboard import build_dashboard
from llmport.evidence import EvidenceReport, build_evidence
from llmport.gate import evaluate_gate, load_gate
from llmport.ground_truth import load_ground_truth
from llmport.profiles import load_profile, save_profile
from llmport.registry import Registry, RegistryError
from llmport.report import format_report
from llmport.runner import load_run, run_eval
from llmport.runtime import OutputInvalidError, Portability
from llmport.tasks import load_task

app = typer.Typer(no_args_is_help=True, add_completion=False)
registry_app = typer.Typer(no_args_is_help=True, help="Approve, promote and roll back profiles.")
app.add_typer(registry_app, name="registry")

_FILE = {"exists": True, "dir_okay": False, "readable": True}
_REGISTRY = typer.Option(Path("registry"), "--registry", help="Registry directory.")


@app.callback()
def main() -> None:
    """LLM portability: measure, migrate and hot-swap AI tasks between models."""


def _print_outcome(report: EvidenceReport, paths: dict[str, Path]) -> None:
    gate = report.gate
    typer.echo(f"\nGate outcome: {gate['outcome']}")
    for check in gate["checks"]:
        if check["status"] != "ok":
            typer.echo(
                f"  {check['status'].upper():4}  {check['name']} [{check['scope']}]: "
                f"{check['detail']}"
            )
    typer.echo(f"Evidence: {paths['html']}")


@app.command("eval")
def eval_command(
    task: Path = typer.Option(..., "--task", help="Task YAML.", **_FILE),
    profile: Path = typer.Option(..., "--profile", help="Task profile YAML.", **_FILE),
    ground_truth: Path = typer.Option(..., "--ground-truth", help="Cases JSONL.", **_FILE),
    split: str | None = typer.Option(None, help="Only this split: dev or holdout."),
    repeats: int = typer.Option(1, min=1, help="Runs per case, to measure variance."),
    workers: int = typer.Option(4, min=1, help="Concurrent model calls."),
    out: Path = typer.Option(Path("runs"), help="Directory for the run record."),
) -> None:
    """Run a task profile over ground truth and report its metrics."""
    gt = load_ground_truth(ground_truth)
    if split:
        gt = gt.subset(split)  # type: ignore[arg-type]
    run = run_eval(load_task(task), load_profile(profile), gt, repeats=repeats, max_workers=workers)
    path = run.save(out)
    typer.echo(format_report(run))
    typer.echo(f"\nSaved: {path}")


@app.command("gate")
def gate_command(
    baseline_run: Path = typer.Option(..., "--baseline-run", help="Saved baseline run.", **_FILE),
    candidate_run: Path = typer.Option(
        ..., "--candidate-run", help="Saved candidate run.", **_FILE
    ),
    gate: Path = typer.Option(..., "--gate", help="Gate YAML.", **_FILE),
    out: Path = typer.Option(Path("reports"), help="Directory for the evidence report."),
) -> None:
    """Compare two saved runs on the same ground truth and apply the gate."""
    base, cand = load_run(baseline_run), load_run(candidate_run)
    comparison = compare(base, cand)
    report = build_evidence(comparison, evaluate_gate(comparison, load_gate(gate)), base, cand)
    _print_outcome(report, report.save(out))


@app.command("migrate")
def migrate_command(
    task: Path = typer.Option(..., "--task", **_FILE),
    baseline: Path = typer.Option(..., "--baseline", help="Current profile.", **_FILE),
    target: Path = typer.Option(
        ..., "--target", help="Starting profile on the new model.", **_FILE
    ),
    ground_truth: Path = typer.Option(..., "--ground-truth", **_FILE),
    gate: Path = typer.Option(..., "--gate", **_FILE),
    optimiser: Path | None = typer.Option(
        None, "--optimiser", help="Profile of a model that may rewrite prompts.", **_FILE
    ),
    max_iterations: int = typer.Option(4, min=0),
    repeats: int = typer.Option(1, min=1),
    workers: int = typer.Option(4, min=1),
    out: Path = typer.Option(Path("migrations"), help="Output directory."),
) -> None:
    """Port a task to a new model: adapt on dev, prove on held-out, write the evidence."""
    target_profile = load_profile(target)
    optimiser_adapter, optimiser_params = None, None
    if optimiser:
        optimiser_profile = load_profile(optimiser)
        optimiser_adapter = build_adapter(optimiser_profile)
        optimiser_params = generation_params(optimiser_profile)
    result = migrate(
        load_task(task),
        load_profile(baseline),
        target_profile,
        load_ground_truth(ground_truth),
        load_gate(gate),
        strategies=default_strategies(target_profile, optimiser_adapter, optimiser_params),
        max_iterations=max_iterations,
        repeats=repeats,
        max_workers=workers,
        runs_dir=out / "runs",
        on_event=typer.echo,
    )
    profile_path = save_profile(
        result.final_profile, out / "profiles" / f"{result.evidence.report_id}.yaml"
    )
    typer.echo(f"\nFinal profile: {profile_path}")
    _print_outcome(result.evidence, result.evidence.save(out / "reports"))


@app.command("dashboard")
def dashboard_command(
    reports: Path = typer.Option(Path("reports"), help="Directory of evidence reports."),
    out: Path | None = typer.Option(None, help="Output HTML (default: <reports>/index.html)."),
) -> None:
    """Build an index page of every evidence report."""
    typer.echo(f"Dashboard: {build_dashboard(reports, out)}")


@app.command("run")
def run_command(
    task: Path = typer.Option(..., "--task", help="Task YAML.", **_FILE),
    input_json: str = typer.Option(..., "--input", help="Task input as a JSON object."),
    routing_key: str | None = typer.Option(None, help="Stable key for canary routing."),
    registry: Path = _REGISTRY,
) -> None:
    """Run a task through the registry's active profile, as an application would."""
    port = Portability(Registry(registry), [load_task(task)])
    task_name = load_task(task).name
    try:
        result = port.run(task_name, json.loads(input_json), routing_key=routing_key)
    except OutputInvalidError as exc:
        typer.echo(f"Invalid output from {exc.profile_id}: {exc.errors}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(json.dumps(result.output, indent=2))
    typer.echo(
        f"\nprofile {result.profile_id} ({result.model}){' [canary]' if result.canary else ''}",
        err=True,
    )


def _registry_call(fn) -> None:
    try:
        fn()
    except RegistryError as exc:
        typer.echo(f"Refused: {exc}", err=True)
        raise typer.Exit(1) from exc


@registry_app.command("register")
def registry_register(
    profile: Path = typer.Option(..., "--profile", **_FILE),
    evidence: Path | None = typer.Option(None, "--evidence", help="Evidence JSON.", **_FILE),
    registry: Path = _REGISTRY,
) -> None:
    """Store an immutable copy of a profile, with its evidence report."""
    p = load_profile(profile)
    ev = EvidenceReport.load(evidence) if evidence else None
    _registry_call(lambda: Registry(registry).register(p, ev))
    typer.echo(f"Registered {p.profile_id}")


@registry_app.command("approve")
def registry_approve(
    profile_id: str,
    by: str = typer.Option(..., "--by", help="Name of the person approving."),
    allow_warnings: bool = typer.Option(False, help="Sign off a PASS_WITH_WARNINGS gate."),
    initial: bool = typer.Option(False, help="First profile of a task (no baseline exists)."),
    note: str = typer.Option("", help="Why it is approved (required with --initial)."),
    registry: Path = _REGISTRY,
) -> None:
    """Approve a registered profile. Refused unless its evidence passed the gate."""
    _registry_call(
        lambda: Registry(registry).approve(
            profile_id, by, allow_warnings=allow_warnings, initial=initial, note=note
        )
    )
    typer.echo(f"Approved {profile_id}")


@registry_app.command("promote")
def registry_promote(task: str, profile_id: str, registry: Path = _REGISTRY) -> None:
    """Make an approved profile the active one for a task (the hot-swap)."""
    _registry_call(lambda: Registry(registry).promote(task, profile_id))
    typer.echo(f"{task}: active profile is now {profile_id}")


@registry_app.command("canary")
def registry_canary(
    task: str,
    profile_id: str,
    pct: float = typer.Option(..., "--pct", help="Share of traffic, 0-100."),
    registry: Path = _REGISTRY,
) -> None:
    """Send a share of a task's traffic to an approved profile."""
    _registry_call(lambda: Registry(registry).set_canary(task, profile_id, pct))
    typer.echo(f"{task}: {pct:g}% of traffic to {profile_id}")


@registry_app.command("rollback")
def registry_rollback(task: str, registry: Path = _REGISTRY) -> None:
    """Return a task to its previous active profile."""
    holder: list[str] = []
    _registry_call(lambda: holder.append(Registry(registry).rollback(task)))
    typer.echo(f"{task}: rolled back to {holder[0]}")


@registry_app.command("status")
def registry_status(registry: Path = _REGISTRY) -> None:
    """Show each task's active and canary profiles."""
    state = Registry(registry).status()
    if not state["tasks"]:
        typer.echo("No tasks registered.")
    for task, ts in sorted(state["tasks"].items()):
        typer.echo(f"{task}")
        typer.echo(f"  active:   {ts['active']}")
        if ts["canary"]:
            typer.echo(f"  canary:   {ts['canary']} ({ts['canary_pct']:g}%)")
        if ts["previous"]:
            typer.echo(f"  previous: {', '.join(ts['previous'])}")
    for pid, entry in sorted(state["profiles"].items()):
        typer.echo(f"profile {pid}: {entry['status']}")
