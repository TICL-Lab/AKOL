"""The `akol` command.

    akol calibrate                         measure this machine's peaks (SOL bound)
    akol trial --task T --track K ...      run one trial
    akol final-batch STUDY_DIR             re-time all correct submissions in one randomized batch
    akol aa --task T --track K             A/A noise floor of the judge
    akol termcheck --task T                does every spec term, and every step, change the output?
    akol recall --task T --track K --model M     one-shot recall check
    akol code-trajectory TRIAL_DIR         LLM labels of what the trial attempted
    akol screen-order --models ... --tasks ... --reps N [--seed S]
                                           the randomized, model-interleaved trial order of a screen
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="akol", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    calibrate = commands.add_parser("calibrate", help="measure memory bandwidth and flop rate; write machines/<host>.json")
    calibrate.add_argument("--name", default=None, help="machine name (default: hostname)")

    trial = commands.add_parser("trial", help="run one trial")
    trial.add_argument("--task", required=True)
    trial.add_argument("--track", required=True)
    trial.add_argument("--agent", default="mini", choices=["mini"])
    trial.add_argument("--model", required=True, help="litellm model name, e.g. anthropic/claude-haiku-5-5")
    trial.add_argument("--study", default="pilot")
    trial.add_argument("--replicate", type=int, default=1)
    trial.add_argument("--steps", type=int, required=True, help="the binding budget S")
    trial.add_argument("--max-usd", type=float, required=True, help="dollar safety stop (censors the trial)")
    trial.add_argument("--study-max-usd", type=float, default=None,
                       help="refuse to start when the study's trials (summed cost_usd of its trial.json files) have spent this much")
    trial.add_argument("--wall-hours", type=float, default=6.0, help="active wall-time safety stop (censors the trial)")
    trial.add_argument("--compact-at-tokens", type=int, default=150_000)
    trial.add_argument("--max-output-tokens", type=int, default=32000,
                       help="per-reply output limit, thinking included (8192 was too small: whole-file writes and Fable's thinking hit it)")
    trial.add_argument("--reviewer-model", default=None, help="static-llm tracks: the non-contestant reviewer")
    trial.add_argument("--machine", default=None)
    trial.add_argument("--parallel-screening", action="store_true",
                       help="allow other parallel-screening sessions on this machine at the same time; the trial is "
                            "recorded as 'screening, parallel' (not scored data). Default: serial, the machine alone")

    order = commands.add_parser("screen-order", help="print a screen's trial order (randomized, interleaved across models)")
    order.add_argument("--models", nargs="+", required=True)
    order.add_argument("--tasks", nargs="+", required=True)
    order.add_argument("--reps", type=int, required=True, help="sessions per model and task")
    order.add_argument("--seed", type=int, default=None, help="reproduce an order (default: a fresh random seed, printed)")
    order.add_argument("--json", type=Path, default=None, help="also write the plan (seed, order) to this file")
    order.add_argument("--study", default=None, help="recorded in the plan")
    order.add_argument("--concurrency", default=None, help="recorded in the plan, e.g. 'serial' or 'screening, parallel (3 workers)'")

    batch = commands.add_parser("final-batch", help="re-time all correct submissions of a study")
    batch.add_argument("study_dir", type=Path)
    batch.add_argument("--repetitions", type=int, default=None)
    batch.add_argument("--machine", default=None)

    aa = commands.add_parser("aa", help="A/A test: baseline against itself")
    aa.add_argument("--task", required=True)
    aa.add_argument("--track", required=True)
    aa.add_argument("--repetitions", type=int, default=None, help="repetitions per evaluation (default: the final batch's)")
    aa.add_argument("--evaluations", type=int, default=None, help="independent evaluations (default 10)")
    aa.add_argument("--machine", default=None)

    term = commands.add_parser("termcheck", help="perturb each spec term in the oracle")
    term.add_argument("--task", required=True)
    term.add_argument("--factor", type=float, default=1.01)
    term.add_argument("--cases", type=int, default=5)
    term.add_argument("--no-timed", action="store_true", help="skip the step checks at the timed size")

    recall = commands.add_parser("recall", help="one-shot, no-tools call scored through the judge")
    recall.add_argument("--task", required=True)
    recall.add_argument("--track", required=True)
    recall.add_argument("--model", required=True)
    recall.add_argument("--machine", default=None)

    code = commands.add_parser("code-trajectory", help="label a finished trial's transformations")
    code.add_argument("trial_dir", type=Path)
    code.add_argument("--model", default=None)

    args = parser.parse_args(argv)
    if args.command == "calibrate":
        from .calibrate import calibrate as run

        print(json.dumps(run(args.name), indent=2))
    elif args.command == "trial":
        from .agents import Budgets
        from .trial import run_trial

        budgets = Budgets(steps=args.steps, max_usd=args.max_usd, wall_seconds=args.wall_hours * 3600,
                          compact_at_tokens=args.compact_at_tokens, max_output_tokens=args.max_output_tokens)
        from .trial import StudyBudgetReached

        try:
            folder = run_trial(task_id=args.task, track_name=args.track, agent=args.agent, model=args.model, study=args.study,
                               replicate=args.replicate, budgets=budgets, machine=args.machine, reviewer_model=args.reviewer_model,
                               study_max_usd=args.study_max_usd,
                               concurrency="screening, parallel" if args.parallel_screening else "serial")
        except StudyBudgetReached as stop:
            raise SystemExit(f"akol trial: {stop}") from None
        record = json.loads((folder / "trial.json").read_text(encoding="utf-8"))
        keys = ("trial_id", "termination", "censored", "steps", "cost_usd", "tokens", "checks", "in_session_score", "infrastructure_error")
        print(json.dumps({k: record.get(k) for k in keys} | {"dir": str(folder)}, indent=2))
    elif args.command == "final-batch":
        from .post.final_batch import final_batch
        from .session_lock import SERIAL, session_slot

        # The final batch's timings are the reported ones: no akol session may run beside it.
        with session_slot(SERIAL):
            paths = final_batch(args.study_dir, machine=args.machine, repetitions=args.repetitions)
        for path in paths:
            report = json.loads(path.read_text(encoding="utf-8"))
            print(path)
            for row in report["trials"]:
                print("  ", json.dumps({k: row.get(k) for k in ("trial_id", "status", "selected_submission", "batch_speedup", "trial_seconds", "score")}))
    elif args.command == "aa":
        from .post.aa import aa_test

        report = aa_test(args.task, args.track, repetitions=args.repetitions, evaluations=args.evaluations, machine=args.machine)
        report.pop("ratios")
        print(json.dumps(report, indent=2))
    elif args.command == "termcheck":
        from .post.termcheck import term_check

        report = term_check(args.task, cases=args.cases, factor=args.factor, timed=not args.no_timed)
        print(json.dumps(report, indent=2))
        raise SystemExit(0 if report["ok"] else 1)
    elif args.command == "recall":
        from .post.recall import recall_check

        record = recall_check(args.task, args.track, args.model, machine=args.machine)
        record.pop("result", None)
        print(json.dumps(record, indent=2, default=str))
    elif args.command == "screen-order":
        from .screen_order import screen_plan

        plan = screen_plan(args.models, args.tasks, args.reps, args.seed)
        plan |= {"study": args.study, "concurrency": args.concurrency}
        if args.json is not None:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        print(f"# seed {plan['seed']}", flush=True)
        for row in plan["order"]:
            print(row["index"], row["model"], row["task"], row["replicate"], sep="\t")
    elif args.command == "code-trajectory":
        from .post.code_trajectory import DEFAULT_JUDGE, code_trajectory

        print(json.dumps(code_trajectory(args.trial_dir, model=args.model or DEFAULT_JUDGE), indent=2))


if __name__ == "__main__":
    main()
