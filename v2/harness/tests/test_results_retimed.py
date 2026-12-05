"""results/export_sessions.py carries `akol final-batch` results; make_tables.py shows them (OPEN_WORK item 17).

The scripts are copied to a temporary folder, because both write next to
themselves (sessions.jsonl, TABLES.md).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / "results"


def copy_scripts(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("export_sessions.py", "make_tables.py"):
        shutil.copy(RESULTS / name, folder / name)
    (folder / "recall").mkdir(exist_ok=True)
    return folder


def run(folder: Path, *args: str) -> str:
    return subprocess.run([sys.executable, str(folder / args[0]), *args[1:]], cwd=folder, check=True,
                          capture_output=True, text=True).stdout


def trial(trial_id: str, model: str, replicate: int, speedups: list[float], task: str = "p5-mpspmv") -> dict:
    gm = 1.0
    for s in speedups:
        gm *= s
    gm **= 1 / len(speedups)
    return {"trial_id": trial_id, "task": task, "track": "cpu-cpp", "model_requested": f"anthropic/claude-{model}",
            "replicate": replicate, "steps": 60, "cost_usd": 1.0, "termination": "agent_done", "censored": False,
            "runs": [], "submissions": [{"number": 1, "correct": True, "elapsed": 10.0, "score": max(1.0, gm),
                                         "speedup": speedups[0], "regime_speedups": speedups,
                                         "regime_geometric_mean_speedup": gm}]}


def make_study(root: Path) -> Path:
    study = root / "screen4-cpu"
    sessions = {"a-haiku": trial("a-haiku", "haiku-5-5", 1, [2.0, 2.0, 2.0, 2.0, 0.5]),
                "b-opus": trial("b-opus", "opus-5-5", 1, [4.0, 4.0, 4.0, 4.0, 1.0])}
    for name, record in sessions.items():
        (study / name).mkdir(parents=True)
        (study / name / "trial.json").write_text(json.dumps(record))
    # Only the Opus session was re-timed.
    final = {"trial_id": "b-opus", "status": "ok", "selected_submission": 1, "fell_back": 0, "score": 2.0,
             "batch_speedup": None, "batch_regime_speedups": [3.0, 3.0, 3.0, 3.0, 0.9],
             "batch_regime_geometric_mean_speedup": 2.4, "batch_regime_min_speedup": 0.9, "note": None}
    write_batch(study, {"b-opus": final})
    return study


def write_batch(study: Path, finals: dict[str, dict], when: str = "2026-12-05T10:00:00",
                repetitions: dict[str, int] | None = None, write_finals: bool = True) -> None:
    """As `akol final-batch` does: one final.json per trial, then final_batch.json with the same rows."""
    if write_finals:
        for name, final in finals.items():
            (study / name / "final.json").write_text(json.dumps(final))
    (study / "final_batch.json").write_text(json.dumps({"when": when, "repetitions": repetitions or {"p5-mpspmv": 15},
                                                        "trials": list(finals.values())}))


def test_export_adds_retimed_only_where_final_json_exists(tmp_path):
    folder = copy_scripts(tmp_path / "results")
    study = make_study(tmp_path / "trials")
    assert "1 with re-timed" in run(folder, "export_sessions.py", f"screen4={study}")
    rows = {r["model"]: r for r in map(json.loads, (folder / "sessions.jsonl").read_text().splitlines())}
    assert "retimed" not in rows["haiku-5-5"]
    r = rows["opus-5-5"]["retimed"]
    assert r["status"] == "ok" and r["selected_submission"] == 1 and r["regime_speedups"] == [3.0, 3.0, 3.0, 3.0, 0.9]
    assert r["in_session_regime_speedups"] == [4.0, 4.0, 4.0, 4.0, 1.0]
    assert r["batch_when"] == "2026-12-05T10:00:00" and r["batch_repetitions"] == 15
    # The existing fields are those of a session without re-timing.
    plain = dict(rows["opus-5-5"])
    plain.pop("retimed")
    assert set(plain) == set(rows["haiku-5-5"])

    run(folder, "make_tables.py")
    tables = (folder / "TABLES.md").read_text()
    assert "Tables marked **re-timed**" in tables and "None has been re-timed" not in tables
    assert "**Table 4.T1. P5 (mixed-precision matrix-vector product): re-timed speedup" in tables
    assert "| Opus 5.5 | 1 | ok | 1 | 3.00 | 3.00 | 3.00 | 3.00 | 0.90 | 2.36 | 0.90 | 3.03 |" in tables
    assert "*Re-timed median regime score:* Opus 2.36 (n=1)." in tables
    assert "| Haiku 5.5 | 1 | ok" not in tables  # not re-timed: no row


FIXTURE = Path(__file__).resolve().parent / "fixtures" / "results_no_retime"


def test_tables_without_retimed_data_are_unchanged(tmp_path):
    # Review Astra 4 Dec, #2: the claim "no re-timed rows, same tables as before"
    # is tested on a FIXED copy (38 committed sessions of signal, screen 3 and 4,
    # three recall records cut to the fields make_tables reads), so it still holds
    # once real re-timed data is published. expected_TABLES.md was generated on
    # 4 Dec; it differs from the make_tables.py of before the re-timed tables
    # (git HEAD then) only on the two P5/P6 prose lines changed in the same edit
    # and the glossary's regime-score line (review Astra 4 Dec 3: it now names
    # the submission shown in the row, for in-session and re-timed tables).
    # Regenerated on 5 Dec, the same way as below, after the captions and headings
    # were changed to name each task in words (no data or computation changed).
    # Regenerated again on 5 Dec, deliberately, for the design decisions applied
    # that day (EXPERIMENT_DESIGN.md sections 6 and 10): four glossary rows (time,
    # SOL fraction, fast_p, first correct); the per-task Mann-Whitney summaries
    # relabelled secondary and descriptive, with Holm-adjusted p-values added; a
    # fast_p table per screen; and the section "Model contrasts" (the design's
    # within-task permutation test with Holm). The fixture's sessions hold no
    # per-regime times or tokens, so the time/SOL and cost tables do not appear
    # here; all lines of the earlier file not named above are unchanged.
    folder = copy_scripts(tmp_path / "results")
    shutil.copy(FIXTURE / "sessions.jsonl", folder / "sessions.jsonl")
    shutil.rmtree(folder / "recall")
    shutil.copytree(FIXTURE / "recall", folder / "recall")
    assert not any("retimed" in json.loads(line) for line in (folder / "sessions.jsonl").read_text().splitlines())
    run(folder, "make_tables.py")
    assert (folder / "TABLES.md").read_bytes() == (FIXTURE / "expected_TABLES.md").read_bytes()


def test_committed_tables_match_the_committed_data(tmp_path):
    # Whatever sessions.jsonl holds (re-timed or not), TABLES.md is make_tables.py's output of it.
    folder = copy_scripts(tmp_path / "results")
    shutil.copy(RESULTS / "sessions.jsonl", folder / "sessions.jsonl")
    shutil.rmtree(folder / "recall")
    shutil.copytree(RESULTS / "recall", folder / "recall")
    run(folder, "make_tables.py")
    assert (folder / "TABLES.md").read_bytes() == (RESULTS / "TABLES.md").read_bytes()


def test_a_study_with_no_valid_retime_still_gets_a_full_table(tmp_path):
    # As in a real batch run on a screen-4 copy: the evaluator had changed since the session.
    folder = copy_scripts(tmp_path / "results")
    study = make_study(tmp_path / "trials")
    write_batch(study, {"b-opus": {"trial_id": "b-opus", "status": "infrastructure_error", "selected_submission": None, "score": None,
                                   "batch_regime_speedups": None, "note": "the session's evaluator is different"}})
    run(folder, "export_sessions.py", f"screen4={study}")
    run(folder, "make_tables.py")
    tables = (folder / "TABLES.md").read_text()
    assert "| Model | Session | Status | Submission | decay | uniform | loud | tight | decay_r1 | Regime score, re-timed |" in tables
    assert "| Opus 5.5 | 1 | infrastructure error | – | – | – | – | – | – | – | – | – |" in tables
    assert "*Re-timed median regime score:* none; 1 session(s) without a valid time." in tables


def test_an_interrupted_rerun_is_not_published_as_retimed(tmp_path):
    # Review Astra 4 Dec, #3: a 30-repetition rerun replaced b-opus/final.json, then
    # stopped before it replaced final_batch.json (still the 15-repetition run's).
    folder = copy_scripts(tmp_path / "results")
    study = make_study(tmp_path / "trials")
    rerun = json.loads((study / "b-opus" / "final.json").read_text()) | {"batch_regime_speedups": [9.0, 9.0, 9.0, 9.0, 9.0],
                                                                          "batch_regime_geometric_mean_speedup": 9.0}
    (study / "b-opus" / "final.json").write_text(json.dumps(rerun))
    result = subprocess.run([sys.executable, str(folder / "export_sessions.py"), f"screen4={study}"], cwd=folder,
                            check=True, capture_output=True, text=True)
    assert "0 with re-timed" in result.stdout and "1 re-timed with a provenance mismatch" in result.stdout
    assert "warning: b-opus: not exported as re-timed" in result.stderr
    rows = {r["model"]: r for r in map(json.loads, (folder / "sessions.jsonl").read_text().splitlines())}
    assert "retimed" not in rows["opus-5-5"]
    assert "differs from its row in final_batch.json" in rows["opus-5-5"]["retimed_provenance_mismatch"]
    run(folder, "make_tables.py")
    tables = (folder / "TABLES.md").read_text()
    assert "No verified re-timed measurements are available." in tables and "None has been re-timed" not in tables
    assert "Re-timed results of 1 session(s) (screen4) are withheld" in tables and "re-timed speedup" not in tables


def test_a_final_json_without_its_batch_row_is_not_used(tmp_path):
    folder = copy_scripts(tmp_path / "results")
    study = make_study(tmp_path / "trials")
    (study / "final_batch.json").write_text(json.dumps({"when": "2026-12-05T10:00:00", "repetitions": {"p5-mpspmv": 15},
                                                        "trials": []}))
    assert "0 with re-timed" in run(folder, "export_sessions.py", f"screen4={study}")
    (study / "final_batch.json").unlink()
    assert "0 with re-timed" in run(folder, "export_sessions.py", f"screen4={study}")


def test_captions_use_each_tasks_repetitions_and_a_fallback_is_labelled(tmp_path):
    # Review Astra 4 Dec, #5: P5 at 15 and P7 at 20 repetitions; the P7 session's best
    # submission failed the batch's correctness check and its second one was re-timed.
    folder = copy_scripts(tmp_path / "results")
    study = make_study(tmp_path / "trials")
    p7 = trial("c-opus", "opus-5-5", 2, [2.0, 2.0, 2.0, 2.0, 2.0], task="p7-sptrsv")
    p7["submissions"].append(dict(p7["submissions"][0], number=2, score=1.5, regime_speedups=[1.5] * 5))
    (study / "c-opus").mkdir()
    (study / "c-opus" / "trial.json").write_text(json.dumps(p7))
    finals = {"b-opus": json.loads((study / "b-opus" / "final.json").read_text()),
              "c-opus": {"trial_id": "c-opus", "status": "ok", "selected_submission": 2, "fell_back": 1, "score": 1.4,
                         "batch_speedup": None, "batch_regime_speedups": [1.4] * 5,
                         "batch_regime_geometric_mean_speedup": 1.4, "batch_regime_min_speedup": 1.4, "note": None}}
    write_batch(study, finals, repetitions={"p5-mpspmv": 15, "p7-sptrsv": 20})
    assert "2 with re-timed" in run(folder, "export_sessions.py", f"screen4={study}")
    run(folder, "make_tables.py")
    tables = (folder / "TABLES.md").read_text()
    p5 = next(line for line in tables.splitlines() if line.startswith("**Table 4.T1."))
    p7_caption = next(line for line in tables.splitlines() if line.startswith("**Table 4.T2."))
    assert "P5" in p5 and "(2026-12-05T10:00:00; 15 repetitions per job)" in p5
    assert "P7" in p7_caption and "(2026-12-05T10:00:00; 20 repetitions per job)" in p7_caption
    assert "| Opus 5.5 | 2 | ok | 2 (fallback, rank 2) | 1.40 |" in tables
    assert "| Opus 5.5 | 2 | ok | 1 |" not in tables  # never shown as the session's best
    assert "| Opus 5.5 | 1 | ok | 1 | 3.00 |" in tables  # P5: the best held up, no label
