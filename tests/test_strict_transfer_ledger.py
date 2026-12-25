from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from afmvision.afm.records import CandidateState
from afmvision.afm.trainer import AFMTrainer
from afmvision.afm.transfer_ledger import accumulate_damage_upper_bound, strict_progress_lower_bound
from scripts.analyze_afm_run import main as analyze_run
from scripts.check_run_validity import _check_strict_transfer_ledger


def _ledger(endpoint_error: float = 1e-4) -> SimpleNamespace:
    events: list[dict] = []
    objective = {1: 1.0}
    return SimpleNamespace(
        cfg={"afm": {
            "transfer": {"endpoint_tolerance": 0.0},
            "safe_update": {"check_tolerance": 0.0},
            "numerics": {
                "endpoint_error_bound": endpoint_error,
                "endpoint_error_certified": True,
                "endpoint_error_provenance": "test certificate",
            },
        }},
        certificate_mode="strict",
        candidates={0: CandidateState(slot=0, created_step=0, candidate_id=1, certified=True,
                                      transfer_initial_objective=1.0)},
        all_nonzero_steps_certified=True,
        step=1,
        logger=SimpleNamespace(log=lambda kind, **fields: events.append({"event": kind, **fields})),
        events=events,
        objective=objective,
        _candidate_transfer_objective=lambda candidate: objective[candidate.candidate_id],
    )


def test_strict_tolerated_increase_is_accounted_and_not_certified() -> None:
    trainer = _ledger()
    trainer.objective[1] = 1.0001
    AFMTrainer._update_transfer_ledgers(trainer, {1: 1.0}, enforce_nonincrease=True)
    first = trainer.events[-1]
    increase = trainer.objective[1] - 1.0
    assert first["certified_nonincrease"] is False
    assert first["certified_progress_lower_bound"] <= -increase - 2e-4
    assert first["cumulative_damage"] == increase
    assert first["cumulative_damage_upper_bound"] == first["damage_upper_bound"]
    assert first["damage_upper_bound"] >= increase + 2e-4
    assert first["telescoping_value"] == trainer.objective[1]
    assert trainer.all_nonzero_steps_certified is False

    trainer.objective[1] = 0.9
    AFMTrainer._update_transfer_ledgers(trainer, {1: 1.0001}, enforce_nonincrease=True)
    second = trainer.events[-1]
    assert second["certified_nonincrease"] is True
    assert second["damage_upper_bound"] == 0.0
    assert second["cumulative_damage"] == first["cumulative_damage"]
    assert second["cumulative_damage_upper_bound"] == first["cumulative_damage_upper_bound"]
    assert second["telescoping_value"] == pytest.approx(0.9)
    numerics = trainer.cfg["afm"]["numerics"]
    totals: dict = {}
    assert not _check_strict_transfer_ledger(first, numerics, totals)
    assert not _check_strict_transfer_ledger(second, numerics, totals)
    assert _check_strict_transfer_ledger({**first, "certified_nonincrease": True}, numerics, {})
    assert _check_strict_transfer_ledger({**first, "cumulative_damage": 0.0}, numerics, {})


def test_zero_observed_change_requires_a_signed_certificate() -> None:
    trainer = _ledger()
    AFMTrainer._update_transfer_ledgers(trainer, {1: 1.0}, enforce_nonincrease=True)
    assert trainer.events[-1]["certified_nonincrease"] is False
    assert trainer.events[-1]["damage_upper_bound"] == 2e-4

    exact = _ledger(endpoint_error=0.0)
    AFMTrainer._update_transfer_ledgers(exact, {1: 1.0}, enforce_nonincrease=True)
    assert exact.events[-1]["certified_nonincrease"] is True
    assert exact.events[-1]["cumulative_damage_upper_bound"] == 0.0

    missing_certificate = _ledger(endpoint_error=0.0)
    missing_certificate.cfg["afm"]["numerics"]["endpoint_error_provenance"] = None
    AFMTrainer._update_transfer_ledgers(missing_certificate, {1: 1.0}, enforce_nonincrease=True)
    assert missing_certificate.events[-1]["certified_nonincrease"] is False
    assert missing_certificate.events[-1]["cumulative_damage_upper_bound"] is None


def test_strict_out_of_envelope_increase_leaves_all_ledgers_unchanged() -> None:
    trainer = _ledger()
    trainer.candidates[1] = CandidateState(slot=1, created_step=0, candidate_id=2, certified=True)
    trainer.objective.update({1: 0.5, 2: 1.0003})
    with pytest.raises(RuntimeError, match="beyond the declared numerical envelope"):
        AFMTrainer._update_transfer_ledgers(trainer, {1: 1.0, 2: 1.0}, enforce_nonincrease=True)
    assert [event["event"] for event in trainer.events] == ["candidate_progress_invariant_violation"]
    for candidate in trainer.candidates.values():
        assert candidate.transfer_ledger_updates == 0
        assert candidate.transfer_progress_total == 0.0
        assert candidate.transfer_damage_total == 0.0


def test_strict_bounds_round_outward() -> None:
    numerics = _ledger(endpoint_error=2.0 ** -55).cfg["afm"]["numerics"]
    assert strict_progress_lower_bound(1.0, 0.0, numerics) == math.nextafter(1.0, 0.0)
    assert accumulate_damage_upper_bound(1.0, 2.0 ** -54) == math.nextafter(1.0, math.inf)


def test_analyzer_checks_the_strict_ledger_before_claiming_certification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = [
        {"event": "afm_step", "certificate_mode": "strict", "theorem_certified": True,
         "accepted": True, "realised_step_length": 1.0},
        {"event": "candidate_transfer_ledger", "certified_nonincrease": False,
         "certified_progress_lower_bound": -2e-4},
    ]
    log = tmp_path / "events.jsonl"
    report = tmp_path / "afm_analysis.json"
    monkeypatch.setattr("sys.argv", ["analyze_afm_run", "--run-dir", str(tmp_path)])
    log.write_text("\n".join(map(json.dumps, events)))
    analyze_run()
    assert json.loads(report.read_text())["all_nonzero_steps_theorem_certified"] is False

    events[1].update(certified_nonincrease=True, certified_progress_lower_bound=0.0)
    log.write_text("\n".join(map(json.dumps, events)))
    analyze_run()
    assert json.loads(report.read_text())["all_nonzero_steps_theorem_certified"] is True
