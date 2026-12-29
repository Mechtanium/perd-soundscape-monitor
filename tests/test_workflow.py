"""Tests of the operations, as PERD calls them, with files made by WorkflowData.from_records."""

import asyncio
import json
import math

import pytest
from perd_worker import WorkflowData

import soundscape as sc
import workflow as wf


def collect(stream):
    async def run():
        return [row async for row in stream]

    return asyncio.run(run())


def records(name="spinetail", seconds=3.0):
    wave, rate = sc.bundled(name)
    clip = wave[: int(seconds * rate)]
    return [{"time_s": i / rate, "amplitude": float(f"{v:.7g}")} for i, v in enumerate(clip)], rate


def test_importing_the_workflow_reads_no_data():
    import subprocess
    import sys

    code = "import sys, workflow; print('maad' in sys.modules, 'soundscape' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], cwd=sc.ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["False", "False"]
    assert set(wf.workflow.ops) >= {"soundscape_indices", "find_events", "reproduce", "clip_indices", "live_levels", "describe_recording"}


def test_indices_of_a_bundled_recording_match_the_table():
    rows = collect(wf.soundscape_indices("rock_savanna"))
    segments = [r for r in rows if r[0] == "segment"]
    assert len(segments) == 6 and all(len(r) == 12 for r in rows)
    first = json.loads(segments[0][11])
    ref = sc.reference_tables()["spectral"]["rock_savanna"]
    assert first["ACI"] == pytest.approx(ref["ACI"], rel=1e-9)
    check = [r for r in rows if r[0] == "check"]
    assert check and check[0][1] == 60 and check[0][2] < 1e-9
    assert rows[-1][0] == "check" and any(r[0] == "mean" for r in rows)


def test_indices_of_a_users_file():
    recs, rate = records(seconds=4.0)
    data = WorkflowData.from_records(recs, name="clip.json")
    rows = collect(wf.soundscape_indices(segment_s=2.0, data=data))
    segments = [r for r in rows if r[0] == "segment"]
    assert len(segments) == 2
    assert all(math.isfinite(r[2]) for r in segments)
    assert not any(r[0] == "check" for r in rows)


def test_a_file_without_the_fields_is_refused():
    data = WorkflowData.from_records([{"t": 0.0, "a": 0.1}, {"t": 1.0, "a": 0.2}], name="bad.json")
    with pytest.raises(ValueError, match="time_s and amplitude"):
        collect(wf.soundscape_indices(data=data))


def test_wrong_arguments_name_the_fix():
    with pytest.raises(ValueError, match="recording must be one of"):
        collect(wf.soundscape_indices("nowhere"))
    with pytest.raises(ValueError, match="segment_s"):
        collect(wf.soundscape_indices(segment_s=0.1))
    with pytest.raises(ValueError, match="band_split_high_hz"):
        collect(wf.soundscape_indices(band_split_low_hz=5000.0, band_split_high_hz=4000.0))
    with pytest.raises(ValueError, match="bin_per"):
        collect(wf.find_events(bin_per=2.0))


def test_events_are_scored_against_the_labels_and_the_benchmark():
    rows = collect(wf.find_events("cold_forest_daylight"))
    scores = {r[7]: r for r in rows if r[0] == "score"}
    tf = scores["time and frequency"]
    assert tf[3] > 0.7 and tf[3] > tf[6]
    assert sum(r[0] == "label" for r in rows) == 160
    assert rows[-1][0] == "summary" and rows[-1][1] > 50


def test_events_of_a_users_file_have_no_score():
    recs, _ = records(seconds=3.0)
    rows = collect(wf.find_events(data=WorkflowData.from_records(recs, name="clip.json")))
    assert any(r[0] == "event" for r in rows) and not any(r[0] == "score" for r in rows)


def test_reproduce_gives_240_values():
    rows = collect(wf.reproduce())
    assert len(rows) == 240
    assert max(r[4] for r in rows) < 1e-9


def test_clip_indices_from_a_stream():
    recs, rate = records(seconds=2.0)

    async def items():
        for r in recs:
            yield (r["time_s"], r["amplitude"])

    result = json.loads(asyncio.run(wf.clip_indices(items())))
    assert result["rate_hz"] == rate and len(result["indices"]) == 60


def test_live_levels_give_one_row_per_window():
    recs, rate = records(seconds=3.0)

    async def items():
        for r in recs:
            yield (r["time_s"], r["amplitude"])

    rows = collect(wf.live_levels(items(), window_s=1.0))
    assert len(rows) == 3
    assert [round(r[0]) for r in rows] == [0, 1, 2]
    assert all(math.isfinite(r[1]) and r[3] <= 0 for r in rows)


def test_describe_recording():
    info = json.loads(wf.describe_recording("spinetail"))
    assert info["rate_hz"] == 44100 and info["labels"] == 18


def test_the_result_layouts_take_an_empty_run():
    from perdlit.results import check_results

    assert len(check_results(wf.workflow)) == 3


def test_the_result_layouts_take_a_finished_run():
    from perdlit._runs import Run
    from perdlit.results import render

    rows = collect(wf.reproduce())
    layout = next(l for l in wf.workflow.results if l.operation == "reproduce")
    run = Run(id="r", button_id="r", label="reproduce", state="done")
    run.outputs = rows
    assert render(layout, run)
