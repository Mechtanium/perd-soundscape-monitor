"""Tests of tools/to_json.py, which makes a file for PERD's file manager from a WAV recording."""

import json
import subprocess
import sys

import numpy as np

import soundscape as sc


def test_a_wav_becomes_records_that_the_workflow_reads(tmp_path):
    target = tmp_path / "clip.json"
    tool = sc.ROOT / "tools" / "to_json.py"
    subprocess.run([sys.executable, str(tool), str(sc.DATA / "spinetail.wav"), str(target), "--seconds", "1.5"], check=True, capture_output=True)
    records = json.loads(target.read_text())
    assert len(records) == int(1.5 * 44100)
    assert set(records[0]) == {"time_s", "amplitude"}
    wave, rate = sc.wave_of_records(records)
    original, _ = sc.bundled("spinetail")
    part = original[: len(records)]
    assert rate == 44100
    assert np.allclose(wave, part - part.mean(), atol=1e-6)
