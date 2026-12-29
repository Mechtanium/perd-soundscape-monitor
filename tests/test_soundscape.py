"""Tests of the method in soundscape.py, with the stored tables of the original as the reference."""

import json
import math

import numpy as np
import pytest

import soundscape as sc


def test_the_four_recordings_reproduce_the_stored_tables():
    from maad import sound

    ref = sc.reference_tables()
    for name in sc.TABLE_RECORDINGS:
        wave, rate = sc.bundled(name)
        values = sc.all_indices(sound.trim(wave, rate, 0, 10), rate)
        assert len(values) == 60
        for kind, size in (("temporal", 16), ("spectral", 44)):
            rows = sc.compare(ref[kind][name], values)
            assert len(rows) == size
            for index, published, reproduced, rel in rows:
                assert np.isclose(reproduced, published, rtol=1e-9, atol=1e-12), (name, index, published, reproduced)


def test_the_reference_holds_four_recordings_and_sixty_indices():
    ref = json.loads((sc.ROOT / "reference_indices.json").read_text())
    assert set(ref["temporal"]) == set(sc.TABLE_RECORDINGS) == set(ref["spectral"])
    assert len(ref["temporal"]["rock_savanna"]) == 16 and len(ref["spectral"]["rock_savanna"]) == 44


def test_a_wav_from_bytes_equals_the_file():
    path = sc.DATA / "spinetail.wav"
    a, ra = sc.read_wav(path)
    b, rb = sc.read_wav(path.read_bytes())
    assert ra == rb == 44100 and np.array_equal(a, b)
    assert abs(a.mean()) < 1e-12


def test_records_give_the_same_indices_as_the_wave():
    wave, rate = sc.bundled("spinetail")
    clip = wave[: 3 * rate]
    records = [{"time_s": i / rate, "amplitude": float(f"{v:.7g}")} for i, v in enumerate(clip)]
    again, r2 = sc.wave_of_records(records)
    assert r2 == rate
    a = sc.all_indices(clip - clip.mean(), rate)
    b = sc.all_indices(again, rate)
    for key in ("ACI", "NDSI", "BI", "LEQt", "Ht"):
        assert b[key] == pytest.approx(a[key], rel=1e-3, abs=1e-6)


def test_bad_records_name_the_problem():
    with pytest.raises(ValueError, match="between -1 and 1"):
        sc.wave_of_records([(0.0, 0.1), (0.001, 3.0)])
    with pytest.raises(ValueError, match="rise"):
        sc.wave_of_records([(0.0, 0.1), (0.0, 0.2), (0.0, 0.0)])
    with pytest.raises(ValueError, match="at least one second"):
        sc.wave_of_records([(i / 8000, 0.0) for i in range(4000)])
    with pytest.raises(ValueError, match="time_s and amplitude"):
        sc.wave_of_records([{"time": 0.0}])


def test_settings_are_checked():
    with pytest.raises(ValueError, match="n_fft"):
        sc.Settings(n_fft=1000).check()
    with pytest.raises(ValueError, match="half the sampling rate"):
        sc.Settings(flim_mid=(1000.0, 9000.0)).check(16000)


def test_segments_leave_out_a_short_tail():
    wave = np.zeros(25 * 1000)
    starts = [s for s, _ in sc.segments(wave, 1000, 10.0)]
    assert starts == [0.0, 10.0, 20.0]
    starts = [s for s, _ in sc.segments(np.zeros(24 * 1000), 1000, 10.0)]
    assert starts == [0.0, 10.0]


def test_the_detector_beats_the_energy_benchmark_on_the_labelled_recordings():
    for name, low in (("cold_forest_daylight", 0.7), ("spinetail", 0.5)):
        wave, rate = sc.bundled(name)
        labels = sc.labels_of(name)
        events = sc.find_events(wave, rate)
        bench = sc.energy_events(wave, rate)
        a = sc.area_score(events, labels, wave.size / rate, rate / 2)
        b = sc.area_score(bench, labels, wave.size / rate, rate / 2)
        assert a.f1 > low and a.f1 > b.f1, (name, a, b)


def test_the_cwt_detector_of_the_original_reproduces_its_table():
    import csv

    from maad import rois

    wave, rate = sc.bundled("spinetail")
    found = rois.find_rois_cwt(wave, rate, flims=(4500, 8000), tlen=2, th=0)
    with open(sc.ROOT / "tests" / "data" / "find_rois_cwt_trill.csv") as handle:
        stored = [[float(r[k]) for k in ("min_f", "min_t", "max_f", "max_t")] for r in csv.DictReader(handle)]
    assert np.allclose(found[["min_f", "min_t", "max_f", "max_t"]].to_numpy(), stored)


def test_area_score_counts_shared_area():
    label = [sc.Event(0.0, 1.0, 1000.0, 2000.0)]
    assert sc.area_score(label, label, 2.0, 4000.0).f1 == pytest.approx(1.0)
    whole = [sc.Event(0.0, 2.0, 0.0, 4000.0)]
    s = sc.area_score(whole, label, 2.0, 4000.0)
    assert s.recall == pytest.approx(1.0) and s.precision < 0.2
    assert math.isnan(sc.area_score([], label, 2.0, 4000.0).precision)


def test_labels_are_read_with_frequencies():
    labels = sc.labels_of("cold_forest_daylight")
    assert len(labels) == 160
    assert all(l.max_f > l.min_f > 0 and l.max_t > l.min_t for l in labels)
