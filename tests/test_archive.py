from pal_llm import archive
from pal_llm.config import Settings


def recording(runs, name, text="film"):
    (runs / name / "maps").mkdir(parents=True)
    (runs / name / "game.mkv").write_text(text)
    (runs / name / "maps" / "1.png").write_text("map")


def settings(tmp_path):
    (tmp_path / "far").mkdir()
    return Settings(game="g", runs_dir=tmp_path / "runs", state_dir=tmp_path / "state", recordings=str(tmp_path / "far"))


def test_copies_finished_runs_and_only_once(tmp_path):
    s, said = settings(tmp_path), []
    for name in ("20260101-000000", "20260102-000000", "20260103-000000"):
        recording(s.runs_dir, name)
    assert archive.archive(s, "20260102-000000", said.append)
    far = tmp_path / "far" / "g"
    assert sorted(d.name for d in far.iterdir()) == ["20260101-000000", "20260102-000000"]  # the third one may still be going on
    assert (far / "20260101-000000" / "maps" / "1.png").read_text() == "map"
    assert len(said) == 2
    assert archive.archive(s, "20260102-000000", said.append) and len(said) == 2
    assert (s.runs_dir / "20260101-000000" / "game.mkv").exists()


def test_catches_up_on_a_copy_that_broke_off(tmp_path):
    s = settings(tmp_path)
    recording(s.runs_dir, "20260101-000000")
    there = tmp_path / "far" / "g" / "20260101-000000"
    there.mkdir(parents=True)
    (there / "game.mkv.part").write_text("fi")
    assert archive.archive(s, say=lambda _: None)
    assert (there / "game.mkv").read_text() == "film" and not list(there.rglob("*.part"))


def test_a_drive_that_is_away(tmp_path):
    s = settings(tmp_path)
    recording(s.runs_dir, "20260101-000000")
    s.recordings = str(tmp_path / "away")
    said = []
    assert not archive.archive(s, say=said.append)
    assert said and not (tmp_path / "away").exists()


def test_no_folder_no_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(archive.subprocess, "Popen", lambda *a, **k: 1 / 0)
    s = settings(tmp_path)
    s.recordings = ""
    archive.start(s, "20260101-000000")
