from pathlib import Path

from core.frame_ops import list_numbered_frames


def test_list_numbered_frames(tmp_path: Path):
    (tmp_path / "00000002.png").write_text("x")
    (tmp_path / "00000001.png").write_text("x")
    paths = list_numbered_frames(tmp_path)
    assert [p.name for p in paths] == ["00000001.png", "00000002.png"]
