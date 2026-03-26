from core.file_ops import safe_stem


def test_safe_stem_basic():
    assert safe_stem("My Video File.mov") == "my_video_file"
