import pytest

from qubit.paths import PathError, safe_path


def test_inside_ok(tmp_path):
    (tmp_path / "a").mkdir()
    assert safe_path(tmp_path, "a/b.py") == tmp_path.resolve() / "a" / "b.py"
    assert safe_path(tmp_path, "") == tmp_path.resolve()
    assert safe_path(tmp_path, "a\\b.py") == tmp_path.resolve() / "a" / "b.py"


@pytest.mark.parametrize("bad", ["../x", "a/../../x", "..\\x", "C:/Windows", "C:\\x", "a\0b", "f.txt:stream"])
def test_rejects(tmp_path, bad):
    with pytest.raises(PathError):
        safe_path(tmp_path, bad)


def test_absolute_is_relative_to_root(tmp_path):
    assert safe_path(tmp_path, "/etc/passwd") == tmp_path.resolve() / "etc" / "passwd"


def test_symlink_rejected(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    ws = tmp_path / "ws"
    ws.mkdir()
    try:
        (ws / "link").symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not available")
    with pytest.raises(PathError):
        safe_path(ws, "link/secret.txt")
