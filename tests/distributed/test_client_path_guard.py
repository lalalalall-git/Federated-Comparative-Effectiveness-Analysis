from __future__ import annotations

from pathlib import Path

import pytest

from distributed.client_process import _assert_local_path


def test_client_accepts_only_files_inside_its_allowed_root(tmp_path: Path) -> None:
    allowed = tmp_path / "C1"
    allowed.mkdir()
    local_file = allowed / "center.csv"
    local_file.write_text("x\n1\n", encoding="utf-8")
    other_file = tmp_path / "C2.csv"
    other_file.write_text("x\n2\n", encoding="utf-8")

    _assert_local_path(local_file, allowed)
    with pytest.raises(PermissionError, match="outside allowed root"):
        _assert_local_path(other_file, allowed)
