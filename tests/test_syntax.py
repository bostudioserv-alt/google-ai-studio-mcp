import ast
from pathlib import Path


def test_python_sources_parse():
    src_dir = Path(__file__).resolve().parent.parent / "src" / "aistudio_mcp"
    py_files = list(src_dir.glob("*.py"))
    assert len(py_files) >= 3
    for path in py_files:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
