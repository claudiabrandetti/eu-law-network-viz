"""Read immutable ZIP archives without extracting or rewriting checkpoint records."""
from pathlib import Path, PurePosixPath
from zipfile import Path as ZipPath

RECORDS = "records.zip"


def path_ref(path):
    """Preserve an already-open read-only archive member or a filesystem path."""
    return path if isinstance(path, ZipPath) else Path(path)


def open_archive(path):
    """Return the root of a packed archive, or a loose directory for live runs."""
    path = path_ref(path)
    if isinstance(path, ZipPath):
        return path
    candidate = path if path.suffix == ".zip" else path / RECORDS
    return ZipPath(candidate) if candidate.is_file() else path


def relative_name(path, root):
    """Return the portable member name for either path representation."""
    relative = path.relative_to(root)
    return relative if isinstance(relative, str) else relative.as_posix()


def archive_members(archive):
    """Reject unsafe or ambiguous member names before direct replay."""
    names = [name for name in archive.namelist() if not name.endswith("/")]
    if len(set(name.casefold() for name in names)) != len(names):
        raise ValueError("Duplicate archive member")
    for name in names:
        path = PurePosixPath(name)
        if (path.is_absolute() or ".." in path.parts or path.as_posix() != name
                or any(c in name for c in "\\:") or not path.parts):
            raise ValueError(f"Invalid archive member: {name}")
    return names


def archive_files(root):
    """List all leaves, including top-level ZIP members."""
    if isinstance(root, ZipPath):
        return (root / name for name in archive_members(root.root))
    return (p for p in root.rglob("*") if p.is_file())
