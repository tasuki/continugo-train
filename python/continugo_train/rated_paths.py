"""Board-size/date layout for rated SGFs (including legacy archive discovery)."""

from pathlib import Path


def game_paths(store, size=None):
    root = Path(store) / "sgfs"
    paths = sorted(root.rglob("*.sgf"))
    if size is None:
        return paths
    return [path for path in paths if (
        int(path.relative_to(root).parts[0]) == size
        if path.relative_to(root).parts[0].isdigit()
        else size == 9
    )]


def board_directory(directory, size):
    """Normalize sgfs/DATE or sgfs/SIZE/DATE for a game's actual board size."""
    path = Path(directory)
    if path.parts[0] != "sgfs" or len(path.parts) not in (2, 3):
        raise ValueError(f"unexpected rated output directory: {directory}")
    return str(Path("sgfs") / f"{size:02d}" / path.name)
