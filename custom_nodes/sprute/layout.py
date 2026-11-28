"""Arrange direction strips in the 3x3 grid SCAIL2 reads."""
import torch

STRIP = ("S", "SE", "E", "NE", "N", "NW", "W", "SW")          # left to right, counter-clockwise from south
GRID = ("NW", "N", "NE", "W", None, "E", "SW", "S", "SE")     # row by row, around an empty centre
COUNTS = (4, 8)


def directions(count: int) -> tuple[str, ...]:
    if count not in COUNTS:
        raise ValueError("Direction count must be 4 or 8")
    return STRIP[::len(STRIP) // count]


def strip_to_grid(strip: torch.Tensor, empty: float, direction_count: int = 8) -> torch.Tensor:
    """Centre each direction in a square cell, padding with `empty`, then arrange a 3x3 grid."""
    names = directions(direction_count)
    frames, height, width = strip.shape[0], strip.shape[1], strip.shape[2] // direction_count
    if strip.shape[2] != width * direction_count:
        raise ValueError(f"A strip's width must divide by {direction_count}; this one is {strip.shape[2]} wide")
    side = max(height, width)
    top_padding, left_padding = (side - height) // 2, (side - width) // 2
    grid = torch.full((frames, side * 3, side * 3, *strip.shape[3:]), empty, dtype=strip.dtype, device=strip.device)
    for cell, name in enumerate(GRID):
        if name in names:
            top = (cell // 3) * side + top_padding
            left = (cell % 3) * side + left_padding
            source = names.index(name) * width
            grid[:, top:top + height, left:left + width] = strip[:, :, source:source + width]
    return grid


def grid_to_cells(grid: torch.Tensor, direction_count: int = 8) -> torch.Tensor:
    """Flatten the occupied grid cells into a direction-major batch."""
    height, width = grid.shape[1] // 3, grid.shape[2] // 3
    if grid.shape[1] != height * 3 or grid.shape[2] != width * 3:
        raise ValueError(f"A grid's width and height must divide by 3; this one is {grid.shape[2]}x{grid.shape[1]}")
    cells = []
    for name in directions(direction_count):
        cell = GRID.index(name)
        top, left = (cell // 3) * height, (cell % 3) * width
        cells.append(grid[:, top:top + height, left:left + width])
    return torch.cat(cells, dim=0)


def cells_to_strip(cells: torch.Tensor, direction_count: int = 8) -> torch.Tensor:
    """Rejoin a direction-major batch as one strip per animation frame."""
    direction_count = len(directions(direction_count))
    frames = cells.shape[0] // direction_count
    if not frames or cells.shape[0] != frames * direction_count:
        raise ValueError(f"The batch must contain an equal positive number of frames in each of {direction_count} directions")
    return torch.cat(list(cells.split(frames, dim=0)), dim=2)
