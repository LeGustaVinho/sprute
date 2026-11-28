from pathlib import Path

from PIL import Image, ImageSequence

CARDINALS = ("S", "E", "N", "W")


def pack_cardinal_views(folder: Path, destination: Path) -> Path:
    """Pack four equal square PNGs into Sprute's S, E, N, W reference strip."""
    strip = None
    for column, direction in enumerate(CARDINALS):
        with Image.open(folder / f"{direction}.png") as source:
            if source.width != source.height or source.n_frames != 1:
                raise ValueError(f"{source.filename} must be a single square image")
            view = source.convert("RGBA")
        if strip is None:
            strip = Image.new("RGBA", (len(CARDINALS) * view.width, view.height))
        if view.size != (strip.height, strip.height):
            raise ValueError("The four cardinal references must have the same dimensions")
        strip.paste(view, (column * view.width, 0))
    destination.parent.mkdir(parents=True, exist_ok=True)
    strip.save(destination)
    return destination


def export_gif(animation: Path, destination: Path | None = None) -> Path:
    """Export an animation with its transparency, loop count and GIF-quantized timing."""
    destination = destination or animation.with_suffix(".gif")
    frames, original_durations = [], []
    with Image.open(animation) as source:
        loop = source.info.get("loop")
        for frame in ImageSequence.Iterator(source):
            rgba = frame.convert("RGBA")
            alpha = rgba.getchannel("A")
            transparent = alpha.point(lambda value: 255 if value < 128 else 0)
            rgb = Image.new("RGB", rgba.size)
            rgb.paste(rgba.convert("RGB"), mask=transparent.point(lambda value: 255 - value))
            indexed = rgb.quantize(colors=255)
            indexed.paste(255, mask=transparent)
            frames.append(indexed)
            original_durations.append(frame.info.get("duration", 100))
    # GIF stores centiseconds. Round cumulative times to keep the loop at the intended speed.
    durations, elapsed, previous = [], 0, 0
    for duration in original_durations:
        elapsed += duration
        end = max(previous + 10, ((elapsed + 5) // 10) * 10)
        durations.append(end - previous)
        previous = end
    options = {} if loop is None else {"loop": loop}
    frames[0].save(destination, save_all=True, append_images=frames[1:], duration=durations,
                   transparency=255, background=255, disposal=2, optimize=False, **options)
    return destination
