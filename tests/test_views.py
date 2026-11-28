from PIL import Image

from sprute.views import export_gif, pack_cardinal_views


def test_packs_cardinals_in_strip_order_and_preserves_alpha(tmp_path):
    for column, name in enumerate(("S", "E", "N", "W")):
        view = Image.new("RGBA", (8, 8))
        view.putpixel((4, 4), (column * 50, 123, 77, 127))
        view.save(tmp_path / f"{name}.png")
    destination = pack_cardinal_views(tmp_path, tmp_path / "directions.png")
    with Image.open(destination) as strip:
        assert strip.size == (32, 8)
        for column in range(4):
            assert strip.getpixel((column * 8 + 4, 4)) == (column * 50, 123, 77, 127)


def test_gif_rounds_cumulative_timing_and_clears_past_frame(tmp_path):
    frames = []
    for column in range(3):
        frame = Image.new("RGBA", (8, 8))
        frame.putpixel((column, 1), (23, 39, 123, 255))
        frames.append(frame)
    source = tmp_path / "animation.webp"
    frames[0].save(source, save_all=True, append_images=frames[1:], lossless=True, duration=[125] * 3, loop=0)
    destination = export_gif(source)
    with Image.open(destination) as gif:
        assert gif.n_frames == 3
        assert gif.info["loop"] == 0
        for column, duration in enumerate((130, 120, 130)):
            gif.seek(column)
            assert gif.info["duration"] == duration
            assert gif.convert("RGBA").getbbox() == (column, 1, column + 1, 2)
