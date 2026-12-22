"""
Pictures of the README. Figures 1, 2 and 4 of the final report get the same white margin on every side, and the 3D view
of the slides gets a wider dark margin on the right, so that the drawings stand in the middle of the page. They are also
made small enough to load quickly. The drawings themselves are not changed.

    python -m experiments.readme_figures     # -> figures/readme_fig1.png, readme_fig2.png, readme_fig4.png, readme_3d.png
"""
import numpy as np
from PIL import Image

WIDTH = 2000   # pixels
MARGIN = 0.01  # white margin on every side, as a share of the width of the drawing
TEXT = 0.95    # the small text of the 3D view is below this share of its height


def ink_box(im):
    """First and last column and row (left, top, right, bottom) that differ from the colour of the corner."""
    a = np.asarray(im).astype(int)
    ink = np.abs(a - a[0, 0]).max(axis=2) > 18
    x, y = np.where(ink.any(axis=0))[0], np.where(ink.any(axis=1))[0]
    return x[0], y[0], x[-1] + 1, y[-1] + 1


def save(im, name):
    im = im.resize((WIDTH, round(im.height * WIDTH / im.width)), Image.LANCZOS)
    im.save(f"figures/{name}.png", optimize=True)
    print(f"figures/{name}.png {im.size}")


def main():
    for n in (1, 2, 4):
        im = Image.open(f"report/latex/fig{n}_v17.png").convert("RGB")
        drawing = im.crop(ink_box(im))
        m = round(MARGIN * drawing.width)
        out = Image.new("RGB", (drawing.width + 2 * m, drawing.height + 2 * m), "white")
        out.paste(drawing, (m, m))
        save(out, f"readme_fig{n}")

    im = Image.open("figures/slide_margin_3d.png").convert("RGB")
    left, _, right, _ = ink_box(im.crop((0, 0, im.width, round(TEXT * im.height))))  # the terrain without the text
    out = Image.new("RGB", (left + right, im.height), im.getpixel((0, 0)))           # as much space right as left
    out.paste(im, (0, 0))
    save(out, "readme_3d")


if __name__ == "__main__":
    main()
