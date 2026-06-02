"""Generate app icon assets used by PyInstaller builds.

Creates:
- PNG icon for runtime Qt window icon.
- ICO icon for Windows executable resources.

Design goal:
- Professional, minimal icon for an ultrasound enhancement app.
- Visually communicates:
  1) ultrasound imaging,
  2) improved brightness / clarity,
  3) modern AI-assisted polish.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter


def _lerp(a: int, b: int, t: float) -> int:
    return int(a + (b - a) * t)


def _vertical_gradient(size: int, top: tuple[int, int, int], bottom: tuple[int, int, int]) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    for y in range(size):
        t = y / max(1, size - 1)
        color = (
            _lerp(top[0], bottom[0], t),
            _lerp(top[1], bottom[1], t),
            _lerp(top[2], bottom[2], t),
            255,
        )
        draw.line((0, y, size, y), fill=color)
    return img


def _draw_star(draw: ImageDraw.ImageDraw, cx: int, cy: int, r_outer: int, r_inner: int, fill):
    points: list[tuple[float, float]] = []
    for i in range(8):
        angle = -math.pi / 2 + i * (math.pi / 4)
        r = r_outer if i % 2 == 0 else r_inner
        points.append((cx + math.cos(angle) * r, cy + math.sin(angle) * r))
    draw.polygon(points, fill=fill)


def build_icon_image(size: int = 512) -> Image.Image:
    # Base canvas
    img = _vertical_gradient(size, top=(10, 23, 42), bottom=(24, 78, 119))

    # Soft ambient glow
    ambient = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    adraw = ImageDraw.Draw(ambient)
    adraw.ellipse(
        (
            int(size * 0.08),
            int(size * 0.02),
            int(size * 0.92),
            int(size * 0.78),
        ),
        fill=(90, 200, 255, 34),
    )
    ambient = ambient.filter(ImageFilter.GaussianBlur(radius=max(8, size // 28)))
    img = Image.alpha_composite(img, ambient)

    draw = ImageDraw.Draw(img)

    # Outer rounded tile
    pad = int(size * 0.07)
    corner = int(size * 0.18)
    draw.rounded_rectangle(
        (pad, pad, size - pad, size - pad),
        radius=corner,
        fill=(9, 19, 34, 238),
        outline=(150, 220, 255, 90),
        width=max(2, size // 128),
    )

    # Inner highlight ring
    inner_pad = int(size * 0.10)
    draw.rounded_rectangle(
        (inner_pad, inner_pad, size - inner_pad, size - inner_pad),
        radius=int(size * 0.15),
        outline=(255, 255, 255, 26),
        width=max(1, size // 192),
    )

    # Ultrasound sector geometry
    cx = size // 2
    apex_y = int(size * 0.23)
    sector_bottom = int(size * 0.80)
    sector_radius = int(size * 0.34)
    bbox = (
        cx - sector_radius,
        apex_y - sector_radius,
        cx + sector_radius,
        apex_y + sector_radius,
    )

    # Sector glow behind content
    sector_glow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    sg = ImageDraw.Draw(sector_glow)
    for grow, alpha in ((0.00, 50), (0.08, 34), (0.16, 18)):
        r = int(sector_radius * (1.0 + grow))
        sg.pieslice(
            (cx - r, apex_y - r, cx + r, apex_y + r),
            start=58,
            end=122,
            fill=(64, 200, 255, alpha),
        )
    sector_glow = sector_glow.filter(ImageFilter.GaussianBlur(radius=max(6, size // 48)))
    img = Image.alpha_composite(img, sector_glow)
    draw = ImageDraw.Draw(img)

    # Main sector fill
    draw.pieslice(
        bbox,
        start=58,
        end=122,
        fill=(20, 92, 138, 255),
        outline=(120, 220, 255, 160),
        width=max(2, size // 128),
    )

    # Bright center beam to suggest enhancement/focus
    draw.polygon(
        [
            (cx, apex_y),
            (int(size * 0.43), sector_bottom - int(size * 0.03)),
            (int(size * 0.57), sector_bottom - int(size * 0.03)),
        ],
        fill=(160, 245, 255, 52),
    )

    # Scan texture lines inside sector
    line_overlay = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ldraw = ImageDraw.Draw(line_overlay)
    left = int(size * 0.30)
    right = int(size * 0.70)
    top = int(size * 0.34)
    bottom = int(size * 0.76)
    step = max(4, size // 36)

    for i, y in enumerate(range(top, bottom, step)):
        # Wider lines lower in the cone for a more scan-like feel
        t = (y - top) / max(1, bottom - top)
        inset = int((1.0 - t) * size * 0.10)
        alpha = _lerp(60, 150, t)
        color = (210, 245, 255, alpha) if i % 3 == 0 else (120, 200, 230, alpha // 2)
        ldraw.rounded_rectangle(
            (left + inset, y, right - inset, y + max(2, size // 110)),
            radius=max(1, size // 256),
            fill=color,
        )

    # Slight blur for polish
    line_overlay = line_overlay.filter(ImageFilter.GaussianBlur(radius=max(1, size // 256)))
    img = Image.alpha_composite(img, line_overlay)
    draw = ImageDraw.Draw(img)

    # Enhancement highlight at top-right: professional "clarity" cue
    sparkle_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(sparkle_layer)
    star_x = int(size * 0.73)
    star_y = int(size * 0.29)
    _draw_star(
        sdraw,
        star_x,
        star_y,
        r_outer=max(10, size // 20),
        r_inner=max(4, size // 48),
        fill=(255, 245, 170, 235),
    )
    sdraw.ellipse(
        (star_x - size // 18, star_y - size // 18, star_x + size // 18, star_y + size // 18),
        fill=(255, 230, 140, 35),
    )
    sparkle_layer = sparkle_layer.filter(ImageFilter.GaussianBlur(radius=max(2, size // 96)))
    img = Image.alpha_composite(img, sparkle_layer)
    draw = ImageDraw.Draw(img)

    # Tiny AI-inspired node accents, kept subtle so it stays professional
    node_color = (170, 230, 255, 150)
    node_r = max(3, size // 64)
    n1 = (int(size * 0.30), int(size * 0.28))
    n2 = (int(size * 0.38), int(size * 0.22))
    n3 = (int(size * 0.46), int(size * 0.27))
    for a, b in ((n1, n2), (n2, n3)):
        draw.line((a[0], a[1], b[0], b[1]), fill=(120, 200, 255, 90), width=max(1, size // 256))
    for x, y in (n1, n2, n3):
        draw.ellipse((x - node_r, y - node_r, x + node_r, y + node_r), fill=node_color)

    # Bottom reflection / depth shading
    shade = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    shdraw = ImageDraw.Draw(shade)
    shdraw.ellipse(
        (
            int(size * 0.18),
            int(size * 0.62),
            int(size * 0.82),
            int(size * 0.96),
        ),
        fill=(0, 0, 0, 70),
    )
    shade = shade.filter(ImageFilter.GaussianBlur(radius=max(8, size // 32)))
    img = Image.alpha_composite(img, shade)

    return img


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-png", default="packaging/windows/app_icon_2.png")
    parser.add_argument("--out-ico", default="packaging/windows/app_icon_2.ico")
    args = parser.parse_args()

    out_png = Path(args.out_png)
    out_ico = Path(args.out_ico)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_ico.parent.mkdir(parents=True, exist_ok=True)

    icon = build_icon_image(size=512)
    icon.save(out_png, format="PNG")
    icon.save(
        out_ico,
        format="ICO",
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )

    print(f"Wrote {out_png}")
    print(f"Wrote {out_ico}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())