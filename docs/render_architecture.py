"""Render the animated architecture GIF for the LoRA lab README."""

from __future__ import annotations

import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RESULTS = json.loads((ROOT / "benchmarks" / "latest_results.json").read_text(encoding="utf-8"))

W, H = 1200, 480
FRAMES = 72
SLATE = (15, 23, 42)
SAPPHIRE = (59, 130, 246)
CORAL = (249, 115, 22)
WHITE = (248, 250, 252)
MUTED = (148, 163, 184)
CARD = (17, 28, 54)
LINE = (51, 65, 85)

FONT_REG = "/usr/share/fonts/truetype/sand-box/google/Inter/Inter-VariableFont_opsz,wght.ttf"
FONT_FALLBACK = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def font(size: int, weight: int = 500) -> ImageFont.FreeTypeFont:
    path = FONT_REG if Path(FONT_REG).exists() else FONT_FALLBACK
    face = ImageFont.truetype(path, size=size)
    try:
        face.set_variation_by_axes([weight])
    except Exception:
        pass
    return face


def ease(t: float) -> float:
    t = min(1.0, max(0.0, t))
    return t * t * (3.0 - 2.0 * t)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def mix(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    return tuple(int(round(lerp(a, b, t))) for a, b in zip(c1, c2))  # type: ignore[return-value]


def stage_weight(frame: int, index: int, stages: int = 5) -> float:
    """Eased highlight that peaks when the loop reaches this stage and fades smoothly."""
    phase = (frame / FRAMES) * stages
    dist = abs(phase - index)
    dist = min(dist, stages - dist)
    # Width of the glow in stage units.
    raw = max(0.0, 1.0 - dist / 0.85)
    return ease(raw)


def draw_round(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], radius: int, fill, outline=None, width: int = 1) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def arrow_head(draw: ImageDraw.ImageDraw, x: float, y: float, color: tuple[int, int, int], size: float = 8) -> None:
    draw.polygon([(x, y), (x - size, y - size * 0.62), (x - size, y + size * 0.62)], fill=color)


def main() -> None:
    lora = RESULTS["lora"]
    ckpt = RESULTS["checkpoints"]
    qlora = RESULTS["qlora_int8"]
    dist = RESULTS["distillation"]
    merge = RESULTS["merge_latency"]

    cards = [
        ("01", "Frozen Base", "Pretrained MiniCausalLM", "Source language, step +1", SAPPHIRE),
        ("02", "LoRA A / B", "Int8 base optional", "Rank-4 adapters only", CORAL),
        ("03", "Merge", "W + (alpha/r) B A", "Exact inference parity", SAPPHIRE),
        ("04", "Distillation", "Teacher to Student", "T^2 KL + hard CE", CORAL),
        ("05", "Benchmark", "Perplexity + size", "benchmarks/latest_results.json", SAPPHIRE),
    ]

    margin = 28
    gap = 36
    card_w = (W - margin * 2 - gap * 4) // 5
    card_h = 214
    card_y = 108
    centers = []
    boxes = []
    for i in range(5):
        x = margin + i * (card_w + gap)
        boxes.append((x, card_y, x + card_w, card_y + card_h))
        centers.append((x + card_w / 2, card_y + card_h / 2))

    title_font = font(28, 720)
    sub_font = font(15, 500)
    label_font = font(12, 700)
    card_title = font(18, 700)
    card_body = font(13, 500)
    metric_font = font(13, 650)
    small = font(12, 500)

    frames: list[Image.Image] = []
    for f in range(FRAMES):
        base = Image.new("RGB", (W, H), SLATE)
        glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        gdraw = ImageDraw.Draw(glow)
        draw = ImageDraw.Draw(base)

        # Ambient sapphire / coral washes.
        gdraw.ellipse((-180, -160, 420, 280), fill=(59, 130, 246, 46))
        gdraw.ellipse((820, 250, 1380, 620), fill=(249, 115, 22, 40))
        glow = glow.filter(ImageFilter.GaussianBlur(48))
        base = Image.alpha_composite(base.convert("RGBA"), glow).convert("RGB")
        draw = ImageDraw.Draw(base)

        draw.text((36, 26), "Architecture & Training Flow", font=title_font, fill=WHITE)
        draw.text(
            (36, 66),
            "Frozen base  ->  LoRA / int8 QLoRA adapters  ->  merge  ->  distillation  ->  benchmark",
            font=sub_font,
            fill=MUTED,
        )
        draw.rounded_rectangle((930, 28, 1164, 62), radius=16, fill=(23, 37, 84), outline=SAPPHIRE)
        draw.text((1047, 45), "COBALT  |  CORAL", font=label_font, fill=(191, 219, 254), anchor="mm")

        weights = [stage_weight(f, i) for i in range(5)]

        # Connectors and flowing pulses.
        for i in range(4):
            x1 = boxes[i][2]
            x2 = boxes[i + 1][0]
            y = card_y + card_h / 2
            color = mix(SAPPHIRE, CORAL, 0.5 if i % 2 == 0 else 0.15)
            draw.line((x1 + 4, y, x2 - 10, y), fill=LINE, width=3)
            arrow_head(draw, x2 - 4, y, mix(color, WHITE, 0.15), 9)

            # Two pulses per connector, offset, eased along the segment.
            for pulse_i, offset in enumerate((0.0, 0.5)):
                travel = ((f / FRAMES) * 2.0 + offset + i * 0.12) % 1.0
                eased = ease(travel)
                px = lerp(x1 + 8, x2 - 16, eased)
                pulse_color = SAPPHIRE if pulse_i == 0 else CORAL
                radius = 4.5 + 1.5 * math.sin(travel * math.pi)
                overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                od = ImageDraw.Draw(overlay)
                alpha = int(70 + 140 * math.sin(travel * math.pi))
                od.ellipse((px - 12, y - 12, px + 12, y + 12), fill=(*pulse_color, max(30, alpha // 2)))
                od.ellipse((px - radius, y - radius, px + radius, y + radius), fill=(*pulse_color, 230))
                overlay = overlay.filter(ImageFilter.GaussianBlur(1.2))
                base = Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")
                draw = ImageDraw.Draw(base)

        for i, (num, title, line1, line2, accent) in enumerate(cards):
            x1, y1, x2, y2 = boxes[i]
            wgt = weights[i]
            border = mix((51, 65, 85), accent, 0.25 + 0.75 * wgt)
            fill = mix(CARD, accent, 0.08 + 0.16 * wgt)
            if wgt > 0.05:
                halo = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                hd = ImageDraw.Draw(halo)
                pad = 8 + 6 * wgt
                hd.rounded_rectangle(
                    (x1 - pad, y1 - pad, x2 + pad, y2 + pad),
                    radius=22,
                    fill=(*accent, int(28 + 90 * wgt)),
                )
                halo = halo.filter(ImageFilter.GaussianBlur(10))
                base = Image.alpha_composite(base.convert("RGBA"), halo).convert("RGB")
                draw = ImageDraw.Draw(base)
            draw.rounded_rectangle((x1, y1, x2, y2), radius=18, fill=fill, outline=border, width=2)
            draw.rounded_rectangle((x1 + 14, y1 + 16, x1 + 52, y1 + 40), radius=10, fill=mix(accent, SLATE, 0.35))
            draw.text((x1 + 33, y1 + 28), num, font=label_font, fill=WHITE, anchor="mm")
            draw.text((x1 + 16, y1 + 62), title, font=card_title, fill=WHITE)
            draw.text((x1 + 16, y1 + 98), line1, font=card_body, fill=(203, 213, 225))
            draw.text((x1 + 16, y1 + 120), line2, font=card_body, fill=MUTED)

            # Stage-specific mini visual.
            if i == 1:
                # Animated low-rank bars.
                for b in range(4):
                    bh = 10 + 18 * (0.5 + 0.5 * math.sin((f / FRAMES) * math.tau + b))
                    bx = x1 + 18 + b * 28
                    by = y2 - 28
                    draw.rounded_rectangle((bx, by - bh, bx + 16, by), radius=4, fill=mix(CORAL, SAPPHIRE, b / 5))
            elif i == 3:
                pulse = 0.5 + 0.5 * math.sin((f / FRAMES) * math.tau)
                draw.ellipse((x1 + 22, y2 - 46, x1 + 46, y2 - 22), outline=SAPPHIRE, width=2)
                draw.ellipse((x2 - 50, y2 - 42, x2 - 30, y2 - 22), outline=CORAL, width=2)
                tx = lerp(x1 + 50, x2 - 54, ease((f / FRAMES + 0.15) % 1.0))
                draw.line((x1 + 48, y2 - 34, x2 - 52, y2 - 32), fill=LINE, width=2)
                draw.ellipse((tx - 4, y2 - 38, tx + 4, y2 - 30), fill=mix(SAPPHIRE, CORAL, pulse))
            elif i == 2:
                draw.text((x1 + 16, y2 - 40), "merge Δ < 4e-6", font=small, fill=(191, 219, 254))
            elif i == 0:
                draw.text((x1 + 16, y2 - 40), "weights frozen", font=small, fill=(191, 219, 254))
            else:
                draw.text((x1 + 16, y2 - 40), "measured, not estimated", font=small, fill=(254, 215, 170))

        # Metric strip with real benchmark numbers.
        strip_y = 352
        draw.rounded_rectangle((28, strip_y, W - 28, H - 24), radius=16, fill=(11, 19, 40), outline=(30, 58, 138))
        metrics = [
            ("LoRA perplexity", f"{lora['before']['perplexity']:.2f} -> {lora['after']['perplexity']:.2f}"),
            ("Trainable params", f"{lora['parameters']['trainable_percent']:.2f}%"),
            ("Adapter / full", f"{ckpt['adapter_size_ratio'] * 100:.2f}%"),
            ("Merge speedup", f"{merge['merge_latency_speedup']:.2f}x"),
            ("Int8 QLoRA PPL", f"{qlora['after']['perplexity']:.2f}"),
            ("Distilled student", f"{dist['student_distilled']['perplexity']:.3f}"),
        ]
        slot = (W - 72) / len(metrics)
        for i, (label, value) in enumerate(metrics):
            cx = 36 + slot * i + slot / 2
            draw.text((cx, strip_y + 22), label.upper(), font=label_font, fill=SAPPHIRE if i % 2 == 0 else CORAL, anchor="mm")
            draw.text((cx, strip_y + 52), value, font=metric_font, fill=WHITE, anchor="mm")

        frames.append(base.convert("P", palette=Image.Palette.ADAPTIVE, colors=128))

    out = ROOT / "docs" / "architecture.gif"
    frames[0].save(
        out,
        save_all=True,
        append_images=frames[1:],
        duration=70,
        loop=0,
        optimize=False,
        disposal=2,
    )
    print(out, out.stat().st_size, "frames", len(frames))


if __name__ == "__main__":
    main()
