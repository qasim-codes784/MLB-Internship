"""Render the controlled English dataset with DejaVu fonts and Caveat."""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# name, body size, font, paper, ink, shadow strength, blur radius, lines
samples = [
    (
        "memo",
        24,
        "Sans",
        "white",
        "#202432",
        0,
        0,
        "Staff notice|The library closes at six today.|Please return all borrowed keys.|Thank you for your help.",
    ),
    (
        "receipt",
        19,
        "SansMono",
        "#faf7ec",
        "#373737",
        0.12,
        0.35,
        "PINE MARKET|19 March 2026|Bread     3.50|Tea       4.00|Milk      2.50|TOTAL    10.00|Paid by card",
    ),
    ("sign", 45, "Sans-Bold", "#075543", "white", 0.28, 0, "NORTH EXIT|Platform 4"),
    (
        "book",
        21,
        "Serif",
        "#f6edd6",
        "#332416",
        0.23,
        0,
        "The last ferry|At dawn the bay was silver.|Mira folded the map and waited.|One lamp shone across the water.|Then she heard the ferry bell.|47",
    ),
    (
        "note",
        41,
        "script",
        "#ffef92",
        "#173762",
        0.09,
        0,
        "Remember|Call Maya at five|Bring the blue folder",
    ),
    (
        "invoice",
        22,
        "Sans",
        "white",
        "#16395f",
        0,
        0,
        "INVOICE 8042|Oak Street Studio|Design fee   $120.00|Tax   $12.00|Amount due   $132.00",
    ),
    (
        "fine_print",
        11,
        "Serif",
        "white",
        "#464646",
        0,
        0,
        "Storage instructions|Keep in a cool and dry place.|Use within ten days of opening.|Do not freeze.",
    ),
    (
        "faded_form",
        18,
        "Sans",
        "#d2cec9",
        "#aba8a3",
        0.05,
        0,
        "Visitor form|Name   Alex Lane|Room   B12|Arrival   09:45|Host   Nina Park",
    ),
    (
        "poster",
        30,
        "Sans-Bold",
        "#fdc574",
        "#551731",
        0.08,
        0,
        "SUMMER JAZZ|Friday 18 July|Garden Stage|Doors open at 7 PM",
    ),
    (
        "ticket",
        15,
        "SansMono",
        "#d4edf1",
        "#192942",
        0.37,
        0.45,
        "CITY RAIL|East Park to Central|Coach C   Seat 14A|Valid until 18:30",
    ),
    (
        "label",
        13,
        "Sans",
        "#eeeeeb",
        "#999998",
        0,
        0.35,
        "Batch code 79K|Net weight 250 g|Packed on 12 April|Made in India",
    ),
    (
        "menu",
        24,
        "Serif",
        "#202735",
        "#f1e1b5",
        0.21,
        0,
        "Harbour Cafe|Tomato soup   5|Garden salad   8|Lemon cake   4|Black coffee   3",
    ),
    (
        "blurred_card",
        20,
        "Sans",
        "white",
        "#24304b",
        0,
        1.65,
        "June Woods|Field engineer|Lake Road Office|Building 6",
    ),
    (
        "shadow",
        17,
        "Serif",
        "#fcf9ed",
        "#38352f",
        0.68,
        0,
        "Garden journal|The seeds began to grow today.|We moved the pots into the sun.|Rain is expected on Sunday.",
    ),
    (
        "warning",
        28,
        "Sans-Bold",
        "#9f221d",
        "white",
        0.1,
        0.7,
        "CAUTION|Wet floor|Use the side entrance",
    ),
]


def render(caveat):
    out = Path(__file__).parent / "images"
    out.mkdir(exist_ok=True)
    refs = {}
    for i, (name, size, face, bg, fg, shade, blur, body) in enumerate(samples, 1):
        path = caveat if face == "script" else f"DejaVu{face}.ttf"
        lines = body.split("|")
        fonts = [
            ImageFont.truetype(path, round(size * (1.24 if j == 0 else 1)))
            for j in range(len(lines))
        ]
        width = int(max(f.getlength(s) for s, f in zip(lines, fonts))) + 84
        step = round(size * 1.75)
        page = Image.new("RGB", (width, step * len(lines) + 74), bg)
        draw = ImageDraw.Draw(page)
        for j, (s, f) in enumerate(zip(lines, fonts)):
            centered = name in ("sign", "warning", "poster", "menu", "ticket", "book")
            x = width // 2 if centered else 42
            draw.text(
                (x, 34 + step * j),
                s,
                font=f,
                fill=fg,
                anchor="mt" if centered else "lt",
            )
            if j == 0 and name in (
                "memo",
                "receipt",
                "invoice",
                "ticket",
                "menu",
                "faded_form",
            ):
                draw.line((32, 30 + step, width - 32, 30 + step), fg)
        light = 1 - shade * np.linspace(1, 0, width)[None, :, None]
        frame = Image.fromarray((np.asarray(page) * light).astype("uint8"))
        key = f"{i:02}_{name}"
        frame.filter(ImageFilter.GaussianBlur(blur)).save(out / f"{key}.png")
        refs[key] = "\n".join(lines)
    (out.parent / "references.json").write_text(
        json.dumps(refs, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    render(sys.argv[1])
