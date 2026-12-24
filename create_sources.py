"""Создаёт две контрастные тестовые картинки без внешних файлов."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SIZE = 128
ASSETS = Path(__file__).parent / "assets"


def make_symbol() -> Image.Image:
    image = Image.new("L", (SIZE, SIZE), 12)
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((9, 9, 119, 119), radius=10, outline=225, width=3)
    draw.ellipse((25, 25, 103, 103), outline=170, width=2)
    draw.line((22, 64, 106, 64), fill=110, width=2)
    draw.line((64, 22, 64, 106), fill=110, width=2)
    try:
        font = ImageFont.truetype("arial.ttf", 54)
    except OSError:
        font = ImageFont.load_default(size=42)
    text = "P"
    box = draw.textbbox((0, 0), text, font=font)
    draw.text(((SIZE - (box[2] - box[0])) / 2, 37), text, font=font, fill=255)
    return image


def make_landscape() -> Image.Image:
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    background = 35 + 60 * (1 - yy / (SIZE - 1))
    sun = ((xx - 94) ** 2 + (yy - 30) ** 2) < 15**2
    mountain_back = yy > 74 - 0.36 * np.abs(xx - 43)
    mountain_front = yy > 102 - 0.66 * np.abs(xx - 86)
    image = background.astype(np.uint8)
    image[sun] = 235
    image[mountain_back] = 115
    image[mountain_front] = 185
    return Image.fromarray(image, mode="L")


def main(*, overwrite: bool = True) -> None:
    ASSETS.mkdir(exist_ok=True)
    for filename, make_image in (
        ("image_1_symbol.png", make_symbol),
        ("image_2_landscape.png", make_landscape),
    ):
        path = ASSETS / filename
        if overwrite or not path.exists():
            make_image().save(path)
            print(f"Создано изображение: {path}")


if __name__ == "__main__":
    main()
