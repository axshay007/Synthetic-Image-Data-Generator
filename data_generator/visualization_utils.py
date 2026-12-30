from typing import Dict, List, Tuple
from PIL import Image, ImageDraw, ImageFont


def build_contact_sheet(
    samples_by_class: Dict[str, Tuple[List[Image.Image], List[Tuple[Image.Image, str]]]],
    output_path: str,
    tile_size: int = 128,
    max_per_side: int = 6,
) -> str:
    """Create a side-by-side contact sheet comparing real seeds vs generated samples.

    Each class occupies two rows:
    - Top row: Real seed images (blue border)
    - Bottom row: Generated images (green border for AUG, amber border for GAN)
    """
    margin = 12
    label_w = 150
    row_gap = 8
    section_gap = 20
    header_h = 44
    cols = max(1, max_per_side)

    num_classes = max(1, len(samples_by_class))
    canvas_w = label_w + margin + cols * (tile_size + margin)
    section_h = 2 * tile_size + row_gap + 22
    canvas_h = header_h + num_classes * (section_h + section_gap) + margin

    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    draw.text(
        (margin, 14),
        "Synthetic Data Generator  |  Seed (Blue)  vs  Aug/Real (Green)  /  GAN (Amber)  /  Diffusion (Cyan)",
        fill=(235, 238, 245),
        font=font,
    )

    y_cursor = header_h
    for class_name, (seeds, generated) in samples_by_class.items():
        draw.text((margin, y_cursor), f"CLASS: {class_name}", fill=(255, 255, 255), font=font)
        y_row_seed = y_cursor + 18
        y_row_gen = y_row_seed + tile_size + row_gap

        draw.text((margin, y_row_seed + tile_size // 2 - 6), "REAL SEEDS", fill=(120, 175, 255), font=font)
        draw.text((margin, y_row_gen + tile_size // 2 - 6), "GENERATED", fill=(110, 220, 150), font=font)

        for i, img in enumerate(seeds[:cols]):
            x = label_w + margin + i * (tile_size + margin)
            tile = img.convert("RGB").resize((tile_size, tile_size), Image.Resampling.BICUBIC)
            canvas.paste(tile, (x, y_row_seed))
            draw.rectangle([x - 1, y_row_seed - 1, x + tile_size, y_row_seed + tile_size], outline=(75, 145, 255), width=2)

        for i, (img, source) in enumerate(generated[:cols]):
            x = label_w + margin + i * (tile_size + margin)
            tile = img.convert("RGB").resize((tile_size, tile_size), Image.Resampling.BICUBIC)
            canvas.paste(tile, (x, y_row_gen))
            if source == "gan":
                border_color = (245, 170, 60)
                label_txt = "GAN"
            elif source == "diffusion":
                border_color = (56, 202, 224)
                label_txt = "DIF"
            elif source == "realistic":
                border_color = (45, 212, 168)
                label_txt = "REA"
            else:
                border_color = (70, 210, 125)
                label_txt = source.upper()[:3]
            draw.rectangle([x - 1, y_row_gen - 1, x + tile_size, y_row_gen + tile_size], outline=border_color, width=2)
            draw.rectangle([x + 4, y_row_gen + 4, x + 38, y_row_gen + 18], fill=(15, 18, 24))
            draw.text((x + 8, y_row_gen + 6), label_txt, fill=border_color, font=font)

        y_cursor += section_h + section_gap

    canvas.save(output_path)
    return output_path
