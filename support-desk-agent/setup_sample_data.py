"""
Creates the sample knowledge base in a folder called "policies":
  - refund-policy.txt      (a text file)
  - shipping-policy.txt    (a text file)
  - warranty-policy.png    (a PICTURE of text, so the agent must use OCR to read it)

Run once:   python setup_sample_data.py
"""

import os
import textwrap

from PIL import Image, ImageDraw, ImageFont

FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "policies")

REFUND_POLICY = (
    "Refund policy. Refunds are allowed only for damaged items or wrong items. "
    "The item must be reported within 30 days of delivery. "
    "Refunds over $200 require manager approval. "
    "Items reported after 30 days are eligible for store credit only. "
    "Approved refunds go back to the original payment method within 5 to 7 business days."
)

SHIPPING_POLICY = (
    "Shipping policy. Standard shipping takes 3 to 5 business days. "
    "Express shipping takes 1 to 2 business days and costs extra. "
    "Orders over $50 ship free. "
    "A tracking number is emailed when your order ships. "
    "Weather or carrier delays can add up to 2 business days."
)

WARRANTY_TITLE = "WARRANTY POLICY"
WARRANTY_BODY = (
    "All electronics carry a one year warranty from the delivery date. "
    "The warranty covers manufacturing defects only. "
    "Accidental damage and water damage are not covered. "
    "To make a warranty claim, contact support and give your order number."
)


def get_font(size):
    for name in [
        "arial.ttf",
        "DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def make_image(path):
    font = get_font(32)
    lines = [WARRANTY_TITLE, ""] + textwrap.wrap(WARRANTY_BODY, 62)
    line_height = 46
    width, margin = 1300, 50
    height = margin * 2 + line_height * len(lines)

    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    y = margin
    for line in lines:
        draw.text((margin, y), line, fill="black", font=font)
        y += line_height
    image.save(path)


def main():
    os.makedirs(FOLDER, exist_ok=True)
    with open(os.path.join(FOLDER, "refund-policy.txt"), "w", encoding="utf-8") as f:
        f.write(REFUND_POLICY)
    with open(os.path.join(FOLDER, "shipping-policy.txt"), "w", encoding="utf-8") as f:
        f.write(SHIPPING_POLICY)
    make_image(os.path.join(FOLDER, "warranty-policy.png"))
    print(f"Created sample documents in {FOLDER}:")
    for name in sorted(os.listdir(FOLDER)):
        print("  -", name)
    print("\nYou can add your own .txt, .md, .png or .jpg files to that folder.")


if __name__ == "__main__":
    main()
