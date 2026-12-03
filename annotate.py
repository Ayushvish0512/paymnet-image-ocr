#!/usr/bin/env python3
import cactus
from PIL import Image, ImageDraw, ImageFont
import json

vision = cactus.Mirage(weights="Model/mirage.cact")
result = vision.describe("WhatsApp Image 2026-11-18 at 3.11.06 PM.jpeg")

img = Image.open("WhatsApp Image 2026-11-18 at 3.11.06 PM.jpeg").convert("RGB")
draw = ImageDraw.Draw(img)

try:
    font = ImageFont.truetype("arial.ttf", 14)
    font_small = ImageFont.truetype("arial.ttf", 10)
except:
    font = ImageFont.load_default()
    font_small = ImageFont.load_default()

colors = {
    'text': (255, 0, 0),
    'app icon': (0, 255, 0),
    'status bar': (0, 0, 255),
    'header': (255, 255, 0),
}

for obj in result.get('objects', []):
    bbox = obj['bbox']
    name = obj['name']
    score = obj['score']
    color = colors.get(name, (255, 128, 0))
    
    draw.rectangle(bbox, outline=color, width=2)
    draw.text((bbox[0], bbox[1]-18), f"{name} {score:.2f}", fill=color, font=font_small)

for region in result.get('regions', []):
    pass

for txt in result.get('text', []):
    bbox = txt['bbox']
    string = txt['string']
    score = txt['score']
    draw.rectangle(bbox, outline=(0, 255, 255), width=1)
    draw.text((bbox[0], bbox[1]-16), f"{string} ({score:.2f})", fill=(0, 255, 255), font=font_small)

output_path = "annotated_output.jpg"
img.save(output_path)
print(f"Saved annotated image to {output_path}")
print(json.dumps(result, indent=2))