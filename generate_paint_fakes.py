"""
Generate Paint-style fakes from real EasyPaisa receipt images.
These simulate what happens when someone opens a screenshot in Paint/PixArt,
draws a white rectangle over a field, types new text, and saves as JPEG.
"""
import os
import random
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = r"C:\codes\Last"
REAL_DIR = os.path.join(BASE_DIR, "Dataset_Raw", "Real")
FAKE_DIR = os.path.join(BASE_DIR, "Dataset_Raw", "Fake")

# Source real images (unique base images, not augmented)
SOURCE_IMAGES = [
    "original_img.jpeg",
    "original_img3.jpeg",
    "original_img4.jpeg",
    "original_img5.jpeg",
    "original_img6.jpeg",
    "original_img7.jpeg",
    "orignial_img2.jpeg",
    "new_1.jpeg",
    "new_2.jpeg",
    "new_3.jpeg",
    "new_6.jpeg",
    "new_7.jpeg",
    "new_8.jpeg",
    "new_9.jpeg",
    "new_10.jpeg",
]

# Fake amounts to write
FAKE_AMOUNTS = ["50,000.00", "25,000.00", "75,000.00", "100,000.00", "35,000.00",
                "15,000.00", "8,500.00", "45,000.00", "20,000.00", "60,000.00"]
FAKE_NAMES = ["Ali Khan", "Ahmed Hassan", "Bilal Raza", "Usman Malik", "Zain Ahmad",
              "Hamza Sheikh", "Farhan Iqbal", "Saad Butt", "Omar Tariq", "Waqas Ali"]

def find_white_region_for_total(img):
    """Find the Total Amount region (bottom 30% of image, look for Rs. text area)."""
    w, h = img.size
    # Total Amount is typically in the 72-90% vertical range
    top = int(h * 0.72)
    bottom = int(h * 0.90)
    return (20, top, w - 20, bottom)

def find_white_region_for_receiver(img):
    """Find the Receiver region (middle of image, 34-52%)."""
    w, h = img.size
    top = int(h * 0.34)
    bottom = int(h * 0.52)
    return (20, top, w - 20, bottom)

def find_white_region_for_date(img):
    """Find the Date/ID region (top area, 18-32%)."""
    w, h = img.size
    top = int(h * 0.18)
    bottom = int(h * 0.32)
    return (20, top, w - 20, bottom)

def get_font(size):
    """Get a font - try common system fonts."""
    font_paths = [
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibri.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/tahoma.ttf",
    ]
    for fp in font_paths:
        if os.path.exists(fp):
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()

def create_total_amount_fake(img, fake_amount, output_path, quality=90):
    """Edit the Total Amount field with a white rectangle + new text."""
    draw = ImageDraw.Draw(img)
    region = find_white_region_for_total(img)
    
    # Draw white rectangle over the region
    draw.rectangle(region, fill="white")
    
    # Write fake content
    font_label = get_font(random.randint(22, 28))
    font_value = get_font(random.randint(28, 36))
    
    x_start = region[0] + 15
    y_pos = region[1] + 10
    
    # "Total Amount" label in green-ish (simulate original)
    draw.text((x_start, y_pos), "Total Amount", fill=(0, 180, 60), font=font_label)
    y_pos += 40
    # Rs. value
    draw.text((x_start, y_pos), f"Rs. {fake_amount}", fill=(30, 30, 30), font=font_value)
    
    img.save(output_path, "JPEG", quality=quality)

def create_receiver_fake(img, fake_name, output_path, quality=90):
    """Edit the Receiver/Sent-to field."""
    draw = ImageDraw.Draw(img)
    region = find_white_region_for_receiver(img)
    
    draw.rectangle(region, fill="white")
    
    font_label = get_font(random.randint(22, 28))
    font_value = get_font(random.randint(20, 26))
    
    x_start = region[0] + 15
    y_pos = region[1] + 10
    
    draw.text((x_start, y_pos), "Sent to", fill=(30, 30, 30), font=font_label)
    y_pos += 38
    draw.text((x_start, y_pos), fake_name, fill=(80, 80, 80), font=font_value)
    y_pos += 32
    # Fake phone number
    fake_num = f"03{random.randint(10,99)}{random.randint(1000000,9999999)}"
    draw.text((x_start, y_pos), fake_num, fill=(80, 80, 80), font=font_value)
    
    img.save(output_path, "JPEG", quality=quality)

def create_date_fake(img, output_path, quality=90):
    """Edit the Date/ID field."""
    draw = ImageDraw.Draw(img)
    region = find_white_region_for_date(img)
    
    draw.rectangle(region, fill="white")
    
    font_value = get_font(random.randint(18, 24))
    
    x_start = region[0] + 15
    y_pos = region[1] + 10
    
    # Fake date
    day = random.randint(1, 28)
    months = ["January", "February", "March", "April", "May", "June",
              "July", "August", "September", "October", "November", "December"]
    month = random.choice(months)
    year = random.choice([2024, 2025, 2026])
    hour = random.randint(1, 12)
    minute = random.randint(0, 59)
    ampm = random.choice(["AM", "PM"])
    
    draw.text((x_start, y_pos), f"{day:02d} {month} {year}   {hour}:{minute:02d} {ampm}", 
              fill=(80, 80, 80), font=font_value)
    y_pos += 30
    # Fake transaction ID
    fake_id = f"ID#{random.randint(10000000000, 99999999999)}"
    draw.text((x_start, y_pos), fake_id, fill=(80, 80, 80), font=font_value)
    
    img.save(output_path, "JPEG", quality=quality)

def create_combo_fake(img, fake_amount, fake_name, output_path, quality=90):
    """Edit both receiver AND total amount (realistic combo edit)."""
    draw = ImageDraw.Draw(img)
    
    # Edit receiver
    region_recv = find_white_region_for_receiver(img)
    draw.rectangle(region_recv, fill="white")
    font_label = get_font(random.randint(22, 28))
    font_value = get_font(random.randint(20, 26))
    x_start = region_recv[0] + 15
    y_pos = region_recv[1] + 10
    draw.text((x_start, y_pos), "Sent to", fill=(30, 30, 30), font=font_label)
    y_pos += 38
    draw.text((x_start, y_pos), fake_name, fill=(80, 80, 80), font=font_value)
    y_pos += 32
    fake_num = f"03{random.randint(10,99)}{random.randint(1000000,9999999)}"
    draw.text((x_start, y_pos), fake_num, fill=(80, 80, 80), font=font_value)
    
    # Edit total amount
    region_total = find_white_region_for_total(img)
    draw.rectangle(region_total, fill="white")
    font_amt = get_font(random.randint(28, 36))
    x_start = region_total[0] + 15
    y_pos = region_total[1] + 10
    draw.text((x_start, y_pos), "Total Amount", fill=(0, 180, 60), font=font_label)
    y_pos += 40
    draw.text((x_start, y_pos), f"Rs. {fake_amount}", fill=(30, 30, 30), font=font_amt)
    
    img.save(output_path, "JPEG", quality=quality)


def main():
    os.makedirs(FAKE_DIR, exist_ok=True)
    
    available_sources = [f for f in SOURCE_IMAGES if os.path.exists(os.path.join(REAL_DIR, f))]
    if not available_sources:
        print("ERROR: No source images found!")
        return
    
    print(f"Found {len(available_sources)} source images")
    count = 0
    
    for src_name in available_sources:
        src_path = os.path.join(REAL_DIR, src_name)
        base_name = os.path.splitext(src_name)[0]
        
        # Generate 1 total_amount fake per source
        img = Image.open(src_path).copy()
        amt = random.choice(FAKE_AMOUNTS)
        quality = random.choice([85, 88, 90, 92, 95])
        out_path = os.path.join(FAKE_DIR, f"paint_{base_name}_total.jpeg")
        create_total_amount_fake(img, amt, out_path, quality)
        count += 1
        
        # Generate 1 receiver fake per source
        img = Image.open(src_path).copy()
        name = random.choice(FAKE_NAMES)
        quality = random.choice([85, 88, 90, 92, 95])
        out_path = os.path.join(FAKE_DIR, f"paint_{base_name}_recv.jpeg")
        create_receiver_fake(img, name, out_path, quality)
        count += 1
        
        # Generate 1 combo fake per source (every other image)
        if random.random() > 0.4:
            img = Image.open(src_path).copy()
            amt = random.choice(FAKE_AMOUNTS)
            name = random.choice(FAKE_NAMES)
            quality = random.choice([85, 88, 90, 92, 95])
            out_path = os.path.join(FAKE_DIR, f"paint_{base_name}_combo.jpeg")
            create_combo_fake(img, amt, name, out_path, quality)
            count += 1
        
        # Generate 1 date fake (every other image)
        if random.random() > 0.5:
            img = Image.open(src_path).copy()
            quality = random.choice([85, 88, 90, 92, 95])
            out_path = os.path.join(FAKE_DIR, f"paint_{base_name}_date.jpeg")
            create_date_fake(img, out_path, quality)
            count += 1
    
    print(f"\n[DONE] Generated {count} Paint-style fakes in {FAKE_DIR}")
    print(f"Total fakes now: {len([f for f in os.listdir(FAKE_DIR) if f.endswith(('.jpeg','.jpg','.png'))])}")


if __name__ == "__main__":
    main()
