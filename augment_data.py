"""
Augment real and fake images to expand the dataset.
Creates brightness/contrast/noise/blur variations.
"""
import os
import random
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

BASE_DIR = r"C:\codes\Last"
REAL_DIR = os.path.join(BASE_DIR, "Dataset_Raw", "Real")
FAKE_DIR = os.path.join(BASE_DIR, "Dataset_Raw", "Fake")


def augment_image(img, aug_type):
    """Apply a single augmentation to a PIL image."""
    if aug_type == "bright_up":
        return ImageEnhance.Brightness(img).enhance(random.uniform(1.08, 1.20))
    elif aug_type == "bright_down":
        return ImageEnhance.Brightness(img).enhance(random.uniform(0.80, 0.92))
    elif aug_type == "contrast_up":
        return ImageEnhance.Contrast(img).enhance(random.uniform(1.10, 1.25))
    elif aug_type == "contrast_down":
        return ImageEnhance.Contrast(img).enhance(random.uniform(0.78, 0.90))
    elif aug_type == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 0.8)))
    elif aug_type == "noise":
        arr = np.array(img).astype(np.int16)
        noise = np.random.normal(0, random.uniform(3, 8), arr.shape).astype(np.int16)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)
    elif aug_type == "sharpen":
        return ImageEnhance.Sharpness(img).enhance(random.uniform(1.3, 2.0))
    elif aug_type == "color_shift":
        return ImageEnhance.Color(img).enhance(random.uniform(0.85, 1.15))
    return img


def augment_folder(folder, base_files, augs_per_image, prefix=""):
    """Augment specific files in a folder."""
    count = 0
    aug_types = ["bright_up", "bright_down", "contrast_up", "contrast_down", 
                 "blur", "noise", "sharpen", "color_shift"]
    
    for fname in base_files:
        fpath = os.path.join(folder, fname)
        if not os.path.exists(fpath):
            continue
            
        img = Image.open(fpath)
        base_name = os.path.splitext(fname)[0]
        
        # Pick random augmentation types (don't repeat)
        chosen_augs = random.sample(aug_types, min(augs_per_image, len(aug_types)))
        
        for i, aug_type in enumerate(chosen_augs):
            augmented = augment_image(img.copy(), aug_type)
            out_name = f"{prefix}{base_name}_aug_{i+1}.jpeg"
            out_path = os.path.join(folder, out_name)
            if not os.path.exists(out_path):
                augmented.save(out_path, "JPEG", quality=random.randint(88, 95))
                count += 1
    
    return count


def main():
    print("=" * 50)
    print("DATASET AUGMENTATION")
    print("=" * 50)
    
    # --- AUGMENT REAL IMAGES ---
    # Target: augment the new additional_data real images + some base images
    real_files = [f for f in os.listdir(REAL_DIR) 
                  if f.endswith(('.jpeg', '.jpg', '.png')) and '_aug_' not in f]
    
    # Focus on images that DON'T already have augmented versions
    already_augmented_bases = set()
    all_real = os.listdir(REAL_DIR)
    for f in all_real:
        if '_aug_' in f:
            # This base already has augmentations
            base = f.split('_aug_')[0]
            already_augmented_bases.add(base)
    
    # Find real images without augmentations
    needs_aug_real = [f for f in real_files 
                      if os.path.splitext(f)[0] not in already_augmented_bases]
    
    print(f"\nReal images without augmentations: {len(needs_aug_real)}")
    print(f"Augmenting each with 3 variations...")
    
    real_count = augment_folder(REAL_DIR, needs_aug_real, augs_per_image=3)
    print(f"  Created {real_count} augmented real images")
    
    # --- AUGMENT FAKE IMAGES ---
    # Focus on the new additional_data fakes and paint-generated fakes
    fake_files = [f for f in os.listdir(FAKE_DIR) 
                  if f.endswith(('.jpeg', '.jpg', '.png')) and '_aug_' not in f]
    
    # Find fake images without augmentations
    already_augmented_fake_bases = set()
    all_fake = os.listdir(FAKE_DIR)
    for f in all_fake:
        if '_aug_' in f:
            base = f.split('_aug_')[0]
            already_augmented_fake_bases.add(base)
    
    needs_aug_fake = [f for f in fake_files 
                      if os.path.splitext(f)[0] not in already_augmented_fake_bases]
    
    print(f"\nFake images without augmentations: {len(needs_aug_fake)}")
    print(f"Augmenting each with 2 variations...")
    
    fake_count = augment_folder(FAKE_DIR, needs_aug_fake, augs_per_image=2)
    print(f"  Created {fake_count} augmented fake images")
    
    # --- FINAL COUNTS ---
    final_real = len([f for f in os.listdir(REAL_DIR) if f.endswith(('.jpeg', '.jpg', '.png'))])
    final_fake = len([f for f in os.listdir(FAKE_DIR) if f.endswith(('.jpeg', '.jpg', '.png'))])
    
    print(f"\n{'='*50}")
    print(f"FINAL DATASET:")
    print(f"  Real: {final_real}")
    print(f"  Fake: {final_fake}")
    print(f"  Total: {final_real + final_fake}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
