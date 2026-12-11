from pathlib import Path
import cv2

DATASET = Path(__file__).resolve().parent / "LOLdataset"

for split in ["our485", "eval15"]:

    low_dir = DATASET / split / "low"
    high_dir = DATASET / split / "high"

    low_images = sorted(low_dir.glob("*.png"))
    high_images = sorted(high_dir.glob("*.png"))

    low_names = {p.name for p in low_images}
    high_names = {p.name for p in high_images}

    print(f"\n--- {split} ---")
    print("Low görüntü sayısı:", len(low_images))
    print("High görüntü sayısı:", len(high_images))
    print("Eşleşen görüntüler:", len(low_names & high_names))
    print("Eşleşmeyen görüntüler:", len(low_names ^ high_names))

    if low_images:
        img = cv2.imread(str(low_images[0]))

        if img is not None:
            print("Örnek görüntü boyutu:", img.shape)