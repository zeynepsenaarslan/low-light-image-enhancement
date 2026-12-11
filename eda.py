from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio
from skimage.metrics import structural_similarity

# Dataset ve sonuc klasorleri
ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "LOLdataset"
OUTPUT = ROOT / "results" / "eda"

OUTPUT.mkdir(parents=True, exist_ok=True)

# Gelistirme verisi
low_dir = DATASET / "our485" / "low"
high_dir = DATASET / "our485" / "high"

records = []

for path in sorted(low_dir.glob("*.png")):

    low = cv2.imread(str(path))
    high = cv2.imread(str(high_dir / path.name))

    if low is None or high is None:
        print("Okunamayan goruntu:", path.name)
        continue

    if low.shape != high.shape:
        print("Boyut uyusmazligi:", path.name)
        continue

    low_gray = cv2.cvtColor(low, cv2.COLOR_BGR2GRAY)
    high_gray = cv2.cvtColor(high, cv2.COLOR_BGR2GRAY)

    psnr = peak_signal_noise_ratio(
        high, low, data_range=255
    )

    ssim = structural_similarity(
        high, low,
        channel_axis=2,
        data_range=255
    )

    records.append({
        "image": path.name,
        "low_brightness": np.mean(low_gray),
        "high_brightness": np.mean(high_gray),
        "low_contrast": np.std(low_gray),
        "high_contrast": np.std(high_gray),
        "psnr": psnr,
        "ssim": ssim
    })

df = pd.DataFrame(records)

if df.empty:
    raise RuntimeError("Gecerli goruntu cifti bulunamadi.")

# CSV kaydi
df.to_csv(OUTPUT / "dataset_statistics.csv", index=False)

# Istatistiksel ozet
summary = df.describe()

summary.to_csv(OUTPUT / "summary_statistics.csv")

print("\nDATASET ANALYSIS")
print(summary.round(3))

# Parlaklik dagilimi
plt.figure(figsize=(10, 6))

plt.hist(
    df["low_brightness"],
    bins=30,
    alpha=0.7,
    label="Low-light"
)

plt.hist(
    df["high_brightness"],
    bins=30,
    alpha=0.7,
    label="Normal-light"
)

plt.xlabel("Mean Pixel Intensity")
plt.ylabel("Number of Images")
plt.title("Brightness Distribution")
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT / "brightness_distribution.png",
    dpi=300
)

plt.close()

# Kontrast dagilimi
plt.figure(figsize=(10, 6))

plt.hist(
    df["low_contrast"],
    bins=30,
    alpha=0.7,
    label="Low-light"
)

plt.hist(
    df["high_contrast"],
    bins=30,
    alpha=0.7,
    label="Normal-light"
)

plt.xlabel("Pixel Intensity Standard Deviation")
plt.ylabel("Number of Images")
plt.title("Contrast Distribution")
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT / "contrast_distribution.png",
    dpi=300
)

plt.close()

# Baslangic performansi
print("\nBASELINE RESULTS")
print("Image pairs:", len(df))
print("Mean PSNR:", df["psnr"].mean())
print("Mean SSIM:", df["ssim"].mean())

print("\nResults saved to:", OUTPUT)