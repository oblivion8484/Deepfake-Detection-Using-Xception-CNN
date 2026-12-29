import os
import pandas as pd
import requests
from urllib.parse import urlparse


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_FILE = r"C:\Users\mehar malhotra\OneDrive\ドキュメント\vs idk\MINOR PROJECT\Datasets\archive\FINAL_DATASET.csv"

OUTPUT_FOLDER = r"C:\Users\mehar malhotra\OneDrive\ドキュメント\vs idk\MINOR PROJECT\Datasets\AI dataset\val"


# ============================================================
# CREATE FOLDER STRUCTURE
# ============================================================

REAL_FOLDER = os.path.join(OUTPUT_FOLDER, "real")
FAKE_FOLDER = os.path.join(OUTPUT_FOLDER, "fake")

os.makedirs(REAL_FOLDER, exist_ok=True)
os.makedirs(FAKE_FOLDER, exist_ok=True)


# ============================================================
# READ CSV
# ============================================================

df = pd.read_csv(DATASET_FILE)

print(f"Loaded {len(df)} total records.")


# ============================================================
# SELECT ONLY VALIDATION IMAGES
# ============================================================

val_df = df[
    df["dataset_split"]
    .astype(str)
    .str.strip()
    .str.lower()
    == "val"
].copy()

print(f"Validation images found: {len(val_df)}")


# ============================================================
# IMAGE EXTENSION
# ============================================================

def get_extension(url, response):

    path = urlparse(url).path
    extension = os.path.splitext(path)[1].lower()

    if extension in [".jpg", ".jpeg", ".png", ".webp", ".bmp"]:
        return extension

    content_type = response.headers.get(
        "Content-Type", ""
    ).lower()

    if "jpeg" in content_type or "jpg" in content_type:
        return ".jpg"

    if "png" in content_type:
        return ".png"

    if "webp" in content_type:
        return ".webp"

    if "bmp" in content_type:
        return ".bmp"

    return ".jpg"


# ============================================================
# DOWNLOAD SETTINGS
# ============================================================

headers = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 "
        "(KHTML, like Gecko) "
        "Chrome/120.0 Safari/537.36"
    )
}


# ============================================================
# DOWNLOAD VALIDATION IMAGES
# ============================================================

successful = 0
skipped = 0
failed = []


for index, row in val_df.iterrows():

    image_id = str(row["image_id"]).strip()
    image_url = str(row["image_url"]).strip()
    category = str(row["category"]).strip().lower()

    print(
        f"\n[{successful + skipped + len(failed) + 1}"
        f"/{len(val_df)}] Processing {image_id}"
    )


    # --------------------------------------------------------
    # CHECK URL
    # --------------------------------------------------------

    if not image_url or image_url.lower() == "nan":

        print("  FAILED: Missing URL")

        failed.append({
            "image_id": image_id,
            "reason": "Missing URL"
        })

        continue


    # --------------------------------------------------------
    # DETERMINE REAL / FAKE
    # --------------------------------------------------------

    if category == "authentic":

        output_folder = REAL_FOLDER

    elif category == "ai generated":

        output_folder = FAKE_FOLDER

    else:

        print(
            f"  FAILED: Unknown category: {category}"
        )

        failed.append({
            "image_id": image_id,
            "reason": f"Unknown category: {category}"
        })

        continue


    # --------------------------------------------------------
    # DOWNLOAD
    # --------------------------------------------------------

    try:

        response = requests.get(
            image_url,
            headers=headers,
            timeout=30,
            stream=True
        )

        response.raise_for_status()

        extension = get_extension(
            image_url,
            response
        )

        filename = image_id + extension

        output_path = os.path.join(
            output_folder,
            filename
        )


        # ----------------------------------------------------
        # SKIP EXISTING IMAGE
        # ----------------------------------------------------

        if os.path.exists(output_path):

            print("  SKIPPED: Already exists")

            skipped += 1
            continue


        # ----------------------------------------------------
        # SAVE IMAGE
        # ----------------------------------------------------

        with open(output_path, "wb") as file:

            for chunk in response.iter_content(
                chunk_size=8192
            ):

                if chunk:
                    file.write(chunk)


        successful += 1

        print(
            f"  SUCCESS -> "
            f"{'real' if category == 'authentic' else 'fake'}"
        )


    except Exception as e:

        print(f"  FAILED: {e}")

        failed.append({
            "image_id": image_id,
            "reason": str(e)
        })


# ============================================================
# SAVE FAILED DOWNLOADS
# ============================================================

if failed:

    failed_df = pd.DataFrame(failed)

    failed_df.to_csv(
        os.path.join(
            OUTPUT_FOLDER,
            "failed_val_downloads.csv"
        ),
        index=False
    )


# ============================================================
# SUMMARY
# ============================================================

print("\n")
print("=" * 60)
print("VALIDATION DOWNLOAD COMPLETE")
print("=" * 60)

print(f"Total dataset records : {len(df)}")
print(f"Validation records    : {len(val_df)}")
print(f"Downloaded            : {successful}")
print(f"Already existed       : {skipped}")
print(f"Failed                : {len(failed)}")

print("\nFolder structure:")
print(f"{OUTPUT_FOLDER}")
print("├── real")
print("└── fake")