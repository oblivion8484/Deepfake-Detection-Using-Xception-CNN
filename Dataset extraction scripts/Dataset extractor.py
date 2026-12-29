import os
import re
import pandas as pd
import requests
from urllib.parse import urlparse

# ============================================================
# CONFIGURATION
# ============================================================

EXCEL_FILE = r"C:\Users\mehar malhotra\OneDrive\ドキュメント\vs idk\MINOR PROJECT\Datasets\archive\FINAL_DATASET.csv"
OUTPUT_FOLDER = r"C:\Users\mehar malhotra\OneDrive\ドキュメント\vs idk\MINOR PROJECT\Datasets\AI dataset"

# ============================================================
# CREATE FOLDER STRUCTURE
# ============================================================

folders = [
    os.path.join(OUTPUT_FOLDER, "train", "authentic"),
    os.path.join(OUTPUT_FOLDER, "train", "ai_generated"),
    os.path.join(OUTPUT_FOLDER, "test", "authentic"),
    os.path.join(OUTPUT_FOLDER, "test", "ai_generated"),
]

for folder in folders:
    os.makedirs(folder, exist_ok=True)


# ============================================================
# READ EXCEL
# ============================================================

df = pd.read_csv(EXCEL_FILE)

print(f"Loaded {len(df)} records.")


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def clean_filename(name):
    """
    Remove characters that are invalid in Windows filenames.
    """
    return re.sub(r'[<>:"/\\|?*]', '_', str(name))


def determine_split(row):
    """
    Determine train/test folder from dataset_split.
    """

    split = str(row["dataset_split"]).strip().lower()

    if split == "train":
        return "train"

    if split == "test":
        return "test"

    return None


def determine_category(row):
    """
    Determine authentic/AI folder from category.
    """

    category = str(row["category"]).strip().lower()

    if category == "authentic":
        return "authentic"

    if category == "ai generated":
        return "ai_generated"

    return None


def get_extension(url, response):
    """
    Determine the image extension.
    """

    # Try extension from URL
    path = urlparse(url).path
    extension = os.path.splitext(path)[1].lower()

    if extension in [
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
        ".bmp"
    ]:
        return extension

    # Try Content-Type
    content_type = response.headers.get(
        "Content-Type",
        ""
    ).lower()

    if "jpeg" in content_type or "jpg" in content_type:
        return ".jpg"

    if "png" in content_type:
        return ".png"

    if "webp" in content_type:
        return ".webp"

    if "bmp" in content_type:
        return ".bmp"

    # Default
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
# DOWNLOAD IMAGES
# ============================================================

successful_downloads = 0
skipped_downloads = 0
failed_downloads = []

for index, row in df.iterrows():

    image_id = clean_filename(row["image_id"])
    image_url = str(row["image_url"]).strip()

    print(
        f"\n[{index + 1}/{len(df)}] "
        f"Processing image {image_id}"
    )

    # --------------------------------------------------------
    # CHECK URL
    # --------------------------------------------------------

    if not image_url or image_url.lower() == "nan":

        print("  ERROR: Missing image URL")

        failed_downloads.append({
            "image_id": image_id,
            "image_url": image_url,
            "reason": "Missing image URL"
        })

        continue


    # --------------------------------------------------------
    # DETERMINE TRAIN / TEST
    # --------------------------------------------------------

    split = determine_split(row)

    if split is None:

        print(
            f"  ERROR: Unknown dataset split: "
            f"{row['dataset_split']}"
        )

        failed_downloads.append({
            "image_id": image_id,
            "image_url": image_url,
            "reason": "Unknown dataset split"
        })

        continue


    # --------------------------------------------------------
    # DETERMINE AUTHENTIC / AI
    # --------------------------------------------------------

    category = determine_category(row)

    if category is None:

        print(
            f"  ERROR: Unknown category: "
            f"{row['category']}"
        )

        failed_downloads.append({
            "image_id": image_id,
            "image_url": image_url,
            "reason": "Unknown category"
        })

        continue


    # --------------------------------------------------------
    # CREATE OUTPUT PATH
    # --------------------------------------------------------

    folder = os.path.join(
        OUTPUT_FOLDER,
        split,
        category
    )


    # --------------------------------------------------------
    # DOWNLOAD IMAGE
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
            folder,
            filename
        )


        # ----------------------------------------------------
        # SKIP IF ALREADY DOWNLOADED
        # ----------------------------------------------------

        if os.path.exists(output_path):

            print(
                f"  SKIPPED: Already exists"
            )

            skipped_downloads += 1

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


        successful_downloads += 1

        print(
            f"  SUCCESS: {filename}"
        )

        print(
            f"  Location: {folder}"
        )


    # --------------------------------------------------------
    # HANDLE DOWNLOAD FAILURE
    # --------------------------------------------------------

    except Exception as e:

        print(
            f"  FAILED: {e}"
        )

        failed_downloads.append({
            "image_id": image_id,
            "image_url": image_url,
            "reason": str(e)
        })


# ============================================================
# SAVE FAILED DOWNLOADS
# ============================================================

if failed_downloads:

    failed_df = pd.DataFrame(
        failed_downloads
    )

    failed_file = os.path.join(
        OUTPUT_FOLDER,
        "failed_downloads.csv"
    )

    failed_df.to_csv(
        failed_file,
        index=False
    )

else:

    print("\nNo failed downloads.")


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 60)
print("DOWNLOAD COMPLETE")
print("=" * 60)

print(
    f"Total records       : {len(df)}"
)

print(
    f"Successfully        : {successful_downloads}"
)

print(
    f"Already existed     : {skipped_downloads}"
)

print(
    f"Failed              : {len(failed_downloads)}"
)

print("\nDataset structure:")

print(
    f"  {OUTPUT_FOLDER}/"
)

print(
    "  ├── train/"
)

print(
    "  │   ├── authentic/"
)

print(
    "  │   └── ai_generated/"
)

print(
    "  │"
)

print(
    "  └── test/"
)

print(
    "      ├── authentic/"
)

print(
    "      └── ai_generated/"
)