import os
import shutil
import pandas as pd

# --------------------------------------------------
# Base directory
# --------------------------------------------------

BASE_DIR = r"C:\Users\mehar malhotra\OneDrive\ドキュメント\vs idk\MINOR PROJECT\Datasets\AI Dataset"

# CSV files
TRAIN_CSV = os.path.join(BASE_DIR, "train_labels.csv")
TEST_CSV = os.path.join(BASE_DIR, "test_labels.csv")
VAL_CSV = os.path.join(BASE_DIR, "val_labels.csv")

# Image dataset directory
DATASET_DIR = os.path.join(
    BASE_DIR,
    "my_real_vs_ai_dataset",
    "my_real_vs_ai_dataset"
)

AI_DIR = os.path.join(DATASET_DIR, "ai_images")
REAL_DIR = os.path.join(DATASET_DIR, "real")


# --------------------------------------------------
# Create train/test/val folders
# --------------------------------------------------

for folder in [AI_DIR, REAL_DIR]:
    os.makedirs(os.path.join(folder, "train"), exist_ok=True)
    os.makedirs(os.path.join(folder, "test"), exist_ok=True)
    os.makedirs(os.path.join(folder, "val"), exist_ok=True)


# --------------------------------------------------
# Function to process a CSV
# --------------------------------------------------

def process_csv(csv_path, split_name):

    print(f"\nProcessing {split_name}...")
    print(f"CSV: {os.path.basename(csv_path)}")

    df = pd.read_csv(csv_path)

    # Check required columns
    if "filename" not in df.columns or "label" not in df.columns:
        print("ERROR: CSV must contain 'filename' and 'label' columns.")
        return

    moved = 0
    missing = 0
    already_exists = 0

    for _, row in df.iterrows():

        filename = str(row["filename"]).strip()
        label = int(row["label"])

        # label 1 = real
        # label 0 = AI
        if label == 1:
            source_dir = REAL_DIR
            destination_dir = os.path.join(REAL_DIR, split_name)

        elif label == 0:
            source_dir = AI_DIR
            destination_dir = os.path.join(AI_DIR, split_name)

        else:
            print(f"WARNING: Unknown label {label} for {filename}")
            continue

        source_path = os.path.join(source_dir, filename)
        destination_path = os.path.join(destination_dir, filename)

        # Check whether source image exists
        if not os.path.isfile(source_path):

            # It may already have been moved previously
            if os.path.isfile(destination_path):
                already_exists += 1
            else:
                print(f"Missing: {filename}")
                missing += 1

            continue

        # Move image
        shutil.move(source_path, destination_path)
        moved += 1

    print(f"Moved:          {moved}")
    print(f"Already exists: {already_exists}")
    print(f"Missing:        {missing}")


# --------------------------------------------------
# Process all three CSV files
# --------------------------------------------------

process_csv(TRAIN_CSV, "train")
process_csv(TEST_CSV, "test")
process_csv(VAL_CSV, "val")


# --------------------------------------------------
# Finished
# --------------------------------------------------

print("\n===================================")
print("Dataset sorting completed.")
print("===================================")