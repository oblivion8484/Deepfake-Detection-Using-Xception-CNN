"""
Deepfake / manipulated-media detection: Xception CNN binary image classifier
(TensorFlow / Keras, transfer learning from ImageNet).

CLASSES AND OUTPUT CONVENTION
    real = 0   (authentic / non-manipulated)
    fake = 1   (manipulated: AI-generated and conventionally edited images, one class)

    The model has ONE sigmoid output neuron:

        fake_probability = model prediction              (0.0 .. 1.0)
        fake_percentage  = fake_probability * 100

        0.00 -> 0%   fake probability (strongly real)
        0.50 -> 50%  fake probability (undecided)
        1.00 -> 100% fake probability (strongly fake)

        Example: model output 0.873 -> fake probability 87.3%

    The raw probability is kept in the saved model. Class labels are only produced
    afterwards by comparing the probability with CLASSIFICATION_THRESHOLD.

INFERENCE (for the future Flask app)
    The Xception preprocessing is INSIDE the saved model, so feed raw RGB pixels in
    the range 0-255, resized to IMAGE_SIZE (299x299):

        model = tf.keras.models.load_model("training_output/deepfake_xception.keras")
        batch = np.expand_dims(img_array.astype("float32"), 0)   # shape (1, 299, 299, 3)
        prediction = model.predict(batch)
        fake_probability = float(prediction[0][0])
        fake_percentage = fake_probability * 100

ENVIRONMENT NOTE
    TensorFlow GPU support on native Windows ended after TF 2.10. For an NVIDIA GPU
    with a recent TensorFlow, use Linux or WSL2 (e.g. pip install "tensorflow[and-cuda]").

Required packages: tensorflow, numpy, scikit-learn, matplotlib, pillow
"""

import csv
import json
import os
import time

import matplotlib
matplotlib.use("Agg")  # save figures to files; no display needed
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, log_loss,
    precision_recall_fscore_support,
)

# =============================================================================
# CONFIGURATION
# =============================================================================
DATASET_PATH = r"C:\Users\mehar malhotra\OneDrive\ドキュメント\vs idk\MINOR PROJECT\Datasets\Dataset"        
OUTPUT_DIR = "training_output"
MODEL_OUTPUT_PATH = os.path.join(OUTPUT_DIR, "deepfake_xception.keras")

IMAGE_SIZE = (299, 299)                 
BATCH_SIZE = 16                         
EPOCHS = 4                              
FINE_TUNE_EPOCHS = 2                    
LEARNING_RATE = 1e-3                    
FINE_TUNE_LEARNING_RATE = 1e-5          
UNFREEZE_LAST_N_LAYERS = 30            
CLASSIFICATION_THRESHOLD = 0.5          
CLASS_NAMES = ["real", "fake"]          
SEED = 42

USE_MIXED_PRECISION = True               
USE_CLASS_WEIGHTS = True                 
IMBALANCE_WARN_RATIO = 1.5              
CHECK_IMAGE_READABILITY = False         

EARLY_STOPPING_PATIENCE = 2
REDUCE_LR_PATIENCE = 1
REDUCE_LR_FACTOR = 0.3

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".gif")
SPLITS = ("train", "validation", "test")


# =============================================================================
# 1. GPU CHECK
# =============================================================================
def check_gpu():
    """Print TensorFlow / GPU info, enable memory growth, return True if a GPU is usable."""
    print(f"TensorFlow version: {tf.__version__}")
    gpus = tf.config.list_physical_devices("GPU")
    print(f"Detected GPUs: {len(gpus)}")

    if not gpus:
        print("WARNING: No GPU detected. Training will run on the CPU and will be very slow.")
        return False

    for gpu in gpus:
        # Memory growth: allocate VRAM as needed instead of grabbing all of it at start.
        tf.config.experimental.set_memory_growth(gpu, True)
        try:
            name = tf.config.experimental.get_device_details(gpu).get("device_name", gpu.name)
        except Exception:
            name = gpu.name
        print(f"  GPU: {name}")
    return True


# =============================================================================
# 2. DATASET VERIFICATION
# =============================================================================
def _list_images(folder):
    """Return (image_paths, number_of_ignored_non_image_files) found under folder."""
    images, ignored = [], 0
    for root, _, files in os.walk(folder):
        for name in files:
            if name.lower().endswith(IMAGE_EXTENSIONS):
                images.append(os.path.join(root, name))
            else:
                ignored += 1
    return images, ignored


def verify_dataset():
    """Check the folder layout, print image counts and class balance, return the counts."""
    if not os.path.isdir(DATASET_PATH):
        raise FileNotFoundError(f"DATASET_PATH not found: {os.path.abspath(DATASET_PATH)}")

    counts = {}
    missing = []
    for split in SPLITS:
        for cls in CLASS_NAMES:
            if not os.path.isdir(os.path.join(DATASET_PATH, split, cls)):
                missing.append(os.path.join(split, cls))
    if missing:
        raise FileNotFoundError("Missing dataset folders: " + ", ".join(missing))

    print("\nDataset verification")
    print("-" * 40)
    unreadable = []
    for split in SPLITS:
        counts[split] = {}
        for cls in CLASS_NAMES:
            paths, ignored = _list_images(os.path.join(DATASET_PATH, split, cls))
            counts[split][cls] = len(paths)
            line = f"{split}/{cls}: {len(paths)}"
            if ignored:
                line += f"  (WARNING: {ignored} non-image files will be ignored)"
            print(line)
            if not paths:
                raise ValueError(f"No images found in {split}/{cls}")
            if CHECK_IMAGE_READABILITY:
                from PIL import Image
                for p in paths:
                    try:
                        with Image.open(p) as im:
                            im.verify()
                    except Exception:
                        unreadable.append(p)
        print(f"{split} total: {sum(counts[split].values())}\n")

    if unreadable:
        raise ValueError(f"{len(unreadable)} unreadable images found, e.g. {unreadable[:5]}")

    for split in SPLITS:
        hi = max(counts[split].values())
        lo = min(counts[split].values())
        ratio = hi / lo
        if ratio > IMBALANCE_WARN_RATIO:
            print(f"WARNING: significant class imbalance in {split} (ratio {ratio:.2f}:1)")
        else:
            print(f"Class balance in {split}: ratio {ratio:.2f}:1 (OK)")
    return counts


# =============================================================================
# 3. DATASETS
# =============================================================================
def create_datasets():
    """
    Load train / validation / test from the EXISTING folders (no new split is made).

    Images are loaded as float32 RGB with pixel values 0-255. Xception preprocessing is
    done inside the model (see build_model), so the same pipeline works at inference.
    Labels: real = 0, fake = 1 (from CLASS_NAMES order).
    """
    def load(split, shuffle):
        return tf.keras.utils.image_dataset_from_directory(
            os.path.join(DATASET_PATH, split),
            labels="inferred",
            label_mode="binary",        # one 0/1 label per image, matches a single sigmoid outpu
            class_names=CLASS_NAMES,
            color_mode="rgb",
            image_size=IMAGE_SIZE,
            batch_size=BATCH_SIZE,
            shuffle=shuffle,
            seed=SEED,
        )

    train_ds = load("train", shuffle=True)
    val_ds = load("validation", shuffle=False)
    test_ds = load("test", shuffle=False)
    print(f"\nClass mapping used by the loader: {dict(zip(train_ds.class_names, range(len(CLASS_NAMES))))}")

    augment = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.03),   # about +/- 11 degrees
        tf.keras.layers.RandomZoom(0.05),
    ], name="augmentation")
    train_ds = train_ds.map(lambda x, y: (augment(x, training=True), y),
                            num_parallel_calls=tf.data.AUTOTUNE)

    autotune = tf.data.AUTOTUNE
    return train_ds.prefetch(autotune), val_ds.prefetch(autotune), test_ds.prefetch(autotune)


# =============================================================================
# 4. MODEL
# =============================================================================
def build_model():
    """
    Xception (ImageNet weights, no top) + binary classification head.

    Transfer learning: the pretrained convolutional base already knows general visual
    features. Stage 1 keeps it frozen and trains only the new head; stage 2 (see
    train_model) carefully unfreezes the top layers.
    """
    inputs = tf.keras.Input(shape=IMAGE_SIZE + (3,), name="image")  # raw RGB, 0-255

    x = tf.keras.layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="xception_preprocess")(inputs)

    base = tf.keras.applications.Xception(include_top=False, weights="imagenet",input_shape=IMAGE_SIZE + (3,))
    base.trainable = False  # stage 1: frozen


    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_pool")(x)
    x = tf.keras.layers.Dropout(0.3, name="dropout")(x)

    # Single sigmoid unit -> fake probability in [0, 1]. Kept float32 so it stays
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", dtype="float32",
                                    name="fake_probability")(x)

    model = tf.keras.Model(inputs, outputs, name="deepfake_xception")
    return model, base


def compile_model(model, learning_rate):
    """Binary cross-entropy loss with the Adam optimizer. Must be re-called after changing trainability."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=[tf.keras.metrics.BinaryAccuracy(name="accuracy", threshold=CLASSIFICATION_THRESHOLD),
                 tf.keras.metrics.AUC(name="auc")],
    )


# =============================================================================
# 5. TRAINING (+ VALIDATION)
# =============================================================================
class EpochTimer(tf.keras.callbacks.Callback):
    """Records and prints how long each epoch took."""
    def __init__(self):
        super().__init__()
        self.seconds = []

    def on_epoch_begin(self, epoch, logs=None):
        self._start = time.time()

    def on_epoch_end(self, epoch, logs=None):
        self.seconds.append(time.time() - self._start)
        print(f"  Epoch duration: {self.seconds[-1] / 60:.1f} min")


def make_callbacks(initial_best_val_loss=None):
    """
    Callbacks, all driven by VALIDATION loss (validation data never updates weights):
      - ModelCheckpoint: keep only the best model seen so far (not the last epoch)
      - EarlyStopping: stop when validation loss stops improving, restore best weights
      - ReduceLROnPlateau: lower the learning rate when validation loss stalls
    """
    timer = EpochTimer()
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        MODEL_OUTPUT_PATH, monitor="val_loss", mode="min",
        save_best_only=True, save_weights_only=False,   # full mode
        initial_value_threshold=initial_best_val_loss,  # stage 2 must beat stage 1 to overwrite it
        verbose=1)
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", mode="min", patience=EARLY_STOPPING_PATIENCE,
        restore_best_weights=True, verbose=1)
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", mode="min", factor=REDUCE_LR_FACTOR,
        patience=REDUCE_LR_PATIENCE, min_lr=1e-7, verbose=1)
    return [checkpoint, early_stop, reduce_lr, timer], timer


def train_model(model, base, train_ds, val_ds, counts):
    """Stage 1: train the head (base frozen). Stage 2: fine-tune upper Xception layers."""
    n_real, n_fake = counts["train"]["real"], counts["train"]["fake"]
    class_weight = None
    if USE_CLASS_WEIGHTS:
        total = n_real + n_fake
        class_weight = {0: total / (2.0 * n_real), 1: total / (2.0 * n_fake)}
        print(f"\nClass weights: real={class_weight[0]:.3f}, fake={class_weight[1]:.3f}")

    head_epochs = EPOCHS - FINE_TUNE_EPOCHS
    history_rows = []  # one dict per epoch across both stages

    def collect(history, timer, stage):
        for i in range(len(history.history["loss"])):
            row = {"epoch": len(history_rows) + 1, "stage": stage}
            row.update({k: v[i] for k, v in history.history.items() if k in
                        ("loss", "accuracy", "auc", "val_loss", "val_accuracy", "val_auc")})
            row["epoch_seconds"] = round(timer.seconds[i], 1)
            history_rows.append(row)

    # ---- Stage 1: classification head only ----
    print(f"\n=== Stage 1: training classification head ({head_epochs} epochs, base frozen) ===")
    compile_model(model, LEARNING_RATE)
    callbacks, timer = make_callbacks()
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=head_epochs,
                   callbacks=callbacks, class_weight=class_weight,verbose=1)
    collect(h1, timer, "head")
    fine_tune_start_epoch = len(history_rows)

    # ---- Stage 2: controlled fine-tuning ----
    if FINE_TUNE_EPOCHS > 0:
        print(f"\n=== Stage 2: fine-tuning top {UNFREEZE_LAST_N_LAYERS} Xception layers "
              f"({FINE_TUNE_EPOCHS} epochs) ===")
        base.trainable = True
        for layer in base.layers[:-UNFREEZE_LAST_N_LAYERS]:
            layer.trainable = False
        for layer in base.layers:  # keep BatchNorm statistics fixed for stable fine-tuning
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False
        n_trainable = sum(1 for l in base.layers if l.trainable)
        print(f"Trainable Xception layers: {n_trainable} of {len(base.layers)}")

        compile_model(model, FINE_TUNE_LEARNING_RATE)
        best_so_far = min(r["val_loss"] for r in history_rows)
        callbacks, timer = make_callbacks(initial_best_val_loss=best_so_far)
        h2 = model.fit(train_ds, validation_data=val_ds, epochs=FINE_TUNE_EPOCHS,
                       callbacks=callbacks, class_weight=class_weight,verbose=1)
        collect(h2, timer, "fine-tune")

    return history_rows, fine_tune_start_epoch


# =============================================================================
# 6. FINAL TEST EVALUATION
# =============================================================================
def evaluate_model(test_ds):
    """
    Load the BEST saved model and evaluate it once on the untouched test set.
    The test set was not used for any training or model-selection decision.
    """
    print(f"\nLoading best model from {MODEL_OUTPUT_PATH}")
    model = tf.keras.models.load_model(MODEL_OUTPUT_PATH)

    y_true, y_prob = [], []
    for images, labels in test_ds:
        y_prob.append(model.predict_on_batch(images).reshape(-1))
        y_true.append(labels.numpy().reshape(-1))
    y_true = np.concatenate(y_true).astype(int)
    y_prob = np.concatenate(y_prob).astype("float64")


    y_pred = (y_prob >= CLASSIFICATION_THRESHOLD).astype(int)


    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    correct = int((y_true == y_pred).sum())

    results = {
        # Same quantity as Keras' binary cross-entropy loss, computed from the saved probabilities.
        "test_loss": float(log_loss(y_true, np.clip(y_prob, 1e-7, 1 - 1e-7), labels=[0, 1])),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_fake": float(precision),
        "recall_fake": float(recall),
        "f1_fake": float(f1),
        "confusion_matrix": cm,
        "correct": correct,
        "incorrect": int(len(y_true) - correct),
        "total": int(len(y_true)),
        "report": classification_report(y_true, y_pred, labels=[0, 1],
                                        target_names=["Real", "Fake"], digits=4, zero_division=0),
    }

    print(f"\nTest loss: {results['test_loss']:.4f}")
    print(f"Accuracy: {results['accuracy']:.4f}  Precision(fake): {precision:.4f}  "
          f"Recall(fake): {recall:.4f}  F1(fake): {f1:.4f}")
    print(f"Correct: {correct}  Incorrect: {results['incorrect']}  Total: {results['total']}")
    print("Confusion matrix (rows = true Real/Fake, columns = predicted Real/Fake):")
    print(cm)
    print(results["report"])


    example = float(y_prob[0])
    print(f"Example: model output {example:.3f} -> fake probability {example * 100:.1f}%")
    return results


# =============================================================================
# 7. SAVE RESULTS
# =============================================================================
def save_results(history_rows, fine_tune_start_epoch, results):
    """Write history CSV, training curves, confusion matrix, report and model_config.json."""
    # --- training_history.csv ---
    csv_path = os.path.join(OUTPUT_DIR, "training_history.csv")
    fields = ["epoch", "stage", "loss", "accuracy", "auc",
              "val_loss", "val_accuracy", "val_auc", "epoch_seconds"]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history_rows)

    # --- training_curves.png ---
    epochs = [r["epoch"] for r in history_rows]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (train_key, val_key, title, ylabel) in zip(axes, [
        ("accuracy", "val_accuracy", "Training vs Validation Accuracy", "Accuracy"),
        ("loss", "val_loss", "Training vs Validation Loss", "Loss (binary cross-entropy)"),
    ]):
        ax.plot(epochs, [r[train_key] for r in history_rows], "o-", label="Training")
        ax.plot(epochs, [r[val_key] for r in history_rows], "s-", label="Validation")
        if 0 < fine_tune_start_epoch < len(history_rows):
            ax.axvline(fine_tune_start_epoch + 0.5, color="gray", linestyle="--", label="Fine-tuning starts")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_xticks(epochs)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "training_curves.png"), dpi=200)
    plt.close(fig)

    # --- confusion_matrix.png ---
    cm = results["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.imshow(cm, cmap="Blues")
    labels = ["Real", "Fake"]
    ax.set_xticks([0, 1], labels=labels)
    ax.set_yticks([0, 1], labels=labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix (Test Set)")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=200)
    plt.close(fig)

    # --- classification_report.txt ---
    with open(os.path.join(OUTPUT_DIR, "classification_report.txt"), "w") as f:
        f.write("Final evaluation on the independent test set\n")
        f.write("(fake_probability >= %.2f -> predicted 'fake'; 'fake' is the positive class)\n\n"
                % CLASSIFICATION_THRESHOLD)
        f.write(f"Test loss : {results['test_loss']:.4f}\n")
        f.write(f"Accuracy  : {results['accuracy']:.4f}\n")
        f.write(f"Precision : {results['precision_fake']:.4f}\n")
        f.write(f"Recall    : {results['recall_fake']:.4f}\n")
        f.write(f"F1-score  : {results['f1_fake']:.4f}\n\n")
        f.write(f"Correct predictions  : {results['correct']}\n")
        f.write(f"Incorrect predictions: {results['incorrect']}\n")
        f.write(f"Total test images    : {results['total']}\n\n")
        f.write("Confusion matrix (rows = true Real/Fake, columns = predicted Real/Fake):\n")
        f.write(f"{cm}\n\n")
        f.write(results["report"])


    config = {
        "model_file": os.path.basename(MODEL_OUTPUT_PATH),
        "input_image_size": list(IMAGE_SIZE),
        "input_shape": list(IMAGE_SIZE) + [3],
        "color_mode": "RGB",
        "input_pixel_range": "0-255 (float32)",
        "preprocessing": ("Built into the model: Rescaling(scale=1/127.5, offset=-1), identical to "
                          "tf.keras.applications.xception.preprocess_input. Do NOT preprocess again."),
        "class_mapping": {"real": 0, "fake": 1},
        "output": "single sigmoid unit = fake_probability (0.0 real ... 1.0 fake)",
        "fake_percentage": "fake_probability * 100",
        "classification_threshold": CLASSIFICATION_THRESHOLD,
        "tensorflow_version": tf.__version__,
    }
    with open(os.path.join(OUTPUT_DIR, "model_config.json"), "w") as f:
        json.dump(config, f, indent=2)

    print(f"\nSaved results to {os.path.abspath(OUTPUT_DIR)}/")
    for name in ("deepfake_xception.keras", "model_config.json", "training_history.csv",
                 "training_curves.png", "confusion_matrix.png", "classification_report.txt"):
        print(f"  {name}")


# =============================================================================
# MAIN
# =============================================================================
def main():
    if not 0 <= FINE_TUNE_EPOCHS < EPOCHS:
        raise ValueError("Need 0 <= FINE_TUNE_EPOCHS < EPOCHS (at least one head-training epoch).")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    tf.keras.utils.set_random_seed(SEED)

    gpu_available = check_gpu()
    if USE_MIXED_PRECISION and gpu_available:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        print("Mixed precision enabled (float16 compute, float32 output).")

    counts = verify_dataset()
    train_ds, val_ds, test_ds = create_datasets()

    model, base = build_model()
    model.summary()

    history_rows, fine_tune_start = train_model(model, base, train_ds, val_ds, counts)
    results = evaluate_model(test_ds)
    save_results(history_rows, fine_tune_start, results)


if __name__ == "__main__":
    main()