# Web-Based Multimedia Deepfake Detection using Xception CNN

A web application for analysing images and videos and assessing whether the uploaded media may be authentic or manipulated. The project uses an Xception-based deep learning model for classification and provides additional forensic measurements and visualisations to help examine the media.

## Project overview

The system classifies media into two categories: **Real** and **Fake**.

The model was trained using transfer learning with ImageNet-pretrained Xception weights. The training dataset contains **416,000 images**. On the reported test evaluation, the model achieved:

| Metric | Result |
|---|---:|
| Test loss | 0.1626 |
| Accuracy | 92.64% |
| Precision | 85.70% |
| Recall | 92.82% |
| F1-score | 89.12% |
| AUC | 98% |

The web application supports JPG, JPEG, PNG, and MP4 uploads, with a maximum upload size of 50 MB.

## Main features

- Image classification using the trained Xception CNN.
- Video analysis by sampling frames and aggregating their predictions.
- Real and fake probability scores with a final classification.
- Supporting forensic analysis, including noise analysis, noise consistency, Error Level Analysis (ELA), and metadata inspection.
- ELA and noise visualisations, along with selected video-frame previews.
- A browser-based interface connected to a Python Flask backend.

Forensic measurements are presented as supporting information alongside the model's classification.

## Technologies

- Python
- TensorFlow / Keras
- Xception CNN and transfer learning
- OpenCV
- NumPy
- Pillow
- Flask
- HTML, CSS, and JavaScript

## Project structure

The project is organised into dataset preparation, model training, documentation, and web application components.

```text
Minor Project/
├── Dataset/
│   ├── Dataset/
│   │   ├── Train/
│   │   │   ├── real/
│   │   │   └── fake/
│   │   ├── Validation/
│   │   │   ├── real/
│   │   │   └── fake/
│   │   └── Test/
│   │       ├── real/
│   │       └── fake/
│   └── Work Arounds/
│       ├── Dataset.zip
│       ├── Dataset Extractor.py
│       ├── Dataset Val Corrector.py
│       └── Dataset Sorter.py
│
├── Model and Results/
│   ├── Training Output/
│   │   ├── DeepFake_Xception.keras
│   │   ├── Training History.csv
│   │   ├── Training Curves.png
│   │   ├── Model Config.json
│   │   ├── Confusion Matrix.png
│   │   └── Classification Report.txt
│   └── Model Trainer.py
│
├── Non-Code/
│
└── Website/
    ├── Home Run.html
    ├── Project.html
    ├── JS/
    │   └── functionality.js
    ├── CSS/
    │   └── design.css
    ├── app.py
    ├── config.py
    ├── forensics.py
    └── model_service.py
```

The names and capitalisation above reflect the project layout. If your local filenames differ, use the names present in your copy of the project.

## Requirements

- Python 3.10 is recommended for the environment used during development.
- pip
- A trained model file (`deepfake_xception.keras`) for running the web application.
- The dataset is required only if you intend to train the model again.

A compatible NVIDIA GPU can be used for training when the installed TensorFlow and CUDA environment supports it. The application can also run without a GPU, although inference may be slower.

## Installation

1. Clone or download this repository and open a terminal in the project directory.

2. Create and activate a virtual environment:

   **Windows**
   ```bash
   py -3.10 -m venv .venv
   .venv\Scripts\activate
   ```

   **Linux / macOS**
   ```bash
   python3.10 -m venv .venv
   source .venv/bin/activate
   ```

3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Configure the trained model

Before starting the website, open `Website/config.py` and check the `MODEL_PATH` setting.

Set it to the location of your trained `deepfake_xception.keras` file on your machine. The model path in a local copy may need to be changed because an absolute path from another computer will not work on your system.

The model's preprocessing configuration must remain consistent with the saved model. The current model includes its own rescaling layer, so the application configuration uses `PREPROCESS = "none"`.

## Run the web application

1. Open a terminal.
2. Change into the `Website` directory:

   ```bash
   cd Website
   ```

3. Start the Flask application:

   ```bash
   python app.py
   ```

4. Open the local address shown by the application. With the current configuration, it is:

   ```text
   http://127.0.0.1:5000
   ```

5. Upload a supported image or MP4 video and start the analysis.

The model is loaded when the Flask application starts. Make sure the model path is correct before running the server.

## Train the model

Training is separate from running the web application. If you want to train the model again:

1. Arrange the dataset into the required `Train`, `Validation`, and `Test` directories, each containing `real` and `fake` class folders.
2. Open the model training script in `Model and Results`.
3. Check the dataset path and output settings in the training configuration.
4. Run the script in an environment with the required training dependencies:

   ```bash
   python "Model Trainer.py"
   ```

5. The script trains the classification head and then fine-tunes selected layers of the Xception base. It evaluates the saved model on the test set and writes the training history, curves, confusion matrix, model configuration, and classification report to the training output directory.

The dataset preparation utilities in `Dataset/Work Arounds` are provided for the dataset preparation workflows used in this project. Review their input CSV paths and directory settings before running them; those paths may need to be updated for your machine.

## How the application processes media

### Images

The uploaded image is opened, its orientation is corrected where applicable, and it is converted to RGB. The prepared image is passed to the Xception model to obtain a fake probability. The application applies its configured decision threshold to produce the Real or Fake result.

### Videos

The backend extracts up to 16 evenly distributed frames from an MP4 video. The model predicts each selected frame, and the frame probabilities are combined using the configured mean aggregation to produce the overall video result.

### Supporting forensic analysis

The forensic module calculates image and video measurements such as noise characteristics, compression-related differences, and metadata-related indicators. It also creates visual outputs, including ELA and noise maps. For video, selected frames are examined and displayed with their corresponding model scores.

## Notes

- The application currently accepts JPG, JPEG, PNG, and MP4 files up to 50 MB.
- The deployment decision threshold is configured separately from the threshold used by the training script's evaluation.
- Model predictions and forensic measurements should be treated as analytical indicators, not as absolute proof of authenticity or manipulation.
- The trained model file and dataset may be stored separately from the source code, depending on how the project is shared.

## Project status

This project was developed as an academic project to explore deepfake detection through deep learning and supporting digital media analysis.
