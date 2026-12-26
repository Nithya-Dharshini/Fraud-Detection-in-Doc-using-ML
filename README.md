# Fraud Detection in Documents using Machine Learning

Cheque text extraction and offline signature forgery detection with Siamese neural networks.

## Table of Contents
- [Demo / Preview](#demo--preview)
- [Overview](#overview)
- [Motivation and Goal](#motivation-and-goal)
- [Technical Aspect](#technical-aspect)
- [Installation](#installation)
- [Run](#run)
- [Deployment](#deployment)
- [Directory Tree](#directory-tree)
- [Bug / Feature Request](#bug--feature-request)
- [Technologies Used](#technologies-used)
- [Team](#team)
- [License](#license)
- [Credits](#credits)

## Demo / Preview
![Pipeline](assets/pipeline.png)

## Overview
Built with Python, TensorFlow/Keras, OpenCV, scikit-learn and PaddleOCR, this project reads text from cheque images and checks whether a signature is genuine or forged.
VGG16, DenseNet121 and EfficientNetB0 Siamese networks were benchmarked on the CEDAR dataset (2,640 signature images, 1,848 used for training); cheque OCR was tried on sample images from the IDRBT Cheque Image Dataset.
**EfficientNet performed best** on FCC images, with 96.36% test accuracy and an F1-score of 0.9637.

## Motivation and Goal
Checking cheques and signatures by hand is slow and depends on the reviewer's judgement, and skilled forgeries are easy to miss.
The goal is to automate the two key checks: reading the cheque's contents and comparing its signature with a genuine reference.

## Technical Aspect
1. **Text extraction:** PaddleOCR detects and recognises the text on a cheque image.
2. **Preprocessing:** grayscale, CLAHE contrast enhancement, bilateral filtering, a False Colour Composite (FCC) using the JET colour map, resize to 128x128 and scaling to [0, 1].
3. **Split:** 70% train, 20% validation, 10% test (by image, stratified by genuine/forged).
4. **Pairing:** genuine-genuine pairs from one writer are positive; genuine-forged and different-writer pairs are negative. Training pairs are augmented (rotation, brightness, contrast, warping). This gave 4,429 training, 1,600 validation and 573 test pairs.
5. **Model:** two inputs share an ImageNet-pretrained backbone; the L1 distance between embeddings feeds a sigmoid classifier.
6. **Training:** binary cross-entropy, Adam, early stopping and learning-rate reduction on a Kaggle T4 GPU.
7. **Evaluation:** accuracy, F1, ROC AUC, precision-recall and confusion matrix.

### Results
| Model | Test accuracy, non-FCC | Test accuracy, FCC | F1-score, non-FCC | F1-score, FCC |
|---|---|---|---|---|
| VGGNet | 91.45% | 95.91% | 0.9213 | 0.9609 |
| DenseNet | 92.33% | 95.45% | 0.9321 | 0.9535 |
| **EfficientNet** | **94.21%** | **96.36%** | **0.9439** | **0.9637** |

- A Random Forest classifier alongside the CNN, for the final decision.
- Grad-CAM heatmaps, to show which parts of a signature influence the model.

**Limitations**
- Writers appear in more than one split, so these figures do not show performance on unseen writers.
- Validation pairs are imbalanced (about 71% negative).
- The false-colour step is derived from ordinary grayscale images. It is not hyperspectral imaging, which remains future work.
- OCR and signature verification run as separate modules.

## Installation
Requires Python 3.10.
```bash
git clone https://github.com/<your-username>/fraud-detection-documents-ml.git
cd fraud-detection-documents-ml
```

## Run
### Linux
```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```
### macOS
```bash
brew install python@3.10
python3.10 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```
### Both
Place the datasets as described in [data/README.md](data/README.md), then:
```bash
# signature verification benchmark (GPU recommended)
CEDAR_PATH=data/cedar python src/signature_benchmark.py

# cheque text extraction
python src/cheque_ocr.py data/cheques/sample.jpg
```

## Deployment
This is a research prototype and is not deployed. Training was run in Kaggle notebooks: upload `notebooks/signature_benchmark.ipynb`, attach the CEDAR dataset, change the `CEDAR_PATH` line in the first cell to its path and enable a GPU.

## Directory Tree
```
├── assets/          README images
├── data/            dataset instructions only
├── experiments/     early baseline scripts
├── notebooks/
│   ├── cheque_ocr.ipynb
│   └── signature_benchmark.ipynb
├── src/
│   ├── cheque_ocr.py
│   └── signature_benchmark.py
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Bug / Feature Request
Open an issue in this repository's **Issues** tab with the steps to reproduce, or a description of the feature you want.

## Technologies Used
Python, TensorFlow/Keras, OpenCV, PaddleOCR, scikit-learn, NumPy, pandas, Matplotlib, seaborn, Kaggle.

## Team
B.Tech Computer Science and Engineering (IoT) capstone project, Shiv Nadar University Chennai.
- Adhyuth K
- Dharshini N T
- Nithya Dharshini Uthayasankar
- T. Aditya Varun

Supervisor: Dr. Kandappan V A, Assistant Professor, Department of Computer Science and Engineering.

## License
All rights reserved. **No one is allowed to use the data, images or code in this repository without written permission.** Third-party datasets are not included and remain under their owners' terms. See [LICENSE](LICENSE).

## Credits
**Datasets**
- CEDAR Signature Database, Center of Excellence for Document Analysis and Recognition, University at Buffalo
- IDRBT Cheque Image Dataset, Institute for Development and Research in Banking Technology

**Research papers**
- Kalera, Srihari and Xu, *Offline Signature Verification and Identification Using Distance Statistics*, 2004
- Bromley et al., *Signature Verification using a "Siamese" Time Delay Neural Network*, 1993
- Dey et al., [*SigNet*](https://arxiv.org/abs/1707.02131), 2017
- Dansena, Bag and Pal, *Differentiating Pen Inks in Handwritten Bank Cheques Using Multi-Layer Perceptron*, PReMI 2017

**References**
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)
- Signature-detection-verification, a CSP 502 course project from Ahmedabad University, used as a reference for signature detection and verification
