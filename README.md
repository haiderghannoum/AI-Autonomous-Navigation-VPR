
cat > README.md <<'EOF'
# AI Autonomous Navigation Using Visual Place Recognition (VPR)

An AI-powered indoor navigation project that combines Visual Place Recognition (VPR), graph-based path planning, and dynamic navigation instructions to help users navigate between locations inside a campus.

The project explores how computer vision and deep learning can identify a user's location from visual information and guide them toward a selected destination.

## Project Overview

The system is designed around three main components:

1. **Visual Place Recognition:** A deep learning model extracts visual descriptors from images and compares them with a reference database to identify the most likely location.
2. **Graph-Based Navigation:** A campus graph represents locations and their connections. Dijkstra's algorithm calculates the shortest available route.
3. **Dynamic Instruction Generation:** The navigation module converts the calculated route into sequential instructions, including turns, landmark directions, and floor transitions.

A bilingual Telegram bot provides the user interface in English and Arabic.

## System Architecture

```mermaid
flowchart TD
    A[User opens Telegram Bot] --> B[Select language]
    B --> C{Choose location method}
    C -->|Manual selection| D[Select starting location]
    C -->|Submit a photo| E[Photo submission]
    E --> F[VPR recognition integration]
    D --> G[Select destination]
    F --> G
    G --> H[Campus Graph]
    H --> I[Dijkstra Shortest Path]
    I --> J[Dynamic Instruction Generation]
    J --> K[Send navigation steps]
    K --> L[Destination reached]
```

**Current implementation note:** Manual starting-location selection is implemented in the Telegram bot. The photo submission interface is also present, but its handler currently uses a placeholder location ID rather than invoking the trained VPR model. Connecting automatic photo recognition to the bot remains an integration task.

## Main Features

- Visual Place Recognition using deep learning.
- ResNet101-based feature extraction.
- Multiple model-training experiments using different metric-learning approaches.
- Image-based place matching using cosine similarity.
- Shortest-path calculation using Dijkstra's algorithm.
- Landmark-aware navigation instructions.
- Left/right landmark guidance based on geometric angles.
- Floor-transition instructions.
- English and Arabic Telegram interface.
- Optional landmark photographs in navigation messages when local images are available.

## Repository Structure

```text
hiast_ai_club/
│
├── bot.py                  # Bilingual Telegram navigation bot
├── build_graph.py          # Campus graph construction
├── campus_graph.pkl        # Serialized campus navigation graph
├── navigate.py             # Shortest path and instruction generation
│
├── model.py                # VPR model architectures
├── dataset.py              # Dynamic video-frame dataset
├── loss.py                 # Multi-Similarity Loss
├── triplet_loss.py         # Hard Triplet Margin Loss
├── pk_sampler.py           # P-K batch sampler
│
├── process_dataset.py      # Extract frames and generate dataset metadata
├── register_photos.py      # Register static validation photographs
│
├── train.py                # Extracted-image training pipeline
├── retrain_dynamic.py      # Dynamic video-frame fine-tuning
├── train_triplet.py        # Triplet-loss training
├── train_pk.py             # Hybrid P-K training
│
├── evaluate.py             # Recall@1 and confusion-matrix evaluation
├── test.py                 # Single-image VPR inference
│
├── requirements.txt        # Python dependencies
├── .gitignore              # Excludes private and generated data
└── tests/                  # Navigation tests
```

## Visual Place Recognition

The project uses ResNet101-based feature extraction to represent images as numerical descriptors.

Two model configurations are implemented:

- **VPRModel:** Produces 1024-dimensional global descriptors and is used with Multi-Similarity Loss.
- **VPRFeatureExtractor:** Produces 128-dimensional normalized embeddings and is used in triplet-based and hybrid training experiments.

At inference time, a query image is transformed using the same image preprocessing configuration used during training. Its descriptor is compared with reference descriptors using cosine similarity.

The reference image with the highest similarity determines the predicted place.

## Dataset Preparation

The original videos and campus photographs are private project data and are not included in this repository.

To reproduce the experiments, prepare your own dataset locally.

The expected original video directory structure is:

```text
dataset/
├── train/
│   ├── class1/
│   ├── class2/
│   └── ...
│
└── val/
    ├── class1/
    ├── class2/
    └── ...
```

Each class represents a distinct location. Video files should be organized inside their corresponding location folders.

### Extracting Frames

Run:

```bash
python process_dataset.py
```

This script extracts frames from the videos and creates the processed image directory and dataset metadata.

The expected processed-image structure is:

```text
processed_images/
├── train/
│   ├── class1/
│   ├── class2/
│   └── ...
│
└── val/
    ├── class1/
    ├── class2/
    └── ...
```

The generated `dataset.csv` contains the following fields:

| Field | Description |
|---|---|
| `image_path` | Relative image path |
| `place_id` | Numerical location identifier |
| `split` | Training or validation split |

**Important:** `train.py` reads extracted images from `processed_images/`. The dynamic dataset implementation in `dataset.py`, on the other hand, reads the original videos from `dataset/` and samples frames during data loading.

### Registering Static Validation Photos

To add static validation photographs to the dataset:

```bash
python register_photos.py
```

This script copies supported image files from the validation folders into `processed_images/val/` and updates `dataset.csv`.

## Model Training Experiments

The repository contains several training approaches developed and tested during experimentation. They are alternative pipelines, not mandatory consecutive steps.

### 1. Extracted-Image Training

```bash
python train.py
```

- Uses `VPRModel`.
- Produces 1024-dimensional descriptors.
- Uses Multi-Similarity Loss.
- Uses a custom batch sampler to select multiple images from different locations.
- Trains for 10 epochs.
- Saves `custom_gsv_model.pth`.

### 2. Dynamic Video-Frame Fine-Tuning

```bash
python retrain_dynamic.py
```

- Uses `DynamicVideoDataset`.
- Samples frames directly from the original videos.
- Uses `VPRModel` and Multi-Similarity Loss.
- Trains for 25 epochs.
- Loads `custom_gsv_model.pth` if available and fine-tunes it.
- Saves the updated weights to `custom_gsv_model.pth`.

If the baseline checkpoint is unavailable, the script starts training from scratch.

### 3. Triplet-Loss Training

```bash
python train_triplet.py
```

- Uses `VPRFeatureExtractor`.
- Produces 128-dimensional embeddings.
- Uses Hard Triplet Margin Loss.
- Uses P-K sampling.
- Trains for 20 epochs.
- Saves `vpr_triplet_gradacc.pth`.

### 4. Hybrid P-K Training

```bash
python train_pk.py
```

- Uses a hybrid model containing a feature extractor and a classification head.
- Combines Hard Triplet Margin Loss and Cross-Entropy Loss.
- Uses a P-K batch sampler.
- Trains for 20 epochs.
- Saves `vpr_pk_hybrid_model.pth`.

## Evaluation and Inference

### Single-Image Inference

```bash
python test.py
```

The script loads `custom_gsv_model.pth`, extracts a descriptor from a query image, and compares it with the reference descriptors generated from the training split.

It reports:

- Predicted location class.
- Best matching similarity score.

The example query image path is configured inside `test.py`. Change it to an available local image before running the script.

### Dataset-Level Evaluation

```bash
python evaluate.py
```

The evaluation script uses the triplet-trained feature extractor and its checkpoint to calculate:

- Recall@1.
- Number of correctly identified validation queries.
- Confusion matrix.

The default checkpoint is `vpr_triplet_gradacc.pth`.

## Campus Graph and Navigation

The navigation environment is represented as a weighted graph.

Each node represents a campus location and stores information such as:

- Location name.
- Landmark name.
- Geometric coordinates.
- Floor level.
- Landmark direction.
- Neighboring locations.
- Optional landmark image path.

Connections between nodes represent available navigation paths.

### Coordinate Representation

The graph uses three coordinate values:

- **X and Y:** Horizontal map coordinates.
- **Z:** Discrete floor-level identifier.

The horizontal coordinates are derived from the campus map representation. A pixels-per-meter scale is used to calculate physical distances between locations.

Floor identifiers are used to recognize transitions between levels.

### Shortest-Path Calculation

The navigation module uses Dijkstra's algorithm to find the shortest route between the selected starting point and destination.

The graph stores edge information such as distance, heading angle, and floor-level change.

### Dynamic Navigation Instructions

After calculating the route, the system generates instructions based on the geometry of consecutive path segments.

The navigation module considers:

- Whether the user should continue straight.
- Whether a left or right turn is required.
- Whether the user should turn around.
- Whether a landmark should remain on the left or right.
- Whether a floor transition is required.

Turn instructions are determined using the change in heading angle:

| Angle difference | Instruction |
|---|---|
| -45° to +45° | Walk straight |
| Greater than +45° to +135° | Turn right |
| Greater than -135° to less than -45° | Turn left |
| Remaining angles | Turn around |

For a floor transition, the system generates an instruction to use stairs or an elevator to reach the required level.

The resulting instructions are generated in English or Arabic.

## Telegram Bot

The Telegram bot provides a bilingual interface for navigating the campus.

### User Workflow

1. Start the bot using `/start`.
2. Select English or Arabic.
3. Choose manual starting-location selection or photo submission.
4. Select a destination.
5. Receive sequential navigation instructions.

The bot can send associated landmark photographs when the referenced local image files are available.

### Bot Configuration

Create a Telegram bot and obtain its API token through BotFather.

Set the token as an environment variable rather than placing it directly in the source code.

Linux:

```bash
export TELEGRAM_BOT_TOKEN="YOUR_TELEGRAM_BOT_TOKEN"
python bot.py
```

Windows PowerShell:

```powershell
$env:TELEGRAM_BOT_TOKEN="YOUR_TELEGRAM_BOT_TOKEN"
python bot.py
```

Do not publish your actual bot token or other credentials.

**Photo-recognition integration:** The current photo handler contains a placeholder prediction (`predicted_node_id = 1`). The trained VPR inference pipeline and Telegram photo interface are present as separate components, but they have not yet been connected end-to-end.

## Installation

### Requirements

- Python 3.10 or a compatible Python version.
- PyTorch and Torchvision.
- NumPy.
- Pandas.
- OpenCV.
- Pillow.
- python-telegram-bot.

### Setup

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Linux:

```bash
source .venv/bin/activate
```

Windows:

```powershell
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

For GPU acceleration, install a PyTorch and Torchvision build compatible with your CUDA environment. Refer to the official installation selector:

https://pytorch.org/get-started/locally/

## Tests

The repository includes tests for navigation functionality.

Run the test suite with:

```bash
python -m pytest tests/
```

Install `pytest` separately if it is not already available.

## Privacy and Data Availability

This public repository contains the source code and campus navigation graph, but does not include:

- Original campus videos.
- Private training and validation datasets.
- Actual campus landmark photographs.
- Generated processed image collections.
- Trained model checkpoints.
- Telegram bot credentials.

The `.gitignore` file excludes local datasets, generated images, model weights, virtual environments, and sensitive configuration files.

The campus graph data is included to demonstrate the navigation structure. Its landmark photographs are not included, so image-based landmark messages require the corresponding local images to be supplied separately.

## Limitations and Future Improvements

Potential future improvements include:

- Integrating the trained VPR model directly into the Telegram photo handler.
- Improving automatic starting-location recognition.
- Expanding the campus graph to cover additional locations.
- Adding more validation data and evaluating recognition performance across different lighting and viewing conditions.
- Improving navigation feedback and landmark visualization.
- Exploring more robust localization and route correction methods.

## Technologies Used

- Python
- PyTorch
- Torchvision
- ResNet101
- Computer Vision
- Visual Place Recognition
- Metric Learning
- Multi-Similarity Loss
- Triplet Loss
- Dijkstra's Algorithm
- Graph-Based Navigation
- Telegram Bot API

---

**Project:** AI Autonomous Navigation Using Visual Place Recognition

**Focus:** Deep Learning, Computer Vision, and Intelligent Navigation
EOF
