# NutriVision AI project and algorithm guide

> Start with sections 1–4 for the product workflow, sections 5–7 for the model and evaluation, and sections 8–10 to run the app or take over development.

## 1. What does NutriVision do?

**NutriVision is a local web app that estimates nutrition from a meal photo, lets the user confirm a diary entry, and uses confirmed records to suggest the next meal.**

Looking up foods, estimating portions and calculating calories takes time. The image model supplies an initial estimate that users can check and edit before saving.

The app has three parts.

| Component | User question | Implementation |
| --- | --- | --- |
| Photo analysis | What ingredients might be on this plate? How much does it weigh and how much energy does it contain? | A local model predicts ingredients and estimates whole-plate weight and nutrition. |
| Meal diary | What did I eat today, and how much have I logged? | Store the photo, meal type and confirmed values. Add missing meals, edit entries and browse history. |
| AI meal assistant | What could I eat next? | A cloud text model uses confirmed records, preferences and local calculation tools to suggest a meal. |

**One plate photo produces ingredient candidates and five numeric estimates for the entire plate.** The web interface handles review, corrections and record management. The assistant handles conversation and meal suggestions.

### Inputs and outputs

| Item | Description |
| --- | --- |
| Image input | One JPG, JPEG or PNG color photo of a plate |
| Ingredients | Scores for the 100 ingredient classes selected from training data and a list of those meeting the threshold |
| Whole-plate estimates | Weight (g), energy (kcal), protein (g), fat (g) and carbohydrates (g) |
| Saved record | The confirmed meal, including date, meal type, photo and nutrition values |

A class represents an ingredient. Several ingredients can appear in one photo. Predictions cover totals for the entire plate. Individual weights, bounding boxes and segmentation masks are outside the model's current outputs.

## 2. From lunch photo to dinner suggestion

Consider a photo of rice, chicken and vegetables.

1. On Home, choose the photo and select **Analyze photo**.
2. Review the editable list of ingredients that passed the score threshold. Add missing items or remove incorrect ones.
3. Check the plate weight, energy and three macronutrients. If the input fails the estimation checks, enter the values manually.
4. Select the date and meal type, then save. The confirmed meal now counts toward intake.
5. Check the daily diary for totals and, if a daily target is set, the difference from that target.
6. Ask the AI meal assistant for a dinner pairing. It uses confirmed records and preferences and can calculate nutrition locally when reliable food data is available.
7. Accept a suggestion to save the plan. After eating, log the actual meal separately.

This example illustrates the workflow. Recognition of any particular ingredient depends on the photo and model.

## 3. Current capabilities

| Capability | Status | Scope |
| --- | --- | --- |
| Ingredient recognition from a photo | Trained and evaluated | 100-class ingredient vocabulary |
| Weight and nutrition estimation | Available | Whole-plate estimates with manual correction |
| Nutrition calculation by ingredient weight | Available | Requires measured grams and an unambiguous match in the local food table |
| Meal and photo storage | Available | Local SQLite database and image directory |
| Daily intake, history and trends | Available | Based on confirmed records |
| Daily targets, preferences and foods to avoid | Available | Entered by the user |
| Conversation and next-meal suggestions | Integration implemented | Requires a configured, reachable cloud API |
| RGB-D (color and depth) | Research code and controlled experiments | The regular upload workflow uses RGB |

The app runs locally for one user in Streamlit. Training, photo inference, nutrition calculations and storage run on the host. The cloud assistant receives relevant text, goals and nutrition summaries. Photos stay on the host.

## 4. How the components connect

```mermaid
flowchart TD
    A[Upload a plate photo] --> B[Local image model]
    B --> C[Ingredient candidates and whole-plate estimates]
    C --> D[Review and edit]
    E[Known ingredients and measured weights] --> F[Local nutrition table]
    F --> D
    D --> G[Confirm and save]
    G --> H[Local diary and photos]
    H --> I[Daily intake and historical trends]
    H --> J[AI meal assistant]
    K[Question, goals and preferences] --> J
    J --> L[Next-meal suggestion or draft plan]
    L --> M[Save plan after confirmation]
```

Nutrition figures have three sources.

| Source | Method | When used |
| --- | --- | --- |
| Model estimate | Image features predict five whole-plate values | Only a photo is available |
| Calculation by weight | Sum each ingredient's weight multiplied by its nutrient values per gram | Actual ingredient weights are known |
| Manual entry | The user enters or edits the values | Adding a missed meal or correcting an estimate |

**Editing an ingredient name or the plate weight leaves the model's energy estimate unchanged.** Classification and regression use separate output heads. Recalculating from ingredients requires each ingredient's weight.

## 5. How the algorithm works

### 5.1 Two prediction tasks

- **Multi-label classification** scores each ingredient independently, so rice and chicken can both appear on one plate.
- **Regression** predicts continuous measurements such as plate weight in grams and energy in kilocalories.

The tasks share an image backbone through multi-task learning.

### 5.2 Image processing and inference

```text
Plate photo
   ↓ Convert to RGB, resize to 224 × 224 and normalize using ImageNet means and standard deviations
EfficientNet-B0 extracts image features
   ↓ Global average pooling produces a 1,280-dimensional feature vector
   ├─ Classification head → 100 scores → sigmoid → select ingredients above threshold
   └─ Regression head → five standardized values → restore units → plate weight and nutrition
```

The backbone starts with visual features learned on ImageNet. Fine-tuning on meal images connects those features to ingredients, plate weights and nutrition labels.

The regression head returns weight, energy, protein, fat and carbohydrates, in that order. Training uses the training-set mean and standard deviation for each target. Inference restores grams or kcal and clips negative values to zero.

Implementation: [model](src/models/multitask_model.py), [image processing](src/data/dataset.py) and [app inference](app/main.py).

### 5.3 Training and checkpoint selection

| Parameter | Default or selection rule |
| --- | --- |
| Ingredient loss | Binary cross-entropy per class |
| Regression loss | Huber loss between predictions and reference values |
| Total loss | Equal weights for classification, mass, energy and macronutrient regression |
| Optimizer / learning rate | AdamW / 0.0002 |
| Batch size / epochs | 16 / up to 8 epochs |
| Seed / early stopping patience | 42 / 5 epochs without improvement |
| Best checkpoint | Lowest validation score for `mass MAE + energy MAE / 10` |
| Artifacts | Weights, class order, target means and standard deviations, configuration, logs and curves |

The macronutrient term averages the protein, fat and carbohydrate losses. Checkpoint selection emphasizes weight and energy error. Ingredient F1 is evaluated separately.

See the [default configuration](configs/rgb_config.yaml), [loss functions](src/models/losses.py) and [training entry point](src/training/train.py).

### 5.4 Calibration

The saved ingredient threshold is **0.24**, selected using validation micro-F1. It determines which candidates appear on the review screen.

The app also checks the highest ingredient score, the distance of the image features from the training distribution, and whether the photo is nearly uniform. These checks reject some unsuitable inputs. A photo that passes can still yield an inaccurate estimate.

Calibration uses training and validation data and saves parameters in the checkpoint. Recalibrate after retraining. See the [calibration script](src/training/calibrate.py) and [saved parameters](checkpoints/rgb_top100/calibration.json).

## 6. Training data

**Nutrition5k** provides meal images, dish IDs, whole-plate weights and nutrients, ingredient identities and measured quantities. Dish IDs link images to labels.

```text
Raw images + dish nutrition labels + ingredient table + official splits
   ↓ Parse CSV files, align by dish ID, validate images and labels, exclude invalid records
Training / validation / test
   ↓ Select the 100 most frequent ingredients from training data
100 binary ingredient labels + five numeric plate targets
```

| Split | Samples in the reported experiment | Purpose |
| --- | ---: | --- |
| Training | 2,346 | Fit parameters, select the vocabulary and compute target statistics |
| Validation | 407 | Select the checkpoint and calibrate thresholds |
| Test | 507 | Report final performance after training and tuning |

Results use the fixed split in `data/processed/`. The official Depth train/test boundary is preserved. Validation plates are selected from inferred scan groups within training to limit overlap between similar samples. True scan-group identifiers are unavailable.

After one image was recovered, `data/processed_full/` contained 2,347 training samples. **Use `data/processed/` to reproduce the reported experiment.** When changing the split, use the same new split for training, calibration and evaluation.

See [dataset notes](docs/dataset.md), the [cleaning summary](data/processed/dataset_analysis.md) and [preprocessing code](src/data/preprocess.py).

## 7. Results and limitations

The following results are from the saved evaluation on **507 Nutrition5k test images**. Mean absolute error (MAE) measures the average magnitude of the error. Lower is better.

| Target | RGB model MAE | Training-mean baseline MAE |
| --- | ---: | ---: |
| Plate weight | 34.53 g | 122.05 g |
| Plate energy | 55.97 kcal | 168.64 kcal |
| Protein | 5.93 g | 15.18 g |
| Fat | 4.28 g | 10.71 g |
| Carbohydrates | 6.36 g | 13.68 g |

An energy MAE of 55.97 kcal means the absolute error averaged about 56 kcal across the test set. Individual errors can exceed that value.

Ingredient recognition reached **0.510 micro-F1**, **49.9% precision** and **52.2% recall**. Precision is the fraction of predicted ingredients that are correct. Recall is the fraction of true, in-vocabulary ingredients detected. Exact matches across an entire photo are a separate measure.

### Limits of the current implementation

- **Test setting.** Evaluation used overhead Nutrition5k cafeteria images. Phone photos, other cuisines and different camera angles require separate evaluation.
- **Portion estimates.** A single RGB photo gives limited information about thickness, occlusion and hidden oil.
- **Ingredient vocabulary.** Foods outside the vocabulary require manual entry. Supported ingredients can also be missed or incorrectly suggested.
- **Individual portions.** Whole-plate totals cannot establish the nutrients in half of the chicken on a plate.
- **Depth research.** Controlled RGB-D experiments use frozen RGB features. Their settings differ from the fine-tuned product model, so compare depth effects within the matched research experiments.
- **Assistant suggestions.** Numeric values should come from confirmed records or local calculations. Users confirm plans separately from recording actual intake.

See the [evaluation CSV](experiments/evaluation_results.csv), [experiment report](docs/results.md), [controlled comparisons](experiments/study/comparison.csv) and [per-plate predictions](experiments/predictions.csv).

## 8. Running the project

### 8.1 Existing workspace

With the virtual environment and model files present, open PowerShell in the project root and run:

```powershell
.\.venv\Scripts\python.exe -s -m streamlit run app/main.py --server.address 127.0.0.1 --server.port 8502
```

Open `http://127.0.0.1:8502`. Upload a photo, review the ingredients and nutrition, save the meal and inspect the daily diary and history.

Photo inference uses the saved weights on the local CPU. Photo analysis and logging work independently of the optional cloud assistant.

### 8.2 New machine

The documented environment uses Windows and Python 3.13. Create the virtual environment and install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe environment_check.py
```

For GPU training, follow the [reproduction guide](docs/reproduce.md) to install the CUDA build of PyTorch. The original setup also recorded an environment report when available.

Bring the files required for the features you plan to use.

| Task | Files needed |
| --- | --- |
| Start the web app | `app/`, `src/` and installed dependencies |
| Run photo inference | `checkpoints/rgb_top100/best_model.pth`. The default path is set in `src/settings.py`. |
| Calculate nutrition or look up ingredients | `data/processed/ingredient_metadata.csv` |
| Train or reproduce tests | Split files and class table under `data/processed/`, plus the raw images referenced there |
| Transfer existing meals and photos | Copy `data/nutrivision.sqlite3` and `data/uploads/` together |

Manual logging remains available if model weights are missing. The app manages the database and image directory on first save. See the [assistant guide](docs/agent.md) for cloud configuration and connectivity checks.

### 8.3 Train, calibrate and evaluate

With the processed split and its source images present, run these commands from the project root:

```powershell
.\.venv\Scripts\python.exe -m src.training.train --out checkpoints/reproduced_rgb
.\.venv\Scripts\python.exe -m src.training.calibrate --checkpoint checkpoints/reproduced_rgb/best_model.pth
.\.venv\Scripts\python.exe -m src.training.evaluate --checkpoint checkpoints/reproduced_rgb/best_model.pth --out experiments/reproduced_rgb
```

These commands save results to a separate experiment directory. The web app loads `checkpoints/rgb_top100/best_model.pth` by default. To use a new checkpoint, update the model directory in `src/settings.py` after calibration and evaluation.

For another dataset, pass the same `--data DIRECTORY` to all three commands. See the [reproduction guide](docs/reproduce.md) for downloading data, RGB-D studies and report generation.

Run the functional tests:

```powershell
.\.venv\Scripts\python.exe -s -m pytest tests -q
```

Tests use a mock cloud API. Use the separate connectivity check in the assistant guide to verify access to a live service.

## 9. Code guide for contributors

Use these entry points to find the code and artifacts for each area of work.

| Area | Entry points | Responsibility | Artifacts |
| --- | --- | --- | --- |
| Data | `src/data/download.py`, `preprocess.py`, `dataset.py` | Download, parse labels, assign splits and load images | Reproducible splits and cleaning summary |
| Models | `src/models/multitask_model.py`, `losses.py`, `configs/rgb_config.yaml` | Feature extraction, classification, regression and training settings | Weights, configuration and logs |
| Training and evaluation | `src/training/train.py`, `calibrate.py`, `evaluate.py` | Select, calibrate and test models, analyze errors | Metrics, per-plate predictions and experiment notes |
| Depth research | `src/models/rgbd_model.py`, `src/training/study.py` | Fuse color and depth, run controlled experiments | Results on matched plates |
| Interface and records | `app/main.py`, `diet_pages.py`, `database.py` | Upload, edit, save, browse history and set targets | Working meal flow and tests |
| Nutrition and assistant | `src/nutrition/calculator.py`, `planner.py`, `src/agent/service.py`, `tools.py` | Calculations, tool calls and draft plans | Verifiable totals and confirmation flow |

### Conventions shared across modules

1. Preserve the output order: weight (g), energy (kcal), protein (g), fat (g) and carbohydrates (g).
2. Keep the checkpoint and ordered class list together. The checkpoint also stores target statistics, input size and calibration parameters.
3. Record the data version. After changing the split or class count, repeat training, calibration and evaluation.
4. Only confirmed food intake contributes to the daily total. Accepting a suggested plan saves it for later.
5. Identify whether each value came from a model estimate, a calculation using weights or a manual correction.

## 10. Documentation and common questions

| Topic | Guide |
| --- | --- |
| Project overview and code entry points | This README |
| Downloads, structure and cleaning | [Dataset](docs/dataset.md) |
| Model and system design | [Technical report](docs/technical.md) |
| Results and controlled comparisons | [Experiments](docs/results.md) |
| Environment and training | [Reproduction guide](docs/reproduce.md) |
| Using the web app | [Product guide](docs/product.md) |
| Assistant settings and plan storage | [Assistant guide](docs/agent.md) |

**What analyzes the photo?** A local image model trained using PyTorch. The cloud text model handles the meal conversation.

**Does recognizing chicken trigger a calorie lookup?** The default image model predicts whole-plate energy directly. Table-based calculations require actual ingredient weights.

**Does a phone photo require depth data?** The upload page accepts an ordinary color image. Depth is used in separate research experiments.

**Does every photo return 100 ingredients?** The model scores each of the 100 classes and fills in candidates that meet the threshold.

**Do corrections automatically retrain the model?** Corrections update the diary. The current implementation has no automatic retraining flow for user edits.

**How would you describe the project?** A local meal diary uses a multi-task image model to suggest ingredients and estimate whole-plate nutrition. Users review each meal before saving it and can request suggestions based on confirmed history and preferences. The model has been evaluated on Nutrition5k. Performance on everyday photos still needs validation.
