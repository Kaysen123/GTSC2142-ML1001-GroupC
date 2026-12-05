# Reproducing the environment and training runs

The reference environment uses Windows x64, Python 3.13 and an NVIDIA driver supporting CUDA 12.8. Its virtual environment inherits CUDA PyTorch from Anaconda and pins a compatible NumPy version. On a new machine, create a clean virtual environment, install CUDA PyTorch and torchvision, then install the remaining dependencies.

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m pip check
    .\.venv\Scripts\python.exe environment_check.py

Download and clean the overhead images with the commands below. The experiments use the frozen splits in data/processed. Write new preprocessing results to a separate directory to preserve the historical splits.

    .\.venv\Scripts\python.exe -m src.data.download metadata
    .\.venv\Scripts\python.exe -m src.data.download sample
    .\.venv\Scripts\python.exe -m src.data.download rgb
    .\.venv\Scripts\python.exe -m src.data.download depth
    .\.venv\Scripts\python.exe -m src.data.preprocess --out data/processed_full

Use the following command to reconstruct the reported sample set from raw files. The RGB-D study finds available depth images within the same splits.

    .\.venv\Scripts\python.exe -m src.data.preprocess --omit-dish dish_1561392710

The default configuration trains the 100-class model, then calibrates and tests it. The default data path is data/processed. If you use another split, pass the same --data path to training, calibration and evaluation.

    .\.venv\Scripts\python.exe -m src.training.train
    .\.venv\Scripts\python.exe -m src.training.calibrate
    .\.venv\Scripts\python.exe -m src.training.evaluate
    .\.venv\Scripts\python.exe -m src.training.study --epochs 8 --workers 0
    .\.venv\Scripts\python.exe -m src.training.report

Torchvision supplies pretrained weights. The first run caches them in .cache/torch/hub/checkpoints. Use the same split, configuration, seed, hardware and software to reproduce the experiment design. CUDA operations and dependency versions can cause small numeric differences.

The saved best_model.pth contains the class table, target statistics and model weights. Calibration adds thresholds. Each research model directory contains the training configuration, logs, per-plate predictions and best head weights. Frozen RGB features come from pretrained torchvision backbones.
