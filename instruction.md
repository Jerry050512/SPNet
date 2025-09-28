# Instruction Manual

This document provides instructions for setting up the environment and running the training and testing scripts for this project.

## Environment Setup

1.  **Python Version:**
    *   This project is developed and tested with Python 3.8. It is recommended to use this version to ensure compatibility.

2.  **Dependencies:**
    *   All required Python libraries are listed in the `requirement.txt` file.
    *   To install these dependencies, run the following command in your terminal:
        ```bash
        pip install -r requirement.txt
        ```

## Training

1.  **Dataset Configuration:**
    *   The model is configured to train on the NEU-RSSDDS-AUG dataset.
    *   Ensure the dataset is structured as follows:
        *   RGB Images: `../datasets/NEU-RSDDS-AUG/Image_train` (`.bmp` format)
        *   Depth Maps: `../datasets/NEU-RSDDS-AUG/Depth_train` (`.tiff` format)
        *   Ground Truth: `../datasets/NEU-RSDDS-AUG/GT_train` (`.png` format)

2.  **Running the Training Script:**
    *   To start the training process, execute the `train.py` script:
        ```bash
        python train.py
        ```
    *   The script will automatically log training progress to `/hy-tmp/output/result.log` and save model checkpoints to `/hy-tmp/output/checkpoint.pth`.

## Testing

1.  **Test Data:**
    *   The testing script is designed to work with the following data paths:
        *   RGB Images: `../datasets/NEU-RSDDS-AUG/Image_test` (`.bmp` format)
        *   Depth Maps: `../datasets/NEU-RSDDS-AUG/Depth_test` (`.tiff` format)

2.  **Running the Testing Script:**
    *   To generate prediction maps from the trained model, run the `test.py` script:
        ```bash
        python test.py
        ```
    *   The script will load the last saved checkpoint from `/hy-tmp/output/checkpoint.pth`, process the test images, and save the output predictions as `.png` files in the `/hy-tmp/output/predictions/` directory.

## Verification

*   To ensure the entire process works correctly, you can run the `run_test.sh` script.
*   This script will create dummy data, run the training, and then perform testing.
    ```bash
    bash run_test.sh
    ```
*   After running, you can check the output in the `/hy-tmp/output` directory.