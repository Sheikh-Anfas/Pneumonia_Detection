# Pneumonia Detection Using Chest X-Ray Images

A deep learning project that classifies chest X-ray images into **Normal** and **Pneumonia** categories using a Convolutional Neural Network (CNN) built with TensorFlow/Keras.

> **Disclaimer:** This is an educational project, not a medical device. Its predictions must not be used for diagnosis or treatment decisions. Always consult a qualified healthcare professional.

## Project Overview

The notebook `Pneumonia_Detection.ipynb` demonstrates an image-classification workflow:

1. Load chest X-ray images from training, validation, and test folders.
2. Rescale and augment training images.
3. Build and train a CNN for binary classification.
4. Plot training/validation loss and accuracy.
5. Save and reload the trained model.
6. Evaluate the model on the test dataset and run predictions on individual images.

## Model Architecture

The notebook defines a sequential CNN containing:

- Five convolutional layers with 16, 32, 64, 128, and 128 filters.
- ReLU activations and max-pooling layers.
- A flatten layer.
- Two fully connected layers with 256 and 512 units.
- A one-unit sigmoid output layer.

The model is compiled with the **Adam** optimizer, **binary cross-entropy** loss, and **accuracy** as its metric.

## Dataset Structure

The notebook expects a dataset arranged in class-specific folders:

```text
chest_xray/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
├── val/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

The dataset is not included in this repository. Obtain the chest X-ray dataset from an authorized source and place it in the structure above.

## Requirements

The notebook uses:

- Python 3
- TensorFlow
- Keras (provided through TensorFlow in compatible installations)
- NumPy
- Matplotlib
- OpenCV (`opencv-python`)

Install the main dependencies with:

```bash
pip install tensorflow numpy matplotlib opencv-python
```

The notebook also imports `google.colab`, so its existing drive-mounting cell is intended for Google Colab.

## Running the Notebook

### Option 1: Google Colab

1. Upload `Pneumonia_Detection.ipynb` to Google Colab.
2. Put the `chest_xray` dataset in your Google Drive.
3. Make sure the dataset is available at:

   ```text
   /content/drive/MyDrive/chest_xray
   ```

4. Run the notebook cells in order.
5. The trained model is saved as `trained.h5` in the notebook's current working directory.

If your dataset is stored elsewhere, update the paths in the notebook's training, validation, and test data-loading cells.

### Option 2: Local Jupyter environment

To run locally, install the dependencies and open the notebook in Jupyter. Replace the Google Drive paths with paths to your local `chest_xray` directory, and remove or replace the Google Colab Drive-mounting cell.

## Image Processing

- Input image size: **300 × 300 pixels**
- Pixel values are rescaled to the **0–1** range.
- Training augmentation: random shear, zoom, and horizontal flip.
- Validation and test images are rescaled without augmentation.
- Batch size: **128**
- Training duration: **50 epochs**

## Results

The notebook's plotting cells print the following values:

| Metric | Value shown in notebook |
|---|---:|
| Training loss | 0.0519 |
| Validation loss | 0.0701 |
| Training accuracy | 98.16% |
| Validation accuracy | 100.00% |

These values are printed in the notebook's plotting cells; they are not independently verified here. Test-set loss and accuracy are evaluated in a separate cell, but the resulting values are not recorded in the notebook source.

## Model Output

The model produces a sigmoid score for a binary class prediction. The notebook uses a threshold of `0.5`:

- Score at or above `0.5`: **Pneumonia**
- Score below `0.5`: **Normal**

This interpretation assumes that the generator's class index for `PNEUMONIA` is `1`. Check the output of `train_generator.class_indices` to confirm the mapping for your dataset.

## Repository Contents

```text
.
├── Pneumonia_Detection.ipynb
└── README.md
```

After training, the notebook also creates `trained.h5`. You can choose to keep the model file in the repository or store it separately, depending on its size.

## Important Notes

- The dataset is not bundled with this project.
- Results can vary with the dataset, data split, preprocessing, and training environment.
- The notebook's single-image prediction examples use OpenCV, while Keras' directory generator loads images through a different image-loading path. For reliable inference, ensure that color-channel ordering and preprocessing are consistent with training.
- The reported validation accuracy is not evidence of clinical performance or generalization to other hospitals, scanners, or patient populations.
- Further work should include robust test-set reporting, class-wise precision/recall, a confusion matrix, and evaluation on an independent dataset.

## License

Add a license before redistributing or accepting contributions. Also verify that the dataset's license permits your intended use.
