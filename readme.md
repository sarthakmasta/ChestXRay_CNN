# Pneumonia Detection using Custom CNN

Binary classification system to detect pneumonia from chest X-ray images using a convolutional neural network (CNN) built with PyTorch.

## Demo

### Test Results on Random Images
<img src="images/test_pneumonia.png" alt="Test Pneumonia" width="600" />
<img src="images/test_normal.png" alt="Test Normal" width="600" />

---

***Images above are random screenshots from a medical blog post. The model successfully classified both pneumonia and normal cases without seeing these images during training. The original image is also attached below:***

![Original Image](images/original_blog_image.jpg)

### Confusion Matrix for Performance Evaluation
![Confusion Matrix](images/confusion_matrix.png)

## Problem Statement

Detect pneumonia from chest X-ray images with somewhat balanced accuracy across both classes (pneumonia and normal). The model can afford to have a bit less specificity(normal detection rate) but it absolutely has to have high recall(pneumonia detection rate). The model can not miss Pneumonia cases and falsely label them as normal.

**Challenge:** Medical image datasets often do have severe class imbalance, leading to biased models that perform well on the majority class but poorly on the minority class. In this case, the dataset leaned towards the 'PNEUMONIA' class as it constituted about 74% percent of the whole dataset.

## Dataset

**Source:** Chest X-Ray Images (Pneumonia) from Kaggle  
**Size:** 5,863 X-ray images  
**Classes:** 2 (NORMAL, PNEUMONIA)  
**Split:** Train/Val/Test  
**Format:** JPEG images, grayscale

**Class Distribution (Training Set):**
- Pneumonia: 3,875 images (74%)
- Normal: 1,341 images (26%)


## Model Architecture

3-layer Convolutional Neural Network:

**Convolutional Blocks:**
1. Conv2D (1→16 filters) + BatchNorm + ReLU + MaxPool
2. Conv2D (16→32 filters) + BatchNorm + ReLU + MaxPool
3. Conv2D (32→64 filters) + BatchNorm + ReLU + MaxPool

**Fully Connected Layers:**
- FC1: 64×28×28 → 128 (with Dropout 0.5)
- FC2: 128 → 2 (output classes)

**Total Parameters:** ~6.4 million

## Training Configuration

**Optimizer:** Adam (lr=0.001, weight_decay=1e-4)  
**Loss Function:** CrossEntropyLoss with class weights [3.0, 1.0]  
**Epochs:** 10  
**Batch Size:** 16  
**Hardware:** T4 on Google Colab

### Addressing Class Imbalance

1. **Data Augmentation:** Prevented overfitting and helped the model learn real patterns
2. **Weighted Random Sampler:** Fixed class imbalance by assigning higher weights to minority samples
3. **Weight decay:** Weight decay penalizes large weights. Paired with dropout, it helped in reducing overfitting

## The Challenge: Severe Class Imbalance

### Initial Results (Before Fixes)

The model was initially biased toward 'PNEUMONIA':

```
Pneumonia Detection: 385/390 = 98.7% ✓
Normal Detection:     105/234 = 44.8% ✗
```

**Problem:** Model learned to predict "pneumonia" for almost everything because 74% of training data was pneumonia. Also, there was no penalty for misclassifying normal images.

### Solutions Tried

**What DIDN'T Work:**
- Adding class weights alone: Minimal improvement
- Adding extra convolutional layer: No change
- Adjusting learning rate: Didn't address root cause

**What DID Work:**
- Heavy data augmentation (flips, rotations, crops, etc.)
- WeightedRandomSampler for balanced sampling for both classes
- Dropout layer to prevent overfitting
- Weight decay (L2 regularization) in optimizer

### Final Results (After Fixes)

```
Pneumonia Detection: 372/390 = 95.4%
Normal Detection:    184/234 = 78.6%
```

**Improvement:** Achieved balanced performance by sacrificing some pneumonia accuracy to drastically improve normal detection.

Overall Accuracy: **~89.1%**

## How to Run

### Prerequisites

```bash
pip install -r requirements.txt
```

You'll also need a Kaggle API key (`kaggle.json`) for dataset download.

### Running the Notebook

1. Open `pneumonia_detection.ipynb` in Google Colab or Jupyter
2. Run all cells sequentially
3. Upload your `kaggle.json` when prompted
4. Gradio interface launches at the end for interactive predictions


## Future Improvements

- Use transfer learning for better feature extraction
- Add confidence scores to predictions
- Introduce several other classes, along with a language model integration to generate reports.
- Deploy as web API for clinical integration

## Technical Stack

- **Framework:** PyTorch
- **Dataset:** Kaggle
- **Visualization:** Matplotlib, scikit-learn
- **Interface:** Gradio
- **Hardware:** T4 GPU

## License

This project is for educational purposes. The Chest X-Ray dataset is from Kaggle and subject to its own licensing terms.