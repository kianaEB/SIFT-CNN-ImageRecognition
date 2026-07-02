# SIFT vs. CNN Image Recognition

Head-to-head comparison of classic hand-crafted **SIFT** descriptors and pretrained-**CNN (VGG16)** features for image classification, across three benchmark datasets and five classifiers. (B.Sc. thesis project.)

## Overview
Two feature-extraction strategies are tested on the same images: traditional **SIFT** keypoint descriptors and deep features from a frozen, pretrained **VGG16**. Both feature sets are fed into the same five classical classifiers, so the comparison isolates the *features* rather than the model.

## Approach
1. **Datasets** - MNIST, CIFAR-10, and Fashion-MNIST.
2. **SIFT features** - extract SIFT keypoint descriptors with OpenCV (`cv2.SIFT_create`); represent each image by its mean descriptor.
3. **CNN features** - pass images through a pretrained **VGG16** (`include_top=False`, frozen) and flatten the feature maps (transfer learning).
4. **Classification** - train and evaluate five classifiers on each feature set: **SVM, Random Forest, Logistic Regression, KNN, Naive Bayes**.
5. **Compare** - accuracy per feature type across classifiers and datasets.

## Results
Deep **CNN (VGG16)** features clearly outperform SIFT mean-descriptors - up to **~77%** vs **~47%** accuracy on the held-out set - confirming that learned features beat hand-crafted descriptors for these datasets.

## Tech stack
Python, OpenCV (SIFT), TensorFlow/Keras (VGG16), scikit-learn, NumPy. Jupyter Notebook.

## Repo contents
- `SIFT_CNN.ipynb` - SIFT + CNN feature extraction, classifier evaluation, and comparison.

## Run it
```
pip install numpy opencv-python tensorflow scikit-learn
jupyter notebook
```
