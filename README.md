# CS 470/547: Computer Vision and Image Processing
***Fall 2026***  
***Author: Christopher J. Siegel***  
***Original Author: Dr. Michael J. Reale***  
***SUNY Polytechnic Institute*** 

## Runnable Python Scripts

### BasicVision.py

A basic sample that loads up the relevant libraries, prints versions numbers, and either 1) loads an image from a path specified on the command line, or 2) opens a webcam.
Image(s) will be displayed until a key is hit.

### Exercise02

A simple exercise tht shows off NumPy/OpenCV code / A basic demo of intensity transformations.

### Exercise_LearnGray

Uses NN to learn grayscale transform.

### Exercise_Intensity

A basic demo of intensity transformations.

### Exercise04_*

Several exercises on data loading. (ex. CIFAR, Oxford, etc.)
### ProfExercise05_*

Several exercises on correlation/convolution (professor edition).

### ProfExercise06

Basic Fourier experiments (professor edition).

### ProfExercise09

Examples of edge detection and Hough transform (professor edition).

### ProfExercise10

Examples of classical thresholding approaches (professor edition).

### ProfFreqHelper

Utility functions for Fourier transforms and complex numbers (professor edition).

### Exercise05_*

Several exercises on image filtering, correlation and convoltution.

### Exercise06

Basic Fourier experiments.

### Exercise09

Examples of edge detection and Hough transform.

### Exercise10

Examples of classical thresholding approaches.

### FreqHelper

Utility functions for Fourier transforms and complex numbers.

### Assign01.py

Implements logarithmic, gamma, histogram equalization, and piecewise-linear intensity transformations using lookup tables. For CS 547, the gamma value is found using the median of the valid pixel-wise log-ratio estimates. The evaluator gave an average histogram loss of 0.0454, which is below the 0.3 target.

### Assign02.py

#### General Functionality

Implements zero-padded image convolution using a reference loop implementation, a vectorized NumPy implementation, and a Fourier-transform implementation. It also detects separable kernels and applies them as two one-dimensional convolutions.

#### Optimal Convolution

The optimal implementation uses the separable method for separable kernels, the vectorized method for smaller non-separable kernels, and the Fourier method for larger non-separable kernels. Timing results depend on the machine and image size.

On the 373 x 280 evaluation image, ten-run spot checks measured the 3 x 3 vectorized filter at about 2.21 ms versus 4.42 ms for Fourier, and the 5 x 5 vectorized filter at 3.85 ms versus 4.45 ms for Fourier. At 7 x 7, Fourier was slightly faster (4.42 ms versus 4.91 ms), with its advantage growing on larger kernels. This motivated the 49-element crossover. The 10-trial evaluation charts show the increasing cost of direct two-dimensional filtering and the benefit of separable convolution for Gaussian kernels.

![Convolution timing comparison](assign02/charts/Figure_1.png)

![Total convolution timings](assign02/charts/Figure_2.png)

### Assign03.py

Implements blood-cell bounding-box detection for white and red blood cells. White blood cells are found from superpixel K-means color clusters combined with blue/purple HSV segmentation, followed by connected-component filtering and bounding-box expansion. Red blood cells are found from red/pink HSV segmentation, connected-component filtering, and non-maximal suppression. Both training functions learn small image-relative size and count parameters from the PBC training boxes and save them in `assign03/output_models`; no dataset files or ground-truth CSV files are read from the prediction functions.

### Assign04.py

Trains and evaluates eight from-scratch PyTorch classifiers for the eight PBC blood-cell classes. Run `python Prepare_Assign04.py` once, then train each method with `python Train_Assign04.py`, and evaluate saved models with `python Eval_Assign04.py` (enter `-1` to evaluate all approaches). Training uses only the training and validation splits; the test split is reserved for evaluation.

#### Methods

| Approach | Distinguishing method |
|---|---|
| `CNN_Small` | Compact three-stage CNN, Adam, small classifier head |
| `CNN_Deep` | Four-stage batch-normalized CNN, AdamW, light augmentation |
| `CNN_Wide` | Wider three-stage CNN, momentum SGD |
| `CNN_Augment` | Batch normalization, flips, rotations, and color augmentation |
| `CNN_Residual` | Residual blocks with identity shortcuts |
| `CNN_Separable` | Four-stage depthwise-separable CNN |
| `CNN_GAP` | Four-stage CNN with global average pooling and RMSprop |
| `CNN_SGD_Aug` | Batch-normalized CNN with light augmentation and momentum SGD |

#### Results

Measured results from `assign04/output/ALL_RESULTS.txt`:

| Approach | Train accuracy / F1 / merged F1 | Validation accuracy / F1 / merged F1 | Test accuracy / F1 / merged F1 |
|---|---|---|---|
| `CNN_Small` | 0.3300 / 0.2394 / 0.2774 | 0.3075 / 0.2225 / 0.2633 | 0.3071 / 0.2167 / 0.2604 |
| `CNN_Deep` | 0.8400 / 0.8311 / 0.9148 | 0.8050 / 0.7953 / 0.8898 | 0.8021 / 0.7909 / 0.8892 |
| `CNN_Wide` | 0.1250 / 0.0278 / 0.0317 | 0.1250 / 0.0278 / 0.0317 | 0.1250 / 0.0278 / 0.0317 |
| `CNN_Augment` | 0.7425 / 0.7280 / 0.7819 | 0.7300 / 0.7193 / 0.7741 | 0.7338 / 0.7169 / 0.7735 |
| `CNN_Residual` | 0.9258 / 0.9256 / 0.9774 | 0.8875 / 0.8867 / 0.9378 | 0.8733 / 0.8728 / 0.9383 |
| `CNN_Separable` | 0.9650 / 0.9647 / 0.9886 | 0.8525 / 0.8532 / 0.9109 | 0.8542 / 0.8531 / 0.9159 |
| `CNN_GAP` | 0.8783 / 0.8722 / 0.9539 | 0.8225 / 0.8144 / 0.9042 | 0.8317 / 0.8247 / 0.9132 |
| `CNN_SGD_Aug` | 0.7675 / 0.7457 / 0.8421 | 0.7375 / 0.7192 / 0.8173 | 0.7475 / 0.7266 / 0.8228 |

`CNN_Residual` has the highest test accuracy (0.8733), test macro F1 (0.8728), and test merged F1 (0.9383) among these eight approaches. `CNN_Wide` collapsed to predicting only monocytes (0.1250 accuracy, the balanced eight-class chance rate); this is visible in its testing confusion matrix and is a clear opportunity for further tuning.

#### Trained Models

Training saves weights to `assign04/output/model_<approach>.pth`; evaluation output is saved in the same folder. Commit model files up to 15 MB. If a model exceeds 15 MB, keep it out of Git and provide download instructions here.

#### References

All eight classifiers are built from scratch; no external model architecture or code was copied. AI assistance: Copilot (Copilot SDK in VS Code) helped draft the approach configurations, model architectures, data transforms, training loop, and this README description. The code was checked against the assignment requirements and should be reviewed before submission.
