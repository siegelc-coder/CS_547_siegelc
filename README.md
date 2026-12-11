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
