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