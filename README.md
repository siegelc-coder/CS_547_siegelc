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

A simple exercise tht shows off NumPy/OpenCV code

### Exercise03
Various experiments with intensity transformations.

### Assign01.py

Implements logarithmic, gamma, histogram equalization, and piecewise-linear intensity transformations using lookup tables. For CS 547, the gamma value is found using the median of the valid pixel-wise log-ratio estimates. The evaluator gave an average histogram loss of 0.0454, which is below the 0.3 target.

### ProfExercise02

A simple exercise that shows off NumPy/OpenCV code (the professor version :).