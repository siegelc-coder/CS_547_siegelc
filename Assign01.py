"""
CS 547: Computer Vision and Image Processing
Assignment 01: Grayscale Intensity Transformations and Histogram Equalization
Author: Christopher J. Siegel
"""

import numpy as np


def apply_intensity_transform(image, int_transform):

    """
    The "apply_intensity_transform" function applies a 256-entry intensity transformation LUT to a grayscale image.

    The functions parameters include "image" (Grayscale uint8 NumPy array) and "int_transform" (256-entry LUT)

    The functions returns a transformed image with the same shape and uint8 dtype.
    """
    transform_lut = np.asarray(int_transform, dtype=np.uint8)
    return transform_lut[image]

def get_log_transform(max_r=255):
    """
    The "get_log_transform" function creates a 256-entry LUT for the logarithmic intensity transformation.

    The function's parameter is "max_r" (the input intensity that maps to 255).

    The function returns a uint8 LUT with values clipped to [0, 255] and rounded to the nearest integer.
    """
    r = np.arange(256, dtype=np.float64)

    c = 255.0 / np.log(1.0 + float(max_r))
    s = c * np.log(1.0 + r)

    s = np.clip(s, 0.0, 255.0)

    return np.round(s).astype(np.uint8)
    

def get_gamma_transform(gamma=1.0):
    """
    The "get_gamma_transform" function creates a 256-entry LUT for the gamma intensity transformation.

    The function's parameter is "gamma" (the exponent used by the transformation).

    The function returns a uint8 LUT with values clipped to [0, 255] and rounded to the nearest integer.
    """
    r = np.arange(256, dtype=np.float64)

    s = 255.0 * ((r / 255.0) ** float(gamma))

    s = np.clip(s, 0.0, 255.0)

    return np.round(s).astype(np.uint8)


if __name__ == "__main__":
    print("Assign01.py")
    print("Grayscale intensity transformations")
    print("and histogram equalization.")

    # python Test_Assign01.py
    # python Eval_Assign01_Grad.py