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


if __name__ == "__main__":
    print("Assign01.py")
    print("Grayscale intensity transformations")
    print("and histogram equalization.")

    # python Test_Assign01.py
    # python Eval_Assign01_Grad.py