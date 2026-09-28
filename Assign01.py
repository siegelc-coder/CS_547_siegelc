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

def get_hist_equalize_transform(image, do_stretching=False):
    """
    The "get_hist_equalize_transform" function creates a LUT for histogram equalization.

    The function's parameters include "image" (a grayscale uint8 image or 256-entry histogram) and "do_stretching" (whether to stretch the input intensity range before equalization).

    The function returns a 256-entry uint8 LUT for the input intensities.
    """

    image_array = np.asarray(image)

    # The following if/else statement determines whether the input is an image or a histogram.
    if image_array.ndim == 1 and image_array.size == 256:
        hist = image_array.astype(np.float64)
    else:
        hist = np.bincount(
            image_array.ravel(),
            minlength=256
        ).astype(np.float64)

    hist = hist[:256]

    # Optional Intensity Stretching: This changes the locations of the histogram bins from the original [r_min, r_max] range to [0, 255].
    if do_stretching:
        nonzero = np.flatnonzero(hist)

        if nonzero.size == 0:
            return np.zeros(256, dtype=np.uint8)

        r_min = int(nonzero[0])
        r_max = int(nonzero[-1])

        if r_min == r_max:
            lut = np.zeros(256, dtype=np.float64)
            lut[r_min:] = 255.0
            lut[:r_min] = 0.0
            return np.round(lut).astype(np.uint8)

        r = np.arange(256, dtype=np.float64)

        # Linear Intensity Stretch
        stretch_lut = (
            (r - float(r_min))
            * 255.0
            / float(r_max - r_min)
        )

        stretch_lut = np.clip(stretch_lut, 0.0, 255.0)

        # Creates the stretched histogram from the stretched pixel values.
        if image_array.ndim > 1:
            stretched_image = np.round(
                stretch_lut[image_array]
            ).astype(np.uint8)

            hist = np.bincount(
                stretched_image.ravel(),
                minlength=256
            ).astype(np.float64)

        # If the input is already a histogram, redistribute the histogram counts according to the stretched bins.
        else:
            stretched_bins = np.round(
                stretch_lut
            ).astype(np.uint8)

            hist = np.bincount(
                stretched_bins,
                weights=hist,
                minlength=256
            ).astype(np.float64)

    # Histogram Equalization Script
    cdf = np.cumsum(hist)

    total = float(cdf[-1])

    if total <= 0:
        return np.zeros(256, dtype=np.uint8)

    nonzero = np.flatnonzero(hist)

    if nonzero.size == 0:
        return np.zeros(256, dtype=np.uint8)

    if do_stretching:
        cdf_min = float(cdf[nonzero[0]])
        denominator = total - cdf_min

        if denominator <= 0:
            lut = np.zeros(256, dtype=np.float64)
            lut[nonzero[0]:] = 255.0
        else:
            lut = (
                (cdf - cdf_min)
                * 255.0
                / denominator
            )
    else:
        lut = (
            cdf
            * 255.0
            / total
        )

    lut = np.clip(lut, 0.0, 255.0)

    if do_stretching:
        lut = lut[np.round(stretch_lut).astype(np.uint8)]

    return np.round(lut).astype(np.uint8)

def get_piecewise_linear_transform(points):
    """
    The "get_piecewise_linear_transform" function creates a LUT from piecewise-linear control points.

    The function's parameter is "points" (a list of input and output intensity pairs).

    The function returns a 256-entry uint8 LUT with values clipped to [0, 255] and rounded to the nearest integer.
    """

    if not points:
        return np.arange(256, dtype=np.uint8)

    # sort the stored points by input intensity.
    sorted_points = sorted(
        points,
        key=lambda p: p[0]
    )

    r_coords, s_coords = zip(*sorted_points)

    r_inputs = np.arange(
        256,
        dtype=np.float64
    )

    s_outputs = np.interp(
        r_inputs,
        r_coords,
        s_coords
    )

    s_outputs = np.clip(
        s_outputs,
        0.0,
        255.0
    )

    return np.round(
        s_outputs
    ).astype(np.uint8)


if __name__ == "__main__":
    print("Assign01.py")
    print("Grayscale intensity transformations")
    print("and histogram equalization.")

    # python Test_Assign01.py
    # python Eval_Assign01_Grad.py