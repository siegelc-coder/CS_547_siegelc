"""
CS 547: Computer Vision and Image Processing
Assignment 02: Convolutions and Kernels
Author: Christopher J. Siegel
"""

import cv2
import numpy as np


def read_kernel_file(filepath):
    with open(filepath, "r") as file:
        tokens = file.readline().split()

    row_cnt = int(tokens[0])
    col_cnt = int(tokens[1])
    return np.asarray(tokens[2:], dtype=np.float64).reshape((row_cnt, col_cnt))


def _finish_output(output, alpha, beta, convert_uint8):
    if convert_uint8:
        return cv2.convertScaleAbs(output, alpha=alpha, beta=beta)
    return output


def do_convolution_slow(image, kernel, alpha=1.0, beta=0.0, convert_uint8=True):
    image = image.astype(np.float64)
    kernel = kernel.astype(np.float64)
    height, width = image.shape
    kernel_height, kernel_width = kernel.shape
    anchor_y = kernel_height // 2
    anchor_x = kernel_width // 2
    output = np.zeros((height, width), dtype=np.float64)

    for y in range(height):
        for x in range(width):
            total = 0.0
            for kernel_y in range(kernel_height):
                image_y = y + anchor_y - kernel_y
                if 0 <= image_y < height:
                    for kernel_x in range(kernel_width):
                        image_x = x + anchor_x - kernel_x
                        if 0 <= image_x < width:
                            total += (image[image_y, image_x]
                                      * kernel[kernel_y, kernel_x])
            output[y, x] = total

    return _finish_output(output, alpha, beta, convert_uint8)


def do_convolution_fast(image, kernel, alpha=1.0, beta=0.0, convert_uint8=True):
    image = image.astype(np.float64)
    kernel = kernel.astype(np.float64)
    height, width = image.shape
    kernel_height, kernel_width = kernel.shape
    anchor_y = kernel_height // 2
    anchor_x = kernel_width // 2
    padded = np.pad(
        image,
        ((anchor_y, kernel_height - 1 - anchor_y),
         (anchor_x, kernel_width - 1 - anchor_x)),
        mode="constant",
    )
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, (kernel_height, kernel_width)
    )
    output = np.einsum(
        "ijkl,kl->ij", windows, kernel[::-1, ::-1], optimize=False
    )
    return _finish_output(output, alpha, beta, convert_uint8)


def do_convolution_fourier(image, kernel, alpha=1.0, beta=0.0, convert_uint8=True):
    image = image.astype(np.float64)
    kernel = kernel.astype(np.float64)
    height, width = image.shape
    kernel_height, kernel_width = kernel.shape
    full_height = height + kernel_height - 1
    full_width = width + kernel_width - 1
    dft_height = cv2.getOptimalDFTSize(full_height)
    dft_width = cv2.getOptimalDFTSize(full_width)

    padded_image = cv2.copyMakeBorder(
        image, 0, dft_height - height, 0, dft_width - width,
        cv2.BORDER_CONSTANT, value=0
    )
    padded_kernel = cv2.copyMakeBorder(
        kernel, 0, dft_height - kernel_height, 0, dft_width - kernel_width,
        cv2.BORDER_CONSTANT, value=0
    )
    image_dft = cv2.dft(padded_image, flags=cv2.DFT_COMPLEX_OUTPUT)
    kernel_dft = cv2.dft(padded_kernel, flags=cv2.DFT_COMPLEX_OUTPUT)
    product = cv2.mulSpectrums(image_dft, kernel_dft, flags=0)
    full_convolution = cv2.idft(
        product, flags=cv2.DFT_REAL_OUTPUT | cv2.DFT_SCALE
    )

    anchor_y = kernel_height // 2
    anchor_x = kernel_width // 2
    output = full_convolution[
        anchor_y:anchor_y + height, anchor_x:anchor_x + width
    ]
    return _finish_output(output, alpha, beta, convert_uint8)


def check_if_separable(kernel):
    kernel = np.asarray(kernel, dtype=np.float64)
    nonzero = np.argwhere(np.abs(kernel) > 1e-5)
    if nonzero.size == 0:
        return (
            True,
            np.zeros((kernel.shape[0], 1), dtype=np.float64),
            np.ones((1, kernel.shape[1]), dtype=np.float64),
        )

    pivot_row, pivot_col = nonzero[0]
    vertical = kernel[:, pivot_col:pivot_col + 1]
    horizontal = kernel[pivot_row:pivot_row + 1, :] / kernel[pivot_row, pivot_col]
    if np.any(np.abs(kernel - vertical @ horizontal) > 1e-5):
        return False, None, None
    return True, vertical, horizontal


def do_convolution_separable(image, kernel, alpha=1.0, beta=0.0,
                             convert_uint8=True, conv_func=do_convolution_fast):
    separable, vertical, horizontal = check_if_separable(kernel)
    if not separable:
        return None

    intermediate = conv_func(
        image, vertical, convert_uint8=False
    )
    return conv_func(
        intermediate, horizontal, alpha=alpha, beta=beta,
        convert_uint8=convert_uint8
    )


def do_convolution_optimal(image, kernel, alpha=1.0, beta=0.0,
                           convert_uint8=True):
    kernel = np.asarray(kernel, dtype=np.float64)
    separable_output = do_convolution_separable(
        image, kernel, alpha, beta, convert_uint8,
        conv_func=do_convolution_fast
    )
    if separable_output is not None:
        return separable_output

    if kernel.shape[0] * kernel.shape[1] >= 49:
        convolution = do_convolution_fourier
    else:
        convolution = do_convolution_fast
    return convolution(image, kernel, alpha, beta, convert_uint8)


if __name__ == "__main__":
    print("Assign02.py")
    print("Convolutions and Kernels")

    # python Test_Assign02_Grad.py
    # python Eval_Assign02_Grad.py