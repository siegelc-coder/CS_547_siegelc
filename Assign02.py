"""
CS 547: Computer Vision and Image Processing
Assignment 02: Convolutions and Kernels
Author: Christopher J. Siegel
"""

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
    pass

def check_if_separable(kernel):
    pass

def do_convolution_separable(image, kernel, alpha=1.0, beta=0.0, convert_uint8=True,
conv_func=do_convolution_fast):
    pass

def do_convolution_optimal(image, kernel, alpha=1.0, beta=0.0, convert_uint8=True):
    pass


if __name__ == "__main__":
    print("Assign02.py")
    print("Convolutions and Kernels")

    # python Test_Assign02_Grad.py
    # python Eval_Assign02_Grad.py