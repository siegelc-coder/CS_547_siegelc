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
    pass

def do_convolution_fast(image, kernel, alpha=1.0, beta=0.0, convert_uint8=True):
    pass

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