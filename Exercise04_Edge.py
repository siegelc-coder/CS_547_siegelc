import cv2
import numpy as np
import torch
from torch import nn


def sobel_target(gray_image):
    """Create a single-channel Sobel edge target normalized to [0, 1]."""
    sobel = cv2.Sobel(gray_image, cv2.CV_32F, dx=1, dy=0, ksize=3)
    sobel = np.abs(sobel)
    sobel_min = sobel.min()
    sobel_max = sobel.max()
    if sobel_max > sobel_min:
        sobel = (sobel - sobel_min) / (sobel_max - sobel_min)
    return sobel.astype(np.float32)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = nn.Sequential(
        nn.Conv2d(
            in_channels=1,
            out_channels=1,
            kernel_size=3,
            padding="same",
            bias=False,
        )
    ).to(device)

    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    capture = cv2.VideoCapture("images/noice.mp4")
    if not capture.isOpened():
        raise RuntimeError("Unable to open images/noice.mp4")

    key = -1
    while key != 27:
        is_valid, frame = capture.read()
        if not is_valid:
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        input_image = gray / 255.0
        target_image = sobel_target(gray)

        input_tensor = torch.from_numpy(input_image[np.newaxis, np.newaxis, :, :]).to(device)
        target_tensor = torch.from_numpy(target_image[np.newaxis, np.newaxis, :, :]).to(device)

        optimizer.zero_grad()
        prediction = model(input_tensor)
        loss = loss_fn(prediction, target_tensor)
        loss.backward()
        optimizer.step()

        output_image = prediction.detach().cpu().numpy()[0, 0]
        output_image = np.clip(output_image, 0.0, 1.0)

        cv2.imshow("Input", input_image)
        cv2.imshow("Ground Truth (Sobel)", target_image)
        cv2.imshow("Prediction", output_image)
        key = cv2.waitKey(30)

    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()