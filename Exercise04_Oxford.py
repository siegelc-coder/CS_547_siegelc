import torch
from torch.utils.data import DataLoader, Dataset
import torchvision
from torchvision import datasets
from torchvision.transforms import v2
import cv2
import numpy as np

def main():
    data_transform = v2.Compose([
        v2.Resize((256, 256)),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True)
    ])

    target_transform = v2.Compose([
        v2.Resize((256, 256), interpolation=v2.InterpolationMode.NEAREST),
        v2.ToImage()
    ])

    training_data = datasets.OxfordIIITPet(
        root="data",
        split="trainval",
        target_types="segmentation",
        transform=data_transform,
        target_transform=target_transform,
        download=True
    )

    testing_data = datasets.OxfordIIITPet(
        root="data",
        split="test",
        target_types="segmentation",
        transform=data_transform,
        target_transform=target_transform,
        download=True
    )

    batch_size = 5
    train_ds = DataLoader(training_data,
                          batch_size=batch_size,
                          shuffle=True)
    test_ds = DataLoader(testing_data,
                         batch_size=batch_size,
                         shuffle=False)
    train_iter = iter(train_ds)

    for _ in range(3):
        X, y = next(train_iter)
        X = X.numpy()
        y = y.numpy()
        for i in range(batch_size):
            img = X[i]
            img = np.transpose(img, [1, 2, 0])
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            img = np.clip(img * 255, 0, 255).astype(np.uint8)

            seg = y[i]
            seg = np.transpose(seg, [1, 2, 0])
            seg = np.squeeze(seg, axis=-1)

            max_label = int(seg.max())
            lut = np.zeros((max_label + 1, 3), dtype=np.uint8)
            for label in range(1, max_label + 1):
                lut[label] = [
                    (label * 37) % 256,
                    (label * 71) % 256,
                    (label * 113) % 256
                ]

            seg_color = lut[seg.astype(np.int32)]
            seg_color = seg_color.astype(np.uint8)

            cv2.imshow(f"Image_{i:02d}", img)
            cv2.imshow(f"Seg_{i:02d}", seg_color)
        cv2.waitKey(-1)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()