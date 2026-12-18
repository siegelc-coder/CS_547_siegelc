"""
CS 547: Computer Vision and Image Processing
Assignment 04: PyTorch Neural Network for Blood Cell Detection
Author: Christopher J. Siegel
"""

###############################################################################
# ASSIGNMENT 04 CHECKLIST (CS 547)
###############################################################################
# [ ] Run Prepare_Assign04.py once before training or evaluation.
# [ ] Keep data/ in .gitignore.
#
# REQUIRED APPROACHES
# [ ] Define at least FOUR sufficiently different approaches for CS 547.
# [ ] Give each approach a self-documenting name using only letters, digits,
#     and underscores.
# [ ] Bonus goal: experiment with EIGHT or more variants.
# [ ] Make approaches meaningfully distinct (architecture, augmentation,
#     optimizer/training, epoch count, early stopping, scheduler, or pretrained
#     network).
# [ ] Do not vary approaches only by a slightly different learning rate or an
#     insignificant node/filter/epoch count.
#
# Assign04.py FUNCTIONS
# [ ] Implement get_approach_names().
# [ ] Implement get_approach_description(approach_name).
# [ ] Implement get_data_transform(approach_name, training).
# [ ] Implement get_batch_size(approach_name).
# [ ] Implement create_model(approach_name, class_cnt).
# [ ] Implement train_model(approach_name, model, device,
#     train_dataloader, val_dataloader).
# [ ] For every approach, build a model that accepts 3-channel color images.
# [ ] Make the final output layer contain class_cnt nodes.
# [ ] Include at least 3 convolutional and/or fully-connected layers before
#     the final output layer.
# [ ] Resize every image to one fixed size with v2.Resize().
# [ ] Use v2.ToImage(), v2.Resize(...), and
#     v2.ToDtype(torch.float32, scale=True) at minimum.
# [ ] Keep all validation/test transforms free of data augmentation.
# [ ] Preview transformed training images before training.
#
# TRAINING
# [ ] Train only from train_dataloader.
# [ ] Use val_dataloader only for validation and training decisions.
# [ ] Never load testing data in train_model() or Train_Assign04.py.
# [ ] Use CrossEntropyLoss or another clearly justified loss strategy.
# [ ] Choose and save a sensible optimizer and epoch count for each approach.
# [ ] If using early stopping, return the best model rather than the last model.
# [ ] Save each trained model as assign04/output/model_<approach>.pth.
# [ ] Be aware that training is small-data and overfitting is likely.
#
# PRETRAINED MODELS / EXTERNAL CODE
# [ ] If using pretrained networks, use the required input size and
#     normalization and include their weights as available files or downloads.
# [ ] Cite any external architecture/code in a comment next to the code.
# [ ] Include any AI tool used and how it was used in README.md.
# [ ] Cite AI tools in the code next to AI-assisted sections.
# [ ] Do not use code from another student or another course semester.
#
# EVALUATION AND RESULTS
# [ ] Run Eval_Assign04.py for each approach and for all approaches with -1.
# [ ] Verify training, validation, and testing accuracy are reported.
# [ ] Verify macro F1 (f1) is reported over all 8 classes.
# [ ] Verify merged-neutrophil F1 (f1_merged) is reported.
# [ ] Verify the testing confusion matrix is printed and reviewed.
# [ ] Save <approach name>_RESULTS.txt or ALL_RESULTS.txt in
#     assign04/output.
# [ ] Commit ALL_RESULTS.txt and model_*.pth files smaller than 15 MB.
# [ ] Add assign04/output/bigmodel.pth to .gitignore if a model exceeds 15 MB.
# [ ] If a model exceeds 15 MB, provide download instructions in README.md.
#
# README.md
# [ ] Add a runnable-script entry for Assign04.py.
# [ ] Under Methods, briefly describe every approach.
# [ ] Under Results, include a table of train/validation/test accuracy and
#     both F1 measures.
# [ ] Under Trained Models, say where models are stored or give download links.
# [ ] Under References, cite external architectures/code and AI tools used.
# [ ] If no outside code or AI tools were used, state that explicitly.
#
# BONUS
# [ ] Aim to maximize testing f1_merged (the band and segmented neutrophils
#     count as one class).
# [ ] For the CS 547 variant bonus, experiment with 8 or more approaches.
#
# SUBMISSION / GIT
# [ ] Create and stay on the Assignment 04 Git branch.
# [ ] Merge Assignment 04 work into main when finished.
# [ ] Use correct file and branch names.
# [ ] Commit with clear commit messages.
# [ ] Commit the complete assign04/output results folder.
# [ ] Complete final syntax and run/error checks.

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.transforms import v2

APPROACHES = {
    "CNN_Small": {
        "description": "Compact three-stage CNN with Adam and a small classifier head.",
        "architecture": "standard",
        "channels": (24, 48, 96),
        "batch_norm": False,
        "dropout": 0.15,
        "head_hidden": 96,
        "augmentation": "none",
        "batch_size": 64,
        "optimizer": "adam",
        "learning_rate": 0.001,
        "weight_decay": 0.0,
        "epochs": 14,
        "patience": 5,
        "scheduler": False,
    },
    "CNN_Deep": {
        "description": "Four-stage batch-normalized CNN trained with AdamW and a plateau scheduler.",
        "architecture": "standard",
        "channels": (32, 64, 128, 192),
        "batch_norm": True,
        "dropout": 0.25,
        "head_hidden": 128,
        "augmentation": "light",
        "batch_size": 32,
        "optimizer": "adamw",
        "learning_rate": 0.0007,
        "weight_decay": 0.0005,
        "epochs": 22,
        "patience": 6,
        "scheduler": True,
    },
    "CNN_Wide": {
        "description": "Wider three-stage CNN optimized with momentum SGD.",
        "architecture": "standard",
        "channels": (48, 96, 192),
        "batch_norm": False,
        "dropout": 0.3,
        "head_hidden": 128,
        "augmentation": "none",
        "batch_size": 32,
        "optimizer": "sgd",
        "learning_rate": 0.01,
        "weight_decay": 0.0001,
        "epochs": 24,
        "patience": 6,
        "scheduler": True,
    },
    "CNN_Augment": {
        "description": "Batch-normalized CNN with flips, rotations, and color augmentation.",
        "architecture": "standard",
        "channels": (32, 64, 128),
        "batch_norm": True,
        "dropout": 0.4,
        "head_hidden": 128,
        "augmentation": "strong",
        "batch_size": 32,
        "optimizer": "adamw",
        "learning_rate": 0.0005,
        "weight_decay": 0.001,
        "epochs": 26,
        "patience": 7,
        "scheduler": True,
    },
    "CNN_Residual": {
        "description": "Residual CNN with identity shortcuts and AdamW.",
        "architecture": "residual",
        "channels": (32, 64, 128),
        "batch_norm": True,
        "dropout": 0.25,
        "head_hidden": 0,
        "augmentation": "light",
        "batch_size": 32,
        "optimizer": "adamw",
        "learning_rate": 0.0005,
        "weight_decay": 0.0005,
        "epochs": 26,
        "patience": 7,
        "scheduler": True,
    },
    "CNN_Separable": {
        "description": "Depthwise-separable convolutional network with four stages.",
        "architecture": "separable",
        "channels": (32, 64, 128, 192),
        "batch_norm": True,
        "dropout": 0.2,
        "head_hidden": 96,
        "augmentation": "light",
        "batch_size": 32,
        "optimizer": "adam",
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "epochs": 24,
        "patience": 6,
        "scheduler": True,
    },
    "CNN_GAP": {
        "description": "Four-stage CNN using global average pooling and no dense hidden layer.",
        "architecture": "standard",
        "channels": (32, 64, 128, 256),
        "batch_norm": True,
        "dropout": 0.2,
        "head_hidden": 0,
        "augmentation": "none",
        "batch_size": 32,
        "optimizer": "rmsprop",
        "learning_rate": 0.0008,
        "weight_decay": 0.0001,
        "epochs": 24,
        "patience": 6,
        "scheduler": True,
    },
    "CNN_SGD_Aug": {
        "description": "Batch-normalized CNN with light augmentation and momentum SGD.",
        "architecture": "standard",
        "channels": (32, 64, 128),
        "batch_norm": True,
        "dropout": 0.3,
        "head_hidden": 96,
        "augmentation": "light",
        "batch_size": 32,
        "optimizer": "sgd",
        "learning_rate": 0.02,
        "weight_decay": 0.0005,
        "epochs": 30,
        "patience": 8,
        "scheduler": True,
    },
}


def _get_approach(approach_name):
    if approach_name not in APPROACHES:
        raise ValueError("Unknown approach: " + str(approach_name))
    return APPROACHES[approach_name]


def get_approach_names():
    return list(APPROACHES)


def get_approach_description(approach_name):
    return _get_approach(approach_name)["description"]


def get_data_transform(approach_name, training):
    approach = _get_approach(approach_name)
    operations = [v2.ToImage(), v2.Resize((128, 128))]

    if training and approach["augmentation"] in ("light", "strong"):
        operations.extend([
            v2.RandomHorizontalFlip(),
            v2.RandomVerticalFlip(),
        ])
    if training and approach["augmentation"] == "strong":
        operations.extend([
            v2.RandomRotation(15),
            v2.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
        ])

    operations.append(v2.ToDtype(torch.float32, scale=True))
    return v2.Compose(operations)


def get_batch_size(approach_name):
    return _get_approach(approach_name)["batch_size"]


def _conv_unit(in_channels, out_channels, batch_norm):
    layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1,
                        bias=not batch_norm)]
    if batch_norm:
        layers.append(nn.BatchNorm2d(out_channels))
    layers.append(nn.ReLU(inplace=True))
    return layers


class _StandardClassifier(nn.Module):
    def __init__(self, config, class_cnt):
        super().__init__()
        stages = []
        in_channels = 3
        for out_channels in config["channels"]:
            layers = _conv_unit(in_channels, out_channels, config["batch_norm"])
            layers.extend(_conv_unit(out_channels, out_channels, config["batch_norm"]))
            layers.append(nn.MaxPool2d(kernel_size=2))
            if config["dropout"]:
                layers.append(nn.Dropout2d(config["dropout"] / 2))
            stages.append(nn.Sequential(*layers))
            in_channels = out_channels

        self.features = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        hidden = config["head_hidden"]
        if hidden:
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(in_channels, hidden),
                nn.ReLU(inplace=True),
                nn.Dropout(config["dropout"]),
                nn.Linear(hidden, class_cnt),
            )
        else:
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(config["dropout"]),
                nn.Linear(in_channels, class_cnt),
            )

    def forward(self, inputs):
        features = self.features(inputs)
        return self.classifier(self.pool(features))


class _ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, batch_norm):
        super().__init__()
        self.layers = nn.Sequential(
            *_conv_unit(in_channels, out_channels, batch_norm),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1,
                      bias=not batch_norm),
            *( [nn.BatchNorm2d(out_channels)] if batch_norm else [] ),
        )
        self.shortcut = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                *( [nn.BatchNorm2d(out_channels)] if batch_norm else [] ),
            )
        )
        self.activation = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2)

    def forward(self, inputs):
        return self.pool(self.activation(self.layers(inputs) + self.shortcut(inputs)))


class _ResidualClassifier(nn.Module):
    def __init__(self, config, class_cnt):
        super().__init__()
        stages = []
        in_channels = 3
        for out_channels in config["channels"]:
            stages.append(_ResidualBlock(in_channels, out_channels, config["batch_norm"]))
            in_channels = out_channels
        self.features = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(config["dropout"]),
            nn.Linear(in_channels, class_cnt),
        )

    def forward(self, inputs):
        return self.classifier(self.pool(self.features(inputs)))


class _SeparableBlock(nn.Module):
    def __init__(self, in_channels, out_channels, batch_norm):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1,
                      groups=in_channels, bias=False),
        ]
        if batch_norm:
            layers.append(nn.BatchNorm2d(in_channels))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False))
        if batch_norm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        layers.extend([
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1,
                      groups=out_channels, bias=False),
        ])
        if batch_norm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.extend([
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
        ])
        if batch_norm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.extend([nn.ReLU(inplace=True), nn.MaxPool2d(kernel_size=2)])
        self.layers = nn.Sequential(*layers)

    def forward(self, inputs):
        return self.layers(inputs)


class _SeparableClassifier(nn.Module):
    def __init__(self, config, class_cnt):
        super().__init__()
        stages = []
        in_channels = 3
        for out_channels in config["channels"]:
            stages.append(_SeparableBlock(in_channels, out_channels, config["batch_norm"]))
            in_channels = out_channels
        self.features = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        hidden = config["head_hidden"]
        if hidden:
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(in_channels, hidden),
                nn.ReLU(inplace=True),
                nn.Dropout(config["dropout"]),
                nn.Linear(hidden, class_cnt),
            )
        else:
            self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(in_channels, class_cnt))

    def forward(self, inputs):
        return self.classifier(self.pool(self.features(inputs)))


def create_model(approach_name, class_cnt):
    config = _get_approach(approach_name)
    if class_cnt <= 0:
        raise ValueError("class_cnt must be positive")
    if config["architecture"] == "residual":
        return _ResidualClassifier(config, class_cnt)
    if config["architecture"] == "separable":
        return _SeparableClassifier(config, class_cnt)
    return _StandardClassifier(config, class_cnt)


def _create_optimizer(config, model):
    name = config["optimizer"]
    common = {
        "lr": config["learning_rate"],
        "weight_decay": config["weight_decay"],
    }
    if name == "adam":
        return optim.Adam(model.parameters(), **common)
    if name == "adamw":
        return optim.AdamW(model.parameters(), **common)
    if name == "sgd":
        return optim.SGD(model.parameters(), momentum=0.9, **common)
    if name == "rmsprop":
        return optim.RMSprop(model.parameters(), momentum=0.9, **common)
    raise ValueError("Unknown optimizer: " + str(name))


def train_model(approach_name, model, device, train_dataloader, val_dataloader):
    config = _get_approach(approach_name)
    criterion = nn.CrossEntropyLoss()
    optimizer = _create_optimizer(config, model)
    scheduler = None
    if config["scheduler"]:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-6
        )

    best_loss = float("inf")
    best_weights = None
    epochs_without_improvement = 0

    for epoch in range(config["epochs"]):
        model.train()
        train_loss = 0.0
        train_count = 0
        for inputs, labels in train_dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * labels.size(0)
            train_count += labels.size(0)

        model.eval()
        val_loss = 0.0
        val_count = 0
        correct = 0
        with torch.no_grad():
            for inputs, labels in val_dataloader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                logits = model(inputs)
                loss = criterion(logits, labels)
                val_loss += loss.item() * labels.size(0)
                val_count += labels.size(0)
                correct += (logits.argmax(dim=1) == labels).sum().item()

        if train_count == 0 or val_count == 0:
            raise ValueError("Training and validation dataloaders must not be empty")

        train_loss /= train_count
        val_loss /= val_count
        val_accuracy = correct / val_count
        if scheduler is not None:
            scheduler.step(val_loss)

        if val_loss < best_loss:
            best_loss = val_loss
            best_weights = {
                name: tensor.detach().clone()
                for name, tensor in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        print(
            "%s epoch %d/%d - train loss: %.4f - val loss: %.4f - val accuracy: %.4f"
            % (approach_name, epoch + 1, config["epochs"], train_loss, val_loss, val_accuracy)
        )
        if epochs_without_improvement >= config["patience"]:
            print("Early stopping:", approach_name)
            break

    if best_weights is None:
        raise RuntimeError("Training did not produce a best model checkpoint")
    model.load_state_dict(best_weights)
    return model

if __name__ == "__main__":
    print("Assign04.py")
    print("PyTorch Neural Network for Blood Cell Detection")

    # python Test_Assign04_Grad.py
    # python Eval_Assign04_Grad.py