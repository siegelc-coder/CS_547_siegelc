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
import torch.nn.functional as F

# insert code here

if __name__ == "__main__":
    print("Assign04.py")
    print("PyTorch Neural Network for Blood Cell Detection")

    # python Test_Assign04_Grad.py
    # python Eval_Assign04_Grad.py