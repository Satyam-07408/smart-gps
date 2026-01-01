                                                        Smart GPS  

 Overview

This project implements a multi-modal neural network that acts like a Smart GPS.
The model takes:

🖼️ A 2D map image containing colored geometric shapes

📝 A natural language instruction (e.g. “Go to the Green Square”)

and outputs:

📍 A sequence of (x, y) coordinates representing a navigation path to the target object.

The system combines computer vision, natural language understanding, and sequence prediction using a Transformer-based architecture.

                                                    Model Architecture

The system is composed of three main components:

1️. Vision Encoder

A lightweight CNN extracts spatial features from the map image.

The image is converted into a sequence of visual tokens.

2️. Text Encoder

The instruction text is tokenized and embedded.

Text embeddings capture semantic intent (color, shape).

3️. Transformer-based Path Predictor

Visual tokens and text embeddings are concatenated.

A Transformer decoder predicts a sequence of (x, y) coordinates.

Coordinates are normalized to [0, 1] for stable learning.

                                                      Dataset Description

Each training sample consists of:

An image (.png)

A corresponding annotation file (.json) containing:

text: navigation instruction

path: ground-truth trajectory

target: target shape metadata (used only for reference)


                                                    Challenges & Solutions

The hardest part of the assignment was handling the dataset structure and annotation schema correctly and making the entire pipeline consistent across training, validation, and inference.
1. The dataset did not use a single annotations.json file, but instead stored one JSON file per image.

2. The annotation schema used "text" for instructions instead of "command", which required careful inspection.

This required carefully aligning:
1. Dataset loading
2. Tokenizer vocabulary building
3. Model inputs
ACCURACY
Since this is a regression-based navigation task, accuracy was measured using error metrics rather than percentage accuracy. Accuracy was calculated using Mean Squared Error on normalized (x, y) coordinates and by verifying that the predicted path successfully reaches the correct target object.