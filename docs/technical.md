# NutriVision AI technical report

## Research question

Can a single RGB image identify common ingredients and predict the weight, energy, protein, fat and carbohydrates of an entire plate? A separate study evaluates whether raw depth and predicted ingredient features improve regression.

## System design

The data pipeline verifies downloaded Nutrition5k objects, parses labels, decodes images and checks the official splits. An ImageNet-initialized EfficientNet-B0 is fine-tuned on RGB meal photos. A shared representation feeds ingredient classification and whole-plate regression. Training uses AdamW, a cosine learning rate schedule, CUDA mixed precision, Huber regression loss and multi-label binary cross-entropy. Regression targets are scaled using training data. Validation weight and energy MAE determine the best checkpoint.

Controlled experiments freeze pretrained RGB features and train classification and regression heads. A lightweight convolutional encoder processes raw depth and a valid-pixel mask, with 10,000 raw units per meter. The ingredient-fusion experiment uses predicted probabilities. All three paired models see the same matched samples.

Users upload RGB photos. Validation data calibrates the classification threshold, maximum ingredient confidence and feature-distance range. The app displays estimates for accepted inputs and offers manual entry for others. Ingredient-level calculations require measured grams. SQLite stores confirmed values. The training scripts run independently of the interface.

## Results and limitations

See the [experimental results](results.md). Energy MAPE excludes samples with zero reference energy. Testing covers Nutrition5k cafeteria plates. Vocabulary coverage and potentially missed scan groups limit generalization to phone photos and unfamiliar cuisines. Feature-distance screening flags some atypical inputs but can miss photos outside the training distribution.
