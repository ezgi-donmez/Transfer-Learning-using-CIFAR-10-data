# Transfer Learning using CIFAR-10 Data

How much of a trained image classifier has to change when the classes change? This notebook trains a small CNN on
five CIFAR-10 classes, transfers it to the other five with different layers frozen, tests data augmentation, and
compares the result with MobileNetV2 features pretrained on ImageNet.

**Author:** Ezgi Dönmez, MSc in Data Science, Özyeğin University (CS566 Introduction to Deep Learning, Homework 2)

## Problem

CIFAR-10 contains 60,000 colour images of 32 × 32 pixels in 10 classes (50,000 for training, 10,000 for testing).
The classes are split into two groups of five:

| Group | Classes | Training images | Test images |
|---|---|---:|---:|
| A (source) | airplane, automobile, bird, cat, deer | 25,000 | 5,000 |
| B (target) | dog, frog, horse, ship, truck | 25,000 | 5,000 |

A model learns features on Group A, and the experiments measure how well those features carry over to Group B.

## Method

**Custom CNN (Part 1).** Three convolutional layers (32, 64 and 128 filters, 3 × 3, ReLU), each followed by 2 × 2 max
pooling with stride 2 and dropout of 0.3; then two Dense layers of 128 and 64 neurons with dropout of 0.3, and a
five-class softmax output. Trained on Group A for 10 epochs with Adam (learning rate 0.001) and batch size 64.

**Transfer to Group B (Part 2).** Every experiment starts from the same Group A weights:

- **Freeze 1:** only the output layer is trained.
- **Freeze 2:** the two hidden Dense layers and the output layer are trained; the convolutional layers stay frozen.

Each setting is trained with and without data augmentation (horizontal flip, rotation up to 15°, and random crop after
4-pixel reflect padding).

**MobileNetV2 (Part 3).** Group B images are resized to 96 × 96 and passed through MobileNetV2 pretrained on
ImageNet, followed by global average pooling, a Dense layer of 128 neurons with dropout of 0.3, and a softmax output.
Both strategies use augmentation (flip, rotation and translation) and train for 10 epochs:

- **Strategy A:** the whole backbone is frozen; only the new head is trained (Adam, learning rate 0.001).
- **Strategy B:** the last 20 backbone layers (except BatchNormalization) are fine-tuned together with the head
  (Adam, learning rate 0.0001).

## Results

Final results after 10 epochs:

| Model | Augmentation | Test group | Trainable parameters | Test accuracy | Training time (s) |
|---|---|---|---:|---:|---:|
| Custom CNN, from scratch | No | A | 364,101 | 80.58% | 41.75 |
| Custom CNN, Freeze 1 | No | B | 325 | 63.20% | 30.29 |
| Custom CNN, Freeze 1 | Yes | B | 325 | 62.96% | 231.32 |
| Custom CNN, Freeze 2 | No | B | 270,853 | 84.74% | 32.00 |
| Custom CNN, Freeze 2 | Yes | B | 270,853 | 82.18% | 213.31 |
| MobileNetV2, Strategy A | Yes | B | 164,613 | 95.42% | 164.40 |
| MobileNetV2, Strategy B | Yes | B | 1,359,493 | **95.94%** | 185.58 |

The CNN trained from scratch is evaluated on Group A, so its accuracy is not directly comparable with the Group B
results. Training times exclude ImageNet pretraining.

## Key findings

- **Training only the output layer is not enough.** Freeze 1 reached 63.20%, while also training the hidden Dense
  layers (Freeze 2) reached 84.74%, 21.54 points more. The convolutional features from Group A transfer well, but the
  classifier on top has to adapt to the new classes.
- **Augmentation did not help the custom CNN here.** It lowered accuracy slightly (63.20% to 62.96% for Freeze 1,
  84.74% to 82.18% for Freeze 2) and made training roughly seven times slower. With only 10 epochs, the harder,
  augmented images may need longer training to pay off.
- **ImageNet features beat features learned on five small classes.** Even with a frozen backbone, MobileNetV2 reached
  95.42%, more than 10 points above the best custom CNN, because it was pretrained on over a million varied images.
- **Partial fine-tuning gave a small extra gain.** Strategy B improved accuracy by 0.52 points (95.42% to 95.94%) and
  lowered test loss from 0.1376 to 0.1205, at the cost of about 21 more seconds of training and eight times as many
  trainable parameters.

The notebook also includes confusion matrices for the best custom CNN and the best MobileNetV2 model, learning curves
for all seven experiments, and answers to six discussion questions.

## Running the notebook

The notebook was written for **Google Colab** (Python 3.11, TensorFlow/Keras). A GPU runtime is recommended for the
MobileNetV2 part.

1. Open `Transfer Learning using CIFAR-10 data.ipynb` in Colab.
2. Run all cells. On the first run, CIFAR-10 is downloaded through Keras and saved to `MyDrive/CS566_HW2/` in your
   Google Drive, so later runs load it from there. MobileNetV2 ImageNet weights are downloaded automatically.

To run it locally instead, remove the `google.colab` Drive cell and load the data directly with
`keras.datasets.cifar10.load_data()`; then install the dependencies:

```
pip install tensorflow scikit-learn numpy matplotlib
```

Results can differ slightly between runs because of random initialisation and augmentation.

## Repository contents

| File | Description |
|---|---|
| `Transfer Learning using CIFAR-10 data.ipynb` | Full notebook with code, outputs, plots and discussion |
| `LICENSE` | MIT License |

## References

- A. Krizhevsky, "Learning Multiple Layers of Features from Tiny Images," Technical Report, University of Toronto, 2009.
- M. Sandler, A. Howard, M. Zhu, A. Zhmoginov and L.-C. Chen, "MobileNetV2: Inverted Residuals and Linear
  Bottlenecks," CVPR, 2018.

## License

MIT License. See [LICENSE](LICENSE).
