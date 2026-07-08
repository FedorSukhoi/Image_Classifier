# Hand Gesture Classification with Lightweight TIMM Models

## Overview

This project explores lightweight hand gesture classification using **PyTorch** and **timm**. It is based on the excellent tutorial by Christian Mills:

> https://christianjmills.com/posts/pytorch-train-image-classifier-timm-hf-tutorial/

The original tutorial trains a classifier on the complete HaGRID dataset. Since training the full dataset requires significantly more computational resources than were available to me, this project takes a different approach:

* Train **small binary or three-class classifiers**
* Focus on a single gesture (or a small set of gestures)
* Use **no_gesture** as the negative class
* Fine-tune pretrained **ResNet18D** models from `timm`

This approach dramatically reduces training time while still producing practical gesture recognition models.

---

## Models

Currently implemented experiments include:

| Notebook         | Classes                                 |
| ---------------- | --------------------------------------- |
| `2_mute.ipynb`   | `mute`, `no_gesture`                    |
| `3_call.ipynb`   | `call`, `no_gesture`                    |
| `4_dislike.ipynb` | `dislike`, `no_gesture` |
| `5_fist.ipynb`   | `fist`, `no_gesture`                    |
| `6_peaces.ipynb` | `peace`, `peace_inverted`, `no_gesture` |

As well as some additional notebooks with different parameter experiments. Additional gesture-specific models can be created following the same pipeline. The plan for myself is to return to the project to practice parameter-tuning.

---

## Dataset

The project uses images derived from the **HaGRID** dataset.

Rather than training on every gesture simultaneously, only the required gesture folders are loaded together with the `no_gesture` class.

Example datasets:

* `fist` vs `no_gesture`
* `peace` vs `peace_inverted` vs `no_gesture`

The data is split into:

* **90% training**
* **10% validation**

---

## Model Architecture

The models use:

* PyTorch
* timm
* pretrained **ResNet18D**
* ImageNet pretrained weights

Transfer learning allows the models to converge quickly even with relatively small datasets.

---

## Image Preprocessing

Each image undergoes several preprocessing steps:

* Resize while preserving aspect ratio
* Pad to a square image
* Resize to **288 × 288**
* ImageNet normalization
* Data augmentation using `TrivialAugmentWide`

These transformations improve robustness while keeping the preprocessing pipeline simple.

---

## Training Pipeline

The notebooks follow the standard deep learning workflow:

1. Load images
2. Build class labels
3. Create training/validation splits
4. Construct PyTorch datasets
5. Apply augmentations
6. Fine-tune a pretrained TIMM model
7. Evaluate validation performance
8. Export the trained model

---

## Motivation

Training a full gesture recognizer on the complete HaGRID dataset can require substantial GPU memory and long training times.

This project investigates a more practical alternative:

* smaller datasets
* fewer output classes
* faster experimentation
* lower hardware requirements

The resulting models are suitable for experimentation, prototyping, or combining into larger gesture recognition systems.

---

## Technologies

* Python
* PyTorch
* timm
* torchvision
* Pillow
* pandas
* Hugging Face datasets
* Jupyter Notebook

---

## Acknowledgements

This work is adapted from the tutorial by Christian Mills:

https://christianjmills.com/posts/pytorch-train-image-classifier-timm-hf-tutorial/

The gesture images originate from the HaGRID dataset, and the project makes extensive use of the excellent `timm` model library for transfer learning.


# Part 2. Training models with Keras

## 2.1 Recreating

The aim of this notebook is to recreate the pretrained model I've used previously from scratch with TensorFlow Keras. This simple Sequential CNN will serve as a baseline for further changes and fine-tuning.

Results: 

- Test accuracy: **273 / 300** correctly predicted. The proportion of all predictions that were correct (both 'fist' and 'no_gesture').
- Precision: **131 / 139** images labeled by the model as "no_gesture" were indeed "no_gesture" images.
- Recall: **131 / 150** actual "no_gesture" images were successfully detected by the model. 

## 2.2 Shallower model

The initial model took 23 epochs to achieve the early stopping point. Validation accuracy decreased while training accuracy was still increasing quite quickly. A shallower approach can help combat this problem. The main question is whether it will create a better model. The number of epochs will be increased to 40.

It became clear almost instantly that the deeper layer was crucial for the model. Results:

- Test accuracy: **227 / 300** correctly predicted. The proportion of all predictions that were correct (both 'fist' and 'no_gesture').
- Precision: **132 / 187** images labeled by the model as "no_gesture" were indeed "no_gesture" images.
- Recall: **132 / 150** actual "no_gesture" images were successfully detected by the model. 

## 2.3 Deeper model

Naturally, seeing that the shallow model failed, I've decided to add an additional layer to the network. The baseline model with 32-64-128-256 now had a 512 layer.

Results:

- Test accuracy: **273 / 300** correctly predicted. The proportion of all predictions that were correct (both 'fist' and 'no_gesture').
- Precision: **139 / 155** images labeled by the model as "no_gesture" were indeed "no_gesture" images.
- Recall: **139 / 150** actual "no_gesture" images were successfully detected by the model. 

The additional layer added no value to the model.

## 2.4 Lighter model

#### Model Training

Shallower model was training without the last layer. This, lighter one, takes the same amount of layers, with each being smaller. 

Results:

- Test accuracy: **270 / 300** correctly predicted. The proportion of all predictions that were correct (both 'fist' and 'no_gesture').
- Precision: **144 / 168** images labeled by the model as "no_gesture" were indeed "no_gesture" images.
- Recall: **144 / 150** actual "no_gesture" images were successfully detected by the model. 

**The overall accuracy only dropped 1%, while epoch time dropped by ~40-50%.**

![alt text](image-2.png)

The class-wise behavior changed dramatically.

Baseline

- High fist recall
- Lower fist precision

Lighter model

- High fist precision
- Lower fist recall

For this reason, I'll try to find another threshhold for potentially improved performance

### Threshold Testing

![alt text](image.png)

#### Objective

The lighter CNN model initially showed a bias toward predicting the **no_gesture** class, resulting in high precision but reduced recall for the **fist** class. To investigate whether this bias could be corrected without retraining the model, the classification threshold was varied between **0.40 and 0.80**, with a more detailed evaluation between **0.60 and 0.70**. Both produced the same equillibrium of 0.65.

---

#### Results

The threshold sweep demonstrated that the lighter model is **well-calibrated**, with overall accuracy remaining above **88%** across the entire tested range. The highest validation accuracy (**91.3%**) was achieved at a threshold of **0.65**, slightly outperforming the default threshold of 0.50.

The performance metrics reveal the expected trade-off between precision and recall:

* **Lower thresholds (0.40–0.50)** produce very high recall for the *fist* class (up to approximately 98%), meaning almost all fist gestures are detected. However, this comes at the expense of lower precision due to more false-positive predictions.
* **Higher thresholds (0.70–0.80)** substantially increase precision (around 93%), indicating that predicted fist gestures are very reliable, but recall decreases to around 83%, meaning more actual fist gestures are missed.
* At **0.65**, precision and recall intersect, producing the highest F1-score and the highest overall accuracy.

This suggests that **0.65 represents the best operating point**, balancing the competing objectives of detecting fist gestures while minimizing false alarms.

---

#### Comparison with the Baseline Model

The filter-count experiment initially suggested that the lighter architecture performed worse at detecting fist gestures than the baseline model. However, the threshold analysis indicates that this difference is largely due to **decision threshold calibration rather than representational capacity**.

Using the default threshold of 0.50:

* The **baseline model** was more willing to classify images as *fist*, resulting in:

  * Higher recall for the fist class
  * More false positives
* The **lighter model** was considerably more conservative:

  * Higher precision
  * Lower recall
  * More false negatives

By increasing the threshold to **0.65**, the lighter model achieves a much more balanced operating point, with improved overall accuracy and F1-score. This demonstrates that the lighter model was **not inherently inferior**, but rather required a different classification threshold to match its probability distribution.

---

#### Interpretation

These results suggest that reducing the number of filters primarily affected the **confidence calibration** of the network rather than its ability to learn discriminative features.

The lighter model tends to assign lower confidence scores to positive (*fist*) predictions. Consequently, using the conventional threshold of 0.50 introduces a conservative bias toward predicting *no_gesture*. Adjusting the threshold compensates for this calibration difference, recovering much of the lost performance without modifying the architecture or retraining the network.

---

#### Conclusion

The threshold experiment demonstrates that model architecture and classification threshold should be considered together when evaluating CNN performance.

While the baseline model achieved strong performance using the default threshold, the lighter model benefited significantly from threshold tuning. Setting the threshold to **0.65** produced the best balance between precision and recall, yielding the highest validation accuracy and F1-score.

This experiment also illustrates an important principle in binary classification: differences observed in confusion matrices are not always due to a model's learning capacity. In many cases, they arise from differences in the calibration of predicted probabilities, which can often be corrected through threshold optimization rather than architectural changes.


## 2.5 Altering Dropout

The lighter model, now used as a baseline, as it takes much less time to train, did not overfit. For that reason, I wanted to try lowering the dropout rate to 0.35 to see if the model performs worse. If it does, then I'll try a combination of a convolutional and final dropout. If it doesn't overfit, it will learn better. The model is light right now, and given that it achieves good results, it's good at generalising, and might be limited by high dropout of 0.5.

This logic proved to be faulty. The model did significantly worse with lower dropout. 

![alt text](image-1.png)

![alt text](image-3.png)

Best accruacy is at a suspicious threshold of 0.3 and it's only around 70%

## 2.6 Convolutional Dropout

Lowering the dropout for a light model proved to result in a failure. So, for this model, I'll try to add a convolutional dropout in the middle of the neural network, and lower the final dropout slightly.

![alt text](image-4.png)

Overall, the model's results are worse. Apart from that, it was completely unstable when validating.

![alt text](image-5.png)

## Conclusion

The objective of this part of the project was to recreate the original convolutional neural network in TensorFlow Keras and systematically investigate how architectural changes affect its performance. Rather than searching for improvements through arbitrary modifications, each experiment isolated a single design choice—including network depth, filter count, classification threshold, and dropout—to better understand its contribution to the model's behaviour.

The depth experiments demonstrated that the original architecture already provides an appropriate level of representational capacity for the dataset. Removing the deepest convolutional block resulted in a substantial performance degradation, indicating that the network was no longer capable of extracting sufficiently complex features. Conversely, adding an additional convolutional block increased the model complexity without producing any measurable improvement, suggesting that the original model had already reached the point where additional capacity no longer translated into better generalisation.

Reducing the number of filters proved to be the most successful architectural modification. Although the lighter model initially achieved a slightly lower accuracy, it reduced the training time by approximately 40–50% while maintaining almost identical classification performance. More importantly, further investigation revealed that the apparent decrease in performance was primarily caused by the default decision threshold rather than the architecture itself. Through threshold optimisation, the lighter model achieved its highest validation accuracy at a threshold of **0.65**, outperforming its default operating point and demonstrating that probability calibration can have a greater impact on classification performance than increasing network complexity.

The dropout experiments highlighted the importance of selecting regularisation techniques that match the capacity of the network. Because the lighter model already generalised well and exhibited little evidence of overfitting, reducing the final dropout rate was expected to allow the model to learn more discriminative features. Instead, performance deteriorated significantly, indicating that the original regularisation strength remained beneficial despite the reduced network size. Introducing an additional convolutional dropout layer also failed to improve the model, producing unstable validation behaviour and consistently lower accuracy. These experiments suggest that, for this dataset, the original regularisation strategy already provides an effective balance between learning capacity and generalisation.

Overall, the experiments indicate that **simplifying the architecture, rather than increasing its complexity, produced the most practical improvement**. The lighter model combined with a tuned classification threshold offers nearly identical predictive performance to the original baseline while requiring considerably less computational effort. Equally important, the systematic experimentation provided valuable insight into the relationship between network capacity, confidence calibration, and regularisation, illustrating that architectural modifications do not necessarily improve performance and should be evaluated alongside inference-time parameters such as the decision threshold.

This concludes the architectural exploration of the baseline CNN. The resulting lightweight model will serve as the foundation for **Part 3**, where the focus will shift from structural modifications to more advanced optimisation techniques. Potential challenges include identifying improvements that produce meaningful gains beyond the already strong baseline, avoiding overfitting on a relatively simple binary classification task, and distinguishing genuine improvements from normal training variability. Future work may investigate optimisation strategies such as learning rate scheduling, transfer learning, alternative optimisers, enhanced data augmentation, or more sophisticated CNN architectures, while continuing to evaluate changes using systematic ablation experiments.
