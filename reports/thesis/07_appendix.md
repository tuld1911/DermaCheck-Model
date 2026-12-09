# Appendix A Detailed Results of the Additional Experiments

This appendix gives the details of the additional experiments summarised in Section 4.2.8 (Table {@tab:additional}). They check whether common techniques would change the selection of the model; none of them is used in the application. All experiments use ConvNeXt-Tiny unless stated otherwise.

## A.1 Class-Imbalance Methods

**Methods.** The pipeline (class-balanced oversampling with focal loss) is compared with the main alternatives from the class-imbalance literature, all trained with the ConvNeXt-Tiny recipe and selected by validation macro-F1. At the data level: random oversampling to a minority-to-majority ratio of 1:1 or 1:2 (by sampling with $w_i = n_{y_i}^{-1}$ or $n_{y_i}^{-1/2}$) and random undersampling of every class to the size of the smallest. At the loss level, with natural sampling: cross-entropy weighted by inverse class frequency; the class-balanced loss [45], which weights class $c$ by $(1-\beta)/(1-\beta^{n_c})$ with $\beta = 0.9999$; the logit-adjusted loss [46], which adds $\tau \log \pi_c$ ($\pi_c$ the training prior, $\tau = 1$) to each logit during training; and deferred re-weighting [47], which switches on the class-balanced weights only from epoch 25, after the features have been learned. Synthetic oversampling with SMOTE [48] and ADASYN [49] is not applied to pixels, where interpolating two photographs does not produce a plausible image. Instead it is applied in feature space, following the decoupling approach of Kang et al. [50]: the backbone is frozen, each image is represented by its 768-dimensional pooled feature vector, and a logistic-regression classifier is re-trained with each resampling method (imbalanced-learn [51]), with resampling restricted to the training folds of a stratified five-fold cross-validation. Finally, because a resampling method mainly moves the decision boundary, two decision rules chosen on the validation set are evaluated on the probabilities of the selected model, without retraining: class weights on the predicted probabilities that maximise validation macro-F1, and a screening threshold — predict malignant when $\hat{p}_{\text{malignant}} \ge t$, with $t$ the largest threshold that reaches a validation malignant recall of 0.85.

**Results.** Table {@tab:imbalance} compares the methods. Because single-run differences are small, each method was trained with two random seeds (42 and 43) and the mean is reported; the significance of differences was assessed with a paired bootstrap (2,000 resamples) of the test images.

**Table {#tab:imbalance}: Class-imbalance methods for ConvNeXt-Tiny (mean of two seeds)**

| Method | Acc. | Macro-F1 | Recall benign / malig. / non-neo. | AP (mal.) | AUROC (mal.) | DDI AUROC |
|---|---|---|---|---|---|---|
| No handling (natural sampling, cross-entropy) | 0.837 | 0.726 | 0.49 / 0.69 / 0.93 | 0.781 | 0.931 | 0.577 |
| **Pipeline: oversampling 1:1 + focal loss** | 0.836 | 0.742 | 0.58 / 0.73 / 0.90 | 0.754 | 0.912 | 0.563 |
| Focal loss only | 0.839 | 0.743 | 0.57 / 0.72 / 0.91 | 0.770 | 0.925 | 0.613 |
| Oversampling 1:1 (cross-entropy) | 0.833 | 0.737 | 0.57 / 0.73 / 0.90 | 0.753 | 0.920 | 0.568 |
| Oversampling 1:2 (cross-entropy) | 0.839 | 0.745 | 0.57 / 0.73 / 0.91 | 0.769 | 0.929 | 0.600 |
| Undersampling 1:1 (cross-entropy) | 0.744 | 0.669 | 0.68 / 0.78 / 0.75 | 0.712 | 0.926 | 0.648 |
| Inverse-frequency class weights | 0.807 | 0.722 | 0.66 / 0.75 / 0.85 | 0.768 | 0.914 | 0.607 |
| Class-balanced loss [45] | 0.825 | 0.738 | 0.64 / 0.74 / 0.88 | 0.767 | 0.918 | 0.592 |
| Logit adjustment [46] | 0.816 | 0.723 | 0.61 / 0.73 / 0.87 | 0.773 | 0.925 | 0.586 |
| Deferred re-weighting [47] | 0.840 | 0.741 | 0.55 / 0.72 / 0.92 | 0.774 | 0.930 | 0.588 |

Handling the imbalance is necessary, but accuracy does not show it. Without any handling the accuracy is unchanged (0.837), while the benign recall falls to 0.49 and macro-F1 to 0.726; the pipeline improves macro-F1 over this baseline significantly (seed 42, 95% CI of the difference +0.003 to +0.045). No alternative, however, is better than the pipeline by more than the variation between seeds (about 0.01 macro-F1): focal loss alone, oversampling 1:2 and deferred re-weighting reach the same macro-F1 (0.741–0.745). Loss re-weighting (class weights, class-balanced loss, logit adjustment) raises the recall of the minority classes at the cost of accuracy and of malignant precision, and undersampling, which discards about 80% of the non-neoplastic images, loses nine points of accuracy. The malignancy AUROC stays within 0.91–0.93 for every method, and the average precision is highest without any handling: the methods learn similar rankings and differ mainly in where they place the decision boundary, as already observed for natural versus balanced sampling.

Feature-space resampling did not help either (Table {@tab:crt}). On the features of the backbone trained without handling, none of the resampled classifiers outperformed the plain logistic regression on the validation or test set, and SMOTE gave the same result at ratios 1:3, 1:2 and 1:1. The cross-validated macro-F1 on the training set is much higher than on validation (0.89–0.92 versus 0.69–0.71) because the backbone has already seen these training images, so the validation set, not training-set cross-validation, is the appropriate selection criterion here.

**Table {#tab:crt}: Classifier re-training on frozen features with resampling**

| Classifier | Val. macro-F1 | Test acc. | Test macro-F1 | Recall malig. | DDI AUROC |
|---|---|---|---|---|---|
| No resampling | 0.709 | 0.824 | 0.711 | 0.67 | 0.576 |
| Class weights | 0.705 | 0.814 | 0.701 | 0.67 | 0.576 |
| Random oversampling 1:1 | 0.709 | 0.813 | 0.701 | 0.67 | 0.572 |
| Random undersampling 1:1 | 0.693 | 0.785 | 0.687 | 0.72 | 0.557 |
| SMOTE 1:3 | 0.707 | 0.821 | 0.709 | 0.67 | 0.573 |
| SMOTE 1:2 | 0.703 | 0.817 | 0.704 | 0.67 | 0.572 |
| SMOTE 1:1 | 0.705 | 0.815 | 0.703 | 0.68 | 0.570 |
| ADASYN 1:1 | 0.691 | 0.807 | 0.694 | 0.68 | 0.569 |

Since the methods mainly shift the decision boundary, the same effect can be obtained without retraining by choosing the decision rule on the validation set (Table {@tab:threshold}). With the screening threshold ($t = 0.194$), the selected model misses 47 instead of 90 of the 338 malignant test lesions and detects 75% instead of 56% of the malignant lesions in DDI (60% instead of 40% on types V–VI), at the price of 264 instead of 99 false alarms. The AUROC is unchanged, so the choice between the two rules is a clinical one about the relative cost of a missed cancer and a false alarm.

**Table {#tab:threshold}: Decision rules chosen on the validation set**

| Decision rule | Acc. | Macro-F1 | Malig. recall / precision | Missed / false alarms (malig.) | DDI sens. / spec. | DDI sens. V–VI |
|---|---|---|---|---|---|---|
| Most probable class | 0.837 | 0.746 | 0.73 / 0.71 | 90 / 99 | 0.56 / 0.53 | 0.40 |
| Class weights maximising val. macro-F1 | 0.838 | 0.735 | 0.77 / 0.67 | 78 / 128 | 0.60 / 0.44 | 0.42 |
| Screening threshold (val. malig. recall ≥ 0.85) | 0.790 | 0.709 | 0.86 / 0.52 | 47 / 264 | 0.75 / 0.33 | 0.60 |

None of the methods resolves the external gap: the DDI AUROC remains between 0.56 and 0.65 and close to chance on types V–VI. The poor external performance is therefore caused mainly by the shift between data sources, not by class imbalance. The pipeline is kept unchanged, and the class-imbalance methods are reported as an ablation that supports its design.

## A.2 Methods for Improving Generalisation

**Methods.** The methods follow the protocol of Section 2.8.8: the checkpoint, the interpolation weight, the probe regularisation and the ensemble members are all chosen on the validation set.

- **Fine-grained labels.** Following Esteva et al. [1], the network is trained on the 114 individual diagnoses of Fitzpatrick17k instead of the three groups, and at inference the probabilities of the diagnoses in each group are summed to obtain the three-class output.
- **Skin-tone colour augmentation.** A light version of CIRCLe [32] without the generative model: each training image is shifted towards a lighter or darker skin tone in the CIE-Lab colour space (lightness change up to ±20 units with a matching change of the yellow–blue channel), and a consistency loss makes the features of the original and shifted images equal.
- **Colour constancy.** Shades of Gray [38] normalises the illuminant of every image (training and test) before the network.
- **Skin-tone disentanglement.** A FairDisCo-style [14] auxiliary branch that is trained so that the Fitzpatrick type cannot be predicted from the features (confusion loss), combined with a supervised contrastive loss. Mixup is switched off for this method, so a run without mixup is used as its control.
- **Weight averaging.** Stochastic weight averaging (SWA) [34] over epochs 20–32; a *uniform model soup* [35], which averages the weights of several fine-tuned runs that start from the same pre-trained model; and WiSE-FT [36] (Equation 2.14), for which the value of $\alpha$ among 0.25, 0.5, 0.6, 0.7, 0.8, 0.9 and 1 with the best validation macro-F1 is kept.
- **Ensembles.** The softmax outputs of models with different architectures (EfficientNet-B0, ResNet-50, EfficientNetV2-S, all trained with fine-grained labels, and a Swin-T transformer [29]) are averaged with equal weights [37]. The members were fixed before the external results were computed.
- **Foundation models.** Four pre-trained ViT encoders are used without fine-tuning: DINOv2-B and DINOv2-L [30], trained by self-supervision on 142 million natural images; MONET [31], a CLIP model trained on dermatology image–text pairs; and PanDerm-L [22], trained by self-supervision on about two million skin images. A logistic-regression classifier (linear probe) is trained on their features of the training set, either for the three groups or for the 114 diagnoses.
- **Other variations.** A higher input resolution (384 instead of 224), and a one-factor-at-a-time search around the recipe (phase-3 learning rate $5\times10^{-5}$ and $2\times10^{-4}$, focal $\gamma \in \{0, 1\}$, weight decay 0.01), each with two seeds; a setting replaces the recipe only if it improves validation macro-F1 by at least 0.01.

**Results.** Table {@tab:generalise} reports the results. The interval after each DDI AUROC is the 95% CI of its difference from the selected model (first row); an asterisk marks intervals that exclude zero. The second row, the same configuration trained with another seed, shows how much the results vary by chance alone.

**Table {#tab:generalise}: Methods for improving generalisation (ConvNeXt-Tiny unless stated)**

| Method | Acc. | Macro-F1 | AUROC (mal.) | DDI AUROC (95% CI of difference) | DDI AUROC V–VI | PAD AUROC |
|---|---|---|---|---|---|---|
| *Single models* | | | | | | |
| Selected model (Table {@tab:indomain}) | 0.837 | 0.746 | 0.914 | 0.558 | 0.502 | 0.690 |
| Same recipe, seed 43 | 0.834 | 0.737 | 0.910 | 0.568 (−0.016…+0.036) | 0.469 | 0.703 |
| Fine-grained labels (114 → 3) | 0.858 | 0.760 | 0.953 | 0.566 (−0.032…+0.047) | 0.513 | 0.708 |
| Skin-tone colour augmentation | 0.843 | 0.746 | 0.916 | 0.578 (−0.010…+0.048) | 0.505 | 0.682 |
| Fine-grained labels + colour augmentation | 0.866 | 0.770 | 0.953 | 0.589 (−0.008…+0.070) | 0.520 | 0.674 |
| Shades of Gray [38] | 0.832 | 0.738 | 0.918 | 0.569 (−0.015…+0.034) | 0.530 | 0.697 |
| Without mixup (control for the next row) | 0.815 | 0.718 | 0.899 | 0.576 (−0.007…+0.043) | 0.524 | 0.686 |
| Skin-tone disentanglement (FairDisCo-style) | 0.827 | 0.725 | 0.915 | 0.547 (−0.038…+0.016) | 0.477 | 0.674 |
| Phase-3 learning rate 2e-4 (mean of 2 seeds) | 0.841 | 0.743 | 0.902 | 0.519 | – | 0.693 |
| Input resolution 384 | 0.837 | 0.742 | 0.915 | 0.590 (−0.001…+0.063) | 0.564 | 0.658 |
| SWA, epochs 20–32 [34] | 0.829 | 0.743 | 0.916 | 0.563 (−0.002…+0.011) | 0.504 | 0.690 |
| WiSE-FT, α = 0.7 chosen on validation [36] | 0.841 | 0.747 | 0.928 | 0.610 (+0.031…+0.070)\* | 0.514 | 0.733 |
| Swin-T [29], fine-grained labels | 0.846 | 0.756 | 0.947 | 0.600 (−0.002…+0.084) | 0.494 | 0.726 |
| *Weight averaging and ensembles* | | | | | | |
| Uniform soup of 6 three-class runs [35] | 0.838 | 0.738 | 0.938 | 0.603 (+0.023…+0.067)\* | 0.521 | 0.715 |
| Uniform soup of 6 fine-label runs | 0.856 | 0.770 | 0.951 | 0.615 (+0.017…+0.095)\* | 0.571 | 0.716 |
| Fine-label soup + EfficientNet-B0, ResNet-50, EfficientNetV2-S | 0.854 | 0.768 | 0.949 | 0.639 (+0.041…+0.119)\* | 0.575\* | 0.751 |
| … + Swin-T | 0.861 | 0.778 | 0.952 | 0.634 (+0.039…+0.115)\* | 0.553 | 0.755 |
| … + PanDerm-L probe instead of Swin-T (added afterwards) | **0.874** | **0.791** | 0.957 | 0.633 (+0.035…+0.112)\* | 0.572\* | **0.755** |
| *Foundation models, linear probe chosen on validation* | | | | | | |
| DINOv2-B [30], 114 diagnoses | 0.835 | 0.715 | 0.930 | 0.559 (−0.062…+0.062) | 0.503 | 0.728 |
| DINOv2-L [30], 114 diagnoses | 0.847 | 0.731 | 0.938 | 0.487 (−0.118…−0.024)\* | 0.402 | 0.679 |
| MONET [31], 114 diagnoses | 0.849 | 0.743 | 0.948 | 0.544 (−0.061…+0.033) | 0.457 | 0.728 |
| PanDerm-L [22], 114 diagnoses | 0.868 | 0.778 | **0.960** | 0.576 (−0.032…+0.067) | 0.562 | 0.677 |
| PanDerm-L, 3 classes (not chosen on validation) | 0.759 | 0.680 | 0.929 | **0.668 (+0.065…+0.157)\*** | 0.547 | 0.666 |

In-domain, the most effective single change is training on fine-grained labels. It raises the accuracy from 0.837 to 0.858 and the malignant AUROC from 0.914 to 0.953, and together with colour augmentation it reaches 0.866 accuracy and 0.770 macro-F1. The gain is stable across random seeds: three seeds reach 0.842–0.863 with fine-grained labels alone and 0.859–0.866 with colour augmentation added. The 114 diagnoses give the network a more detailed signal than the three broad groups, which mix visually very different diseases.

On DDI, however, no change to the training of a single model is clearly better than chance. The intervals of fine-grained labels, colour augmentation, Shades of Gray and skin-tone disentanglement all include zero, and none of these methods raises the AUROC on types V–VI above 0.53. The seeds show why single runs cannot be trusted here: three seeds of the fine-label model have similar in-domain results (accuracy 0.842–0.863) but DDI AUROCs of 0.566, 0.568 and 0.648. Only methods that *average* models improve DDI consistently. WiSE-FT keeps the in-domain results (0.841 / 0.747) while raising the DDI AUROC to 0.610 and the PAD-UFES-20 AUROC to 0.733, at no extra cost at inference time, because the result is still one ConvNeXt-Tiny. Model soups reach 0.603–0.615, and averaging the predictions of different architectures reaches 0.634–0.639 on DDI and 0.75–0.76 on PAD-UFES-20. Even the best ensembles, however, stay below 0.58 on types V–VI and below 0.64 overall, far from their in-domain AUROC of 0.95.

The foundation models used without fine-tuning are not better in general. The DINOv2 models, pre-trained on natural images, are below the fine-tuned ConvNeXt-Tiny, and DINOv2-L is significantly worse on DDI. PanDerm-L, pre-trained on skin images, gives the best single in-domain AUROC (0.960) with only a linear classifier, but it is about eleven times larger than ConvNeXt-Tiny and does not improve DDI. Its three-class probe has the highest DDI AUROC of all methods (0.668), but its validation macro-F1 is lower (0.670 versus 0.783), so a selection based on validation data does not choose it. The PanDerm-L ensemble was added after the planned ensembles had been evaluated, so it is reported as exploratory.

This mismatch between validation and external results occurs repeatedly. The hyperparameter search chose a phase-3 learning rate of $2\times10^{-4}$ on validation (+0.015 macro-F1), but the test results were tied and the DDI AUROC fell to 0.519 for both seeds, so the original recipe was kept. For WiSE-FT, validation chose α = 0.7, whereas α = 0.5 would give a higher DDI AUROC (0.631) at a lower in-domain accuracy. The conclusion is that in-domain validation cannot predict external performance, which is why the external datasets are kept strictly for testing and why results on them are reported for every method.
