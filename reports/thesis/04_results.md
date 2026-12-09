# Chapter 4 Results and Evaluation

## 4.1 Training Results

Figure {@fig:curves} shows the validation curves of the four models trained with class-balanced sampling. The three phases are visible: accuracy changes little while only the head is trained, rises once the last stages are unfrozen, and improves steadily during full fine-tuning. ConvNeXt-Tiny is ahead from the second phase onwards. ResNet-50 plateaus at a much lower level, and EfficientNetV2-S fluctuates more from epoch to epoch. The best validation macro-F1 was reached at epoch 26 (EfficientNet-B0), 24 (ResNet-50), 30 (ConvNeXt-Tiny) and 20 (EfficientNetV2-S); early stopping ended the EfficientNetV2-S run at epoch 28, while the other runs used the full 32 epochs.

<!-- FIGURE: fig_curves_fitz3.png | {#fig:curves} Validation accuracy and macro-F1 during training (balanced sampling) || Dotted lines separate the three fine-tuning phases. -->

## 4.2 Evaluation of the Models

The evaluation follows the order of the methodology. The four models are first compared on the in-domain test set under the two sampling strategies and with published results, and the best model is selected. The selected model is then checked across skin types and on the two external datasets. Finally, a set of additional experiments tests whether common techniques would change the selection.

### 4.2.1 Comparison of the Four Models

Table {@tab:indomain} compares the four backbones trained with class-balanced sampling on the 2,280 test images of Fitzpatrick17k-C. Accuracy, macro-F1 and per-class recall use the predicted class; AUROC uses $\hat{p}_{\text{malignant}}$ for the task "malignant versus the rest".

**Table {#tab:indomain}: In-domain results on the Fitzpatrick17k-C test set (balanced sampling)**

| Model | Params | Input | Train time | Acc. | Macro-F1 | AUROC (mal.) | Recall benign | Recall malig. | Recall non-neo. |
|---|---|---|---|---|---|---|---|---|---|
| EfficientNet-B0 | 4.0M | 256 | 9.3 min | 0.755 | 0.670 | **0.922** | **0.66** | 0.72 | 0.78 |
| ResNet-50 | 23.5M | 224 | 11.8 min | 0.677 | 0.607 | 0.908 | 0.64 | **0.79** | 0.66 |
| **ConvNeXt-Tiny** | 27.8M | 224 | 15.0 min | **0.837** | **0.746** | 0.914 | 0.59 | 0.73 | **0.90** |
| EfficientNetV2-S | 20.2M | 300 | 19.8 min | 0.786 | 0.696 | 0.914 | 0.61 | 0.72 | 0.83 |

ConvNeXt-Tiny achieves the highest accuracy (83.7%, 95% bootstrap CI 82.2–85.2%) and macro-F1 (0.746, CI 0.722–0.768) and is the only model above the 80% accuracy target with class-balanced sampling. All four models separate malignant from non-malignant lesions well within the dataset (AUROC 0.908–0.922), so the differences in accuracy come mainly from the majority non-neoplastic class: ResNet-50 recognises only 66% of non-neoplastic images, because balanced sampling pushes it to predict the minority classes more often (its malignant precision is only 0.48). ConvNeXt-Tiny keeps a non-neoplastic recall of 90% while detecting 73% of malignant lesions. Benign lesions are the hardest class for every model (recall 0.59–0.66); they are most often confused with non-neoplastic conditions, as the confusion matrix in Figure {@fig:cm} shows.

<!-- FIGURE: fig_cm_fitz3_convnext_tiny.png | {#fig:cm} Confusion matrix of ConvNeXt-Tiny on the Fitzpatrick17k-C test set || Counts and row-normalised percentages. -->

### 4.2.2 Effect of the Sampling Strategy

Each backbone was also trained with natural sampling and checkpoint selection by validation accuracy. Table {@tab:sampling} compares the two strategies on the in-domain test set and on DDI.

**Table {#tab:sampling}: Class-balanced (B) versus natural (N) sampling**

| Model | Sampling | Acc. | Macro-F1 | AUROC (mal.) | Recall benign | Recall malig. | Recall non-neo. | DDI AUROC | DDI sens. I–II | DDI sens. V–VI |
|---|---|---|---|---|---|---|---|---|---|---|
| EfficientNet-B0 | B | 0.755 | 0.670 | 0.922 | 0.66 | 0.72 | 0.78 | 0.638 | 0.82 | 0.52 |
| | N | 0.830 | 0.710 | 0.910 | 0.45 | 0.65 | 0.94 | 0.607 | 0.73 | 0.35 |
| ResNet-50 | B | 0.677 | 0.607 | 0.908 | 0.64 | 0.79 | 0.66 | 0.621 | 0.86 | 0.56 |
| | N | 0.811 | 0.662 | 0.909 | 0.33 | 0.65 | 0.93 | 0.647 | 0.61 | 0.33 |
| **ConvNeXt-Tiny** | **B** | **0.837** | **0.746** | 0.914 | 0.59 | **0.73** | 0.90 | 0.558 | 0.57 | 0.40 |
| | N | 0.840 | 0.717 | 0.929 | 0.41 | 0.67 | 0.95 | 0.604 | 0.63 | 0.38 |
| EfficientNetV2-S | B | 0.786 | 0.696 | 0.914 | 0.61 | 0.72 | 0.83 | 0.586 | 0.78 | 0.38 |
| | N | **0.843** | 0.726 | 0.915 | 0.46 | 0.65 | 0.95 | 0.615 | 0.69 | 0.21 |

Natural sampling raises accuracy for every model — all four exceed 80%, with EfficientNetV2-S reaching the highest value (84.3%) — because the models predict the majority non-neoplastic class more often (recall 0.93–0.95). The gain comes at the cost of the minority classes: benign recall falls to 0.33–0.46 and malignant recall to 0.65–0.67, so roughly one in three malignant lesions is missed. The in-domain AUROC for malignancy barely changes (0.908–0.929), which shows that the two strategies learn similar rankings of the images and differ mainly in their decision threshold. On DDI, natural sampling slightly increases the AUROC for three of the four models but lowers the sensitivity on types V–VI for every model, to as little as 0.21 for EfficientNetV2-S. Choosing a model by overall accuracy alone would therefore select a model that misses most malignant lesions on the darkest skin.

### 4.2.3 Comparison with Published Results

Table {@tab:published} places the selected model next to published results on clinical images with the same three-class task.

**Table {#tab:published}: Comparison with published results on the three-class task**

| Study | Model | Data | Test set | Accuracy |
|---|---|---|---|---|
| Esteva et al. (2017) [1] | Inception-v3 | 129,450 clinical images (private) | Own split | 72.1% |
| Groh et al. (2021) [11] | VGG-16 | Fitzpatrick17k | Original split | 62.4% |
| FairDisCo (2022) [14] | ResNet-18 | Fitzpatrick17k | Original split (with leakage [10]) | 85.8% |
| **This study** | **ConvNeXt-Tiny** | **Fitzpatrick17k-C** | **Cleaned, leakage-free split** | **83.7%** |

The selected model is clearly above the baselines of Esteva et al. and of the dataset's authors. It is below the 85–88% reported by fairness methods on the original Fitzpatrick17k [14], [16], [17], but these results are not directly comparable: they were obtained on the original dataset, whose test partition contained duplicates of training images [10], whereas the result here uses the cleaned data and is therefore a more realistic estimate. The comparison shows that the selected model reaches a level consistent with the literature; it is not a claim of superiority.

### 4.2.4 Model Selection

For a screening application, missing a malignant lesion is more harmful than a false alarm. ConvNeXt-Tiny trained with class-balanced sampling is therefore selected for the application: it exceeds the 80% accuracy target (83.7%, only 0.6 points below the most accurate run), has the highest macro-F1 (0.746), and has the highest malignant recall of all runs above 80% accuracy (0.73). It is also fast enough for interactive use (Section 4.3.4). EfficientNet-B0 remains an attractive alternative when the cost of inference matters (4.0M parameters), but it is below the accuracy target with class-balanced sampling, and under natural sampling its sensitivity on dark skin is lower.

### 4.2.5 Checking the Selected Model Across Skin Types

Before deployment, the selected model is checked on the questions that in-domain accuracy does not answer: whether it works equally well for all skin types, and whether it works on images from other sources. The other three models are reported alongside it for reference. Table {@tab:fairin} reports the accuracy for each Fitzpatrick skin type in the test set, together with the fairness metrics of Section 2.8.7 (images with an unknown skin type are excluded).

**Table {#tab:fairin}: Accuracy by skin type and fairness metrics on Fitzpatrick17k-C**

| Model | I (n=456) | II (n=739) | III (n=430) | IV (n=356) | V (n=161) | VI (n=77) | PQD ↑ | DPM ↑ | EOM ↑ | NAR ↓ |
|---|---|---|---|---|---|---|---|---|---|---|
| EfficientNet-B0 | 0.737 | 0.744 | 0.749 | 0.781 | 0.770 | 0.844 | 0.873 | 0.518 | 0.599 | 0.139 |
| ResNet-50 | 0.671 | 0.675 | 0.658 | 0.688 | 0.689 | 0.766 | 0.859 | 0.609 | **0.796** | 0.156 |
| **ConvNeXt-Tiny** | 0.840 | 0.815 | 0.826 | 0.874 | 0.882 | 0.857 | 0.924 | 0.595 | 0.684 | 0.079 |
| EfficientNetV2-S | 0.794 | 0.778 | 0.777 | 0.801 | 0.826 | 0.766 | **0.928** | **0.615** | 0.712 | **0.076** |

Within the dataset, accuracy does not decrease for darker skin; types V and VI are often classified as accurately as, or more accurately than, types I–III. ConvNeXt-Tiny and EfficientNetV2-S have the most uniform accuracy (PQD 0.92–0.93, NAR below 0.08). This pattern agrees with earlier observations on Fitzpatrick17k that per-type accuracy shows no systematic trend [14], but it should not be read as evidence of fairness. The class mix differs between skin types: the share of non-neoplastic images, the easiest class, rises from about 70% for types I–III to 79% for type V and 82% for type VI (Figure {@fig:distribution}), so per-type accuracy partly reflects the class mix. The darkest groups are also small — the type VI test set contains only 5 malignant and 9 benign images. The recall-based EOM, which compares the detection rate of each class across skin types, is clearly below 1 for every model (0.60–0.80), showing that the true-positive rate of at least one class varies substantially between skin types. A dataset with balanced skin types and verified labels is needed to measure fairness reliably, which motivates the external evaluation below.

### 4.2.6 Checking the Selected Model on External Data

Table {@tab:extall} reports the binary malignant-versus-non-malignant performance on DDI and PAD-UFES-20, which none of the models saw during training. Sensitivity and specificity use the predicted class (malignant if it is the most probable of the three classes); AUROC uses $\hat{p}_{\text{malignant}}$.

**Table {#tab:extall}: External evaluation on DDI and PAD-UFES-20 (balanced sampling)**

| Model | DDI AUROC | DDI sens. | DDI spec. | PAD AUROC | PAD sens. | PAD spec. | PAD AUROC excl. AK |
|---|---|---|---|---|---|---|---|
| EfficientNet-B0 | **0.638** | 0.702 | 0.491 | 0.679 | 0.855 | 0.375 | 0.736 |
| ResNet-50 | 0.621 | **0.778** | 0.363 | **0.719** | **0.887** | 0.366 | **0.768** |
| **ConvNeXt-Tiny** | 0.558 | 0.556 | **0.528** | 0.690 | 0.676 | **0.618** | 0.652 |
| EfficientNetV2-S | 0.586 | 0.626 | 0.493 | 0.680 | 0.756 | 0.496 | 0.730 |

The drop from in-domain to external performance is large for every model. The AUROC for detecting malignancy falls from 0.91–0.92 on Fitzpatrick17k-C to 0.56–0.64 on DDI and 0.68–0.72 on PAD-UFES-20. For the selected ConvNeXt-Tiny, the AUROC falls from 0.914 (CI 0.891–0.933) to 0.558 (CI 0.508–0.608) on DDI and 0.690 (CI 0.669–0.711) on PAD-UFES-20. The size of the drop on DDI matches the 27–36% loss that Daneshjou et al. reported for published dermatology models on the same dataset [9], and the DDI AUROC of the models here (0.56–0.64) lies in the same range as theirs (about 0.56–0.67). The ranking of the models also changes: ConvNeXt-Tiny, the best model in-domain, has the lowest AUROC on DDI, whereas EfficientNet-B0 and ResNet-50, the weakest in-domain, transfer best. In-domain accuracy therefore does not predict robustness to a new data source.

On PAD-UFES-20, all models have high sensitivity but low specificity. Part of this is a difference in label definitions rather than in model behaviour: Fitzpatrick17k labels actinic keratosis as malignant (142 training images), whereas the cancer/non-cancer grouping of PAD-UFES-20 treats it as non-cancerous, and 730 of its images are actinic keratoses. The models classify 36–74% of these lesions as malignant, consistently with their training labels. When actinic keratoses are excluded (last column), the AUROC rises to 0.73–0.77 for three of the four models, but it falls for ConvNeXt-Tiny, so the label mismatch explains only part of the gap.

Table {@tab:extddi} and Figure {@fig:ddi} break down the DDI results by skin-type group, which in DDI are balanced and biopsy-confirmed.

**Table {#tab:extddi}: DDI performance by skin-type group (balanced sampling)**

| Model | AUROC I–II | AUROC III–IV | AUROC V–VI | Sens. I–II | Sens. III–IV | Sens. V–VI |
|---|---|---|---|---|---|---|
| EfficientNet-B0 | 0.685 | 0.666 | **0.565** | 0.82 | 0.74 | **0.52** |
| ResNet-50 | 0.682 | 0.665 | **0.487** | 0.86 | 0.86 | **0.56** |
| **ConvNeXt-Tiny** | 0.564 | 0.585 | **0.502** | 0.57 | 0.65 | **0.40** |
| EfficientNetV2-S | 0.633 | 0.637 | **0.475** | 0.78 | 0.69 | **0.38** |

<!-- FIGURE: fig_ddi_by_tone_fitz3.png | {#fig:ddi} AUROC and malignant sensitivity on DDI by skin-type group || AUROC (left) and malignant sensitivity (right) of the four models; the dashed line marks chance level. -->

Every model performs worst on the darkest skin types. On types V–VI the AUROC is 0.48–0.57, close to chance, compared with 0.56–0.69 on types I–II. The sensitivity gap is larger still: EfficientNetV2-S detects 78% of malignant lesions on types I–II but only 38% on types V–VI, and ResNet-50 86% versus 56%. A malignant lesion on dark skin is therefore substantially more likely to be missed. This bias is not visible in the in-domain evaluation (Table {@tab:fairin}) and only appears on the balanced, biopsy-confirmed DDI dataset, which supports the recommendation of routine external auditing [8]. ConvNeXt-Tiny has the smallest difference between groups (AUROC gap 0.08) but only because its performance is low for all groups. On PAD-UFES-20, which contains almost no images of types V–VI, the AUROC is similar for types I–II (0.61–0.68) and III–IV (0.60–0.63). Figure {@fig:roc} shows the ROC curves of ConvNeXt-Tiny on both external datasets.

<!-- FIGURE: fig_roc_fitz3_convnext_tiny.png | {#fig:roc} ROC curves of ConvNeXt-Tiny on DDI and PAD-UFES-20 || Overall and by skin-type group; groups with fewer than 20 images are omitted. -->

### 4.2.7 Visual Explanation

Figure {@fig:gradcam} shows Grad-CAM maps of ConvNeXt-Tiny for test images of Fitzpatrick17k-C, produced by the same code that the application uses: six correct predictions covering different skin types, and two errors. In several cases the regions with the highest activation lie on the lesion (for example the basal cell carcinoma on type III skin). In many others, however, the map highlights surrounding skin, the edges of the image or anatomical context — the shoulders and armpits for the fixed drug eruption, the border of the arm for naevus comedonicus — rather than the lesion itself. For the missed squamous cell carcinoma, the model attends to the margin of the photograph instead of the ulcer.

<!-- FIGURE: fig_gradcam.png | {#fig:gradcam} Grad-CAM explanations of ConvNeXt-Tiny on test images || Input (top) and heat map for the predicted class (bottom); ✓ correct, ✗ incorrect. Images from Fitzpatrick17k-C [10], [11]. -->

This suggests that the model partly relies on contextual cues — body site, framing and background typical of the atlas photographs — that are correlated with the labels in Fitzpatrick17k but do not transfer to other sources. Such "shortcut" features are a plausible explanation for the sharp drop on DDI and PAD-UFES-20. Grad-CAM must be interpreted with care: the last feature map of ConvNeXt-Tiny is only 7×7, so the maps are coarse, and they show where the evidence is located rather than why the model decided. In the application, the heat map is therefore presented as an approximate explanation, together with an explicit statement that it is not a confirmed lesion location.

### 4.2.8 Additional Experiments

Three groups of additional experiments, described in Section 2.8.8, test whether the selection would change: other methods for class imbalance, methods intended to improve generalisation, and other models. Table {@tab:additional} summarises the main results; the full tables with confidence intervals are given in Appendix A.

**Table {#tab:additional}: Summary of the additional experiments (ConvNeXt-Tiny unless stated)**

| Variant | Acc. | Macro-F1 | AUROC (mal.) | DDI AUROC | PAD AUROC |
|---|---|---|---|---|---|
| **Selected model** | **0.837** | **0.746** | 0.914 | 0.558 | 0.690 |
| Same recipe, seed 43 | 0.834 | 0.737 | 0.910 | 0.568 | 0.703 |
| *Class imbalance (mean of two seeds)* | | | | | |
| Pipeline: oversampling 1:1 + focal loss | 0.836 | 0.742 | 0.912 | 0.563 | – |
| No handling (natural sampling, cross-entropy) | 0.837 | 0.726 | 0.931 | 0.577 | – |
| Focal loss only | 0.839 | 0.743 | 0.925 | 0.613 | – |
| Oversampling 1:2 | 0.839 | 0.745 | 0.929 | 0.600 | – |
| Class-balanced loss [45] | 0.825 | 0.738 | 0.918 | 0.592 | – |
| Undersampling 1:1 | 0.744 | 0.669 | 0.926 | 0.648 | – |
| *Training data and augmentation* | | | | | |
| Fine-grained labels (114 → 3) | 0.858 | 0.760 | 0.953 | 0.566 | 0.708 |
| Fine-grained labels + skin-tone colour augmentation | 0.866 | 0.770 | 0.953 | 0.589 | 0.674 |
| Shades of Gray colour constancy [38] | 0.832 | 0.738 | 0.918 | 0.569 | 0.697 |
| Skin-tone disentanglement (FairDisCo-style) | 0.827 | 0.725 | 0.915 | 0.547 | 0.674 |
| Input resolution 384 | 0.837 | 0.742 | 0.915 | 0.590 | 0.658 |
| *Weight averaging, ensembles and other models* | | | | | |
| SWA [34] | 0.829 | 0.743 | 0.916 | 0.563 | 0.690 |
| WiSE-FT, α = 0.7 [36] | 0.841 | 0.747 | 0.928 | 0.610\* | 0.733 |
| Uniform soup of 6 fine-label runs [35] | 0.856 | 0.770 | 0.951 | 0.615\* | 0.716 |
| Ensemble: fine-label soup + EfficientNet-B0, ResNet-50, EfficientNetV2-S | 0.854 | 0.768 | 0.949 | 0.639\* | 0.751 |
| Swin-T [29], fine-grained labels | 0.846 | 0.756 | 0.947 | 0.600 | 0.726 |
| PanDerm-L [22] foundation model, linear probe | 0.868 | 0.778 | **0.960** | 0.576 | 0.677 |

Test sets: Fitzpatrick17k-C (accuracy, macro-F1, AUROC), DDI and PAD-UFES-20 (AUROC). \* The 95% CI of the DDI difference from the selected model excludes zero.

**Class imbalance.** Handling the imbalance improves macro-F1 significantly, but no alternative is better than the pipeline by more than the variation between two seeds (about 0.01). Moving the decision threshold has a similar effect without retraining. A screening threshold of 0.194, chosen on the validation set, reduces the missed malignant lesions in the test set from 90 to 47 of 338 but increases the false alarms from 99 to 264. The application follows the same idea: its medium-risk level starts at $\hat{p}_{\text{malignant}} = 0.2$ (Equation 3.1), so such lesions are still flagged for examination.

**Generalisation and other models.** Fine-grained labels and the PanDerm-L foundation model improve the in-domain results, but neither closes the external gap. On DDI, changing how a single model is trained brings no gain beyond the variation between random seeds. Among the variants in the table, only those that average models (WiSE-FT, model soups and ensembles) raise the DDI AUROC significantly, to 0.61–0.64. Even these remain far below their in-domain AUROC and below 0.58 on types V–VI. Choices made on validation data also do not predict the external results, so the external datasets must be kept for testing only.

These experiments therefore do not change the selection. The improvements are small compared with the external gap, the ensembles need four to five forward passes per image, and the DDI AUROC of every variant stays between 0.49 and 0.67, against 0.90–0.96 in-domain. The application keeps the selected single model; WiSE-FT, which improves the external AUROC at no extra inference cost, is a candidate for the next model version (Chapter 5).

### 4.2.9 Conclusion

Of the four backbones, ConvNeXt-Tiny trained with class-balanced sampling gives the best in-domain results and the best balance between accuracy and sensitivity to malignant lesions, and it is selected for the application. Its accuracy of 83.7% on the cleaned Fitzpatrick17k-C exceeds the 80% target and is consistent with published results. The check on external data shows that these in-domain results overstate how well the model would work on new images, particularly for patients with dark skin, and the additional experiments show that common techniques do not remove this gap. This finding shapes the design of the application in Chapter 3, which communicates uncertainty and the model's weaker performance on darker skin instead of presenting a single confident answer.

## 4.3 Evaluation of the Application

This section evaluates the application as a whole: whether it satisfies the functional requirements of Section 3.1.5, how its results are presented to users, and how fast it responds. Its limitations are discussed in Section 4.5.

### 4.3.1 Experimental Setup

The inference server was run in two configurations: on the GPU workstation used for training (NVIDIA RTX 4060, CUDA), which represents a deployment server, and on a laptop with an Apple-silicon GPU (MPS backend), which was used during development. The web application was served by the same FastAPI process from its production build. The server was also run as the container of Section 3.9 (CPU only, Podman virtual machine with 5 virtual CPUs on the same laptop). The mobile application was installed on an iPhone as a native build (Section 3.9) and was also run with Expo; the screenshots of the mobile application were taken from the web build of the same code base in a phone-sized viewport. Test images were taken from the Fitzpatrick17k-C test set and, for the screenshots, from PAD-UFES-20, which the model never saw during training. Images from DDI were used only for local testing and are not reproduced, because the DDI licence does not allow redistribution. Table {@tab:testdata} summarises the data used to test the application.

**Table {#tab:testdata}: Data used to test the application**

| Source | Type of image | Use in the tests |
|---|---|---|
| Fitzpatrick17k-C test set [10] | Clinical photographs from dermatology atlases, three categories | Functional tests of classification and Grad-CAM (T3–T5); Grad-CAM examples |
| PAD-UFES-20 [12] | Smartphone photographs, cancers confirmed by biopsy | Example cases and screenshots (Table {@tab:cases}, Figures {@fig:web}–{@fig:mobile}) |
| DDI [9] | Biopsy-confirmed clinical photographs, dark skin | Out-of-distribution test (T6), run locally and not reproduced |
| Synthetic inputs | 64×64 uniform, very dark and over-exposed images; a text file, a corrupted image, a file over 10 MB | Image-quality warnings and input validation (T7, T8) |

### 4.3.2 Functional Testing

Table {@tab:apptests} lists the test cases derived from the functional requirements and their outcomes.

**Table {#tab:apptests}: Functional test cases of the application**

| ID | Requirement | Test case | Expected result | Outcome |
|---|---|---|---|---|
| T1 | FR1 | Upload a JPEG photograph on the web (file chooser and drag-and-drop) | Image previewed, analysis available | Pass |
| T2 | FR1 | Choose a photo from the gallery on the mobile application | Image downscaled to ≤ 1280 px and previewed | Pass (web build) |
| T3 | FR2, FR3 | Analyse a malignant lesion (basal cell carcinoma) | Predicted *Malignant*, risk *High*, probabilities shown | Pass (malignant 0.81) |
| T4 | FR3 | Analyse a benign lesion and a non-neoplastic condition | Correct category, risk *Low* | Pass (0.67 and 0.78) |
| T5 | FR4 | Switch between the cropped input and the Grad-CAM overlay | Heat map overlaid on the same crop, with an explanatory caption | Pass |
| T6 | FR5 | Analyse an out-of-distribution image (DDI melanoma in situ, dark skin) | Low confidence flagged, warning shown | Pass (malignant 0.43 → risk *Medium*, "uncertain") |
| T7 | FR5 | Upload a 64×64 uniform image, a very dark image and an over-exposed image | Image-quality warnings and the uncertainty flag | Pass (all three flagged) |
| T8 | — | Upload a text file / a corrupted image / a file > 10 MB | HTTP 415 / 400 / 413 with a clear message | Pass |
| T9 | — | Mobile application configured with an unreachable server address; analyse an image | Connection status and an explicit error message instead of failing silently | Pass |
| T10 | FR6 | Open "About the model" | Architecture, test metrics, accuracy by skin type and external sensitivity by skin type | Pass |
| T11 | FR7 | Any result | Disclaimer that the result is not a diagnosis | Pass |
| T12 | FR8 | Automated account suite (18 checks): register, duplicate name, wrong password, result saved only with a token, user B cannot read or delete user A's results, delete one and all, sign-out invalidates the token | All checks pass | Pass (18/18, native and container) |
| T13 | FR9 | Automated MLOps suite (19 checks): version in health, model, prediction and history; registry listed without server paths; monitoring refused without a token (401) and for non-operators (403); prediction log counts; drift logic on synthetic logs (stable, alert, too few predictions, no reference) | All checks pass | Pass (19/19, native and container) |
| T14 | Operability | Start with a checkpoint whose checksum differs from the registry; start with `MODEL_VERSION` set to an archived version; restart the container | Start refused; archived version served; accounts, history and log preserved | Pass |

All test cases passed. Tests T12 and T13 are automated scripts that run against a live server (`scripts/test_accounts_api.py` and `scripts/test_mlops_api.py`) and were executed against both the native server and the container; the other cases were performed manually. Test T6 illustrates the purpose of the reliability safeguard: on a dark-skin image from an external dataset, the model leaned towards the correct answer but with low confidence, and the application reported a medium risk together with an explicit warning instead of a confident but unreliable verdict.

### 4.3.3 Results in the User Interface

Figure {@fig:web} shows the web application on a wide screen after analysing a biopsy-confirmed basal cell carcinoma from PAD-UFES-20. The left page lists the user's checks by day, each with its page number, time, confidence and a small risk stamp; the second entry, a benign naevus predicted with only 57% confidence, carries the annotation "uncertain". The right page shows the slip of the selected check: the date, time and model version, the conclusion *Malignant* with a confidence of 72.0%, the stamp *High risk* with the advice to see a dermatologist soon, the probability of each category, and the Grad-CAM view, whose strongest activation lies on the lesion. Below the probabilities, the block "What to know about this result" reminds the user that the model detected only 39.6% of malignant lesions on skin types V–VI in DDI.

<!-- FIGURE: fig_web_result.png | {#fig:web} Web application: history and result slip || Wide screen: history grouped by day (left) and the result slip of a basal cell carcinoma from PAD-UFES-20, with risk stamp, class probabilities, limitations and Grad-CAM (right). -->

The "About the model" page (Figure {@fig:webabout}) reports the architecture, the version and checksum of the served model, the test accuracy and macro-F1, and two views of fairness. The first is the in-domain accuracy for each Fitzpatrick type, drawn as bars in the six skin-tone colours. The second is the malignant-detection sensitivity on the external datasets for each skin-type group. The panel states explicitly that the in-domain bars look even partly because of the class mix, and that sensitivity on types V–VI is markedly lower (39.6% on DDI compared with 57.1% on types I–II), so users with darker skin are advised all the more to consult a doctor. Presenting this information follows the transparency recommendation of the meta-analysis [8].

<!-- FIGURE: fig_web_about.png | {#fig:webabout} "About the model" page of the web application || Served model and test metrics, in-domain accuracy by skin type (left) and external sensitivity by skin-type group (right). -->

Figure {@fig:mobile} shows the mobile application: the history tab with the docked "Check a skin area" button, the bottom sheet for choosing the photo source, and the result slip, which mirrors the web report.

<!-- FIGURE: fig_mobile.png | {#fig:mobile} Mobile application: history, photo source and result slip || History (left), choice of photo source (middle) and result slip with risk stamp and probabilities (right). -->

**Example cases.** Table {@tab:cases} lists seven images analysed through the application with the production model, one for each type of result that a user can receive. The images come from the test sets, so the model had not seen them during training; the PAD-UFES-20 images are external data.

**Table {#tab:cases}: Example cases analysed through the application**

| No. | True diagnosis | Source | Prediction (confidence) | $\hat{p}_{\text{malignant}}$ / risk | What the case shows |
|---|---|---|---|---|---|
| 1 | Melanoma (malignant, biopsy) | PAD-UFES-20 | Malignant (0.77) | 0.77 / High | Malignant lesion detected |
| 2 | Basal cell carcinoma (malignant, biopsy) | PAD-UFES-20 | Malignant (0.72) | 0.72 / High | Malignant lesion detected (Figure {@fig:web}) |
| 3 | Seborrheic keratosis (benign) | PAD-UFES-20 | Benign (0.70) | 0.24 / Medium | Correct, but still flagged for follow-up |
| 4 | Psoriasis (non-neoplastic) | Fitzpatrick17k-C | Non-neoplastic (0.78) | 0.11 / Low | Inflammatory condition, low risk |
| 5 | Eczema (non-neoplastic) | Fitzpatrick17k-C | Non-neoplastic (0.76) | 0.12 / Low | Inflammatory condition, low risk |
| 6 | Naevus (benign, biopsy) | PAD-UFES-20 | Benign (0.57) | 0.07 / Low | "Uncertain" warning shown |
| 7 | Naevus (benign, biopsy) | PAD-UFES-20 | **Malignant (0.79)** | 0.79 / High | False alarm — a limitation of the model |

These cases were chosen to illustrate each kind of output and do not represent the accuracy of the model. Out of the 24 candidate images from which they were chosen, all 8 Fitzpatrick17k-C images were classified correctly. Of the 16 PAD-UFES-20 images, however, 4 of the 8 benign lesions were reported as malignant and 3 of the 8 cancers were missed, in line with the external evaluation in Section 4.2.6. Case 7 is kept for this reason: it shows the user-facing consequence of the weaker performance on smartphone photographs, and why every slip reminds the user that the result is not a diagnosis.

### 4.3.4 Response Time

Table {@tab:latency} reports the inference time of the four models on the RTX 4060 (batch size 1, median of 60 runs after warm-up, model forward pass only), and Table {@tab:latencyserver} the end-to-end time measured inside the server for the selected model, from the uploaded bytes to the complete response — decoding, quality checks, preprocessing, three-view TTA and, optionally, Grad-CAM with its image encoding.

**Table {#tab:latency}: Model inference time on the RTX 4060 (batch size 1, median)**

| Model | Params | Input | Single pass | With TTA (3 views) |
|---|---|---|---|---|
| EfficientNet-B0 | 4.0M | 256 | 2.6 ms | 7.7 ms |
| ResNet-50 | 23.5M | 224 | 2.3 ms | 6.9 ms |
| ConvNeXt-Tiny | 27.8M | 224 | 2.7 ms | 8.1 ms |
| EfficientNetV2-S | 20.2M | 300 | 5.4 ms | 16.2 ms |

**Table {#tab:latencyserver}: End-to-end server processing time of ConvNeXt-Tiny**

| Device | Prediction only | Prediction + Grad-CAM |
|---|---|---|
| NVIDIA RTX 4060 (CUDA) | 10.8 ms / 21.7 ms | 22.6 ms / 34.6 ms |
| Apple silicon laptop (MPS) | 35.1 ms / 40.3 ms | 92.5 ms / 97.7 ms |
| Container, CPU only (same laptop) | 211.5 ms / 251.2 ms | 623.5 ms / 658.6 ms |

On a GPU, all four models need only a few milliseconds per image, so the choice between them for this application can be made on accuracy rather than on cost. ConvNeXt-Tiny with TTA takes about 8 ms; most of the end-to-end time is spent on image decoding, preprocessing and, when requested, the Grad-CAM backward pass and JPEG encoding of the heat maps. Even on a laptop without a dedicated GPU, a complete response with the explanation takes less than 0.1 s, well within the efficiency requirement of Section 3.1.6. The container, restricted to the CPU, is about seven times slower but still answers in about 0.6 s with the explanation, so the portable deployment also meets the requirement. For the user, the perceived waiting time is dominated by uploading the photograph over the network, which is why the mobile application downscales images before sending them.

### 4.3.5 Discussion

**Usability.** The workflow requires three actions — choose or take a photo, analyse, read — and works on both large and small screens; on narrow screens the layout switches to a single column without horizontal scrolling. All text is in Vietnamese, and numbers are given with their meaning (for example "Malignancy risk: High" rather than only a probability).

**Honesty of the output.** The application never presents a diagnosis. It always shows the probability distribution, flags uncertain predictions and poor images, describes Grad-CAM as an approximation, and exposes the model's weaker performance on darker skin. These safeguards follow directly from the evaluation in Section 4.2: because the model's performance drops on external data and on dark skin, the interface must not convey more certainty than the model has.

**Link between model comparison and the system.** The four models compared in Section 4.2 are all registered in the deployed system (Table {@tab:registry}), so the result of the comparison is not a one-off choice: another model can be served later, and every result records which model produced it.

**Contribution evaluation.** The application demonstrates that the model selected in Section 4.2.4 can be delivered as a complete, usable cross-platform tool — inference API, web and mobile clients, accounts and history, model versioning and monitoring — rather than remaining a script. Its distinguishing feature compared with existing applications (Section 2.5) is the transparency of its output: the same evaluation that measures the model's weaknesses is shown to its users.

**Potential applications.** With clinical validation, a system of this kind could serve as a first assessment for people who have no easy access to a dermatologist, as a teaching aid for medical students and general practitioners, or as a triage aid in teledermatology. In its current form it is a research prototype for demonstration and education.

**Summary.** The application meets all functional requirements in the test cases, answers in well under one second even without a GPU, and runs on the web and as a native iPhone application from one server. Its limitations are discussed in Section 4.5, and Chapter 5 outlines how they can be addressed.

## 4.4 Answers to the Research Questions

The study set out to answer three research questions; the findings for each are summarised below.

### 4.4.1 RQ1 — Best Model and Its Cost

Four established backbones were fine-tuned with the same transfer-learning recipe on Fitzpatrick17k-C, the cleaned and leakage-free release of Fitzpatrick17k, to classify images as malignant, benign or non-neoplastic. With class-balanced sampling, ConvNeXt-Tiny achieved the best results — 83.7% accuracy (95% CI 82.2–85.2%), the highest macro-F1 of all runs (0.746) and an AUROC of 0.914 for malignancy on 2,280 test images — ahead of EfficientNetV2-S (78.6%), EfficientNet-B0 (75.5%) and ResNet-50 (67.7%). It was the only model to exceed the 80% accuracy target while being trained for sensitivity to minority classes; it trained in 15 minutes on a consumer GPU and needs about 8 ms per image with test-time augmentation. Natural sampling raised the accuracy of all four models above 80% (up to 84.3% for EfficientNetV2-S) but lowered the recall of malignant lesions to about 0.65, so ConvNeXt-Tiny with class-balanced sampling was selected as the most sensitive model above the target. Its accuracy is clearly above the published baselines on the same three-class task (62.4% and 72.1%) and below the 85–88% reported on the original Fitzpatrick17k, whose test set contained duplicates of training images; the figure reported here is therefore a more realistic estimate rather than a claim of superiority.

### 4.4.2 RQ2 — Reliability of the Selected Model

On two external datasets that were never used for training, the selected model lost much of its discriminative ability: its AUROC for malignancy fell from 0.914 in-domain to 0.558 on the biopsy-confirmed DDI dataset and to 0.690 on the smartphone images of PAD-UFES-20, and the other three models behaved similarly (0.56–0.64 and 0.68–0.72). On DDI, every model performed worst on Fitzpatrick types V–VI, with AUROC close to chance and malignant sensitivity of only 38–56%, compared with 57–86% on types I–II. This disparity was invisible in the in-domain evaluation, where per-type accuracy appeared balanced because darker-skin images in the training dataset are dominated by easy non-neoplastic conditions. A mismatch in label definitions (actinic keratosis) and Grad-CAM maps showing that the model often attends to context rather than to the lesion help explain the drop. Additional experiments with other class-imbalance methods, fine-grained labels, colour augmentation, weight averaging, ensembles and foundation models improved the in-domain results by a few points at most and did not close the external gap — the DDI AUROC of every variant stayed between 0.49 and 0.67 — so they did not change the selection. External, skin-type-stratified evaluation on verified labels is therefore necessary before such a model is deployed, and its results must be communicated to users.

### 4.4.3 RQ3 — Application

A FastAPI inference server, a React web application and an Expo/React Native mobile application were built around the selected model. The system returns the predicted category with its probabilities, a malignancy risk level, a Grad-CAM explanation, and warnings for uncertain predictions and poor-quality images, and it always states that it does not replace a doctor. Its distinguishing design choice is transparency: the "About the model" panel shows not only the in-domain accuracy by skin type but also the lower sensitivity on dark skin found in the external evaluation. Around the model, the system adds user accounts with a personal history, a model registry that pins each served checkpoint by its checksum and stamps every result with the model version, MLflow tracking of all training runs, drift monitoring of the predictions, and a Docker Compose deployment. All functional test cases passed, including two automated suites run against both the native server and the container, and the server returns a complete answer, including the explanation, in about 23 ms on a GPU, under 0.1 s on a laptop and about 0.6 s in the CPU-only container.

## 4.5 Limitations of the Study

Several limitations should be acknowledged. They concern the data and the evaluation, the model, and the application.

**Data and evaluation.** The diagnosis labels of Fitzpatrick17k-C come from dermatology atlases rather than biopsy, and its skin-type labels were assigned by non-experts, so part of the in-domain error and of the per-type differences may reflect label noise. The cleaned release also removed conflicting images instead of correcting them, which reduced the already small dark-skin groups. There are only 77 test images of type VI in Fitzpatrick17k-C, and only 207 images of types V–VI in DDI and 11 in PAD-UFES-20, so the corresponding estimates are uncertain. The external evaluation maps a three-class model onto binary tasks whose label definitions differ slightly between datasets, as the case of actinic keratosis shows. Finally, each of the eight main configurations was trained once with a single random seed, so small differences between models (for example the two EfficientNet variants) are within the run-to-run variation and should not be over-interpreted.

**Model.** The three-category task is coarser than diagnosing specific conditions, and no patient metadata was used. The uncertainty warning relies on thresholds on the softmax output rather than on a dedicated out-of-distribution detector, so an image that is not a skin lesion can still receive a confident prediction. Grad-CAM provides only a coarse explanation.

**Application.** Requests are processed one at a time because Grad-CAM requires a backward pass on the shared model; a production deployment would need batching or several model replicas. The security and privacy limitations described in Section 3.7 must be addressed before a public deployment. The MLOps layer stops at monitoring, and nothing acts automatically on a detected drift (Section 3.3). Finally, the usability of the application was assessed by the author through the test cases, not through a study with patients or clinicians.
