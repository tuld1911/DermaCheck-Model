# Chapter 2 Theoretical Foundations and Proposed Method

Automated analysis of skin lesion images has evolved from rule-based measurements of colour and shape, through machine learning on hand-crafted features, to deep neural networks that learn representations end to end. At the same time, models have started to leave the laboratory as smartphone applications, which raises the question of how well they work on new data and for all patients. Sections 2.1–2.5 review traditional and machine-learning approaches, deep learning for skin lesion classification, the backbone architectures compared in this thesis, the main dermatology datasets and their quality problems, skin-tone bias and external validation, and existing AI-based dermatology applications.

## 2.1 Skin Lesion Classification

Skin lesion classification assigns a photograph of a lesion to a diagnostic category. This thesis uses the three-category partition introduced by Esteva et al. [1]: *malignant* lesions (skin cancers such as melanoma and basal cell carcinoma), *benign* tumours (such as naevi and seborrheic keratoses), and *non-neoplastic* conditions (inflammatory and infectious diseases such as psoriasis and eczema). The partition matches the first decision a patient faces — whether a lesion needs urgent attention — and Figure {@fig:examples} shows an example of each category. The task is difficult because lesions of different categories can look alike, the same condition looks different on light and dark skin, and photographs vary in lighting, distance and background.

<!-- FIGURE: fig_examples.png | {#fig:examples} Example clinical images of the three lesion categories || Images from PAD-UFES-20 (CC BY 4.0) and the Fitzpatrick17k-C test set. -->

### 2.1.1 Traditional and Machine Learning–Based Methods

Early computer-aided diagnosis systems formalised the visual criteria used by dermatologists. The ABCD rule of dermoscopy scores a lesion by its Asymmetry, Border irregularity, Colour variegation and Differential structures [18]. Image-processing pipelines segmented the lesion, measured such properties, and applied thresholds or simple classifiers. Later systems combined many hand-crafted descriptors of colour, texture and shape with machine learning classifiers such as Support Vector Machines and Random Forests [19].

These approaches are interpretable and computationally cheap, but they depend on accurate segmentation and expert-designed features. They are sensitive to imaging conditions such as lighting, hair and skin colour, and they generalise poorly to images acquired differently from the training data.

### 2.1.2 Deep Learning–Based Classification

Deep Convolutional Neural Networks remove the need for hand-crafted features by learning hierarchical representations directly from pixels. The landmark study of Esteva et al. [1] fine-tuned all layers of an Inception-v3 network pre-trained on ImageNet using 129,450 clinical images covering 2,032 diseases. On a three-class task (benign, malignant, non-neoplastic) the network reached 72.1% accuracy, compared with 65.6% and 66.0% for two dermatologists, and it achieved AUC above 0.91 on biopsy-proven binary tasks. This study established the recipe that most later work follows: a pre-trained backbone, full fine-tuning, and a large labelled dataset. It also defined the malignant / benign / non-neoplastic partition adopted in this thesis.

Public challenges organised by the International Skin Imaging Collaboration (ISIC) [20] and the HAM10000 dataset [21] then made dermoscopic benchmarks widely available, and a large body of work has pushed accuracy on these benchmarks higher. Table {@tab:hiacc} summarises representative recent studies.

**Table {#tab:hiacc}: Representative high-accuracy skin lesion classification studies**

| Study | Approach | Dataset | Reported result |
|---|---|---|---|
| DermAI 1.0 (2023) [2] | Ensemble of 6 CNNs with attention | HAM10000 (7 classes) | Accuracy 99.73% |
| MedFusionNet (2025) [3] | ConvNeXt + Vision Transformer fusion | HAM10000 / ISIC-2019 | 98.80% / 97.90% |
| EfficientNet-B4 + soft attention (2026) [4] | CNN + attention | HAM10000 (7 classes) | Accuracy 93.09%, macro-F1 0.835 |
| EfficientFormerV2 dual-stage (2025) [5] | Segmentation + classification | HAM10000 (balanced) | Accuracy 97.11% |
| Multi-scale ECA (2025) [7] | ResNet + efficient channel attention | HAM10000 → hospital data | 88.2% → **77.7%** |

Two observations follow from this table. First, almost all of these results are obtained on dermoscopic images from a single dataset, where training and test images share the same device, protocol and population. Second, the one study that also tested on independent hospital data [7] reported a drop of about ten accuracy points and a fall in recall from 79.1% to 59.8%. High benchmark accuracy therefore does not guarantee reliable performance in practice.

### 2.1.3 Clinical Versus Dermoscopic Images

Dermoscopy uses a magnifying device with controlled illumination pressed against the skin, producing standardised close-up images. Clinical photographs, by contrast, are taken with ordinary or smartphone cameras and vary in distance, angle, lighting, background and resolution. A consumer application receives clinical photographs, not dermoscopic ones. Clinical-image datasets are smaller and noisier, and accuracies reported on them are considerably lower: on Fitzpatrick17k, a VGG-16 baseline reached only 62.4% accuracy on the same three-class task [11]. The meta-analysis of [8] confirmed a gradient of performance by setting, from a pooled AUROC of 0.90 in specialist clinics to 0.85 in community care and 0.81 for smartphone images. This thesis therefore trains and evaluates on clinical images.

### 2.1.4 Comparison of Approaches

Table {@tab:approaches} summarises the evolution of skin lesion classification methods.

**Table {#tab:approaches}: Comparison of skin lesion classification approaches**

| Category | Techniques | Advantages | Limitations |
|---|---|---|---|
| Rule-based methods | ABCD rule, segmentation + thresholds [18] | Interpretable, follows clinical criteria | Needs accurate segmentation; sensitive to imaging conditions |
| Machine learning | Hand-crafted colour/texture/shape features + SVM, Random Forest [19] | Learns from data, cheap to train | Requires feature engineering; generalises poorly |
| Deep learning (CNN) | Pre-trained CNNs fine-tuned end to end [1] | Learns features automatically; highest accuracy | Needs large labelled data; less interpretable |
| Transformers and foundation models | ViT, hybrid CNN–ViT, self-supervised encoders [3], [22] | Global context; strong pre-training | Needs more data and compute; coarse explanations |

Deep learning, and in particular fine-tuning of pre-trained CNNs, is the dominant approach and is adopted in this thesis.

### 2.1.5 Summary

Skin lesion classification has moved from rule-based scores and hand-crafted features to deep networks fine-tuned from ImageNet. Accuracies above 90% are now common on dermoscopic benchmarks, but they are measured on a single dataset, and the few studies that test on independent data or on clinical photographs report much lower results. The choice of backbone and the choice of evaluation data are therefore the two decisions that matter most; they are reviewed in Sections 2.2 and 2.3.

## 2.2 Deep Learning Backbones for Image Classification

The backbone is the feature extractor of a classification network. This section reviews the four families benchmarked in this thesis. All are available with ImageNet pre-trained weights in the timm library [23].

### 2.2.1 Residual Networks (ResNet)

He et al. [24] introduced residual connections, which let a block learn a residual function added to its input. Residual connections ease gradient flow and made very deep networks trainable. ResNet-50 (about 25 million parameters) remains the most widely used baseline in medical imaging and serves as the classical reference in this study.

### 2.2.2 EfficientNet and EfficientNetV2

Tan and Le [25] proposed compound scaling, which scales network depth, width and input resolution together using a fixed ratio, starting from a small baseline (EfficientNet-B0) found by neural architecture search. EfficientNet-B0 achieves strong accuracy with only about 5 million parameters (4 million after replacing the classifier), which makes it attractive for low-latency deployment. EfficientNetV2 [26] adds Fused-MBConv blocks in the early stages and training-aware scaling, improving training speed and accuracy; EfficientNetV2-S has about 20 million parameters.

### 2.2.3 ConvNeXt

Liu et al. [27] "modernised" a standard ResNet by adopting design choices from Vision Transformers — larger 7×7 depthwise convolutions, an inverted bottleneck, LayerNorm, GELU activations and fewer normalisation layers — while remaining a pure convolutional network. ConvNeXt matches or exceeds Swin Transformers of similar size. ConvNeXt-Tiny has about 28 million parameters; weights pre-trained on ImageNet-22k and fine-tuned on ImageNet-1k transfer particularly well.

### 2.2.4 Vision Transformers

Vision Transformers (ViT) [28] split an image into patches and process them with self-attention, capturing long-range dependencies. They are used in recent fusion models [3] and fairness methods [16], but they typically need more data or stronger pre-training than CNNs and produce token rather than spatial feature maps, which complicates Grad-CAM explanations. They are therefore not included in the main comparison. Two later developments are tested only in the additional experiments of Chapter 4: the Swin Transformer [29], which restricts self-attention to local windows and builds a hierarchical feature map like a CNN, and *foundation models* — large ViT encoders pre-trained by self-supervision on very large image collections, such as DINOv2 [30] on natural images, MONET [31] on dermatology image–text pairs and PanDerm [22] on about two million skin images — whose features can be reused with only a linear classifier.

### 2.2.5 Comparison and Model Selection

Table {@tab:backbones} compares the four backbones selected for the benchmark.

**Table {#tab:backbones}: Backbones compared in this thesis**

| Model | Key idea | Parameters | Input size | Strength | Limitation |
|---|---|---|---|---|---|
| EfficientNet-B0 [25] | Compound scaling, MBConv | 4.0M | 256×256 | Very light, fast inference | Lower capacity |
| ResNet-50 [24] | Residual connections | 23.5M | 224×224 | Classical, well understood baseline | Older design |
| ConvNeXt-Tiny [27] | Modernised ConvNet (ViT design ideas) | 27.8M | 224×224 | Strong transfer from ImageNet-22k | Larger model |
| EfficientNetV2-S [26] | Fused-MBConv, training-aware scaling | 20.2M | 300×300 | High accuracy per parameter | Slower to train at high resolution |

The four models cover a range of capacity (4M–28M parameters) and design families (classical residual, NAS-derived efficient, and modernised ConvNet). Comparing them under one training recipe allows an informed choice between accuracy and cost for server-side deployment, which is the basis of the model selection in Chapter 4.

## 2.3 Dermatology Datasets and Data Quality

The dataset determines what a model can learn and how far its reported accuracy can be trusted. For this thesis a dataset must contain clinical rather than dermoscopic images, support the three-category task, and carry skin-type labels so that performance can be checked for each skin type. Table {@tab:datasets} summarises the datasets relevant to this thesis.

**Table {#tab:datasets}: Dermatology datasets considered in this study**

| Dataset | Images | Modality | Labels | Skin-tone labels | Role in this thesis |
|---|---|---|---|---|---|
| HAM10000 [21] | 10,015 | Dermoscopy | 7 diagnoses (>50% histopathology) | No | Not used (different modality, no skin tone) |
| Fitzpatrick17k [11] | 16,577 | Clinical | 114 conditions; 3- and 9-class partitions | Fitzpatrick I–VI (crowd-sourced) | Basis of the cleaned set |
| **Fitzpatrick17k-C** [10] | **11,394** | Clinical | as above, cleaned | Fitzpatrick I–VI | **Training / in-domain test** |
| **DDI** [9] | **656** | Clinical | Malignant / benign, **100% biopsy** | Grouped I–II, III–IV, V–VI | **External test** |
| **PAD-UFES-20** [12] | **2,298** | Smartphone | 6 diagnoses (58.4% biopsy) | Fitzpatrick (partial) | **External test** |

### 2.3.1 Fitzpatrick17k

Groh et al. [11] released Fitzpatrick17k, the first large clinical dataset annotated with Fitzpatrick skin types. Its 16,577 images were collected from two online dermatology atlases and cover 114 conditions, grouped into a three-class partition (malignant, benign, non-neoplastic) and a nine-class partition. The dataset is strongly imbalanced towards lighter skin: types I–II contain 7,755 images, compared with 2,168 for types V–VI. Diagnosis labels come from the atlases rather than biopsy, and skin-type labels were annotated by crowd workers. When the authors trained on one skin-type group and tested on others, accuracy was highest on skin types similar to those seen in training.

### 2.3.2 DDI

Daneshjou et al. [9] introduced the Diverse Dermatology Images (DDI) dataset: 656 clinical images from Stanford, all confirmed by biopsy and balanced across skin-type groups (208 images of types I–II, 241 of III–IV, and 207 of V–VI). Three published models lost 27–36% AUROC on DDI compared with their original test sets, and performed worst on types V–VI (for example, AUROC 0.61 versus 0.50 for DeepDerm). Robust-training methods such as GroupDRO did not close the gap, whereas fine-tuning on diverse data did. DDI has since become the standard benchmark for skin-tone fairness, but it is small and binary.

### 2.3.3 PAD-UFES-20

PAD-UFES-20 [12] contains 2,298 smartphone images collected in Brazil, labelled with six diagnoses: three skin cancers (basal cell carcinoma, squamous cell carcinoma, melanoma) and three non-cancerous lesions (actinic keratosis, nevus, seborrheic keratosis). All cancers are biopsy-proven, so 58.4% of the images are biopsy-confirmed overall. Smartphone acquisition makes it a realistic proxy for images an application would receive. Its skin-type labels are incomplete and concentrated in types I–IV.

### 2.3.4 Data Quality and Leakage

Abhishek et al. [10] audited DermaMNIST, HAM10000 and Fitzpatrick17k and found serious quality problems. In Fitzpatrick17k they identified 1,402 duplicated images, 2,498 near-identical pairs with conflicting diagnosis labels, 4,030 pairs with conflicting skin-type labels (some differing by four Fitzpatrick types), non-dermatological images such as radiology scans, and no strictly held-out test set. Because 133 duplicates appeared in the commonly used test partition, results reported on the original dataset are partly inflated. The authors released Fitzpatrick17k-C, which removes duplicates, erroneous images and conflicting clusters and provides a fixed, leakage-free 70/10/20 split. This thesis uses that release. Because conflicting clusters were removed rather than relabelled, about 31% of the images were lost, which further reduces the already small dark-skin groups.

### 2.3.5 Discussion and Dataset Selection

HAM10000 and the ISIC archive are the largest public collections, but they contain dermoscopic images and no skin-type labels, so they do not match the photographs an application receives. Fitzpatrick17k is the largest public clinical dataset that has both the three-category partition and skin-type labels, but its original split leaks test images into training. DDI is fully biopsy-confirmed and balanced across skin types, but too small and only binary for training. PAD-UFES-20 matches smartphone use but contains only six neoplastic diagnoses.

Therefore, this thesis trains, selects and tests the models on Fitzpatrick17k-C, the cleaned release with a fixed split, and uses DDI and PAD-UFES-20 only as external test sets. Neither external dataset is used for training or model selection, so their results show how the selected model behaves on data from another source.

## 2.4 Skin-Tone Bias and External Validation

A model that is accurate on average can still fail for a group of patients or on images from another source. This section reviews the evidence of skin-tone bias, the metrics used to measure it, the methods proposed to reduce it, and general techniques for robustness to distribution shift. In this thesis these are used to *check* the selected model rather than as the subject of the research.

### 2.4.1 Evidence of Bias

Adamson and Smith [13] warned in 2018 that dermatology datasets over-represent lighter skin, so models trained on them may perform worse on patients of colour, who already experience later diagnosis of skin cancer. This warning was quantified by Groh et al. [11] and Daneshjou et al. [9], as described above, and generalised by a meta-analysis of 18 studies and more than 70,000 test images [8]. The meta-analysis found a pooled AUROC of 0.89 for types I–III versus 0.82 for types IV–VI (p < 0.01). It recommended external validation across settings and devices, more diverse datasets, routine fairness auditing by subgroup, and human-in-the-loop deployment.

### 2.4.2 Fairness Metrics

To quantify fairness with multiple classes and multiple skin-type groups, Du et al. [14] adapted three metrics, all ratios in which higher values mean fairer:

- **Predictive Quality Disparity (PQD):** the lowest accuracy among skin-type groups divided by the highest.
- **Demographic Parity Measure (DPM):** for each class, the minimum over groups of the rate at which that class is predicted, divided by the maximum, averaged over classes.
- **Equality of Opportunity Measure (EOM):** the same ratio applied to the true-positive rate (recall) of each class. EOM is the most clinically relevant because it captures whether patients who truly have a condition are detected equally across skin types.

Pakzad et al. [32] proposed the Normalized Accuracy Range (NAR), the range of per-group accuracy divided by the mean accuracy, for which lower values are fairer.

### 2.4.3 Bias-Mitigation Methods

A line of work proposes in-processing methods that change how the model is trained. Table {@tab:fairmethods} summarises five of these methods: FairDisCo [14], CIRCLe [32], PatchAlign [16], DFCA [17] and FairDITA [33].

**Table {#tab:fairmethods}: Methods for skin-tone fairness in dermatology classification**

| Method | Backbone | Mechanism | Main result |
|---|---|---|---|
| FairDisCo (2022) [14] | ResNet-18 | Adversarial removal of skin-tone information + supervised contrastive learning | Fitzpatrick17k (3-class): accuracy 85.76%, EOM 67.88 → 75.62 |
| CIRCLe (2022) [32] | VGG-16 | StarGAN changes the skin tone of a lesion image; loss makes the two representations equal | Accuracy on the darkest type nearly doubled (0.26 → 0.51) on 114 classes |
| PatchAlign (2024) [16] | ViT + text encoder | Aligns image patches with clinical-label text embeddings via masked graph optimal transport | Fitzpatrick17k accuracy 88.6%; DDI 87.4% |
| DFCA (2025) [17] | 2 × ResNet-101 | Two orthogonal encoders, contrastive learning on von Mises–Fisher mixtures, feature augmentation | Best accuracy–fairness balance (AFBD) on Fitzpatrick17k and DDI |
| FairDITA (2025) [33] | 2 × ResNet-50 + BERT | Image–text alignment with separate disease and skin-tone anchors | Best out-of-domain accuracy, evaluated on types I–IV only |

These methods improve fairness metrics, but they evaluate "out-of-domain" performance by holding out skin-type groups within the same dataset rather than by testing on an independent source, and their results on Fitzpatrick17k were obtained before its leakage was documented [10]; the reported accuracies of about 85–88% therefore cannot be compared directly with results on the cleaned Fitzpatrick17k-C. Because developing such methods is not the goal of this thesis, they are reviewed as context, and simplified versions of two of them are tested only as additional experiments.

### 2.4.4 Robustness to Distribution Shift

Outside dermatology, several general techniques improve robustness to distribution shift without changing the training data: averaging the weights of one or several fine-tuned runs (SWA [34], model soups [35]), interpolating between pre-trained and fine-tuned weights (WiSE-FT [36]), averaging the predictions of several networks (deep ensembles [37]), and colour-constancy preprocessing such as Shades of Gray [38]. They are used in this thesis only to check whether the selected model could easily be improved.

## 2.5 AI-Based Dermatology Applications

Several AI-based dermatology tools have reached end users. SkinVision, a CE-marked smartphone application, classifies a photographed lesion as low or high risk; a study by its developers reported a sensitivity of 95.1% for malignant and premalignant lesions [39]. Google's deep learning system for differential diagnosis combines clinical photographs with patient metadata and reached a top-1 accuracy of 0.66 on 26 common conditions, comparable to dermatologists (0.63) [40]. Independent evaluations are less favourable. A systematic review in the BMJ found only nine studies of six apps, all small and of poor methodological quality; for SkinVision the pooled sensitivity was 80% and specificity 78%, and the authors concluded that current apps cannot be relied on to detect all skin cancers and are likely to perform worse in the intended users [6]. Table {@tab:apps} compares SkinVision and Google's system with the application developed in this thesis.

**Table {#tab:apps}: Examples of AI-based dermatology applications**

| System | Input | Output | Reported result | Limitation |
|---|---|---|---|---|
| SkinVision [6], [39] | Smartphone photo | Low / high risk | Sensitivity 95.1% (developer study); 80% / 78% sensitivity / specificity (pooled, independent review) | Closed model; evidence mostly from small studies |
| Google DLS [40] | Photos + metadata | Differential over 26 conditions | Top-1 accuracy 0.66 | Teledermatology data from one provider; not public |
| **This thesis (DermaCheck)** | Clinical or smartphone photo | 3 categories, malignancy risk, Grad-CAM, warnings | Accuracy 83.7% in-domain; external AUROC reported | Research prototype; not clinically validated |

These systems show the value of an accessible first assessment, but also that their performance on new users and devices is rarely reported transparently. The application in this thesis therefore reports its external results and its weaker performance on darker skin openly, and shows warnings when a prediction is uncertain.

## 2.6 Summary of Related Work

Deep learning has become the dominant approach for skin lesion classification, and modern backbones such as EfficientNet and ConvNeXt achieve high accuracy on benchmark datasets. However, the literature reveals four gaps that motivate this thesis:

1. **Lack of integrated systems:** models are rarely turned into applications that people can use, and existing applications seldom report how well they work on new data or show uncertainty and explanations to users [6].
2. **Laboratory results do not transfer:** most high accuracies are measured on a single, mostly dermoscopic dataset, and performance drops by around 10 points on independent clinical data [7], [8].
3. **Worse performance on darker skin:** models trained on datasets dominated by lighter skin perform worse on types IV–VI [8], [9], and fairness studies assess this within one dataset rather than on independent data.
4. **Unreliable evaluation data:** Fitzpatrick17k contains duplicates, leakage and label noise, so earlier results must be re-examined on the cleaned release [10].

This thesis therefore compares four well-established backbones on Fitzpatrick17k-C and selects the best one, tests the selected model on two external datasets, DDI (biopsy-confirmed) and PAD-UFES-20, with per-skin-type analysis, and integrates it into a cross-platform application that communicates its limitations. Bias-mitigation methods are reviewed as context rather than developed, so that the contribution focuses on model selection, honest evaluation and practical deployment.

## 2.7 Methodology

To classify skin lesions from clinical images, this study follows a deep learning methodology with three phases: requirement analysis, model design, and experimental implementation and evaluation.

The first phase analyses the requirements of the system: the characteristics of clinical skin images, the preprocessing they need, and the expected output of the model. Clinical photographs are heterogeneous and the available datasets are imbalanced, both across lesion categories and across skin types, so these properties directly shape the design.

The second phase designs the classification framework. Instead of proposing a new architecture, the study compares four established backbones — EfficientNet-B0, ResNet-50, ConvNeXt-Tiny and EfficientNetV2-S — under one shared training recipe based on transfer learning. This makes the comparison fair: differences in the results reflect the architectures, not differences in tuning.

The final phase implements and evaluates the models and selects the best one for the application. The selected model is then checked on two external datasets, DDI (biopsy-confirmed) and PAD-UFES-20, and across Fitzpatrick skin types, using accuracy, macro-F1, AUROC, sensitivity, specificity and the fairness metrics PQD, DPM, EOM and NAR.

**Problem definition.** Skin lesion assessment is formulated as a multi-class image classification problem. Let the input image be defined as in Equation 2.1:

$$X \in \mathbb{R}^{H \times W \times 3} \quad (2.1)$$

where $H$ and $W$ are the height and width of the RGB image. The model $f_\theta$ outputs a probability vector over $C = 3$ classes, as given in Equation 2.2:

$$\hat{p} = \mathrm{softmax}\big(f_\theta(X)\big) \in [0,1]^{C}, \quad \sum_{c=1}^{C} \hat{p}_c = 1 \quad (2.2)$$

and the predicted class is $\hat{y} = \arg\max_c \hat{p}_c$, where the class $c$ is benign, malignant or non-neoplastic. For external evaluation on binary datasets, the probability of malignancy $\hat{p}_{\text{malignant}}$ is used directly as a risk score.

Each image is also associated with a sensitive attribute $s \in \{1, \dots, 6\}$, its Fitzpatrick skin type. The attribute is not given to the model; it is used only to evaluate whether performance is similar across skin types.

## 2.8 Proposed Neural Network Model

Accurate classification of clinical skin images requires features that capture both fine texture (scale, borders, pigment networks) and global context (lesion shape, distribution, surrounding skin). CNN backbones pre-trained on ImageNet provide such hierarchical features and transfer well to medical images with limited data. This section describes the overall pipeline, the architecture of the selected backbone, the transfer-learning strategy, the loss function, sampling and augmentation, and evaluation metrics.

### 2.8.1 Overall Pipeline

Figure {@fig:pipeline} shows the pipeline used for all four backbones. An input image is preprocessed and augmented, passed through the backbone to obtain a feature map, globally pooled, and mapped by a new fully connected classification head to three logits. During training the logits are compared with the (possibly mixed) labels by a focal loss. During evaluation, predictions are averaged over three views of the image (test-time augmentation).

<!-- FIGURE: fig_pipeline.png | {#fig:pipeline} Training and inference pipeline shared by the four backbones -->

The only architectural change made to each pre-trained backbone is to replace its 1000-class ImageNet classifier with a three-class linear layer, preceded by dropout with rate 0.3. Stochastic depth (drop path) with rate 0.2 is applied inside the backbone blocks for regularisation.

### 2.8.2 Architecture of ConvNeXt-Tiny

The four backbones share the same structure — a convolutional feature extractor followed by a classifier head — and differ in the blocks inside the extractor (Section 2.2). This section describes ConvNeXt-Tiny in detail, because it is the model selected for the application in Section 4.2.4; the other three backbones are used with their standard timm configurations. Figure {@fig:convnext} shows its structure.

<!-- FIGURE: fig_convnext.png | {#fig:convnext} Architecture of ConvNeXt-Tiny used in this thesis || (a) Stem, four stages and the new three-class head; (b) one ConvNeXt block. -->

The network first applies a *stem*, a 4×4 convolution with stride 4, which divides the 224×224 image into non-overlapping 4×4 patches and produces a 56×56 feature map with 96 channels. Four stages of ConvNeXt blocks follow, with 3, 3, 9 and 3 blocks. Between stages, a downsampling layer (LayerNorm and a 2×2 convolution with stride 2) halves the spatial resolution and doubles the number of channels, so the last stage outputs a 7×7 map with 768 channels. Early stages capture local texture such as scale and pigment, and later stages capture larger structures such as the shape of the lesion and its surroundings.

Each ConvNeXt block transforms its input $x$ as shown in Equation 2.3:

$$y = x + \mathrm{DropPath}\Big(\gamma \odot W_2\,\mathrm{GELU}\big(W_1\,\mathrm{LN}(\mathrm{DWConv}_{7\times7}(x))\big)\Big) \quad (2.3)$$

where $\mathrm{DWConv}_{7\times7}$ is a depthwise convolution that mixes information spatially within each channel, LN is layer normalisation, $W_1$ and $W_2$ are 1×1 convolutions (applied as fully connected layers) that expand the channels four times and project them back, $\gamma$ is a learnable per-channel *layer scale*, and DropPath randomly skips the residual branch during training. The large 7×7 kernel gives each block a wide receptive field, and the residual connection keeps gradients stable in a deep network.

In ConvNeXt-Tiny, global average pooling over the 7×7 map and layer normalisation come before the new classifier of Section 2.8.1, and softmax (Equation 2.2) is applied to its three outputs. Table {@tab:convnext} lists the layers, their output shapes and their numbers of parameters.

**Table {#tab:convnext}: Layers of the ConvNeXt-Tiny model**

| Layer | Configuration | Output shape | Parameters |
|---|---|---|---|
| Input | RGB image | 224×224×3 | 0 |
| Stem | Conv 4×4, stride 4 + LayerNorm | 56×56×96 | 4,896 |
| Stage 1 | 3 ConvNeXt blocks | 56×56×96 | 237,888 |
| Downsampling | LayerNorm + Conv 2×2, stride 2 | 28×28×192 | 74,112 |
| Stage 2 | 3 ConvNeXt blocks | 28×28×192 | 918,144 |
| Downsampling | LayerNorm + Conv 2×2, stride 2 | 14×14×384 | 295,680 |
| Stage 3 | 9 ConvNeXt blocks | 14×14×384 | 10,817,280 |
| Downsampling | LayerNorm + Conv 2×2, stride 2 | 7×7×768 | 1,181,184 |
| Stage 4 | 3 ConvNeXt blocks | 7×7×768 | 14,289,408 |
| Global average pooling | – | 768 | 0 |
| LayerNorm | – | 768 | 1,536 |
| Dropout | rate 0.3 | 768 | 0 |
| Fully connected (new) | 768 → 3 | 3 | 2,307 |
| **Total** | | | **27,822,435** |

Stages 3 and 4 hold more than 90% of the parameters. In the progressive fine-tuning below, these two stages are the "last two stages" unfrozen in the second phase. Grad-CAM (Section 4.2.7) is computed on the output of stage 4, so its heat maps have a resolution of only 7×7 before they are resized to the image.

### 2.8.3 Transfer Learning with Progressive Fine-tuning

Fine-tuning all layers from the first step can destroy useful pre-trained features while the new classification head is still random. The study therefore uses progressive fine-tuning in three phases, each with its own AdamW optimiser [41] and cosine learning-rate schedule with linear warm-up:

1. **Head (3 epochs, learning rate $1\times10^{-3}$):** the backbone is frozen and only the new head (and final normalisation layers) is trained.
2. **Last two stages (5 epochs, $5\times10^{-4}$):** the last two stages of the backbone are unfrozen.
3. **All layers (up to 24 epochs, $1\times10^{-4}$):** the whole network is fine-tuned with a small learning rate.

The "stages" are the natural blocks of each architecture: the four stages of ConvNeXt, the residual layers of ResNet, and the MBConv block groups of EfficientNet. Training stops early if the validation selection metric does not improve for eight consecutive epochs, and the checkpoint with the best validation metric is kept.

### 2.8.4 Loss Function

Because of the strong class imbalance, the study uses the focal loss [42], which down-weights easy, well-classified examples and focuses training on hard ones, as defined in Equation 2.4:

$$\mathcal{L}_{\text{focal}} = -\sum_{c=1}^{C} y_c \,(1-\hat{p}_c)^{\gamma} \log \hat{p}_c \quad (2.4)$$

where $y$ is the (soft) target distribution and $\gamma = 2$ is the focusing parameter. With $\gamma = 0$ the loss reduces to the standard cross-entropy. Soft targets with label smoothing of 0.1 are used. The loss is computed in 32-bit floating point even when the forward pass uses 16-bit mixed precision, which avoids numerical overflow in $(1-\hat{p})^{\gamma}\log\hat{p}$.

### 2.8.5 Sampling Strategies and Augmentation

Two sampling strategies are compared, since they optimise different clinical goals.

**Class-balanced sampling.** Each training image $i$ with class $y_i$ is drawn with probability proportional to the inverse frequency of its class, as given in Equation 2.5:

$$w_i = \frac{1}{n_{y_i}} \quad (2.5)$$

where $n_c$ is the number of training images of class $c$. Each mini-batch then contains roughly equal numbers of benign, malignant and non-neoplastic images. This increases the model's sensitivity to the minority classes, including malignant lesions, but makes it predict those classes more often. The checkpoint is selected by validation macro-F1.

**Natural sampling.** Images are drawn uniformly, so the class frequencies in training match those of the data. This favours the majority class and therefore overall accuracy. The checkpoint is selected by validation accuracy.

**Additional class-imbalance methods.** To check that this choice is sound, the pipeline is also compared with the main alternatives from the class-imbalance literature (Section 2.8.8).

In both cases the following augmentations are applied: random resized cropping (scale 0.7–1.0), horizontal flips, vertical flips (p = 0.3), RandAugment (two operations, magnitude 7), mild colour jitter and random erasing (p = 0.25). Clinical lesions have no canonical orientation, so flips and rotations do not change the label. In addition, with probability 0.5 a batch is mixed with either mixup [43] ($\alpha = 0.2$) or CutMix [44] ($\alpha = 1.0$), following Equation 2.6:

$$\tilde{x} = \lambda x_i + (1-\lambda) x_j, \qquad \tilde{y} = \lambda y_i + (1-\lambda) y_j, \qquad \lambda \sim \mathrm{Beta}(\alpha, \alpha) \quad (2.6)$$

CutMix pastes a rectangular patch of $x_j$ into $x_i$ and sets $\lambda$ to the proportion of the area that is kept. Both regularise the model and discourage over-confidence.

### 2.8.6 Test-time Augmentation

At evaluation and inference time, the softmax outputs for the original image, its horizontal flip and its vertical flip are averaged, as shown in Equation 2.7:

$$\hat{p}_{\text{TTA}} = \frac{1}{3}\Big(\hat{p}(X) + \hat{p}(\mathrm{flip}_h X) + \hat{p}(\mathrm{flip}_v X)\Big) \quad (2.7)$$

This reduces the variance of the prediction at the cost of three forward passes.

### 2.8.7 Evaluation Metrics

**Classification metrics.** With TP, FP, TN and FN denoting true/false positives/negatives for a given class, precision, recall (sensitivity) and specificity are defined in Equation 2.8, and the F1-score and macro-F1 in Equation 2.9:

$$\text{Precision} = \frac{TP}{TP+FP}, \quad \text{Recall (Sensitivity)} = \frac{TP}{TP+FN}, \quad \text{Specificity} = \frac{TN}{TN+FP} \quad (2.8)$$

$$F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}, \qquad \text{macro-}F_1 = \frac{1}{C}\sum_{c=1}^{C} F_{1,c} \quad (2.9)$$

Accuracy is the proportion of correctly classified images. Because the data are imbalanced, accuracy is dominated by the non-neoplastic class, so macro-F1, which weights all classes equally, is reported alongside it. For malignancy detection, the Area Under the ROC Curve (AUROC) of $\hat{p}_{\text{malignant}}$ is reported; it is independent of the decision threshold and robust to class imbalance. Balanced accuracy, the mean of sensitivity and specificity, is used for the binary external tests.

**Fairness metrics.** Following [14], with $S$ the set of skin types, PQD, DPM and EOM are defined in Equations 2.10, 2.11 and 2.12, respectively:

$$PQD = \frac{\min_{j \in S} acc_j}{\max_{j \in S} acc_j} \quad (2.10)$$

$$DPM = \frac{1}{C}\sum_{i=1}^{C} \frac{\min_{j \in S} P(\hat{y}=i \mid s=j)}{\max_{j \in S} P(\hat{y}=i \mid s=j)} \quad (2.11)$$

$$EOM = \frac{1}{C}\sum_{i=1}^{C} \frac{\min_{j \in S} P(\hat{y}=i \mid y=i, s=j)}{\max_{j \in S} P(\hat{y}=i \mid y=i, s=j)} \quad (2.12)$$

Higher values of PQD, DPM and EOM indicate fairer behaviour (1 means identical behaviour for all skin types). The Normalized Accuracy Range [32], defined in Equation 2.13, is also reported, for which lower is fairer:

$$NAR = \frac{\max_{j} acc_j - \min_{j} acc_j}{\frac{1}{|S|}\sum_{j} acc_j} \quad (2.13)$$

Images with unknown skin type (Fitzpatrick label 0) are excluded from the fairness metrics. For the external datasets, AUROC and sensitivity are compared between skin-type groups, and the difference between the best and worst group is reported as the gap.

**Statistical comparison.** Differences between two models are tested with a paired bootstrap: the test images are resampled with replacement 2,000 times, both models are scored on each resample, and the 2.5th and 97.5th percentiles of the difference give a 95% confidence interval (CI). A difference is treated as real only if its CI excludes zero and it is larger than the difference between two random seeds of the same configuration.

### 2.8.8 Additional Experiments

Three groups of additional experiments check whether common techniques would change the selection of the model. They use the ConvNeXt-Tiny recipe of Table {@tab:hparams} unless stated otherwise, and every choice is made on the Fitzpatrick17k-C validation set only; DDI and PAD-UFES-20 are never used for training or selection. Their details are given in Appendix A.

- **Class-imbalance methods:** random oversampling (1:1 and 1:2) and undersampling; cross-entropy weighted by inverse class frequency, the class-balanced loss [45], the logit-adjusted loss [46] and deferred re-weighting [47]; SMOTE [48] and ADASYN [49] applied to frozen features [50], [51]; and decision thresholds chosen on the validation set.
- **Methods for improving generalisation:** training on the 114 fine-grained diagnoses instead of the three groups [1]; skin-tone colour augmentation inspired by CIRCLe [32]; Shades of Gray colour constancy [38]; a FairDisCo-style skin-tone disentanglement branch [14]; a higher input resolution; weight averaging with SWA [34], model soups [35] and WiSE-FT [36], which interpolates between the pre-trained weights $\theta_0$ and the fine-tuned weights $\theta_1$, as shown in Equation 2.14:

$$\theta_\alpha = (1-\alpha)\,\theta_0 + \alpha\,\theta_1 \quad (2.14)$$

- **Other models:** ensembles of different architectures [37], a Swin-T transformer [29], and four pre-trained foundation models (DINOv2-B/L [30], MONET [31] and PanDerm-L [22]) used with a linear classifier on frozen features.

## 2.9 Visual Explanation with Grad-CAM

Grad-CAM [15] highlights the image regions that most increase the score of a class. Let $A^k \in \mathbb{R}^{u \times v}$ be the $k$-th channel of the last convolutional feature map and $y^c$ the logit of the predicted class $c$. The importance of channel $k$ is the spatially averaged gradient, as given in Equation 2.15:

$$\alpha_k^c = \frac{1}{uv}\sum_{i=1}^{u}\sum_{j=1}^{v}\frac{\partial y^c}{\partial A^k_{ij}} \quad (2.15)$$

and the class activation map is given by Equation 2.16:

$$L^c = \mathrm{ReLU}\Big(\sum_k \alpha_k^c A^k\Big) \quad (2.16)$$
