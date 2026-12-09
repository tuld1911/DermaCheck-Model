# Chapter 1 Introduction to skin lesion classification from clinical images

## 1.1 General Introduction

Skin diseases are among the most common health conditions worldwide, and skin cancer is one of the few cancers that can be seen directly on the body surface. Early recognition of a suspicious lesion strongly improves outcomes, yet access to dermatologists is limited, especially outside large cities and in developing countries such as Vietnam. A first, low-cost assessment from a photograph, which tells a person whether to seek a specialist, therefore has clear practical value.

Deep learning, and in particular Convolutional Neural Networks (CNNs), has shown strong performance on this task. Esteva et al. [1] demonstrated that a CNN fine-tuned on 129,450 clinical images could classify skin cancer at the level of board-certified dermatologists, and more recent models have reported accuracies of 93–99% on benchmark datasets such as HAM10000 and ISIC [2]–[5].

Despite this progress, four gaps remain. First, few models are integrated into a complete, usable system, and the applications that do exist rarely report how well they work on new data [6]. Second, most models are trained and tested on a single dataset, often of dermoscopic images, and their performance drops sharply on data from another source [7]. Third, models perform worse on darker skin [8], [9]. Finally, results reported on the widely used Fitzpatrick17k dataset are partly inflated by train–test leakage [10], so the choice of a model has to be re-examined on clean data.

This thesis addresses these gaps by comparing four deep learning models on clean clinical data, selecting the best one, checking it on external data and across skin tones, and integrating it into a web and mobile application that states its limitations to users.

## 1.2 Objectives of the Thesis

The main objective of this thesis is to develop a cross-platform system that supports the preliminary assessment of skin lesions from clinical images using deep learning. It is divided into two parts:

- **RO1 — Model:** Train and compare several deep learning models on a cleaned clinical skin dataset, reach an accuracy above 80%, select the best model for the application, and check it on external datasets and across skin tones.
- **RO2 — Application:** Build a web application and a mobile application, both served by a server-side inference API, that return the predicted lesion category with a confidence score, a malignancy risk level, a visual explanation, and warnings when the prediction is unreliable.

These objectives lead to three research questions:

- **RQ1:** Which deep learning architecture achieves the best performance (accuracy above 80%) for classifying clinical skin lesion images into malignant, benign and non-neoplastic categories, and what is its computational cost?
- **RQ2:** How reliable is the selected model on external data and across Fitzpatrick skin types?
- **RQ3:** How can a web and mobile application with server-side inference deliver these predictions in a way that is usable and communicates uncertainty?

## 1.3 Implementation Content

The implementation of this thesis consists of three parts: data preparation, model development and evaluation, and system implementation.

First, Fitzpatrick17k-C [10], the cleaned release of Fitzpatrick17k [11], is used for training, validation and in-domain testing. It contains 11,394 clinical images, each assigned to one of three categories: malignant, benign or non-neoplastic. Two further datasets are used only for external testing: DDI [9], with 656 biopsy-confirmed images balanced across skin tones, and PAD-UFES-20 [12], with 2,298 smartphone images.

Second, EfficientNet-B0, ResNet-50, ConvNeXt-Tiny and EfficientNetV2-S are fine-tuned with the same transfer-learning recipe under two sampling strategies, class-balanced and natural. They are compared on accuracy, macro-F1 and AUROC, and the best model is selected on the validation set. Because skin datasets are dominated by lighter skin types [11], [13], the selected model is evaluated on the external datasets and by skin type, using the fairness metrics PQD, DPM and EOM [14]. A small set of additional experiments checks whether common improvement techniques would change this selection.

Third, the selected model is integrated into an application. A FastAPI server returns class probabilities, a malignancy risk level and a Grad-CAM explanation [15], and raises warnings for low-confidence or poor-quality images. A React web application and a React Native (Expo) mobile application use this API. The system also provides per-user history, model versioning and drift monitoring.

## 1.4 Research Scope

This study classifies clinical photographs of skin lesions into three categories. It does not identify specific diseases, segment lesions, or use patient metadata such as age or lesion history. Training uses publicly available data, and the skin-type labels come from the datasets themselves and inherit their limitations. Techniques for improving generalisation or fairness are tested only as additional experiments. Developing new bias-mitigation methods, such as FairDisCo [14], PatchAlign [16] and DFCA [17], and fine-tuning large foundation models are outside the scope.

The application is a research prototype for decision support and education. It does not provide a diagnosis and always advises users to consult a dermatologist. On-device inference, integration with hospital information systems, clinical validation and medical-device certification are out of scope.

The rest of this thesis is organised as follows. Chapter 2 presents the theoretical foundations and the proposed method, Chapter 3 the system implementation, Chapter 4 the results and evaluation, and Chapter 5 the conclusion and future work.
