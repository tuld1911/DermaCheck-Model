# Abstract

Skin diseases are among the most common health problems, and skin cancer can be cured if it is recognised early. In Vietnam and many other countries, however, access to dermatologists is limited outside large cities. Deep learning models classify skin lesions accurately in published studies, but they are rarely turned into tools that people can use, and rarely tested on images from other sources.

This thesis develops DermaCheck, a cross-platform system that gives a preliminary assessment of a skin lesion from a clinical photograph. It consists of an inference server, a web application and a mobile application. The model is trained on Fitzpatrick17k-C, the cleaned release of Fitzpatrick17k, to classify images as malignant, benign or non-neoplastic.

Four pre-trained architectures — EfficientNet-B0, ResNet-50, ConvNeXt-Tiny and EfficientNetV2-S — were fine-tuned with the same transfer-learning recipe and compared. ConvNeXt-Tiny achieved the best results, with an accuracy of 83.7% and a macro-F1 of 0.746 on 2,280 test images, and was selected. On two independent datasets, DDI (biopsy-confirmed) and PAD-UFES-20, its ability to detect malignancy dropped (AUROC 0.56 and 0.69), especially on darker skin. Additional experiments with common improvement techniques did not change the selection.

The application returns the predicted category with its probabilities, a malignancy risk level, a Grad-CAM explanation and warnings for uncertain results, and it shows users the model's measured limitations. On the server, a complete response takes under 0.1 s on a GPU workstation or a laptop and about 0.6 s in a CPU-only container, and all functional tests passed. The system shows how a carefully compared and checked model can become a practical decision-support tool that is honest about where it can be trusted.

*Keywords: skin lesion classification, deep learning, transfer learning, ConvNeXt, model comparison, external validation, cross-platform application*
