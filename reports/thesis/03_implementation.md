# Chapter 3 System Implementation

## 3.1 Requirement Analysis

The proposed system aims to assess a photograph of a skin lesion and report whether it most resembles a malignant lesion, a benign tumour, or a non-neoplastic skin condition such as inflammation or infection. This information helps a user decide how urgently to consult a dermatologist. The system processes clinical images, applies a trained neural network, and evaluates the results with quantitative metrics.

### 3.1.1 Image Input Requirement

The system accepts ordinary clinical photographs in RGB format (JPEG or PNG), such as those taken with a smartphone. Unlike dermoscopic images, clinical photographs are not standardised: the lesion may occupy a small or large part of the frame, and lighting, focus and background vary. Each image is processed independently, and only the image itself is used; patient metadata such as age, body site or lesion history is not required.

### 3.1.2 Data Characteristics

Clinical skin images present several challenges that affect classification:

- **Heterogeneous acquisition:** images come from different cameras, distances and angles.
- **Imbalance:** both the lesion categories and the skin types are unevenly represented.
- **Label noise:** neither the diagnosis labels, which are not based on biopsy, nor the skin-type labels, which were assigned by non-experts, are fully reliable [10], [11].
- **Visual similarity:** benign and malignant lesions can look alike, and the same condition looks different on light and dark skin.

Table {@tab:datachar} summarises the characteristics of the data.

**Table {#tab:datachar}: Characteristics of the clinical skin image data**

| Feature | Description |
|---|---|
| Modality | Clinical photographs (RGB), not dermoscopy |
| Classes | Malignant / benign / non-neoplastic (three-partition label of Fitzpatrick17k) |
| Class imbalance | Non-neoplastic 72.0%, malignant 14.8%, benign 13.2% |
| Skin-tone imbalance | Fitzpatrick I–III 73.5%, IV–VI 26.5% of known types; type VI 3.4% |
| Label source | Online dermatology atlases (training); biopsy for the DDI external test |
| Image quality | Varying resolution, lighting, framing; some watermarks or text |

Figure {@fig:distribution} shows how the three categories are distributed across skin types. Every skin type is dominated by non-neoplastic conditions, and types V and VI together contain only 1,252 images.

<!-- FIGURE: fig_distribution.png | {#fig:distribution} Lesion categories by Fitzpatrick skin type in Fitzpatrick17k-C -->

### 3.1.3 Image Preprocessing Requirement

Before entering the network, every image is converted to RGB, resized and normalised. For training, images are randomly cropped and resized to the input resolution of each backbone (224×224 for ResNet-50 and ConvNeXt-Tiny, 256×256 for EfficientNet-B0, 300×300 for EfficientNetV2-S). For evaluation and inference, images are resized so that the shorter side equals the input resolution divided by 0.9 and then centre-cropped to the input resolution. Pixel values are scaled to [0, 1] and normalised with the ImageNet mean (0.485, 0.456, 0.406) and standard deviation (0.229, 0.224, 0.225), matching the pre-training statistics of the backbones.

In the deployed system, images from phones are additionally rotated according to their EXIF orientation tag, and the mobile application downscales photographs to at most 1280 pixels on the longest side before upload to reduce transfer time.

### 3.1.4 Classification Output

The model outputs a probability for each of the three classes. The application reports the most probable class with its probability as a confidence score, the full probability distribution, and a malignancy risk level derived from $\hat{p}_{\text{malignant}}$, as defined in Equation 3.1:

$$\text{risk} = \begin{cases} \text{high} & \hat{p}_{\text{malignant}} \ge 0.5 \\ \text{medium} & 0.2 \le \hat{p}_{\text{malignant}} < 0.5 \\ \text{low} & \hat{p}_{\text{malignant}} < 0.2 \end{cases} \quad (3.1)$$

The medium band deliberately starts well below 0.5, so that lesions with a moderate probability of malignancy are still flagged for examination; in screening, missing a cancer is more harmful than a false alarm. A prediction is marked as uncertain when the top probability is below 0.6 or when the normalised entropy of $\hat{p}$ exceeds 0.85. A Grad-CAM heat map shows which image regions most influenced the prediction.

### 3.1.5 Functional Requirements

The system must satisfy the following functional requirements:

- **FR1 — Image input:** accept a photograph uploaded from a computer, chosen from a phone's library, or captured with a phone camera.
- **FR2 — Preprocessing:** standardise the input through EXIF correction, resizing, cropping and normalisation.
- **FR3 — Classification:** apply the trained model and return the predicted class, the class probabilities and a malignancy risk level.
- **FR4 — Explanation:** provide a Grad-CAM visualisation overlaid on the input image.
- **FR5 — Reliability warnings:** warn the user when the prediction is uncertain or the image is too small, too dark, too bright or nearly uniform.
- **FR6 — Model information:** display the model architecture, its test performance, and its accuracy by skin type.
- **FR7 — Disclaimer:** always state that the result is not a diagnosis and recommend consulting a dermatologist.
- **FR8 — Accounts and history:** let a user register and sign in, keep the results of signed-in analyses as a personal history, and let the user open or delete them; no user can read another user's history.
- **FR9 — Traceability:** every result must record which model version produced it, and the running model version must be visible to users and operators.

### 3.1.6 Non-functional Requirements

- **Accuracy:** the selected model should exceed 80% accuracy on the in-domain test set, and its sensitivity to malignant lesions and its performance across skin types should be reported.
- **Efficiency:** inference, including the explanation, should complete fast enough for interactive use (well under one second per image on the server).
- **Portability:** the same API must serve both a web browser and a mobile application.
- **Usability:** the interface must be usable without technical knowledge, work on small screens, and present results in plain Vietnamese.
- **Reproducibility:** training must use fixed random seeds, fixed data splits and saved configurations.
- **Safety:** the system must not present itself as a diagnostic device.
- **Operability:** the server must be deployable with one command on a machine without the development environment, must refuse to start with a model file that differs from the evaluated one, and must record enough information about its predictions to detect a shift in the input data.
- **Privacy:** passwords must never be stored in plain text, and operational monitoring must not retain images or user identities.

## 3.2 System Introduction

The DermaCheck application lets a user photograph or upload an image of a skin lesion and receive a preliminary assessment generated by the deep learning model selected in Chapter 4. It integrates the model with a server-side inference API, a web application and a mobile application. The aim is to show how a research model can become a usable tool, and to apply the safeguards that such a tool needs: explaining the prediction, flagging uncertain results, and making clear that it does not replace a doctor.

### 3.2.1 General Context

In many studies, models for skin lesion classification are evaluated only offline, as scripts or notebooks. A patient or a general practitioner cannot use such a model, and offline metrics say nothing about how the model behaves on a photograph taken by an untrained user. The application addresses this by turning the trained model into a service with an interface that reports results honestly, including when the model is unsure.

### 3.2.2 System Overview

The system follows a client–server design with three components:

- **Inference server (back end):** a FastAPI service that loads the trained checkpoint once at start-up and exposes a REST API. It preprocesses images exactly as during evaluation, applies the model with test-time augmentation, computes the malignancy risk, the uncertainty, image-quality warnings and a Grad-CAM explanation, and returns them as JSON. In production it also serves the compiled web application, so the web client and API share one origin.
- **Web application:** a single-page React application for desktop and mobile browsers. Users can drag and drop an image, choose a file, or, on phones, take a photo with the camera.
- **Mobile application:** an Expo/React Native application for Android and iOS that captures a photo with the camera or chooses one from the gallery, downscales it, and sends it to the server. The address of the server can be configured in the application.

Both clients share one account system; a signed-in user's results are stored on the server and listed as a personal history (Section 3.7).

Inference runs entirely on the server. This keeps the clients light, allows a large and accurate model to be used regardless of the phone's hardware, and ensures that all users receive the same model version, which every result records. The trade-off is that the client needs a network connection to the server.

## 3.3 System Architecture Design

The prototype is organised into eight layers (Figure {@fig:arch}): (1) a **data layer** holding the Fitzpatrick17k-C partition, the two external test sets and the preprocessing pipeline; (2) a **model layer** holding the trained checkpoints and the training pipeline; (3) an **explainability and safety layer** that computes Grad-CAM, the malignancy risk level, the uncertainty flag and image-quality warnings; (4) an **MLOps layer** combining a model registry, MLflow experiment tracking and prediction monitoring with drift detection; (5) a **serving layer** exposing a FastAPI REST interface; (6) a **persistence layer** storing accounts, per-user history and the prediction log in SQLite; (7) a **presentation layer** with a React web application and an Expo mobile application; and (8) a **packaging layer** that containerises the server and MLflow with Docker Compose. The web and mobile clients send images to a single API; the server preprocesses the image, runs the model, computes the explanation and the warnings, and returns one JSON response that both clients render in the same way.

<!-- FIGURE: fig_architecture.png | {#fig:arch} Eight-layer architecture of DermaCheck || The maturity of each layer is shown; the dashed frame (layer 8) marks the components packaged in the API container. -->

The maturity of these layers is not uniform, and it is stated here rather than implied. Layers 3, 5, 6 and 7 run together and were tested end to end, both natively on the development laptop and inside the container of layer 8. Layers 1 and 2 are offline: they run on the training workstation, and only their output — a checkpoint and its evaluation results — reaches the deployed system. The MLOps layer is partial. The model registry, the checksum check at start-up, the version stamp on every result, MLflow tracking of all training runs and the drift statistics are implemented and tested. There is, however, no CI/CD pipeline, no automated retraining and no alerting, and the drift monitor has so far been exercised only with test traffic, because the prototype has no real users. The containerised deployment runs on a single host and has not been load-tested.

The server is written in Python because the model, preprocessing and explanation code are shared with the training pipeline, which avoids discrepancies between training and deployment. The clients are written in TypeScript: the web application uses React, and the mobile application uses React Native with the Expo framework, so both share the same language, data types and visual design.

### 3.3.1 Technology Stack

Table {@tab:stack} lists the technologies used in the application and the purpose of each.

**Table {#tab:stack}: Technologies used in the application**

| Layer | Technology | Purpose |
|---|---|---|
| Model | PyTorch 2.13, timm 1.0 | Load the trained checkpoint and run the backbone |
| API server | FastAPI, Uvicorn | REST API, input validation, static file serving |
| Image processing | Pillow, torchvision, NumPy | EXIF correction, resizing, normalisation, Grad-CAM rendering |
| Web client | React 19, TypeScript, Vite | Single-page web application |
| Mobile client | Expo SDK 58, React Native 0.88, TypeScript | Android/iOS application |
| Native iOS build | Expo prebuild, Xcode 27, CocoaPods, SideStore | Native iPhone application, installed without the App Store |
| Mobile device APIs | expo-image-picker, expo-image-manipulator, expo-secure-store, AsyncStorage | Camera and gallery access, downscaling, session token in Keychain / Keystore, settings |
| Persistence | SQLite (Python standard library) | Accounts, sessions, per-user history, prediction log |
| Security | PBKDF2-HMAC-SHA256, `secrets` | Password hashing, random session tokens stored only as hashes |
| MLOps | JSON model registry, MLflow 3.17 | Model versions with checksums; experiment tracking and registry mirror |
| Packaging | Docker Compose (tested with Podman 5.8), PyTorch CPU wheels | One-command deployment of the API, web build and MLflow |
| Hardware | NVIDIA RTX 4060 (CUDA) / Apple silicon (MPS) / CPU | The server selects the available device automatically; the container uses the CPU |

### 3.3.2 Detailed Design Diagrams

Figure {@fig:arch} shows the system at the level of layers. This section adds a component diagram, a deployment diagram, data flow diagrams at two levels and three sequence diagrams for the main runtime flows, so that the design is documented beyond one high-level box diagram.

**Component diagram.** Figure {@fig:component} shows the software components and their dependencies. Both clients follow the same structure — screens or pages, a store holding the session and the history, and an API client — and depend on one provided interface, the REST/JSON API. Inside the server, the HTTP routes validate requests and call the other components: the authentication dependency, which resolves a bearer token to a user through the account store; the classifier, which runs the whole inference pipeline; and the prediction log. The registry resolver runs once at start-up and gives the classifier the checkpoint it may load. Persistent state lives in four stores: the model registry, the checkpoints, the evaluation results shown in the "About the model" panel, and the SQLite database. The scripts at the bottom run outside the server: the registry tool, the drift report, the MLflow import and the training scripts.

<!-- FIGURE: fig_component.png | {#fig:component} Component diagram of DermaCheck || Clients, server components, data stores and offline tools. -->

**Deployment diagram.** Figure {@fig:deployment} shows where the components run. The phone runs the mobile application as a native iOS application, installed with SideStore, whose JavaScript bundle is embedded in the package; it reaches the laptop over Wi-Fi. During development the application can instead run inside Expo Go, which loads the bundle from the Metro server. Any browser loads the web application from the same port that serves the API. On the laptop, port 8000 is served either natively, in a Python environment that uses the Apple GPU, or by the API container inside a Podman virtual machine; the second container runs MLflow. The training workstation is used only to train and evaluate models. Its datasets never leave it; only the run folders and evaluation results are copied to the laptop over SSH.

<!-- FIGURE: fig_deployment.png | {#fig:deployment} Deployment diagram of DermaCheck || Devices, execution environments, containers and communication paths. -->

**Data flow diagrams.** The data flow diagrams use the Gane–Sarson notation: external entities as shaded boxes, processes as numbered rounded boxes and data stores as open-ended boxes. The context diagram (Figure {@fig:dfdctx}) treats the whole system as one process exchanging data with three external entities. The user sends photographs, credentials and history requests and receives assessments and history. The operator manages model versions and receives drift reports and run comparisons. The public datasets supply images and labels for training and testing.

<!-- FIGURE: fig_dfd_context.png | {#fig:dfdctx} Context data flow diagram (level 0) of DermaCheck -->

The level-1 diagram (Figure {@fig:dfd1}) divides the system into nine processes and five data stores. In the online part, the client prepares the photograph (2.0); the server validates and classifies it with the production model read from the model store (3.0); and the result is recorded and returned (4.0). The diagram makes the flows of personal data explicit. Photographs reach a store only through the "result (signed in)" flow into the user's own history (D2), from which the user can delete them (5.0). The prediction log (D3) receives only an anonymous record without the image, and passwords appear only as hashes in D1. In the operations part, training (8.0) is the only process that reads the public datasets. Its output, the checkpoints, logs and evaluation results, enters the model store (D4). Model versions are registered and promoted from there (6.0), and the runs are copied to MLflow (9.0). The drift monitor (7.0) compares the prediction log with the reference distribution stored with each model version.

<!-- FIGURE: fig_dfd_level1.png | {#fig:dfd1} Level-1 data flow diagram of DermaCheck || Online processes (top); operations and offline training (bottom). -->

**Sequence diagrams.** Figure {@fig:seqpredict} shows the main flow, the analysis of an image by a signed-in user. Invalid uploads are rejected before the model runs. A valid image passes through the classifier under a lock, because Grad-CAM needs a backward pass on the shared model. The result is stamped with the model version and recorded in the prediction log, and it is saved to the user's history only when the token is valid.

<!-- FIGURE: fig_seq_predict.png | {#fig:seqpredict} Sequence diagram: analysing a lesion image as a signed-in user -->

Figure {@fig:seqauth} shows sign-in and history retrieval. The password is verified against its PBKDF2 hash with a constant-time comparison. Only the hash of the session token is stored. Every history query is restricted to the signed-in user, so another user's item returns 404 rather than revealing that it exists. An expired token makes the client sign out and tell the user why.

<!-- FIGURE: fig_seq_auth.png | {#fig:seqauth} Sequence diagram: signing in and opening a saved result -->

Figure {@fig:seqmlops} shows the MLOps flow. An operator registers and promotes a model version. The server, when restarted, resolves the production version from the registry and refuses to start if the checkpoint's checksum differs from the registered one. Later, the operator reads the drift status computed from the prediction log.

<!-- FIGURE: fig_seq_mlops.png | {#fig:seqmlops} Sequence diagram: releasing a model version and monitoring it for drift -->

### 3.3.3 System Workflow

Seen from the user's side, one analysis proceeds as follows:

1. The user signs in on the web or mobile application and opens the check page.
2. The user takes a photograph of the skin area or chooses one from the computer or the phone's library; the mobile application crops it to a square and downscales it.
3. The client sends the image to the server in an HTTP request, together with the session token.
4. The server validates the file, corrects its orientation, checks its quality and preprocesses it exactly as during evaluation.
5. The selected model classifies the image with test-time augmentation; the server derives the malignancy risk and the uncertainty flag and computes the Grad-CAM map.
6. The server stamps the result with the model version, writes an anonymous record to the prediction log and saves the result to the user's history.
7. The client displays the result slip: category, probabilities, risk level and advice, Grad-CAM view, warnings and the limitations of the model.

### 3.3.4 Summary

The application is a client–server system in which a single inference API serves a web and a mobile client. The design diagrams document its components, where they run, how personal data flows, and the three main runtime flows. Inference, explanation and safeguards are all computed on the server, so both clients show the same result, produced by a model version that can be traced.

## 3.4 Data Preparation and Model Training

This section describes the datasets and their preparation, and the implementation environment and training procedure.

### 3.4.1 Preparation

**Training data.** The models are trained on Fitzpatrick17k-C [10]. The study uses the official split of the cleaned release instead of creating a new one. Because duplicates and near-duplicates were assigned to the same partition when the split was built, images of the same lesion cannot appear in both training and test sets. Each image is labelled with the three-partition label of Fitzpatrick17k. The images were obtained from the original Fitzpatrick17k release and matched to the cleaned metadata through their MD5 hash; all 11,394 images were found. Table {@tab:fitzsplit} gives the number of images of each class in the three partitions, and Table {@tab:fitztone} gives the distribution of skin types.

**Table {#tab:fitzsplit}: Fitzpatrick17k-C partitions used for training and in-domain testing**

| Partition | Benign | Malignant | Non-neoplastic | Total |
|---|---|---|---|---|
| Train | 1,056 | 1,177 | 5,742 | 7,975 |
| Validation | 151 | 168 | 820 | 1,139 |
| Test | 300 | 338 | 1,642 | 2,280 |
| **Total** | **1,507** | **1,683** | **8,204** | **11,394** |

**Table {#tab:fitztone}: Distribution of Fitzpatrick skin types in Fitzpatrick17k-C**

| Skin type | Unknown | I | II | III | IV | V | VI |
|---|---|---|---|---|---|---|---|
| Images | 296 | 2,353 | 3,649 | 2,160 | 1,684 | 879 | 373 |
| Of which test | 61 | 456 | 739 | 430 | 356 | 161 | 77 |

**External test data.** Two datasets are used only for testing, as binary malignant-versus-non-malignant tasks. In DDI [9], the malignancy label is provided directly. In PAD-UFES-20 [12], basal cell carcinoma, squamous cell carcinoma and melanoma are labelled malignant, and actinic keratosis, nevus and seborrheic keratosis non-malignant, following the cancer/non-cancer grouping of the original publication. Skin types are grouped into I–II, III–IV and V–VI, as in DDI. Table {@tab:external} summarises the two datasets.

**Table {#tab:external}: External test datasets**

| Dataset | Images | Malignant | Non-malignant | Biopsy-confirmed | I–II | III–IV | V–VI |
|---|---|---|---|---|---|---|---|
| DDI | 656 | 171 | 485 | 656 (100%) | 208 | 241 | 207 |
| PAD-UFES-20 | 2,298 | 1,089 | 1,209 | 1,342 (58.4%) | 1,029 | 454 | 11 |

PAD-UFES-20 contains only 11 images of types V–VI and 804 images without a skin-type label, so it is used to compare types I–II and III–IV only; DDI is the reference for the darkest skin types.

**Implementation environment.** The models are implemented in Python 3.11 with PyTorch 2.13 and the timm 1.0 library [23], which provides the pre-trained backbones. Training runs on a workstation with an NVIDIA GeForce RTX 4060 GPU (8 GB) under Ubuntu Linux. Every run saves its configuration, environment information, a per-epoch log and the best checkpoint (with the class names, architecture name and input size, which the inference server reads directly).

### 3.4.2 Training the Model and Hyperparameters

All models are trained with the same configuration, summarised in Table {@tab:hparams}. Effective batch size is obtained through gradient accumulation so that each model fits in 8 GB of GPU memory.

**Table {#tab:hparams}: Training hyperparameters (shared by all backbones)**

| Hyperparameter | Value |
|---|---|
| Pre-trained weights | ImageNet (ConvNeXt-Tiny and EfficientNetV2-S: ImageNet-22k → 1k; EfficientNet-B0: JFT noisy-student → 1k; ResNet-50: ImageNet-1k "A1" recipe) |
| Input size | 256 (EfficientNet-B0), 224 (ResNet-50, ConvNeXt-Tiny), 300 (EfficientNetV2-S) |
| Optimiser | AdamW, weight decay 0.05, betas (0.9, 0.999) |
| Learning rate / epochs | Head 1e-3 / 3 → last 2 stages 5e-4 / 5 → all layers 1e-4 / ≤24 (cosine, warm-up) |
| Batch size | 24 (32 for ResNet-50) × 2 accumulation steps |
| Loss | Focal loss, γ = 2, label smoothing 0.1 |
| Regularisation | Dropout 0.3, drop path 0.2, mixup 0.2 / CutMix 1.0 (p = 0.5), gradient clipping 1.0 |
| Mixed precision | FP16 automatic mixed precision, channels-last memory format |
| Sampling | Class-balanced (select by val macro-F1) or natural (select by val accuracy) |
| Early stopping | 8 epochs without improvement |
| Test-time augmentation | Original + horizontal flip + vertical flip |
| Random seed | 42 |

### 3.4.3 Model Training

Each of the four backbones is trained twice, once with each sampling strategy, giving eight runs with identical hyperparameters (Table {@tab:hparams}). During training, the validation set is evaluated after every epoch without test-time augmentation; the best checkpoint is then evaluated once on the test set with test-time augmentation. External datasets and skin-type information are never used for training or model selection.

## 3.5 Image Processing in the System

### 3.5.1 API Design

The server exposes the endpoints listed in Table {@tab:api}.

**Table {#tab:api}: Endpoints of the inference API**

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Server status, inference device and the model version being served |
| GET | `/api/model` | Architecture, parameter count, input size, class descriptions, test metrics, accuracy by skin type and the served version (name, stage, checksum) |
| GET | `/api/models` | The model registry: every evaluated version with its stage and metrics |
| POST | `/api/predict` | Upload one image (multipart form, ≤ 10 MB); optional query parameters `gradcam` and `tta`. Returns the prediction stamped with `model_version`; with a valid token the result is also saved to the user's history |
| POST | `/api/auth/register`, `/login`, `/logout` | Create an account, sign in (returns a token), sign out |
| GET | `/api/auth/me` | The signed-in user |
| GET, DELETE | `/api/history`, `/api/history/{id}` | List, open or delete the signed-in user's results |
| GET | `/api/monitoring` | Daily prediction statistics and drift status (operators listed in `ADMIN_USERS` only) |

The response of `/api/predict` contains the predicted class with its confidence and a short description, the probabilities of all classes, the malignancy risk (level, probability and advice), an uncertainty flag with the normalised entropy, a list of warnings, a disclaimer, the inference time, and the input and Grad-CAM images encoded as JPEG data URLs. Invalid input is rejected with explicit messages: a non-image file returns HTTP 415, a file larger than 10 MB returns 413, and a corrupted image returns 400. Because the backward pass needed for Grad-CAM must not run concurrently on one model instance, requests are serialised with a lock.

The server reads the architecture name, the class list and the input size from the checkpoint saved during training, and it chooses which checkpoint to load from the model registry (Section 3.8), so switching to another model requires no code change.

### 3.5.2 Inference Pipeline

For each request, the server performs the following steps:

1. **Decoding:** the uploaded bytes are decoded with Pillow; the image is rotated according to its EXIF orientation tag (phone photographs often store rotation as metadata) and converted to RGB.
2. **Quality checks:** warnings are raised if the shorter side is below 96 pixels, if the grey-level standard deviation is below 10 (an almost uniform image), or if the mean brightness is below 30 or above 235.
3. **Preprocessing:** the image is resized and centre-cropped to the input size of the model and normalised with ImageNet statistics, exactly as in Section 3.1.3.
4. **Prediction:** softmax probabilities are averaged over the original image and its horizontal and vertical flips (Equation 2.7).
5. **Uncertainty and risk:** the prediction is flagged as uncertain if the top probability is below 0.6 or the normalised entropy $H(\hat{p})/\log C$ exceeds 0.85; the risk level is derived from $\hat{p}_{\text{malignant}}$ (Equation 3.1).
6. **Explanation:** a Grad-CAM map is computed for the predicted class and overlaid on the input.

### 3.5.3 Grad-CAM Implementation

The map is normalised to [0, 1], upsampled to the input size, coloured with a blue-to-red colour map, and blended with the input image (55% image, 45% heat map). The implementation uses the `forward_features` and `forward_head` interface of timm, so the same code works for ConvNeXt, EfficientNet and ResNet without architecture-specific hooks. The interface states that the map is an approximate explanation, not a confirmed lesion location.

## 3.6 Web and Mobile Applications

### 3.6.1 Web Application

The web application requires the user to sign in and has four pages: the history, a check page, the information about the model and the account. The history is the home page; on wide screens it opens as a two-page spread with the list of checks on the left and the selected result on the right, and on phones it becomes a single column. On the check page the user drags and drops a photograph, chooses a file or, on a phone, opens the camera; the image is shown in a square frame and is analysed as soon as it is chosen, and the result is saved to the history. The result slip contains the predicted category with its description and confidence, the malignancy risk level and advice, the probability of each category, a switch between the cropped input and the Grad-CAM overlay, the warnings, the limitations of the model and the model version. The "About the model" page shows the architecture, the test accuracy and macro-F1, the accuracy for each Fitzpatrick skin type and the sensitivity on the external datasets. A photography guide is shown the first time a user signs in.

The interface is written in Vietnamese. Its visual identity is modelled on the paper health booklet that Vietnamese patients bring to a clinic (*sổ khám bệnh*): a blue cover bar, blue-grey "pages" and dark navy text. Each check is one numbered page of the booklet, and its number never changes, even when other checks are deleted. The result is presented as a slip with dotted-leader field rows (date, time, model version and the probability of each category), the conclusion in a large serif type, and the malignancy risk as a tilted rubber stamp. The stamp colours (red, ochre and green) are used only for the three risk levels, so that they keep their meaning, and violet is used only where the model describes itself (its version, or the note that a prediction is uncertain). Every slip ends with a block titled "What to know about this result", which states that the result is not a diagnosis and gives the model's measured sensitivity on dark skin. Titles and verdicts use Noto Serif and all other text uses Be Vietnam Pro; both typefaces support Vietnamese diacritics. The application supports keyboard navigation with visible focus and respects the operating system's reduced-motion setting.

### 3.6.2 Mobile Application

The mobile application provides the same functions in a form designed for phones and shares the booklet design of the web application, while keeping native conventions such as a bottom sheet for choosing the photo source, safe areas and back navigation. After sign-in, the main tab is the history, grouped by day, with a small risk stamp on each row; a second tab shows the information about the model. A button docked at the bottom of the screen, "Check a skin area", opens a sheet with "Take photo" and "Choose from library". The camera and gallery are accessed with expo-image-picker, which asks the user for permission with a Vietnamese explanation, and the user crops the photograph to a square around the lesion. Before upload, the photograph is downscaled to at most 1,280 pixels on the longest side and compressed as JPEG, which keeps uploads small without affecting the model, whose input is at most 300 pixels. The analysis starts immediately, and the result slip, which mirrors the web report, is saved to the history. A photography guide opens automatically the first time a user signs in on a device, and a settings screen lets the user sign out, delete the history and enter the address of the inference server, which is stored on the device.

Because the server runs on a local network in this prototype, the application is configured to allow HTTP connections to local addresses (App Transport Security on iOS and cleartext traffic on Android), and on iOS it declares why it needs access to the local network, which the system asks the user to allow on first use.

## 3.7 Accounts and Per-User History (Persistence Layer)

Both applications require the user to sign in, and every result is then saved to that user's history. The API itself also accepts an analysis request without a token, in which case the result is returned but not saved to any history. The persistence layer is a single SQLite database accessed only by the API; its tables are listed in Table {@tab:schema}.

**Table {#tab:schema}: Tables of the application database**

| Table | Content | Notes |
|---|---|---|
| `users` | user name, display name, password salt and hash, creation time | Password hashed with PBKDF2-HMAC-SHA256, 200,000 iterations, 16-byte random salt |
| `sessions` | SHA-256 of the session token, user, expiry | Token of 256 random bits sent to the client; only its hash is stored; expires after 30 days |
| `analyses` | user, time, full result (including the cropped image and the Grad-CAM overlay) | The user's history; at most 200 results per user, oldest removed first |
| `predictions` | time, model version, predicted class, confidence, malignancy probability, risk level, uncertainty flag, number of quality warnings, inference time | Monitoring log written for every prediction, signed in or not; contains no image and no user identity |

Every history query filters on the signed-in user, so one user cannot read or delete another user's results, and a wrong user name and a wrong password return the same message so that the login form does not reveal which accounts exist. The mobile application keeps the token in the operating system's secure storage (Keychain on iOS, Keystore on Android); the web application keeps it in the browser's local storage. In both clients the history is the home screen, and each saved result opens as the same result slip as a new analysis.

Three limitations remain. The prototype runs over HTTP, so passwords cross the local network unencrypted; there is no limit on failed sign-in attempts; and the server stores photographs of users' skin in their history without an explicit consent and retention policy, although users can delete any result at any time. All three must be addressed before a public deployment.

## 3.8 Model Versioning and Monitoring (MLOps Layer)

**Model registry.** Every model that may be served is recorded in a registry file (`models/registry.json`) maintained by a command-line tool. An entry records the version name, its stage (*production*, *staging* or *archived*), the training run it comes from, the path and SHA-256 checksum of the checkpoint, the architecture and sampling strategy, the in-domain and external metrics, and a reference distribution — the share of each predicted class, the mean confidence and the uncertain rate of the model on the Fitzpatrick17k-C test set. The four class-balanced models of Chapter 4 are registered (Table {@tab:registry}); ConvNeXt-Tiny is in production.

**Table {#tab:registry}: Model registry of the deployed system**

| Version | Stage | Accuracy | Macro-F1 | DDI AUROC | Checksum |
|---|---|---|---|---|---|
| `convnext-tiny-b-v1` | production | 0.837 | 0.746 | 0.558 | `aa78d5f903e3` |
| `effnetv2s-b-v1` | archived | 0.786 | 0.696 | 0.586 | `e7b09fd6c04b` |
| `effnet-b0-b-v1` | archived | 0.755 | 0.670 | 0.638 | `d569b89a1a95` |
| `resnet50-b-v1` | archived | 0.677 | 0.607 | 0.621 | `96c578805c92` |

At start-up the server loads the production version, or the version named in the `MODEL_VERSION` variable, recomputes the checksum of its checkpoint and refuses to start if it differs from the registry, so a weight file that was not the one evaluated cannot be served by mistake. Every prediction is stamped with the model version, which is stored with the user's history and shown on the result slip and in the "About the model" panel. Promoting another version is a single command followed by a restart; no code changes.

**Experiment tracking.** The training runs of Section 3.4 were executed before experiment tracking was added, so they were imported into MLflow afterwards from the files each run had saved: the full configuration as parameters; the training loss, learning rate and validation metrics of every epoch; the test, external and fairness metrics; and the configuration, log and evaluation files as artifacts. All twelve runs are tracked, in one experiment for the eight Fitzpatrick17k-C runs and one for the four preliminary runs. The registry is mirrored into the MLflow model registry, with the alias *production* pointing to the served version. The model weights are not uploaded; MLflow records their checksum instead. The JSON registry remains the single source of truth for serving, so the server does not depend on MLflow being available.

**Monitoring and drift detection.** Because no ground-truth label is available once the system is in use, its accuracy cannot be measured in operation. What can be observed is whether the predictions drift away from those seen during evaluation, which indicates that the incoming images differ from the training data. The monitor compares the share of each predicted class over a time window, $a_c$, with the reference share on the test set, $e_c$, using the population stability index, as defined in Equation 3.2:

$$\mathrm{PSI} = \sum_{c} (a_c - e_c)\,\ln\frac{a_c}{e_c} \quad (3.2)$$

Following common practice, a PSI below 0.1 is treated as stable, 0.1–0.25 as a shift to watch and above 0.25 as an alert. Two secondary signals are an uncertain rate more than twice the reference (13.8%) and a mean confidence more than 0.10 below the reference (0.72). No conclusion is drawn from fewer than 30 predictions. The statistics, per day and overall, are available to operators through `/api/monitoring` and as a Markdown report from a command-line script.

## 3.9 Packaging and Deployment

The server is packaged as one container image built in two stages: a Node.js stage compiles the web application, and a Python 3.13 stage installs the CPU build of PyTorch with pinned versions of the other dependencies, copies the server code, the registry and the evaluation results, and adds the compiled web application. The image (1.08 GB) runs as a non-root user and declares a health check on `/api/health`. Model weights are not baked into the image: the checkpoint directory and the registry are mounted read-only, so promoting a model only needs a restart, and the SQLite database lives in a named volume that survives restarts and upgrades. A Docker Compose file starts the API with one command and, in an optional profile, an MLflow server that reads the tracking database of Section 3.8. The deployment was built and tested with Podman 5.8 and Docker Compose on an Apple-silicon Mac.

Containers on macOS cannot use the Apple GPU, so the container runs the model on the CPU. For development and demonstrations on the Mac, the same server can also be started natively with Apple's MPS backend by a shell script. The mobile application can be run in Expo Go during development, but it is also built as a native application. For iOS, `expo prebuild` generates the Xcode project from the application configuration, and a script archives a release build with Xcode, with the JavaScript bundle embedded, as an unsigned IPA package. The package is installed on an iPhone with SideStore, which signs it on the device with a free Apple developer account; such signatures expire after seven days and are renewed from SideStore. An Android APK can be produced with the same configuration through an EAS build profile. No App Store or Play Store build was produced.
