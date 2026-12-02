# Signature ID

Few-shot handwritten signature verification and identification on Android, fully offline.

Take a photo of a signature and the app answers two questions:
- **Verify:** is this really this client's signature? (match / not a match)
- **Identify:** who signed this? (the best matching client, or "unknown signer")

A new client is enrolled from **only 3 signatures**, with no retraining. The model is **9 MB** and runs in **about 28 ms** on a mid-range phone (Redmi Note 10 Pro).

| Home | It's a match | Not a match (dark) | Crop |
|---|---|---|---|
| ![](docs/images/screen_home.png) | ![](docs/images/screen_verify_match.png) | ![](docs/images/screen_verify_reject_dark.png) | ![](docs/images/screen_crop.png) |

*Emulator screenshots with demo clients. The names are made up and the signatures come from a public dataset.*

**Download:** the latest APK is on the [Releases page](https://github.com/amar21-ai/signature-id/releases/latest) (Android 8.0+).

## How it works

![Pipeline](docs/images/pipeline.png)

Instead of training a classifier per person (3 images is far too few), one embedding network is trained once, offline, on 1,605 writers. It maps a signature to a 256-number unit vector, so that signatures of the same person are close, different people are far apart, and forgeries are far from the real owner.

On the phone, enrolling stores 3 vectors per client. To verify, the app compares the new signature with the normalised mean of the client's vectors (cosine similarity) and accepts it above a threshold fitted on validation writers. To identify, it compares against every client and answers "unknown" if nobody is close enough.

### Model
- **Teacher:** ConvNeXt-Tiny (ImageNet-22k), about 110 MB, used only for training.
- **Student (in the app):** MobileNetV4-Conv-Medium, distilled from the teacher, int8 ONNX, 9 MB.
- Input 1×160×320 grayscale, output 256-d L2-normalised embedding.

### Training
- **Sub-center ArcFace** for tight, well-separated writer clusters.
- **Forgery-aware batch-hard triplet loss:** every batch includes skilled forgeries of the same writers, so the model learns to push copies away.
- **Knowledge distillation:** cosine and relational (batch similarity matrix) distillation from the teacher.
- AdamW, cosine schedule with warm-up, EMA, early stopping on validation EER. Trained on Kaggle T4 GPUs.

### Data
Six public datasets with skilled forgeries, across Arabic, Persian, Bengali, Hindi and Latin scripts: ASVAR, UTSig, BHSig260 (Bengali and Hindi), CEDAR and a combined Kaggle collection. That's 1,605 writers and 55,387 images after removing 362 writers duplicated across datasets. Splits are writer-disjoint (70/10/20). Half the training images are turned into simulated phone photos (paper texture, lighting, shadow, perspective, blur, noise, JPEG).

The datasets are not included in this repo. They are research-use only; `ml/scripts/download_data.py` downloads them from Kaggle.

## Results

On test writers never seen in training (EER, lower is better):

| Model | Size | EER all | EER skilled forgeries | EER other people | Identification top-1 |
|---|---|---|---|---|---|
| Student, no distillation | 9 MB | 10.7% | 15.6% | 0.60% | 98.7% |
| Student + distillation | 9 MB | 9.8% | 14.5% | 0.44% | 99.3% |
| **Student + average scoring (shipped)** | **9 MB** | **9.3%** | **13.5%** | **0.43%** | **99.4%** |
| Teacher + average scoring | ~110 MB | 8.7% | 12.6% | 0.34% | – |

![Model comparison](docs/images/model_comparison.png)

- Distillation gets the 9 MB model most of the way to a teacher 12× its size.
- Other people are almost never confused. Skilled forgeries are the hard case.
- int8 quantization is lossless (9.83% vs 9.82% EER in fp32).

**Real phone test (in progress):** 24 of 25 genuine signatures accepted, 0 of 495 comparisons with other people accepted. Testing with forgeries on the phone is still being collected.

![Phone test](docs/images/phone_test_scores.png)

## The app

Kotlin, Jetpack Compose (Material 3 Expressive), OpenCV for Android, ONNX Runtime Android, SQLite.

- Camera or gallery capture, then a crop screen with a suggested box around the signature.
- Results with the checked signature next to the closest one on file, a similarity meter and a calibrated confidence.
- Balanced and Strict decision modes.
- Fully offline. Embeddings and reference images are encrypted with AES-256-GCM, with the key in the Android Keystore.
- When a new model ships, all clients are re-embedded from the stored ink images, so nobody has to sign again.
- Test mode builds a labelled real-world test set: captures are filed under each client, and after each check one tap marks it genuine or forgery.

### Same preprocessing in Python and Kotlin
The OpenCV preprocessing (lighting flattening, ink extraction, frame and ruled-line removal, crop and fit to 160×320) is defined in `ml/sigver/preprocess.py` and mirrored step by step in `Preprocessor.kt`. A parity test checks that both give the same pixels and embeddings.

## Repository layout

```
ml/sigver/      preprocessing, augmentation, data sampler, model, losses, training, evaluation, ONNX export
ml/scripts/     dataset download and indexing, duplicate checks, Kaggle runner, parity, phone evaluation, threshold refit
android/        the Android app (open this folder in Android Studio)
docs/           project report (PDF), design notes, images
```

## Running it

Python (3.12, with PyTorch, timm, onnxruntime, opencv-python, scikit-learn, pandas, kaggle):
```
python ml/scripts/download_data.py           # needs a Kaggle API token
python ml/scripts/build_index.py
python -m sigver.train --help                # from ml/, or use ml/scripts/kaggle_run.py for Kaggle GPUs
```

Android:
```
cd android
./gradlew assembleRelease
```
The trained model (`android/app/src/main/assets/sig_embedder_int8.onnx`) and its config are included, so the app builds without training. The bundled self-test and parity images are not included (they are made from the datasets); generate them with `ml/scripts/make_selftest.py` and `ml/scripts/parity.py`.

## Report

The full project report, with the datasets, design choices, all training runs, and the problems we hit and how we solved them, is in [docs/SignatureID_Project_Report.pdf](docs/SignatureID_Project_Report.pdf).

## References
- Hafemann, Sabourin, Oliveira. Learning features for offline handwritten signature verification using deep CNNs, 2017
- Dey et al. SigNet, 2017
- Deng et al. ArcFace, 2019; Sub-center ArcFace, 2020
- Hermans, Beyer, Leibe. In defense of the triplet loss, 2017
- Hinton et al. Distilling the knowledge in a neural network, 2015; Park et al. Relational knowledge distillation, 2019
- Liu et al. ConvNeXt, 2022; Qin et al. MobileNetV4, 2024
- Datasets: ASVAR, UTSig, BHSig260, CEDAR

## License

The code is MIT licensed (see [LICENSE](LICENSE)). The datasets are not covered by this license; they belong to their authors and are for research use only.

Built as a bonus project for DSAI308 (Deep Learning), 2026.
