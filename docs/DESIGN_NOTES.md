# Design notes (original plan)

> This is the planning document written at the start of the project. Some details changed later (for example the app now compares against the average of the client vectors, and enrollment asks for 3 separate signatures). See the main README and the project report for the final version.

## 1. The problem

Banks make clients sign papers for almost everything. We build an Android app that takes a photo of a signature and does two things:

- Identification (1 to N): "who signed this?" It compares the signature with all enrolled clients and answers for example "Amar", or "unknown" if it matches nobody.
- Verification (1 to 1): "is this really Amar's signature?" We pick a client and the app answers MATCH or NO MATCH with a confidence.

Challenges from the doctor:
1. It runs on the phone, so it must be small and fast.
2. Only 3 images per new client.

Constraints and answers from the doctor:
- Deadline: 2 weeks. Deliverables: the code and a working Android app.
- Android only is fine.
- Both kinds of negatives matter: other people's signatures AND forgeries (someone trying to copy the signature).
- The 3 enrollment images can come from one session.

### How the doctor will test it (the demo scenario)
1. The doctor signs once on paper and photographs that same signature 3 times from different angles. This is the enrollment.
2. The doctor signs again on paper. The app must say it is the doctor (genuine).
3. Someone else signs, probably also trying to copy the doctor's signature. The app must reject it.

What this means for the design:
- The 3 enrollment images are the same physical signature, so they show almost no natural variation. The model has to accept a new signing with natural variation it never saw at enrollment. We handle this with enrollment augmentation (section 8) and by NOT using the spread among the 3 references to tighten the threshold (it would be near zero and reject the doctor's own new signature).
- Photos from different angles mean perspective correction is critical (section 6).
- Rejecting a copy attempt needs the model to be trained with skilled forgeries as negatives (section 4).

## 2. Main idea: learn similarity, not clients

We never train a classifier with one class per client. With 3 images it would overfit, and every new client would need retraining on the phone.

We train one embedding network offline, once, on public signature datasets with hundreds of writers and their forgeries. It maps a signature image to a 256-number unit vector so that:
- signatures of the same person are close
- signatures of different people are far apart
- forgeries are far from the real owner

This is a Siamese network (shared-weight network that compares signatures), trained with stronger modern losses. The phone never trains anything:
- Enrollment: embed the 3 photos (plus augmented copies), store the vectors under the client's name. Adding a client is instant.
- Identification: embed the new signature, compare with all clients, best match wins, below threshold = "unknown".
- Verification: embed, compare with the claimed client's vectors, accept if the score is above the threshold.

## 3. Model

We use teacher-student training (knowledge distillation) to get big-model accuracy at phone speed.

### Teacher (big, accurate, offline only)
- ConvNeXt-Tiny pretrained on ImageNet-22k (timm), about 28M parameters.
- Trained first with the full metric-learning losses.

### Student (the model that runs on the phone)
- MobileNetV4-Conv-Medium pretrained on ImageNet (timm). MobileNetV4 (2024) is the newest MobileNet family and is designed to be fast on real phone hardware.
- Backup student: MobileNetV3-Large (if any export problem appears).
- Trained with the same losses plus distillation: it learns to reproduce the teacher's embeddings.

### Shared details
- Input: 1-channel grayscale, 160 x 320 (signatures are wide; timm adapts the pretrained first layer to 1 channel).
- Head: global pooling, Linear to 256, BatchNorm, L2 normalization. Output = 256-d unit vector.
- Normalization of pixel values is done inside the model, so the app only feeds 0..1 pixels.

### Losses
1. Sub-center ArcFace over the training writers (genuine signatures only). Gives tight, well separated writer clusters and is robust to noisy samples.
2. Forgery-aware triplet loss with batch-hard mining. Each batch has P writers x K genuine signatures plus some skilled forgeries of the same writers. For every anchor, the hardest negative is often a forgery of the same person. This teaches forgery rejection.
3. Distillation loss for the student: cosine distance between student and teacher embeddings, plus matching the similarity matrix of the batch (relational distillation).

### Training tricks
- AdamW, cosine learning rate schedule with warmup, EMA of weights.
- Mixed precision (fp16) only for the ConvNeXt teacher. Both MobileNets give NaN in fp16 on Turing GPUs (Kaggle T4, our T2000), so the students train in fp32. They are small, so this costs little.
- Lower learning rate for the pretrained backbone than for the new head.
- Early stopping on validation EER (not on loss).

## 4. Data

### Public datasets (all have skilled forgeries)
All are downloaded from Kaggle (ml/scripts/download_data.py).
- ASVAR (Arabic): 70 writers, 1711 genuine + 1752 forged. These are real phone photos of signatures on paper, the closest data to our app.
- UTSig (Persian, close to Arabic script): 115 writers, 3105 genuine + 5175 forged (skilled, simple and opposite-hand).
- BHSig260 Bengali: 100 writers, 2400 genuine + 3000 forged.
- BHSig260 Hindi: 160 writers, 3840 genuine + 4770 forged.
- CEDAR (English): 55 writers, 1320 genuine + 1320 forged.
- "Combined" Kaggle collection (manishvem/signatures-dataset): 1487 people with genuine + forged signatures, many scripts. It is an aggregation of other datasets, so we removed duplicates (see below). 1106 new writers remain.
- GPDS Synthetic was dropped (license request takes too long). "arabic-signature-data" on Kaggle turned out to be an exact copy of ASVAR, so it is not used.

Total after cleaning: 1605 writers, 55387 images (26150 genuine, 29237 forged).

Mixing many scripts makes the model learn "same writer" in general, not one language. Arabic and Persian data help with Arabic signatures in our banks.

### Duplicate removal (important for honest results)
If the same person is in two datasets under different ids, they can end up in train and test, and the test score would be too optimistic. We compare small thumbnails of all genuine images (cosine > 0.97 counts as a copy):
- 362 writers of the combined set were copies of BHSig Hindi (152), BHSig Bengali (100) and CEDAR (110, CEDAR was inside it twice). They were removed from the combined set.
- 19 more writer ids inside the combined set were repeats of 8 people. One id per person is kept.
Scripts: build_index.py (cross-dataset), check_dups.py + merge_dups.py (inside the data).

### Splits
- Always split by writer. Test writers are never seen in training, because every new bank client is a stranger to the model.
- Per dataset: 70% train, 10% validation, 20% test writers. Fixed random seed, saved to a file.
- Extra: cross-dataset test (train without CEDAR, test on all of CEDAR) to measure generalization.

### Our own phone data
- Classmates and family sign on paper about 6 times each, and others try to copy some of them.
- Photographed with our phone from different angles and lighting, like the demo.
- Used ONLY to test and to calibrate the final threshold for phone photos, never to train.
- The app has a data collection mode that saves processed crops for this.

## 5. Making scans look like phone photos (domain gap)

Public datasets are flat scans. The app sees photos. During training we simulate the camera:
1. Take the scanned signature ink.
2. Paste it on a procedurally generated paper background (texture, color tint, noise).
3. Add a lighting gradient and soft shadow, random perspective warp, blur, sensor noise, JPEG compression.
4. Then run our normal preprocessing on it, exactly like the app would.

So the model trains on what the preprocessing produces from a photo, not on clean scans.

Other augmentation: rotation +-8 degrees, scale, shear, stroke width change (dilate/erode), elastic distortion (natural signing variation).

## 6. Preprocessing (one spec, OpenCV in both Python and Android)

We use OpenCV in Python and OpenCV for Android with the same function calls and parameters, so the app reproduces training exactly.

Capture side (app only): Google ML Kit Document Scanner finds the paper edges and corrects the perspective. This fixes photos taken from different angles before anything else.

Then the shared pipeline (ml/sigver/preprocess.py and android/.../ml/Preprocessor.kt):
1. Grayscale, downscale so the longest side is at most 1024.
2. Illumination flattening: divide the image by its background estimate (31x31 morphological closing). Removes shadows and lighting gradients.
3. Otsu threshold (capped at 220) to get the ink mask.
4. Remove frame lines: thin, isolated, perfectly straight horizontal/vertical lines that are in the outer band of the image or span 85% of it. These are signature-box frames in scans and table/paper edges in photos. Many combined-set images had box frames, and without this step the model could learn "frame = forgery". The thickness and isolation tests make sure straight parts of real strokes are not removed (checked by eye on 900 images).
5. Remove specks, and small marks far from the main strokes.
6. Ink intensity image: background = 0, ink = darkness, contrast-normalized (90th percentile of ink = 255) so different pens and scanners look alike.
7. Crop to the ink with a 4 px margin, resize keeping the aspect ratio, center on a 160 x 320 canvas.

Rounding is done half-up in both languages (Python round() is half-even, Kotlin Math.round is half-up).

Parity test result (emulator, 20 simulated phone photos): pixel-identical preprocessing (max difference 0) and identical embeddings (cosine 1.00000). To repeat it on the real phone: start the app with `adb shell am start -n com.dsai.sigver/.MainActivity --ez parity true`, pull the files/parity folder, then run ml/scripts/parity.py check.

## 7. Scoring, thresholds and confidence

- Score = cosine similarity between the query embedding and the client's stored embeddings. We evaluate max, mean, and prototype (mean vector), and keep the best on validation.
- Calibration: a logistic regression maps the score to a probability, so the app can show "92% match".
- Threshold: chosen on validation writers. For a bank we prefer low False Acceptance (FAR), so we use a threshold for FAR around 1% on skilled forgeries, and report the EER too. The final threshold is checked on our phone data.
- Identification is open-set: best match below the threshold means "unknown client".
- Enrollment quality check: the 3 references must be similar to each other, otherwise the app asks for a re-capture (catches a bad crop or a wrong photo).

## 8. Enrollment augmentation (fixes the "same signature 3 times" problem)

At enrollment the app also embeds a few augmented versions of each reference (small elastic distortion, stroke width change, small rotation). That gives about 15 vectors per client that cover some natural variation instead of 3 nearly identical ones. Cost: about 15 forward passes, well under a second, once per client. We measure on test writers whether this helps (with 3 references taken from the same signature vs different signatures).

## 9. Evaluation

### Few-shot protocol
For every test writer, pick 3 genuine signatures as references. Positives: the other genuine signatures. Negatives: skilled forgeries of that writer, and genuine signatures of other writers (random forgeries). Repeat with 10 random reference picks and average.

We also run a "demo-like" protocol: references = 3 augmented views of ONE genuine signature (simulates photographing the same signature from 3 angles).

### Metrics
- Verification: EER, FAR and FRR (skilled and random separately), ROC and AUC.
- Identification: top-1 and top-5 accuracy, unknown-writer rejection rate.
- Mobile: model size, latency on the phone, RAM.

### Baselines and ablations
- Baselines: ImageNet features with no training, classic Siamese with contrastive loss (SigNet style), teacher model (upper bound).
- Ablations: 1/2/3/5 references, with/without camera simulation, with/without forgery-aware triplet, with/without distillation, with/without enrollment augmentation, float32 vs int8.

### Targets
- Under 50 ms per signature on a mid-range phone (preprocessing + model). On the PC emulator the whole pipeline already takes about 45 ms.
- Model size: about 9 MB if int8 is lossless, otherwise about 33 MB in fp32 (MobileNetV4-Medium has 8.8M parameters, so the old 5 MB goal would need a weaker model).
- No accuracy loss from export: fp32 ONNX is exact, and int8 is only used if it loses less than 0.5 EER points.

### Results (test writers never seen in training)
EER in %: all / skilled forgeries / other people (random forgeries). Score = max cosine to the 15 stored vectors.

| Model | Size | Phone-like photos | Demo enrollment (1 signature photographed 3x) | Identification top-1 / unknown rejected |
|---|---|---|---|---|
| Student without teacher | 9 MB | 10.7 / 15.6 / 0.60 | 12.9 / 18.9 / 1.25 | 98.7% / 96.6% |
| Student with distillation (in the app) | 9 MB | 9.8 / 14.5 / 0.44 | 12.4 / 17.9 / 0.91 | 99.3% / 98.2% |
| Teacher ConvNeXt-Tiny (offline only) | about 110 MB (fp32) | 9.1 / 13.5 / 0.39 | 11.9 / 17.2 / 0.87 | 99.4% / 98.6% |

- Distillation helps: the student gets most of the way to the teacher at phone size.
- Other people's signatures are almost never confused (under 0.5% EER). Skilled forgeries are the hard part, as expected.
- Enrolling from one physical signature (the demo) costs about 2.5 points compared with 3 different signatures.
- int8 is lossless after the calibration search (9.83% vs 9.82%).
- Hardest dataset is UTSig (Persian).

## 10. Export to the phone

- PyTorch to ONNX, opset 17, pixel normalization inside the graph. fp32 ONNX matches PyTorch exactly (cosine 0.9999998).
- Int8 static quantization (QDQ, per-channel) with three calibration methods (MinMax, Percentile, Entropy). The one closest to fp32 on held-out images is kept. In our test Percentile was clearly best (mean cosine 0.96 vs 0.89).
- Int8 is shipped only if it is practically lossless (mean cosine >= 0.98 and EER at most 0.5 points worse). Otherwise the fp32 model is shipped (about 33 MB, still fast). The demo matters more than 25 MB.
- Threshold and calibration are fitted on validation writers with the model that is actually shipped, including demo-like references.
- Output: the model file + model_config.json (input size, thresholds, calibration, enrollment settings, preprocessing constants), copied into android/app/src/main/assets.

## 11. Android app (native Kotlin)

### Stack
- Kotlin + Jetpack Compose (UI)
- Capture with the phone's own camera app or the gallery, then an in-app crop screen with a suggested box around the signature (Google ML Kit Document Scanner was tried first, but it failed on our test phone and kept page clutter like binding holes)
- OpenCV for Android (preprocessing, same as Python)
- ONNX Runtime Android (inference)
- Plain SQLite. Every embedding and reference image is encrypted with AES-256-GCM using a key kept in the Android Keystore (it never leaves the secure hardware)
- Everything runs offline on the phone: fast, no internet, signatures never leave the device

### Screens
1. Home: Enroll, Identify, Verify, Clients
2. Enroll: name and ID, capture 3 signatures, quality check, save
3. Identify: capture, best match with confidence, or "unknown"
4. Verify: choose a client, capture, MATCH / NO MATCH with confidence
5. Clients: list, view references, delete
6. Settings / debug: threshold view, inference time, data collection mode

### Storage
- clients(id, name, ext_id, created)
- refs(client_id, augmented, model_version, emb = encrypted 256 floats, ink = encrypted PNG of the ink crop for original captures)
- Each client has 15 vectors: 3 captures + 4 augmented views of each.
- If a new model version is shipped, the app re-embeds everyone from the stored ink crops at start, no re-signing needed.
- 1000 clients x 15 vectors x 256 floats is about 15 MB, and a brute-force search over all of them takes a few milliseconds.

### Debug tools (adb)
- `--ez parity true`: runs the parity images and writes results to the app's files/parity folder.
- `--ez selftest true`: replays the demo scenario with bundled images (enroll A from 3 photos of one signature, enroll B, then A's new signature, a forgery of A, B's new signature). Results in logcat tag SigSelfTest.
- Settings > Data collection: saves every capture (raw + processed) under a label, to build the phone test set.

## 12. Project structure

```
D:\signature_project\
  README.md
  .venv\                   Python environment (local)
  data\
    raw\                   downloaded datasets
    processed\             ink crops + index.csv (writer-disjoint splits)
  ml\
    sigver\                Python package
      preprocess.py        shared preprocessing spec (mirrored in Preprocessor.kt)
      augment.py           signer variation, scan -> phone photo simulation, enrollment views
      data.py              splits, P x K (+ forgeries) sampler, datasets
      model.py             backbone + embedding head
      losses.py            sub-center ArcFace, forgery-aware triplet, relational distillation, contrastive baseline
      train.py             training loop (teacher, student, baselines)
      evaluate.py          few-shot and demo protocols, EER / FAR / FRR, identification
      export.py            ONNX export, int8 search, threshold + calibration, app config
    scripts\
      download_data.py     Kaggle downloads
      build_index.py       process all datasets, cross-dataset duplicate removal, splits
      check_dups.py, merge_dups.py   duplicates inside the data
      kaggle_run.py        run prep / training on Kaggle GPUs from this PC
      parity.py            Python vs Android parity test
      make_selftest.py     images for the app self-test
  models\                  checkpoints, exported models, Kaggle outputs
  android\                 Kotlin app (open this folder in Android Studio)
```

### How to run
- Python env: D:\signature_project\.venv\Scripts\python
- Kaggle (token in C:\Users\ENG\.kaggle\access_token): `python ml/scripts/kaggle_run.py code`, then `push prep`, `push teacher`, `push student`, `fetch <stage>`.
- Android build: `cd android` then `gradlew assembleDebug`, with JAVA_HOME = Android Studio's jbr and GRADLE_USER_HOME on D: (C: is almost full).

## 13. Work plan (2 weeks)

Week 1: model
- Day 1: environment, download datasets, unified index, writer-disjoint splits, preprocessing.
- Day 2: camera simulation, augmentation, evaluation code, ImageNet-features baseline (tests the evaluation code).
- Day 3-4: teacher training on Kaggle GPU. Meanwhile start the Android project.
- Day 5-6: student distillation training, ablations.
- Day 7: threshold and calibration, ONNX export, int8, parity check.

Week 2: app and real-world testing
- Day 8-10: app (scanner, OpenCV preprocessing, ONNX inference, Room, all screens), Python/Android parity test.
- Day 11-12: collect phone data from classmates, measure real FAR/FRR, final threshold, latency on the phone.
- Day 13: rehearse the exact demo scenario many times, fix problems.
- Day 14: polish, release APK, results write-up.

## 14. Risks

- Scan vs photo gap: document scanner, illumination flattening, camera simulation, phone test set.
- Skilled forgeries are hard even for humans: forgery-aware training, low-FAR threshold, report skilled and random separately.
- Python and app preprocessing differ: same OpenCV calls, parity test.
- Enrollment from one physical signature: enrollment augmentation, no reference-spread threshold, demo-like protocol in evaluation.
- Kaggle GPU quota (about 30 h/week): debug locally on the T2000 first, only run full training on Kaggle.
- Dataset licenses: research use only, cite them, do not redistribute.

## 15. References

- Hafemann, Sabourin, Oliveira. Learning features for offline handwritten signature verification using deep CNNs (SigNet), 2017
- Dey et al. SigNet: Convolutional Siamese Network for Writer Independent Offline Signature Verification, 2017
- Deng et al. ArcFace, 2019, and Sub-center ArcFace, 2020
- Hermans, Beyer, Leibe. In Defense of the Triplet Loss for Person Re-Identification (batch-hard), 2017
- Park et al. Relational Knowledge Distillation, 2019
- Liu et al. A ConvNet for the 2020s (ConvNeXt), 2022
- Qin et al. MobileNetV4: Universal Models for the Mobile Ecosystem, 2024
- Pal et al. BHSig260, 2016. Soleimani et al. UTSig, 2016. Kalera et al. CEDAR, 2004.
