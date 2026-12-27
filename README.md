<div align="center">

# ID Document Detection & Photo Quality Check

**Finds an ID card or passport in a phone photo, straightens it, and says whether the photo has to be taken again because of glare, blur, bad light or missing edges. From a good passport photo it also reads the data, so the customer only has to check it. All four corners were in the right place in 99% of 1,800 test images. A tuned OpenCV baseline managed 41.5%.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14-EE4C2C?logo=pytorch&logoColor=white)
![YOLO26](https://img.shields.io/badge/YOLO26-pose-0B23A9)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU-005CED?logo=onnx&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-demo-FF4B4B?logo=streamlit&logoColor=white)
[![tests](https://github.com/ddapppa/id-document-quality-check/actions/workflows/tests.yml/badge.svg)](https://github.com/ddapppa/id-document-quality-check/actions/workflows/tests.yml)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL%20v3-blue.svg)](LICENSE)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Daffa%20Nayottama-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/daffanayottama/)

</div>

<div align="center">
<img src="reports/figures/demo.gif" alt="Demo of a simulated bank app: the first passport photo is cut off and the second has glare, so both have to be taken again. The third is accepted, the form is filled in from the passport, and the customer corrects the surname" width="90%">
<br><sub>Local demo in Indonesian, a simulated bank app: cut off → glare → accepted → the form is filled in from the passport → the customer corrects the surname, and the change is marked for a second check. The passport is a mock-up from the MIDV-2020 dataset, with a computer-generated face.</sub>
</div>

---

## Highlights

- **Corners in the right place in 99.5% of the test images** (796 of 800), and in **98.5%** (985 of 1,000) for two document types the model had never seen. The OpenCV baseline reaches 41.5% in both groups.
- **82 of 83 bad photos rejected, and only 1 of 221 good ones.** Between the two are 56 borderline photos, most of them a little dark. The app is strict and rejects half of those as well.
- **Passport data completely right in 103 of 107 accepted test photos.** Two names had a mistake and two passports were not read. That is why the customer checks the form, and every change is marked ([details](#reading-the-passport-data)).
- **A high score hid a blind spot.** Documents lying sideways were almost never found, although the test score was 99.5%. The failures gave it away, and it was fixed without new training ([details](#5-what-nearly-went-wrong)).
- **INT8 was not worth it on this CPU.** The files are three times smaller, but the models are hardly faster and the corners less exact. The app uses the original FP32 models.
- **Light enough for a normal computer:** 27 MB of models, and 0.2 to 0.45 seconds per 9-megapixel photo on two CPU cores. No GPU needed.

This is a portfolio prototype, **not a system for real identity checks (e-KYC)**. It has only seen mock-ups of foreign documents, not Indonesian ID cards (KTP).

---

## 1. Problem

People who open an account online photograph their own ID card. If the photo is blurred, dark or cropped and nobody notices until it has been sent, they have to start again. This project checks the photo right away: where is the document, is it complete, and can it be read?

Five questions:

1. How exactly can a model find the document and its four corners?
2. How well does it recognise each quality problem?
3. How fast is it on a CPU, and what does INT8 quantization cost?
4. Does it still work on document types it has never seen?
5. Can it fill in the customer's form from a passport? (added after the first four had been answered)

## 2. Data

[MIDV-2020](https://arxiv.org/abs/2107.00396) contains 1,000 mock documents: five types of ID cards and five types of passports, each from a different country. Every document was photographed with one phone and filmed with another (iPhone XR and Samsung S10), in conditions such as low light, reflections, a steep angle or a busy background. This project uses all 1,000 photos and 4,000 video frames, four from each clip, plus 96 extra frames as examples of blurred and readable text.

| Part | Documents | Used for |
|---|---|---|
| Training | 60% of 8 document types | Training both models |
| Validation | 20% of the same 8 types | Choosing models and limits |
| Test, known types | 20% of the same 8 types: 160 photos, 640 frames | Final numbers |
| Test, new types | Albanian ID card and Azerbaijani passport: 200 photos, 800 frames | Final numbers for types never seen in training |

- **No document appears in two parts.** The photo and the video show the same document, so the data is split by document number and not by file.
- **Quality problems for training are mostly artificial:** blur, glare, darkness and overexposure are added to clean photos. 314 real photos and frames from the training part were added later, because the model still missed some real glare and called some readable frames blurred.
- **Quality is tested on real photos and frames.** Their labels for blur, glare and overexposure come from an **AI assistant (Claude) that looked at the images, not from a human**. "Too dark" is calculated by comparing the light with normal photos of the same document type. Doubtful images were left out of the scores.
- **The text on the documents is not part of the downloaded files.** To check the passport reader, the AI assistant typed the names and the sex from the pictures of 146 passports. No human has checked these either.

The dataset is not included in this repository. Only the labels, seven sample photos and some pictures in the figures and notebooks are.

## 3. How It Works

```
Photo, turned upright according to its EXIF note
        │
        ▼
YOLO26n-pose finds the document and its four corners
(less than 90% sure? it also tries the photo turned by 90, 180 and 270 degrees)
        │
        ├──────────────────────────────────────┐
        ▼                                      ▼
Document is straightened                Is more than 2% of the
into a card or passport shape           document outside the photo?
        │                                      │
        ▼                                      │
MobileNetV3-Small looks for                    │
blur, glare, darkness, overexposure            │
        │                                      │
        └──────────────────┬───────────────────┘
                           ▼
   Accepted, or "take it again" with the reason and a tip
                           │ accepted
                           ▼
   PP-OCRv4 reads the code lines of a passport and
   fills in the form, which the customer then checks
```

| Model | Task | Training on an RTX 3060 | File |
|---|---|---|---|
| YOLO26n-pose | One box and four corner points | 60 epochs, about half an hour | 10.2 MB |
| MobileNetV3-Small | Four yes/no questions about the straightened document | 15 epochs, about 8 minutes | 6.1 MB |
| PP-OCRv4, text recognition part | Reads the code lines of a passport | None, used as it is | 10.9 MB |

The first two start from pretrained weights. All three run as ONNX models, so the app needs neither PyTorch nor a GPU.

**Why the code lines?** International passports have two lines of 44 characters at the bottom, made for machines (the machine-readable zone, or MRZ). They contain check digits for the number, the birth date and the expiry date. If one of them does not match, the app leaves the form empty instead of showing wrong data. Names have no check digit, and they lose their accents: CELMIŅŠ is printed as CELMINS. So the customer sees every field and can correct it, and whatever differs from the passport is marked for a second check.

## 4. Results

All choices were made on training and validation data. Both models were measured on the test data only once, on 27 December 2026, after all their settings had been fixed. The OpenCV baseline had been measured there before, with settings chosen on training data. The passport reader was added later that day and was also measured there only once, after its code had been fixed.

### Finding the document

An image counts as correct when the predicted outline and the real one overlap almost completely (intersection over union of at least 0.90).

| | OpenCV baseline | **YOLO, used in the app** | YOLO, INT8 |
|---|---|---|---|
| Correct, known types (of 800) | 332 (41.5%) | **796 (99.5%)** | 793 (99.1%) |
| Correct, new types (of 1,000) | 415 (41.5%) | **985 (98.5%)** | 980 (98.0%) |
| Median corner error, known / new types | 5.32% / 6.71% | 0.48% / 0.63% | 0.78% / 0.89% |
| Empty backgrounds mistaken for a document (of 360) | 258 | 1 | 1 |

*Corner error* is the average distance between predicted and real corners, relative to the diagonal of the document.

<p align="center"><img src="reports/figures/readme_detection.png" alt="Share of test images with correct corners for the OpenCV baseline and YOLO, for photos and video frames of known and new document types" width="85%"></p>

- **OpenCV needs a calm background.** It is right in 91% of the images on a plain table, but only in 21% on printed text. YOLO gets all of the images on printed text right.
- **Steep angles are the hardest.** 13 of the 19 images that YOLO gets wrong are video frames in which the document is held at an angle.
- **Cut-off documents are the weakest point.** 64 of 83 are recognised, and 21 of the 1,717 others are wrongly called cut off. Most of these errors are close to the 2% limit, but one document with 20% missing got through.

### Judging the photo

The model is compared with a simple rule: one measurement and one limit per problem, for example sharpness for blur. Here every document was straightened with its exact corners, so mistakes of YOLO play no part.

<p align="center"><img src="reports/figures/readme_quality.png" alt="Bad photos found and good photos wrongly called bad, for the simple rule and the model" width="95%"></p>

- **Glare:** the model finds more and raises no false alarm. The rule also reacts to documents that are simply bright: 13 of its 24 false alarms are outdoor photos.
- **Too dark:** the rule finds all 47 as well, with only two false alarms. This problem alone would not need a model.
- **Blurred:** the rule finds two more frames, but also rejects half of the readable ones. The six frames missed by the model are blurred on one side and still sharp on the other.
- **Overexposed:** there is no real example in the test photos. On artificial ones, all 177 were found.

### The whole pipeline

Here the corners come from YOLO, as in the app, so its mistakes count too. A photo is rejected if any problem is found.

<p align="center"><img src="reports/figures/readme_overview.jpg" alt="Four photos of ID documents with the detected outline, the straightened document below, and the decision above: accepted, glare, too dark, blurred" width="95%">
<br><sub>Four test images with the detected outline, the decision and the straightened document.</sub></p>

| Real test photos (360) | Rejected |
|---|---|
| Bad photos | 82 of 83 |
| Good photos | 1 of 221 |
| Borderline photos, not counted in the scores above | 28 of 56 |

The app is strict about light. With roughly half the normal light a photo is usually still readable, yet 20 of 22 such photos were rejected as too dark.

Blur is judged on video frames, because none of the test photos is really blurred. With the corners from YOLO, 37 of the 45 blurred frames are found and 2 of the 27 readable ones are rejected.

### Reading the passport data

The app reads a passport only after its photo has been accepted. *Everything right* means that the names, the sex and the nationality are the same as in the picture, and that the number and both dates match their check digits.

| Test photos of passports with code lines | Photos | Accepted | Read | Everything right |
|---|---|---|---|---|
| Known types (Greek, Latvian, Serbian) | 60 | 41 | 40 | **38** |
| New type (Azerbaijani) | 100 | 66 | 65 | **65** |
| Together | 160 | 107 | 105 | **103 (96% of the accepted ones)** |

- **Two mistakes in names:** ORA instead of ZORA, and KAPETANAKI KANDRONIKI in one field instead of KAPETANAKI and ANDRONIKI.
- **Two passports not read:** in one photo a blade of grass covers a digit, the other is slightly blurred. The form stays empty, and the customer types the data.
- **Nothing read where there is nothing to read:** the test data also has 142 accepted photos of documents without code lines, and none of them was taken for a passport.

### FP32 or INT8?

| | **FP32, used in the app** | INT8 |
|---|---|---|
| Size of both trained models | 16.3 MB | 5.2 MB |
| Model time per photo, 1 CPU core | 68 ms | 63 ms |
| Model time per photo, 2 CPU cores | 38 ms | 39 ms |
| Correct corners (of 1,800) | 1,781 | 1,773 |

The quality decisions on all clearly labelled real test images are identical. The times are from a Ryzen 5 5600, which lacks the VNNI instructions that speed up INT8, so another CPU may favour INT8. A complete API request with a 9-megapixel photo takes 0.19 seconds on two cores if the photo is rejected, 0.37 seconds if it is accepted but has no code lines, and 0.45 seconds if a passport is read (medians).

## 5. What Nearly Went Wrong

**1. A blind spot behind a 99.5% score.** Two clearly visible frames of a passport were missed, because it was lying sideways. In the training data 99.7% of the documents are upright, and nearly all test documents are too, so the score could not show the problem. A check with 160 validation photos, turned on purpose, did:

| Position of the document | Found before | Found now |
|---|---|---|
| Upright | 160 | 160 |
| Turned by 90° | 14 | 160 |
| Upside down | 122 | 160 |
| Turned by 270° | 3 | 160 |

When YOLO is less than 90% sure, the app now also tries the photo in the other three positions. The price is one false alarm on 160 empty backgrounds instead of none. This was added after the test data had been opened, so **the results in section 4 are without it**, except those for the passport data.

**2. Labels that pointed to the wrong place.** One of the two phones stores its photos sideways, with a note (EXIF) on how to turn them. The corner labels belong to the turned photo. Without following the note, label and document typically overlap by only 9% in half of the photos, and no error message appears.

**3. A model that recognised noise instead of darkness.** The first quality model was almost perfect on artificial data, but found only 4 of 27 really dark validation photos. The artificial dark photos all had more image noise than the others, and the model had learned the noise. Now the noise no longer depends on the light and the artificial darkness is closer to the real one, and the model finds all 27.

**4. Quantization that broke one of the models.** The first INT8 version of the quality model found 1 of 17 real glare photos in the validation data instead of all 17. Almost all of the damage came from its first two layers. The first block of both models now stays in FP32, and the decisions are the same again.

**5. An opponent that was too weak.** The first OpenCV version was right on only 27% of the test photos. Beating that would have proved little, so the baseline was given colour information and a better way to choose between candidates. It now reaches 50% on the same photos.

## 6. App

The same check can be used in two ways:

- **Demo page (Streamlit, in Indonesian):** a simulated bank app, with the customer's phone on the left and the work of the system on the right. A second tab is for trying the sample photos or uploading another one.
- **API (FastAPI):** for other programs, such as the mobile app of a bank.

| Endpoint of the API | Purpose |
|---|---|
| `POST /api/v1/check` | Checks a photo |
| `GET /` | Simple web page (in Indonesian) for trying the API |
| `GET /health` | Status and model version |
| `GET /docs` | Description of the API |

```bash
curl -F "photo=@data/samples/glare.jpg" http://127.0.0.1:8000/api/v1/check
```

Shortened answer for this sample photo, a passport with a strong reflection:

```json
{
  "document_found": true,
  "accepted": false,
  "messages": ["Ada pantulan cahaya. Ubah sudut HP atau jauhi lampu."],
  "confidence": 0.9772,
  "corners": [[116.6, 726.3], [915.4, 686.1], [960.3, 1271.0], [46.8, 1282.0]],
  "problems": [{"name": "glare", "score": 1.0, "limit": 0.8498, "detected": true}],
  "passport": null
}
```

The message means "There is a reflection. Change the angle of the phone or move away from the lamp." When a passport is accepted and read, `passport` contains the surname, given names, number, nationality, birth date, sex and expiry date.

- **Privacy:** photos are processed in memory and never stored.
- **Limits:** JPEG, PNG or WebP, up to 15 MB and 50 megapixels.
- **Tests:** 130 in total. GitHub Actions runs 123 of them on every push, including five with the real models. The other 7 need PyTorch or the ONNX tools and run locally. GitHub Actions also builds the Docker image and checks three sample photos with it.

## 7. Limitations

- **Never tested on Indonesian ID cards.** The dataset has none, and real ones were deliberately not used, for privacy reasons.
- **Same places, same phones.** The test photos were taken in the same places and with the same two phones as the training photos. Elsewhere the results will probably be lower.
- **Few real examples of bad photos in the test data:** 36 with glare, 47 dark ones and 45 blurred frames. No human has checked these labels yet.
- **Only passports with code lines can be read.** ID cards cannot, and the names come without accents.
- **Still difficult:** steep angles, documents that are only slightly cut off, and blur on one side only.
- **Upside-down documents** are found and judged correctly, but in 99 of 160 cases the straightened picture stays upside down. Of 39 accepted validation passports turned this way, 26 were read, all of them correctly. For the other 13 the form stays empty.
- **It does not check whether a document is real.** It judges the photo and reads what is printed, but it does not detect forgeries or compare faces.

## 8. Project Structure

```
├── notebooks/            # Problem definition, data, baseline, final results (Indonesian)
├── src/                  # Code shared by the experiments and the app
│   ├── dataset.py            # Reads photos and labels, splits the data
│   ├── baseline.py           # OpenCV baseline
│   ├── geometry.py           # Overlap, corner error, straightening
│   ├── degrade.py            # Artificial blur, glare, darkness and overexposure
│   ├── inference.py          # The whole check with ONNX models, used by the app
│   ├── passport.py           # Reads the code lines of a passport
│   ├── guard.py              # Logs RAM and GPU temperature, stops heavy jobs safely
│   ├── modeling/             # Training of both models
│   └── ...                   # Scoring, quality measurements, charts
├── scripts/              # Prepare the data, evaluate, export to ONNX, draw the figures
├── streamlit_app/        # Demo: simulated bank app
├── FastAPI/              # API, simple web page, ONNX models and tests
├── tests/                # Tests for src/, scripts/ and the demo, no dataset needed
├── data/                 # Labels and seven sample photos, not the dataset itself
├── reports/              # Result tables and figures
├── Dockerfile, compose.yaml
└── .github/workflows/    # Runs the tests and the Docker image on every push
```

## 9. How to Run

### The app

The models are included, so the dataset is not needed. With Python 3.11:

```bash
git clone https://github.com/ddapppa/id-document-quality-check.git
cd id-document-quality-check
pip install -r streamlit_app/requirements.txt
python -m streamlit run streamlit_app/demo.py
```

The demo runs at http://localhost:8501. **Please do not use photos of real ID documents.** Seven sample photos are in [`data/samples`](data/samples).

The API runs at http://127.0.0.1:8000, either with Docker (`docker compose up`) or with Python:

```bash
pip install -r FastAPI/requirements.txt
python -m uvicorn app.main:app --app-dir FastAPI
```

### The experiments

1. Install the packages with `pip install -r requirements-dev.txt`. For an NVIDIA GPU, install PyTorch first, as described in [`requirements.txt`](requirements.txt).
2. Download `photo.tar` and `clips.tar` of MIDV-2020 (the [paper](https://arxiv.org/abs/2107.00396) lists the download addresses) and unpack them into `data/raw/midv-2020/photo/` and `data/raw/midv-2020/clips/`.
3. Run the steps in this order:

```bash
# Prepare the images and measure the baseline
python -m scripts.prepare_images photo
python -m scripts.prepare_images clip
python -m scripts.label_real_images
python -m scripts.evaluate_baseline

# Train the detector
python -m scripts.make_yolo_dataset
python -m src.modeling.train_detector --device 0 --batch 16 --workers 2

# Train the quality model
python -m scripts.make_quality_dataset
python -m src.modeling.train_quality --device cuda --batch 32 --workers 2

# Export to ONNX, evaluate, and hand the models to the app
python -m scripts.export_onnx detector
python -m scripts.export_onnx quality
python -m scripts.evaluate_detector --weights models/onnx/detector_fp32.onnx
python -m scripts.evaluate_quality --weights models/onnx/quality_fp32.onnx
python -m scripts.evaluate_pipeline
python -m scripts.prepare_api_models
```

The evaluation scripts use validation data only. The option `--final` adds the test data.

The other numbers and pictures come from `scripts.evaluate_passport` (passport data), `scripts.evaluate_quality_baseline` (simple rule), `scripts.evaluate_rotation` (turned photos), `scripts.measure_speed` and `scripts.build_readme_figures`.

To run the tests, also install `FastAPI/requirements-dev.txt` and `streamlit_app/requirements.txt`, then run `python -m pytest`.

## 10. Tech Stack

Python · PyTorch · Ultralytics YOLO26 · MobileNetV3 (torchvision) · PP-OCRv4 · OpenCV · ONNX Runtime · FastAPI · Streamlit · pandas · matplotlib · pytest · Docker · GitHub Actions

## 11. Further Reading (Indonesian)

- [`00_problem_definition.md`](notebooks/00_problem_definition.md): the rules set before training, all final numbers, and a log of every change
- [`01_data_exploration.ipynb`](notebooks/01_data_exploration.ipynb): the data and its traps
- [`02_detection_baseline.ipynb`](notebooks/02_detection_baseline.ipynb): the OpenCV baseline and where it fails
- [`03_final_results.ipynb`](notebooks/03_final_results.ipynb): the final test, with examples of the mistakes

## License and Credits

- **Code and the two trained models:** [AGPL-3.0](LICENSE), the license of Ultralytics YOLO, on which the detector is built.
- **Text model:** `text_reader.onnx` is the recognition model of PP-OCRv4 from [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR), in the ONNX version of [RapidOCR](https://github.com/RapidAI/RapidOCR). It is unchanged and stays under [Apache-2.0](FastAPI/app/ml/text_reader.LICENSE.txt).
- **Pictures of documents** in the figures, notebooks and sample photos come from MIDV-2020 and stay under [CC BY-SA 2.5](https://creativecommons.org/licenses/by-sa/2.5/). They were cropped, straightened and annotated for this project. The faces are from [Generated Photos](https://generated.photos/).
- **Dataset:** Bulatov K.B., Emelianova E.V., Tropin D.V., Skoryukina N.S., Chernyshova Y.S., Sheshkus A.V., Usilin S.A., Ming Z., Burie J.-C., Luqman M.M., Arlazarov V.V. *MIDV-2020: a comprehensive benchmark dataset for identity document analysis.* Computer Optics 2022; 46(2): 252-270. [DOI: 10.18287/2412-6179-CO-1006](https://doi.org/10.18287/2412-6179-CO-1006)

## Author

**Daffa Nayottama**
[LinkedIn](https://www.linkedin.com/in/daffanayottama/) · [GitHub](https://github.com/ddapppa)
