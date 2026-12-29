# COPD-Cough-Diagnosis
 using the public COPD-Cough dataset, develop and document an initial analysis investigating whether the dataset could support a defensible machine-learning study of COPD using cough audio.

## Why COPD?

Chronic obstructive pulmonary disease (COPD) is the third leading cause of death worldwide, causing 3.4 million deaths in 2023 ([WHO](https://www.who.int/news-room/fact-sheets/detail/chronic-obstructive-pulmonary-disease-%28copd%29)). Diagnosis relies on spirometry, which requires equipment and trained staff. Because cough is a common COPD symptom and can be recorded on an ordinary phone, cough audio could offer a low-cost, non-invasive way to identify people who should be referred for testing.

The Cough-COPD dataset contributes 853 publicly available, labelled recordings, which are useful for developing methods. However, based on my preliminary analysis, background noise in the audio data could strongly bias the model's predictions and make it harder for the model to focus on the coughs themselves. The dataset alone therefore cannot show that cough audio is a reliable marker of COPD.

Clinical use would require spirometry-confirmed diagnoses, standardized recordings, and privacy-compliant collection of information on age, sex, smoking history and environmental exposures such as second-hand smoke. Models should also be tested against other causes of cough, such as asthma and respiratory infections, and validated prospectively among independent populations. Even then, cough analysis would be best used as a supporting signal for screening and referral, complementing other respiratory tests as evidence for clinical diagnosis.

## Research objective

To assess whether the Cough-COPD dataset can support a defensible machine learning study of COPD using cough audio.

## Dataset and preprocessing

The [dataset](https://zenodo.org/records/14881818) (University of Science and Technology of China and Hangzhou slan-health Co, Ltd) contains 853 readable WAV clips with no exact duplicates. The supplied split has 681 training and 172 test clips, with about 26% COPD in each. I scaled the audio to between -1 and 1, converted it to mono and resampled it from 48 to 16 kHz. Background noise was not removed because it appeared to overlap the coughs in frequency.

## Experimental methodology

I compared three random forest models that differed only in their input features:

1. **Baseline:** duration, loudness and quiet fraction (the share of a clip at least 25 dB below its loudest point).
2. **Cough model:** the mean and standard deviation of 12 MFCCs, which describe the character of a sound, from the louder parts of each clip.
3. **Background control:** the same MFCC features from the quietest 20% of each clip, which should contain little coughing.

Models were scored by AUC, because the classes are imbalanced. I compared them using the same 5-fold cross-validation on the training set, then retrained each on the full training set and evaluated it once on the test set.

## Preliminary findings

- **Recording conditions appear uncontrolled.** A small listening sample contained speech, radio and phone vibrations in the background.
- **Clips with little silence (low quiet fraction) were about 8 times more common in the COPD class** (21.6% vs 2.6% of training clips with a quiet fraction below 0.4), possibly reflecting background noise. Background noise is therefore a potential confounding variable.
- **Background audio predicted COPD about as well as coughs:**

| Model | Mean cross-validation AUC | Test AUC |
|---|---|---|
| Baseline | 0.68 | 0.79 |
| Cough model | 0.74 | 0.74 |
| Background control | 0.76 | 0.77 |

This suggests that recording conditions differ between classes, although breathing or cough tails may also contribute. Background noise may weaken the training process, because the model can learn cues from the recording instead of the coughs. A high AUC here is not evidence of detecting COPD from coughs.

## Limitations and next steps

The dataset is suitable for exploring methods, but not for a defensible claim that a model detects COPD. Without patient IDs, the same person could appear in both training and test data. The dataset provides no age, sex, smoking history, recording device or diagnostic criteria, so other group differences cannot be ruled out.

I recommend adding patient-level splits, demographic data, smoking history, spirometry-confirmed diagnoses, identical recording conditions for both groups, and validation on an independent dataset as next steps.

## Setup and reproduction

The dataset is not included in this repository because of its size (524 MB compressed, 1.1 GB extracted).

**1. Clone the repository and create the environment**

```bash
git clone https://github.com/dorajy8/COPD-Cough-Diagnosis.git
cd COPD-Cough-Diagnosis
conda create -n copd -c conda-forge python=3.11 numpy pandas scipy matplotlib scikit-learn librosa ipykernel
conda activate copd
```

Results were produced with Python 3.11, NumPy 2.4.6, pandas 3.1.0, SciPy 1.17.1, scikit-learn 1.9.1 and librosa 0.11.0. Other versions may change the scores slightly.

**2. Download the data**

Download `Cough-COPD(CC).rar` from [Zenodo](https://zenodo.org/records/14881818) (February 2025 version) and place it in the repository folder without renaming it.

**3. Extract the data**

- **macOS:** no action needed. The first notebook cell calls `extract()`, which unpacks the archive into `data/`. To run it on its own:

  ```bash
  python load_data.py
  ```

- **Windows or Linux:** `extract()` relies on a tool built into macOS, so unpack the archive into a folder named `data` using a program such as 7-Zip. `extract()` is skipped when `data/` already exists.

The result should look like this:

```text
data/Cough-COPD(CC)/
├── train/  COPD (176 clips), Healthy (505 clips)
└── test/   COPD (45 clips),  Healthy (127 clips)
```

**4. Run the notebook**

Open `prelimary_analysis.ipynb` in VS Code or Jupyter, select the `copd` kernel, and choose **Restart Kernel and Run All**. Random seeds are fixed for cross-validation and the models, so the AUC values should match the table above.

| File | Purpose |
|---|---|
| `load_data.py` | Extracts the archive, lists the recordings, and loads audio as 16 kHz mono |
| `prelimary_analysis.ipynb` | Exploratory analysis, models and results |
