# Urdu generation workflow

## Selected result and limitations

The retained Tacotron2 model is the **15,000-update** character-based Urdu model:
English Tacotron2-DDC initialization, native Urdu characters, synthetic Urdu audio
from the original pretrained MMS/VITS teacher, and the paired HiFi-GAN vocoder.
The user selected 15,000 over earlier and later checkpoints by listening. This is
not evidence of perfect pronunciation or a formal quality score. Real-audio
fine-tuning and targeted-word trials did not improve the result and were rejected.
The selected Tacotron2 model therefore must **not** be described as successfully
fine-tuned on real speaker recordings. It uses project training transcripts for
synthetic-assisted language training.

VITS uses `facebook/mms-tts-urd-script_arabic`, revision
`4c4f53d52e4f0b40cb8e7f36dcef66a2a73619c5`, with separate adaptation experiments for
`spk_0272`, `spk_0297`, and `spk_0414`. Their generated batches were accepted by the
user. Target-speaker resemblance was not independently verified, and fine-tuning
was not shown to improve pronunciation over the original pretrained Urdu voice.
The upstream MMS model is CC-BY-NC-4.0; retain model provenance and license records.
Code licensing does not replace the terms of external weights or datasets.

## Repository versus Google Drive

Commit source code, the selected runnable Colab cells, tests, small audit summaries,
and model/dataset provenance. Keep WAV/FLAC audio, checkpoints, optimizer states,
virtual environments, generated archives and extracted datasets on Drive. Historical
failed experiments are summarized in this guide rather than included as competing
active paths. Temporary local artifacts and caches are ignored and can be removed;
preparation bundles can be rebuilt with the supplied script.

The working experiment uses this Drive structure (the exact root can be adjusted
at the top of the cells):

```text
MyDrive/VoxAuth_generation/
  voxauth_colab_inputs.zip
  pilot_e8b3a419403acad1/
    prepared_inputs.zip
    prepared_inputs_three.zip
    audio_chunks/
    extra_speakers/
    mms_adaptation_spk_*_frozen_text/
    tacotron2_urdu_language_corpus/
    tacotron2_full_corpus_continuation/67d0d93f65028be2/
    detector_handoff/
```

Retain the selected model's `inference_weights.pth`,
`candidates/weights_total_015000.pth`, `probe_resume.zip`, `probe_plan.json`, and
`initialization/setup_bundle.zip`. The setup bundle supplies matching model/vocoder
configuration and vocoder weights. Keep the three VITS adaptation exports, prepared
inputs, source audio caches, accepted handoff ZIP and its metadata. Do not commit
these large binary files to Git or replace them with misleading empty placeholders.

## Running in Colab

Open `notebooks/generation_pipeline.ipynb`. It runs individual maintained cells
from `notebooks/generation_cells/`; no model weights are embedded in the notebook.
Keep training jobs sequential on a T4. Notebook outputs and execution counts are
cleared before committing.

1. Build the preparation bundle locally:
   `python scripts/generation/build_input_bundle.py`. Its ignored output is
   `artifacts/generation/voxauth_colab_inputs.zip`. The preparation cell restores
   the Drive copy after a reset; upload the locally generated bundle only if absent.
2. Run `colab_persistent_prepare.py`. It audits immutable manifests, prepares the
   original two speakers and saves verified audio ZIP chunks. Run
   `colab_prepare_third_speaker.py` to add `spk_0414` using a separate cache. Do not
   edit source manifests by hand.
3. Run `colab_restore_tacotron2_language_environment.py`. This creates the isolated
   Python 3.13 Coqui environment with Torch/TorchAudio 2.11.0+cu130, Coqui TTS
   0.28.0 and TorchCodec 0.17.0. These are the experiment's recorded environment
   choices, not a promise of compatibility with every future Colab runtime.
4. For VITS, run `colab_mms_finetune_setup.py` to create the separate MMS environment,
   then the pilot/adaptation cells as documented in the cell index. The pinned
   upstream fine-tuning recipe includes the audio/text alignment adapter. Run
   `colab_generate_adapted_speakers.py` to synthesize train candidates. After actual
   listening review, `colab_accept_adapted_batches.py` records acceptance and exports
   the selected speaker batches. Set its speaker list and input folders explicitly.
5. For Tacotron2, `colab_tacotron2_urdu_01_corpus.py` makes up to 6,000 train and 128
   internal-dev teaching candidates with the clear original VITS voice. Basic QC
   and listening remain necessary. `colab_tacotron2_urdu_02_language.py` trains the
   first 10,000-update block. `colab_tacotron2_urdu_full_continue.py` trains a separate
   5,000-update block at learning rate 1e-5, preserving the original model and saving
   candidates each 1,000 updates. Listen to complete unseen sentences to select a
   model; teacher-forced loss and diagonal attention are not intelligibility tests.
6. `colab_tacotron2_urdu_04_synthesize.py` generates new text-only speech from the
   selected model. The default points to the retained 15,000-update folder.
7. Package the VITS handoff, then the three-dataset handoff, using the cells below.
   No original training run needs repeating just to package or extract data.

After a runtime reset restore Drive, manifests and the appropriate isolated
environment. Completed corpus/generation chunks are reused. Training restores its
completed backup; work after the last saved checkpoint can repeat. Installation
checks validate imports, CUDA and audio decoding, not model quality.

## Detector handoff

`colab_package_vits_detector.py` converts accepted VITS batches and matching real
optimization recordings to 16 kHz mono PCM16 FLAC. Run
`colab_package_three_detection_datasets.py` for the exact-count three-folder bundle.
It reuses completed Tacotron generation, tries replacement prompts for failures,
checks duplicate audio and refuses short-count exports. Repeated sentences can be
resynthesized with distinct seeds; this is disclosed in metadata and must not be
mistaken for unique textual coverage. `colab_accept_extract_detection_datasets.py`
records explicit user acceptance and makes the extracted version. Bulk acceptance
is not an independent verification of words or speaker identity.

```text
vits_dataset/       flac/ + manifest.txt + metadata.csv + README.txt
tacotron_dataset/   flac/ + manifest.txt + metadata.csv + README.txt
mix_dataset/        flac/ + manifest.txt + metadata.csv + README.txt
```

Individual manifest: `speaker_ID file_name_without_extension label`.
Mixed manifest: `speaker_ID file_name_without_extension generator label`.
Labels are `bonafide`/`spoof`; generators are `real`/`vits`/`tacotron`.
Files keep the same names and bytes across the folders in which they appear.

**Tacotron IDs 01, 02 and 03 are dataset groups, not three cloned people.** All
Tacotron groups use the same generic synthetic voice. Real recordings retain their
actual identities in metadata; VITS IDs identify adaptation targets, with resemblance
unverified. This revised grouping convention differs from the detector teammate's
original identity-matching requirement. Always send the README and metadata with
the audio, and do not claim speaker-disjoint testing by separating Tacotron groups.

The exact-count target is 500 generated clips per group for each generator: 1,500
VITS, 1,500 Tacotron, and 3,000 generated clips in the mix. Real recordings are added
as well; the mixed dataset includes the real set once. Inspect final manifests and
handoff summaries for actual counts rather than claiming ZIP file counts equal
synthetic counts.

## Data separation and evaluation

Only train-speaker optimization recordings/transcripts are used for training;
internal development holds out transcript groups. Teacher preparation excludes
texts shared with official val/test and reserves real internal-dev text. Official
val audio is never used for generator optimization; test stays reserved for later
detection work. Handoff clips form a **training pool** with generator-training
exposure. A random split of that pool is not an independently held-out,
speaker-disjoint detector evaluation. Group repeated transcripts across splits,
coordinate a fixed real+fake evaluation set, and use it unchanged when comparing
baseline and augmented detectors. No measured MOS/WER/CER or detector EER/F1 is
claimed by the generation code. Upstream pretrained-corpus overlap is unestablished.

Synthetic-assisted target-language learning is motivated by
[Joshi and Garera's Hindi study](https://arxiv.org/html/2312.01107v1); its findings
are not a guaranteed Urdu recipe. See `results/generation/experiment_summary.json`
for the selected experiment and rejected alternatives.

## Tests

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements-generation-test.txt
.venv/bin/python -m pytest -q
```

CPU tests cover manifest/split isolation, alignment adapter contracts, ZIP safety,
corruption checks, acceptance handling, exact-count exports and optimizer budgets.
They do not validate CUDA training convergence, Urdu pronunciation or voice matching.

## Optional small metadata export from Drive

No Drive files are required for this code push. For a later reproducibility update,
run `scripts/generation/export_drive_metadata.py --run-root /content/drive/MyDrive/VoxAuth_generation/pilot_e8b3a419403acad1`
in Colab. Review its small JSON-only ZIP, download it, and place reviewed summaries
under `results/generation/drive_metadata/` in a subsequent commit. The exporter
strips full prompt lists, transcripts, private absolute paths and free-form logs.
Do not download or commit generated audio or model archives for this purpose.
