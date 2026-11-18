# VoxAuth

AI-based audio biometrics and deepfake detection for Urdu and Pashto.

The Urdu generation workflow includes speaker-adapted MMS/VITS, synthetic-assisted
character-based Tacotron2 training, resumable Colab jobs, and detector handoff
packaging. See the [generation guide](docs/generation.md) and
[Colab workflow notebook](notebooks/generation_pipeline.ipynb).

Audio, model checkpoints, generated dataset ZIPs and private runtime backups stay
on Google Drive; they are not stored in this repository. Original dataset manifests
under `data/manifests/` are maintained by the data-preparation scripts.
