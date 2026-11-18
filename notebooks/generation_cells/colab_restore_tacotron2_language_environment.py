# Paste the entire file into one Colab cell after persistent preparation.
# Training will use TTS_PYTHON in a separate environment, not notebook Python.
from pathlib import Path
import os
import subprocess
import sys
import torch

RUN_ROOT=Path('/content/drive/MyDrive/VoxAuth_generation/pilot_e8b3a419403acad1')
if not RUN_ROOT.is_dir():raise RuntimeError('Mount the correct Drive first.')
# Use only the new account's real working folder, never the old shortcut.
EXPECTED_SAVE_ROOT = Path('/content/drive/MyDrive/VoxAuth_generation')
if Path(RUN_ROOT).parent != EXPECTED_SAVE_ROOT:
    raise RuntimeError('RUN_ROOT points outside the new working folder. Rerun updated persistent preparation.')
print('Using new Drive experiment:', RUN_ROOT, flush=True)

if not torch.cuda.is_available():
    raise RuntimeError('Select a GPU runtime and restore preparation first.')
if sys.version_info[:2] != (3, 13):
    raise RuntimeError('This installer targets your Python 3.13 runtime; review if it changes.')
environment_dir = Path(RUN_ROOT) / 'environment'
environment_dir.mkdir(parents=True, exist_ok=True)


def run_checked(command, **kwargs):
    # Stream output so long downloads show progress, and retain errors on Drive.
    with (environment_dir / 'tts_install.log').open('a') as log:
        with subprocess.Popen(command, text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, **kwargs) as process:
            for line in process.stdout:
                print(line, end='', flush=True)
                log.write(line)
            status = process.wait()
    if status:
        raise RuntimeError('Setup stopped. Share the ERROR lines above. Log: ' + str(environment_dir / 'tts_install.log'))


ENV_DIR = Path('/content/voxauth_tts_env')
TTS_PYTHON = str(ENV_DIR / 'bin/python')
if not Path(TTS_PYTHON).exists() or not (ENV_DIR / '.bootstrap_complete').exists():
    # --target keeps the bootstrap package out of Colab's built-in environment.
    bootstrap = Path('/content/voxauth_virtualenv_bootstrap')
    run_checked([sys.executable, '-m', 'pip', 'install', '--target', str(bootstrap), 'virtualenv>=20.35,<21'])
    bootstrap_env = os.environ.copy()
    bootstrap_env['PYTHONPATH'] = str(bootstrap)
    run_checked([sys.executable, '-m', 'virtualenv', '--python', sys.executable, str(ENV_DIR)], env=bootstrap_env)
    (ENV_DIR / '.bootstrap_complete').touch()

constraints = Path('/content/voxauth_tts_constraints.txt')
constraints.write_text('torch==2.11.0+cu130\ntorchaudio==2.11.0+cu130\n')
run_checked([
    TTS_PYTHON, '-m', 'pip', 'install', '-c', str(constraints),
    'torch==2.11.0+cu130', 'torchaudio==2.11.0+cu130',
    '--index-url', 'https://download.pytorch.org/whl/cu130',
])
run_checked([
    TTS_PYTHON, '-m', 'pip', 'install', '-c', str(constraints),
    'coqui-tts==0.28.0', 'torchcodec==0.17.0', 'six==1.17.0',
])

# A fresh process tests imports without stale notebook modules after pip installs.
smoke_test = r'''
import importlib.metadata as metadata
import json
from pathlib import Path
import torch
import torchaudio
from trainer import Trainer, TrainerArgs
from TTS.tts.configs.vits_config import VitsConfig
from TTS.tts.configs.tacotron2_config import Tacotron2Config
from TTS.tts.models.vits import Vits
from TTS.tts.models.tacotron2 import Tacotron2
assert torch.cuda.is_available(), 'CUDA is unavailable after installation'
x = torch.randn(32, 32, device='cuda')
y = x @ x
assert torch.isfinite(y).all().item(), 'CUDA computation failed'
# Exercise the audio decoding path actually required by training.
# Synthetic decoder test avoids restoring the real-audio cache for language training.
import wave, struct, math
clip=Path('/content/voxauth_runtime_audio_probe.wav')
with wave.open(str(clip),'wb') as wav:
    wav.setnchannels(1);wav.setsampwidth(2);wav.setframerate(16000)
    wav.writeframes(b''.join(struct.pack('<h',int(1000*math.sin(2*math.pi*440*i/16000))) for i in range(1600)))
audio, sr = torchaudio.load(str(clip))
assert sr == 16000 and audio.shape[0] == 1 and audio.numel() > 0
report = {
    'python': __import__('sys').version,
    'packages': {name: metadata.version(name) for name in
                 ['torch', 'torchaudio', 'torchcodec', 'coqui-tts', 'coqui-tts-trainer']},
    'gpu': torch.cuda.get_device_name(0),
    'cuda_computation': 'passed', 'audio_decode': 'passed',
    'vits_and_tacotron2_imports': 'passed',
    'training_smoke_test': 'not_run',
}
Path('/content/voxauth_tts_environment.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
'''
run_checked([TTS_PYTHON, '-c', smoke_test])

# Save evidence and resolved package versions alongside the persistent experiment.
if 'RUN_ROOT' not in globals():
    raise RuntimeError('Run the persistent preparation cell first to restore RUN_ROOT.')
environment_dir = RUN_ROOT / 'environment'
environment_dir.mkdir(parents=True, exist_ok=True)
import shutil
shutil.copyfile('/content/voxauth_tts_environment.json', environment_dir / 'tts_environment.json')
freeze = subprocess.check_output([TTS_PYTHON, '-m', 'pip', 'freeze'], text=True)
(environment_dir / 'pip_freeze.txt').write_text(freeze)
print('ENVIRONMENT CHECK PASSED. Saved environment details to:', environment_dir)
print('Runtime restored. Rerun Step 2 Urdu-language training to resume its saved checkpoint.')

print('Use this Python executable for training:', TTS_PYTHON)
