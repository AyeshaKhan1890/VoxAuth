# Paste this entire file into ONE Colab cell. Rerun it after any disconnect.
from pathlib import Path
from google.colab import drive, files
import csv
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import time
import wave
import zipfile

# Your own Drive, separate from your friend's shared audio folder.
drive.mount('/content/drive')
# This must be the NEW real folder owned by the currently mounted account.
# VoxAuth_generation_old is an archive shortcut and is never used for saves.
SAVE_ROOT = Path('/content/drive/MyDrive/VoxAuth_generation')
OLD_SHORTCUT = Path('/content/drive/MyDrive/VoxAuth_generation_old')
print('NEW Drive save folder:', SAVE_ROOT, flush=True)
print('The VoxAuth_generation_old shortcut will not be used or modified.', flush=True)
SAVE_ROOT.mkdir(parents=True, exist_ok=True)
REPO = Path('/content/VoxAuth')
DATA_ROOT = Path('/content/voxauth_data')
SOURCE_CLIPS = Path('/content/drive/MyDrive/cv_ur/clips')
SPEAKERS = ('spk_0272', 'spk_0297')
CHUNK_SIZE = 100
BUNDLE_NAMES = {
    'src/generation/__init__.py', 'src/generation/prepare.py',
    'data/manifests/generation_train.csv',
    'data/manifests/generation_val.csv',
    'data/manifests/generation_test.csv',
    'data/manifests/speaker_stats_train.csv',
}


def publish(local, destination):
    """Write a temporary Drive file before publishing the completed artifact."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + '.partial')
    shutil.copyfile(local, partial)
    if partial.stat().st_size != local.stat().st_size:
        raise OSError(f'Incomplete Drive write: {partial}')
    partial.replace(destination)


def valid_audio(path, duration):
    try:
        with wave.open(str(path), 'rb') as audio:
            frames = audio.getnframes()
            return (audio.getnchannels() == 1 and audio.getsampwidth() == 2
                    and audio.getframerate() == 16000
                    and abs(frames / 16000 - float(duration)) <= 0.15
                    and len(audio.readframes(frames)) == frames * 2)
    except (OSError, wave.Error, EOFError):
        return False


def pack(paths, base, destination):
    with zipfile.ZipFile(destination, 'w', zipfile.ZIP_STORED) as archive:
        for path in paths:
            archive.write(path, path.relative_to(base).as_posix())


# Persist the unchanged source/manifests once, then restore without GitHub login.
saved_bundle = SAVE_ROOT / 'voxauth_colab_inputs.zip'
local_bundle = Path('/content/voxauth_colab_inputs.zip')
if saved_bundle.exists():
    shutil.copyfile(saved_bundle, local_bundle)
elif all((REPO / name).is_file() for name in BUNDLE_NAMES):
    pack([REPO / name for name in sorted(BUNDLE_NAMES)], REPO, local_bundle)
else:
    print('First run only: upload voxauth_colab_inputs.zip from your Mac.')
    uploaded = files.upload()
    if 'voxauth_colab_inputs.zip' not in uploaded:
        raise ValueError('Select voxauth_colab_inputs.zip')
    local_bundle.write_bytes(uploaded['voxauth_colab_inputs.zip'])
with zipfile.ZipFile(local_bundle) as archive:
    if set(archive.namelist()) != BUNDLE_NAMES or archive.testzip() is not None:
        raise ValueError('Invalid source bundle; use the original voxauth_colab_inputs.zip')
    for name in BUNDLE_NAMES:
        target = REPO / name
        if target.exists() and target.read_bytes() != archive.read(name):
            raise ValueError(f'Existing local file differs: {target}; review it before replacing.')
    archive.extractall(REPO)
if not saved_bundle.exists():
    publish(local_bundle, saved_bundle)

subprocess.run([sys.executable, '-m', 'src.generation.prepare', 'audit'], cwd=REPO, check=True)
with (REPO / 'data/manifests/generation_train.csv').open(encoding='utf-8', newline='') as stream:
    selected = sorted([r for r in csv.DictReader(stream) if r['speaker_id'] in SPEAKERS],
                      key=lambda r: (r['speaker_id'], r['audio_path']))
if len(selected) != 3464:
    raise ValueError('Manifest changed; review speaker selection before caching audio.')
for row in selected:
    relative = Path(row['audio_path'])
    if relative.is_absolute() or '..' in relative.parts or relative.parts[:3] != ('processed', 'cv_ur', 'clips'):
        raise ValueError(f'Unexpected manifest path: {relative}')
# A changed source manifest or chunk policy creates a separate cache namespace.
identity = {'rows': selected, 'speakers': SPEAKERS, 'chunk_size': CHUNK_SIZE, 'format_version': 1}
fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
RUN_ROOT = SAVE_ROOT / ('pilot_' + fingerprint)
CACHE = RUN_ROOT / 'audio_chunks'
CACHE.mkdir(parents=True, exist_ok=True)
(RUN_ROOT / 'checkpoints').mkdir(exist_ok=True)
print('Persistent experiment folder:', RUN_ROOT, flush=True)

# Each completed group of 100 clips is saved to your Drive as one ZIP.
# A new runtime restores these ZIPs instead of rereading thousands of shared files.
for start in range(0, len(selected), CHUNK_SIZE):
    rows = selected[start:start + CHUNK_SIZE]
    names = {r['audio_path'] for r in rows}
    archive_name = f'chunk_{start // CHUNK_SIZE:04d}.zip'
    saved_archive = CACHE / archive_name
    local_archive = Path('/content') / ('voxauth_' + archive_name)
    complete_local = all(valid_audio(DATA_ROOT / r['audio_path'], r['duration']) for r in rows)
    if not complete_local and saved_archive.exists():
        shutil.copyfile(saved_archive, local_archive)
        with zipfile.ZipFile(local_archive) as archive:
            if set(archive.namelist()) != names or len(archive.namelist()) != len(names) or archive.testzip() is not None:
                raise ValueError(f'Invalid cached archive: {saved_archive}; do not train from it.')
            archive.extractall(DATA_ROOT)
        if not all(valid_audio(DATA_ROOT / r['audio_path'], r['duration']) for r in rows):
            raise ValueError(f'Cached audio validation failed: {saved_archive}')
    else:
        for row in rows:
            destination = DATA_ROOT / row['audio_path']
            if valid_audio(destination, row['duration']):
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            partial = destination.with_suffix('.partial')
            for attempt, delay in enumerate((0, 2, 5, 10, 20), 1):
                if delay:
                    time.sleep(delay)
                try:
                    shutil.copyfile(SOURCE_CLIPS / destination.name, partial)
                    if not valid_audio(partial, row['duration']):
                        raise OSError('WAV format, duration or completeness check failed')
                    partial.replace(destination)
                    break
                except OSError as exc:
                    partial.unlink(missing_ok=True)
                    print(f'{destination.name}: retry {attempt}/5: {exc}', flush=True)
                    if attempt == 5:
                        raise RuntimeError('Shared Drive read failed. Completed chunks are saved; rerun later.') from exc
    if not saved_archive.exists():
        pack([DATA_ROOT / r['audio_path'] for r in rows], DATA_ROOT, local_archive)
        with zipfile.ZipFile(local_archive) as archive:
            if archive.testzip() is not None:
                raise ValueError('Local archive failed CRC verification')
        publish(local_archive, saved_archive)
    local_archive.unlink(missing_ok=True)
    print(f'Available locally and saved on Drive: {min(start + CHUNK_SIZE, len(selected))}/{len(selected)}', flush=True)

# Always regenerate lightweight inputs against the restored local audio paths.
# prepare refuses existing output directories, so use a unique local export path.
local_parent = Path(tempfile.mkdtemp(prefix='voxauth_inputs_', dir='/content'))
OUTPUT = local_parent / 'pilot'
subprocess.run([
    sys.executable, '-m', 'src.generation.prepare', 'prepare',
    '--data-root', str(DATA_ROOT), '--output', str(OUTPUT),
    '--speakers', *SPEAKERS,
], cwd=REPO, check=True)
experiment = json.loads((OUTPUT / 'experiment.json').read_text())
if not experiment['audio_verified']:
    raise ValueError('Audio verification did not finish')
subprocess.run([
    sys.executable, '-m', 'src.generation.prepare', 'audit',
    '--output', str(local_parent / 'dataset_audit.json'),
], cwd=REPO, check=True)
prepared_archive = local_parent / 'prepared_inputs.zip'
pack(sorted(p for p in OUTPUT.rglob('*') if p.is_file()), OUTPUT, prepared_archive)
publish(prepared_archive, RUN_ROOT / 'prepared_inputs.zip')
publish(OUTPUT / 'experiment.json', RUN_ROOT / 'experiment.json')
publish(local_parent / 'dataset_audit.json', RUN_ROOT / 'dataset_audit.json')
print('\nPREPARATION COMPLETE. Audio cache and inputs are saved in:', RUN_ROOT)
print('Local audio for training:', DATA_ROOT)
print('Local prepared inputs:', OUTPUT)
print('Future training checkpoint destination:', RUN_ROOT / 'checkpoints')
print('No model has been trained yet. Rerun this same cell after a disconnect.')
