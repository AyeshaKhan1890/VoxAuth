# Run AFTER listening to all generated clips in the selected adapted batch(es).
# Running this cell records your acceptance of every clip in SPEAKERS below.
# Validation/dev listening examples are never included.
# WAVs are staged locally; only the completed ZIP is uploaded. Reruns reuse verified local files.
from pathlib import Path
import json
import subprocess
import shutil
import time

RUN_ROOT = Path('/content/drive/MyDrive/VoxAuth_generation/pilot_e8b3a419403acad1')
PYTHON = '/content/voxauth_mms_finetune_env/bin/python'
SPEAKERS = ('spk_0297',)  # Later, after reviewing their batches: ('spk_0272', 'spk_0414')
# Usually leave empty. If multiple batches exist for a speaker, specify its exact folder.
BATCH_FOLDERS = {}  # Example: {'spk_0297': '/content/drive/MyDrive/.../adapted_spk_0297_...'}
EXPECTED_COUNT = 500
worker = RUN_ROOT/'detector_candidates/adapted_batch_worker.py'
if not Path(PYTHON).is_file():
    raise RuntimeError('Restore the MMS environment first; no retraining required.')
local_worker=Path('/content/voxauth_acceptance_batch_worker.py')
for attempt in range(5):
    try:
        shutil.copyfile(worker,local_worker)
        break
    except OSError:
        if attempt==4:raise
        print('Retrying saved worker read...',flush=True)
        time.sleep(2*(attempt+1))
if not SPEAKERS or len(SPEAKERS) != len(set(SPEAKERS)):
    raise ValueError('Select distinct reviewed speakers.')
folders = []
for speaker in SPEAKERS:
    if speaker not in ('spk_0272', 'spk_0297', 'spk_0414'):
        raise ValueError('Unexpected speaker: ' + speaker)
    if speaker in BATCH_FOLDERS:
        folder = Path(BATCH_FOLDERS[speaker])
    else:
        candidates = list((RUN_ROOT/'detector_candidates').glob('adapted_'+speaker+'_*/plan.json'))
        candidates = [p.parent for p in candidates
                      if len(json.loads(p.read_text(encoding='utf-8'))['prompts']) == EXPECTED_COUNT]
        if len(candidates) != 1:
            raise RuntimeError('Expected one adapted batch for '+speaker+'; found '+str(len(candidates))+'. Set BATCH_FOLDERS to the reviewed folder.')
        folder = candidates[0]
    folders.append({'speaker': speaker, 'folder': str(folder)})

APPROVE = '''
"""Stage adapted candidate files locally before review export and Drive upload."""
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


def retry(operation, label, attempts=5):
    for attempt in range(attempts):
        try:
            return operation()
        except OSError:
            if attempt == attempts - 1:
                raise
            delay = min(2 ** (attempt + 1), 16)
            print('Drive access retry %s/%s: %s (%ss)' % (attempt + 1, attempts, label, delay), flush=True)
            time.sleep(delay)


def copy_local(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + '.partial')
    retry(lambda: shutil.copyfile(source, part), source.name)
    part.replace(target)


def stage_and_accept(selected, functions, expected_count=500,
                     staging_root=Path('/content/voxauth_acceptance_staging')):
    verified = []
    for entry in selected:
        folder, speaker = Path(entry['folder']), entry['speaker']
        local = staging_root / folder.name
        local.mkdir(parents=True, exist_ok=True)
        for name in ('plan.json', 'listening_review.csv', 'README.txt', 'environment.json'):
            copy_local(folder / name, local / name)
        plan = json.loads((local / 'plan.json').read_text(encoding='utf-8'))
        if not plan.get('fine_tuned_on_project_data') or plan.get('speaker_id') != speaker or not plan.get('adaptation_checkpoint_sha256'):
            raise ValueError('Not the requested speaker-adapted batch: ' + str(folder))
        prompts = plan['prompts']
        if len(prompts) != expected_count:
            raise ValueError('Unexpected number of generated clips')
        ids = [p['clip_id'] for p in prompts]
        if len(set(ids)) != expected_count or any(Path(n).name != n or n in ('.', '..') or '\\\\' in n for n in ids):
            raise ValueError('Unsafe or duplicate clip IDs')
        rows = functions['read_csv'](local / 'listening_review.csv')
        if len(rows) != expected_count or {r['clip_id'] for r in rows} != set(ids):
            raise ValueError('Review rows differ from planned clips')
        for i, prompt in enumerate(prompts, 1):
            try:
                cached = functions['verified_record'](local, prompt)
            except (ValueError, OSError):
                cached = None
            if cached is None:
                name = prompt['clip_id']
                copy_local(folder / (name + '.json'), local / (name + '.json'))
                copy_local(folder / 'audio' / (name + '.wav'), local / 'audio' / (name + '.wav'))
                record = functions['verified_record'](local, prompt)
                if record is None:
                    raise ValueError('Missing completed clip: ' + name)
                if record['audio_path'] != 'audio/' + name + '.wav':
                    raise ValueError('Unexpected audio path in clip metadata')
            if i % 25 == 0 or i == expected_count:
                print('%s: locally staged/verified %s/%s' % (speaker, i, expected_count), flush=True)
        verified.append((folder, local, rows, speaker))
    for folder, local, rows, speaker in verified:
        old = local / ('listening_review_before_accept_all_' + uuid4().hex + '.csv')
        shutil.copyfile(local / 'listening_review.csv', old)
        retry(lambda: functions['publish'](old, folder / old.name), 'review backup')
        timestamp = datetime.now(timezone.utc).isoformat()
        for row in rows:
            row['decision'] = 'accept'
            note = 'Batch accepted by user after listening review; recorded ' + timestamp + '. Speaker resemblance not independently verified.'
            row['comments'] = (row.get('comments', '') + ' ' + note).strip()
        functions['write_csv'](local / 'listening_review.csv', rows)
        # All validation and ZIP construction below use local files only.
        functions['finalize'](local)
        archive = local / ('vits_' + speaker + '_adapted_accepted_train.zip')
        print('Uploading completed ZIP:', archive.name, flush=True)
        retry(lambda: functions['publish'](archive, folder / archive.name), archive.name)
        retry(lambda: functions['publish'](local / 'listening_review.csv', folder / 'listening_review.csv'), 'accepted review')
        print('DRIVE EXPORT VERIFIED:', folder / archive.name, flush=True)

import runpy, sys
functions=runpy.run_path(sys.argv[1])
stage_and_accept(json.loads(sys.argv[2]), functions, int(sys.argv[3]))
'''
subprocess.run([PYTHON, '-u', '-c', APPROVE, str(local_worker), json.dumps(folders), str(EXPECTED_COUNT)], check=True)
for entry in folders:
    print('Share this ZIP:', Path(entry['folder'])/('vits_'+entry['speaker']+'_adapted_accepted_train.zip'))
print('Only generated train candidates were exported. No model training or generation was repeated.')
