# Generate from project ADAPTED checkpoints, not the original pretrained model.
from pathlib import Path
import json, subprocess
from IPython.display import Audio, display

RUN_ROOT=Path('/content/drive/MyDrive/VoxAuth_generation/pilot_e8b3a419403acad1')
PYTHON='/content/voxauth_mms_finetune_env/bin/python'
SPEAKERS=('spk_0297',)  # After third-speaker training: ('spk_0272','spk_0297','spk_0414')
COUNT_PER_SPEAKER=500
ACTION='generate'  # After review: 'finalize', with REVIEW_FOLDER set below.
REVIEW_FOLDER=''
if not Path(PYTHON).is_file():raise RuntimeError('Restore MMS setup first; no completed training needs repeating.')

WORKER = '''
"""Generate resumable pretrained MMS candidates; export only human-accepted clips."""
import argparse
import csv
import hashlib
import json
import random
import shutil
import unicodedata
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

MODEL = 'facebook/mms-tts-urd-script_arabic'
REVISION = '4c4f53d52e4f0b40cb8e7f36dcef66a2a73619c5'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def key(text):
    return ' '.join(unicodedata.normalize('NFC', text).split())


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields=None):
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def publish(source, target):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + '.partial')
    shutil.copyfile(source, part)
    if sha(source) != sha(part):
        raise RuntimeError('Drive copy failed verification: ' + str(target))
    part.replace(target)


def build_plan(manifests, count, tokenizer):
    """Exclude held-out text, including train texts duplicated in val/test."""
    if count < 1:
        raise ValueError('Count must be positive')
    tables = {s: read_csv(manifests / ('generation_' + s + '.csv'))
              for s in ('train', 'val', 'test')}
    forbidden = {key(r['transcript']) for s in ('val', 'test') for r in tables[s]}
    pool = sorted(tables['train'], key=lambda r: r['audio_path'])
    random.Random(42).shuffle(pool)
    selected, seen = [], set()
    for row in pool:
        if row['split'] != 'train':
            raise ValueError('Non-training row in train manifest')
        text = key(row['transcript'])
        if text in forbidden or text in seen or not 3 <= len(text) <= 180:
            continue
        ids = tokenizer(text)['input_ids']
        if not ids or (tokenizer.unk_token_id is not None and tokenizer.unk_token_id in ids):
            continue
        seen.add(text)
        selected.append({'clip_id': 'mms_urdu_train_%05d' % (len(selected) + 1),
                         'transcript': text, 'text_source_audio_path': row['audio_path'],
                         'text_source_speaker_id': row['speaker_id'], 'text_source_split': 'train',
                         'seed': 42 + len(selected)})
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError('Only %s eligible unique train texts; requested %s' % (len(selected), count))
    return {'version': 1, 'model_id': MODEL, 'model_revision': REVISION,
            'speaker_id': 'mms_urdu_pretrained_voice', 'fine_tuned_on_project_data': False,
            'license': 'CC-BY-NC-4.0', 'upstream_training_overlap_with_project_data': 'not_established',
            'selection_seed': 42, 'held_out_text_excluded': True,
            'manifest_sha256': {s: sha(manifests / ('generation_' + s + '.csv')) for s in tables},
            'prompts': selected}


def verified_record(folder, prompt):
    """A WAV without its matching completed sidecar is regenerated after interruption."""
    name = prompt['clip_id']
    record_path, audio = folder / (name + '.json'), folder / 'audio' / (name + '.wav')
    if not record_path.is_file() or not audio.is_file():
        return None
    record = json.loads(record_path.read_text(encoding='utf-8'))
    if any(record.get(k) != v for k, v in prompt.items()) or record.get('sha256') != sha(audio):
        raise ValueError('Existing clip failed verification: ' + name)
    return record


def finalize(folder):
    """The separate review CSV is editable; original dataset manifests remain untouched."""
    plan = json.loads((folder / 'plan.json').read_text(encoding='utf-8'))
    review = read_csv(folder / 'listening_review.csv')
    expected = {r['clip_id'] for r in plan['prompts']}
    if len(review) != len(expected) or {r['clip_id'] for r in review} != expected:
        raise ValueError('Review rows must match the candidate clip IDs exactly')
    statuses = {r['clip_id']: r['decision'].strip().lower() for r in review}
    if any(v not in ('pending', 'accept', 'reject') for v in statuses.values()):
        raise ValueError('Use pending, accept or reject in the decision column')
    accepted = []
    for prompt in plan['prompts']:
        if statuses[prompt['clip_id']] != 'accept':
            continue
        record = verified_record(folder, prompt)
        if record is None:
            raise ValueError('Accepted clip is missing: ' + prompt['clip_id'])
        accepted.append(dict(record, listener_review='accepted'))
    if not accepted:
        raise ValueError('No clips accepted yet. Listen and update listening_review.csv first.')
    with TemporaryDirectory(prefix='voxauth_handoff_') as temp:
        local = Path(temp)
        write_csv(local / 'synthetic_train.csv', accepted)
        name = ('vits_' + plan['speaker_id'] + '_adapted_accepted_train.zip'
                if plan.get('fine_tuned_on_project_data') else 'vits_pretrained_accepted_train.zip')
        archive = local / name
        with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
            z.write(local / 'synthetic_train.csv', 'synthetic_train.csv')
            for name in ('plan.json', 'README.txt', 'listening_review.csv', 'environment.json'):
                z.write(folder / name, name)
            for row in accepted:
                z.write(folder / row['audio_path'], row['audio_path'])
        publish(archive, folder / archive.name)
        print('HANDOFF EXPORTED:', len(accepted), 'accepted clips;', folder / archive.name, flush=True)


def generate(args):
    import numpy as np
    import soundfile as sf
    import torch
    import transformers
    from transformers import AutoTokenizer, VitsModel, set_seed

    if not torch.cuda.is_available():
        raise RuntimeError('Select a Colab GPU runtime before generating this batch')
    checkpoint = getattr(args, 'checkpoint', None)
    target = getattr(args, 'speaker', None)
    model_path = MODEL
    checkpoint_hash = None
    if checkpoint:
        model_path, checkpoint_hash = unpack_adapted(checkpoint, target)
    tokenizer = AutoTokenizer.from_pretrained(model_path, **({} if checkpoint else {'revision': REVISION}))
    plan = build_plan(args.manifests, args.count, tokenizer)
    if checkpoint:
        plan.update(speaker_id=target, target_speaker_id=target,
                    fine_tuned_on_project_data=True, adaptation_checkpoint_sha256=checkpoint_hash,
                    voice_similarity='not_established_by_generation',
                    model_origin='project_speaker_adapted_mms_vits')
        for prompt in plan['prompts']:
            prompt['clip_id'] = prompt['clip_id'].replace('mms_urdu', 'vits_' + target)
    fingerprint = hashlib.sha256(json.dumps(plan, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
    prefix = ('adapted_' + target + '_') if checkpoint else 'pretrained_mms_'
    folder = args.run_root / 'detector_candidates' / (prefix + fingerprint)
    folder.mkdir(parents=True, exist_ok=True)
    local = Path('/content/voxauth_mms_candidates') / fingerprint
    local.mkdir(parents=True, exist_ok=True)
    plan_path = folder / 'plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text(encoding='utf-8')) != plan:
        raise ValueError('Existing batch plan differs; refusing to overwrite')
    (local / 'plan.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding='utf-8')
    publish(local / 'plan.json', plan_path)
    print('Persistent candidate folder:', folder, flush=True)
    model = VitsModel.from_pretrained(model_path, **({} if checkpoint else {'revision': REVISION})).to('cuda').eval()
    environment = {'torch': torch.__version__, 'transformers': transformers.__version__,
                   'gpu': torch.cuda.get_device_name(0), 'sample_rate': model.config.sampling_rate}
    (local / 'environment.json').write_text(json.dumps(environment, indent=2))
    publish(local / 'environment.json', folder / 'environment.json')
    rows = []
    for i, prompt in enumerate(plan['prompts'], 1):
        record = verified_record(folder, prompt)
        if record is None:
            set_seed(prompt['seed'])
            inputs = {k: v.to(model.device) for k, v in tokenizer(prompt['transcript'], return_tensors='pt').items()}
            with torch.inference_mode():
                signal = model(**inputs).waveform[0].float().cpu().numpy()
            if not signal.size or not np.isfinite(signal).all():
                raise ValueError('Invalid waveform: ' + prompt['clip_id'])
            rate = int(model.config.sampling_rate)
            audio = local / (prompt['clip_id'] + '.wav')
            sf.write(audio, signal, rate, subtype='PCM_16')
            flags = []
            duration = signal.size / rate
            if duration < 0.5 or duration > 20:
                flags.append('duration_outside_0.5_to_20s')
            if float(np.sqrt(np.mean(signal ** 2))) < 0.003:
                flags.append('low_rms')
            if float(np.mean(np.abs(signal) >= 0.999)) > 0.001:
                flags.append('possible_clipping')
            relative = 'audio/' + audio.name
            record = dict(prompt, audio_path=relative, label='fake', split='train',
                          speaker_id=plan['speaker_id'], source='speaker_adapted_mms_vits' if checkpoint else 'pretrained_mms_vits',
                          fine_tuned_on_project_data=bool(checkpoint),
                          adaptation_checkpoint_sha256=checkpoint_hash or '',
                          voice_similarity='pending_listener_assessment' if checkpoint else 'not_applicable',
                          model_id=MODEL, model_revision=REVISION, duration=round(duration, 6),
                          sample_rate=rate, channels=1, subtype='PCM_16',
                          auto_qc_flags=';'.join(flags), listener_review='pending', sha256=sha(audio))
            publish(audio, folder / relative)
            metadata = local / (prompt['clip_id'] + '.json')
            metadata.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
            publish(metadata, folder / metadata.name)
        rows.append(record)
        if i % 10 == 0 or i == len(plan['prompts']):
            print('Saved/verified %s/%s candidates' % (i, len(plan['prompts'])), flush=True)
    write_csv(local / 'candidates.csv', rows)
    publish(local / 'candidates.csv', folder / 'candidates.csv')
    if not (folder / 'listening_review.csv').exists():
        write_csv(local / 'listening_review.csv', [dict(clip_id=r['clip_id'], transcript=r['transcript'],
                  auto_qc_flags=r['auto_qc_flags'], decision='pending', comments='') for r in rows])
        publish(local / 'listening_review.csv', folder / 'listening_review.csv')
    readme = \'\'\'These are pretrained MMS/VITS candidate clips, not a fine-tuned or cloned project voice.
All prompt texts come from generation_train.csv. Texts also in val/test were excluded.
The original source corpus of the pretrained model may overlap the project corpus; this is not established.
This batch contains ONE pretrained voice. Source speaker IDs describe the text provenance only.
Audio: native model sample rate, mono PCM16 WAV. See environment.json and plan.json.
Candidates require human listening. Automatic flags do not measure Urdu intelligibility.
Edit ONLY this batch's listening_review.csv: accept clear/correct speech, reject unintelligible,
mispronounced or distorted speech, leave unreviewed clips pending. Review all accepted clips.
Run finalize to package accepted clips only. Keep validation listening samples outside detector training.
Label fake = synthetic; adapt this mapping to the detector's existing label convention.
Use matched preprocessing for real and synthetic detector audio. This is one generator/voice,
not evidence of generalization to unseen generators or speakers. Freeze the independent real+fake
detector test set before comparing baseline vs augmented training.
Model license: CC-BY-NC-4.0 https://huggingface.co/facebook/mms-tts-urd-script_arabic
Retain attribution and license terms when sharing. No project training runs in this cell.
\'\'\'
    if checkpoint:
        readme = readme.replace('These are pretrained MMS/VITS candidate clips, not a fine-tuned or cloned project voice.',
                               'These are speaker-adapted MMS/VITS candidates. Target speaker: ' + target + '. Voice similarity requires listening review.')
        readme = readme.replace('This batch contains ONE pretrained voice. Source speaker IDs describe the text provenance only.',
                               'This batch uses ONE adapted checkpoint. Source speaker IDs describe text provenance, not the target voice.')
        readme = readme.replace('This is one generator/voice,', 'This is one adapted generator/target voice,')
    (local / 'README.txt').write_text(readme, encoding='utf-8')
    publish(local / 'README.txt', folder / 'README.txt')
    Path('/content/voxauth_pretrained_batch_result.json').write_text(json.dumps({'folder': str(folder)}))
    print('CANDIDATES SAVED. Listening review pending; no accepted detector batch exported.', flush=True)


def unpack_adapted(checkpoint, speaker, cache_root=Path('/content/voxauth_adapted_models')):
    if speaker not in ('spk_0272', 'spk_0297', 'spk_0414'):
        raise ValueError('Select one of the three project training speakers')
    metadata = json.loads((checkpoint.parent / 'full_complete.json').read_text(encoding='utf-8'))
    plan = json.loads((checkpoint.parent / 'full_plan.json').read_text(encoding='utf-8'))
    if metadata.get('target_speaker') != speaker or not metadata.get('status', '').startswith('MMS_ADAPTATION_BLOCK_COMPLETE'):
        raise ValueError('Checkpoint metadata does not identify this completed speaker adaptation')
    train = plan['partitions']['train']
    if not train or any(r['speaker_id'] != speaker or r['split'] != 'train' for r in train):
        raise ValueError('Checkpoint training provenance differs from target speaker')
    digest = sha(checkpoint)
    target = cache_root / (speaker + '_' + digest[:16])
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(checkpoint) as z:
        names = z.namelist()
        if len(names) != len(set(names)) or any(Path(n).is_absolute() or '..' in Path(n).parts or '\\\\' in n for n in names):
            raise ValueError('Unsafe or duplicate checkpoint archive paths')
        if z.testzip() is not None:
            raise ValueError('Checkpoint archive failed CRC verification')
        z.extractall(target)
    if not (target / 'config.json').is_file():
        raise ValueError('No model config in checkpoint archive')
    return str(target), digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--action', choices=['generate', 'finalize'], default='generate')
    parser.add_argument('--manifests', type=Path, default=Path('/content/VoxAuth/data/manifests'))
    parser.add_argument('--run-root', type=Path)
    parser.add_argument('--count', type=int, default=500)
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--checkpoint', type=Path, help='Completed project adaptation inference ZIP')
    parser.add_argument('--speaker', choices=['spk_0272', 'spk_0297', 'spk_0414'])
    args = parser.parse_args()
    if args.action == 'finalize':
        if args.folder is None:
            parser.error('--folder required for finalize')
        finalize(args.folder)
    else:
        if args.run_root is None:
            parser.error('--run-root required for generate')
        generate(args)


if __name__ == '__main__':
    main()
'''

worker=Path('/content/voxauth_adapted_batch.py')
worker.write_text(WORKER,encoding='utf-8')
backup=RUN_ROOT/'detector_candidates'
backup.mkdir(parents=True,exist_ok=True)
(backup/'adapted_batch_worker.py').write_text(WORKER,encoding='utf-8')

def run(command):
    process=subprocess.Popen(command,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    with (backup/'adapted_batch_console.log').open('a') as log:
        try:
            for line in process.stdout:
                print(line,end='',flush=True)
                log.write(line);log.flush()
            status=process.wait()
        except KeyboardInterrupt:
            process.terminate()
            try:process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill();process.wait()
            raise
    if status:raise RuntimeError('Stopped; completed audio remains saved. Share the final error lines.')

if ACTION=='finalize':
    if not REVIEW_FOLDER:raise ValueError('Set REVIEW_FOLDER to the batch whose listening_review.csv you updated.')
    run([PYTHON,'-u',str(worker),'--action','finalize','--folder',REVIEW_FOLDER])
else:
    if len(set(SPEAKERS))!=len(SPEAKERS) or not SPEAKERS:raise ValueError('Select distinct speakers')
    models={}
    for speaker in SPEAKERS:
        if speaker not in ('spk_0272','spk_0297','spk_0414'):raise ValueError('Unexpected speaker')
        candidates=[]
        for report_path in (RUN_ROOT/('mms_adaptation_'+speaker+'_frozen_text')).glob('*/full_complete.json'):
            report=json.loads(report_path.read_text(encoding='utf-8'))
            archive=report_path.parent/'finetuned_inference.zip'
            if report.get('target_speaker')==speaker and report.get('status','').startswith('MMS_ADAPTATION_BLOCK_COMPLETE') and archive.is_file():
                candidates.append(archive)
        if len(candidates)!=1:
            raise RuntimeError('Expected one completed adaptation for '+speaker+'; found '+str(len(candidates))+'. Finish training or resolve model selection first.')
        models[speaker]=candidates[0]
    for speaker,archive in models.items():
        print('GENERATING TARGET:',speaker,'CHECKPOINT:',archive,flush=True)
        run([PYTHON,'-u',str(worker),'--run-root',str(RUN_ROOT),'--count',str(COUNT_PER_SPEAKER),
             '--checkpoint',str(archive),'--speaker',speaker])
        folder=Path(json.loads(Path('/content/voxauth_pretrained_batch_result.json').read_text())['folder'])
        print('Review folder:',folder)
        print('Review file:',folder/'listening_review.csv')
        plan=json.loads((folder/'plan.json').read_text(encoding='utf-8'))
        for prompt in plan['prompts'][::max(1,len(plan['prompts'])//5)][:5]:
            print(speaker,prompt['clip_id'],prompt['transcript'])
            display(Audio(filename=str(folder/'audio'/(prompt['clip_id']+'.wav')),normalize=False))
    print('New adapted candidates saved. Previous approval of pretrained clips does not approve these new clips.')
    print('Review each batch listening_review.csv; finalize each speaker folder separately. Voice similarity remains a subjective assessment.')
