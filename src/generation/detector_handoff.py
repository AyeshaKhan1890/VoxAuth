"""Package accepted speaker-adapted VITS and real train recordings for detection."""
import argparse
import csv
import hashlib
import io
import json
import random
import shutil
import tempfile
import unicodedata
import zipfile
from pathlib import Path

SPEAKER_MAP={'spk_0272':'01','spk_0297':'02','spk_0414':'03'}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def safe(name):
    p=Path(name)
    return bool(name) and not p.is_absolute() and '..' not in p.parts and '\\' not in name


def validate_zip(z):
    names=z.namelist()
    if len(names)!=len(set(names)) or any(not safe(n) for n in names) or z.testzip():raise ValueError('Unsafe or corrupted ZIP')


def csv_rows(stream):return list(csv.DictReader(stream))


def accepted_rows(archive):
    with zipfile.ZipFile(archive) as z:
        validate_zip(z)
        plan=json.loads(z.read('plan.json'))
        speaker=plan.get('speaker_id')
        if speaker not in SPEAKER_MAP or not plan.get('fine_tuned_on_project_data') or not plan.get('adaptation_checkpoint_sha256'):
            raise ValueError('Expected accepted speaker-adapted VITS, not pretrained/teacher audio')
        rows=csv_rows(io.StringIO(z.read('synthetic_train.csv').decode('utf-8-sig')))
        if not rows:raise ValueError('Accepted batch is empty')
        planned={r['clip_id']:r for r in plan['prompts']}
        if len({r['clip_id'] for r in rows})!=len(rows):raise ValueError('Duplicate accepted clip IDs')
        for row in rows:
            if row.get('speaker_id')!=speaker or row.get('listener_review')!='accepted' or row.get('split')!='train' or row.get('text_source_split')!='train':
                raise ValueError('Fake clip is not accepted train-source audio')
            prompt=planned.get(row['clip_id'])
            if prompt is None or any(row.get(k)!=str(v) for k,v in prompt.items()):raise ValueError('Prompt provenance differs')
            if row['audio_path']!='audio/'+row['clip_id']+'.wav':raise ValueError('Unexpected fake audio path')
            if hashlib.sha256(z.read(row['audio_path'])).hexdigest()!=row['sha256']:raise ValueError('Fake audio SHA mismatch')
        return plan,rows


def filename(generator,speaker,identity):
    if generator not in ('real','vits','tacotron') or speaker not in SPEAKER_MAP:raise ValueError('Invalid generator/speaker')
    return generator+'_'+SPEAKER_MAP[speaker]+'_'+hashlib.sha256(identity.encode()).hexdigest()[:16]


def validate_manifest(dataset,records):
    expected=set();pairs={}
    for row in records:
        stem=row['file_name_without_extension'];speaker=row['speaker_ID'];label=row['label']
        if any(c.isspace() for c in stem+speaker) or label not in ('bonafide','spoof'):raise ValueError('Invalid manifest token')
        if stem in expected:raise ValueError('Filename collision')
        expected.add(stem)
        pairs.setdefault(speaker,set()).add(label)
    if any(labels!={'bonafide','spoof'} for labels in pairs.values()):raise ValueError('Every speaker needs both classes')
    actual={p.stem for p in (dataset/'flac').iterdir() if p.suffix=='.flac'}
    if actual!=expected or len(list((dataset/'flac').iterdir()))!=len(expected):raise ValueError('Manifest/audio mismatch')
    return '\n'.join('%s %s %s'%(r['speaker_ID'],r['file_name_without_extension'],r['label']) for r in records)+'\n'


def main():
    import numpy as np
    import soundfile as sf
    from math import gcd
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root',type=Path,required=True)
    p.add_argument('--data-root',type=Path,default=Path('/content/voxauth_data'))
    p.add_argument('--work-root',type=Path,default=Path('/content'))
    p.add_argument('--archive',type=Path,action='append',required=True)
    a=p.parse_args()
    local=Path(tempfile.mkdtemp(prefix='voxauth_vits_handoff_',dir=a.work_root))
    dataset=local/'vits_dataset';(dataset/'flac').mkdir(parents=True)
    inputs=[];seen_speakers=set()
    for i,source in enumerate(a.archive):
        staged=local/('accepted_%02d.zip'%i);shutil.copyfile(source,staged)
        plan,rows=accepted_rows(staged)
        if plan['speaker_id'] in seen_speakers:raise ValueError('Choose one accepted batch per speaker')
        seen_speakers.add(plan['speaker_id']);inputs.append((staged,plan,rows))
    # Only optimization recordings from saved prepared inputs, never internal-dev.
    prepared={}
    for bundle_name in ('prepared_inputs.zip','prepared_inputs_three.zip'):
        source=a.run_root/bundle_name
        if not source.is_file():continue
        target=local/bundle_name;shutil.copyfile(source,target)
        with zipfile.ZipFile(target) as z:
            validate_zip(z)
            for speaker in seen_speakers:
                member=speaker+'/train.jsonl'
                if member in z.namelist():
                    selected=[json.loads(s) for s in z.read(member).decode('utf-8').splitlines() if s.strip()]
                    if speaker in prepared and prepared[speaker]!=selected:raise ValueError('Prepared optimization partitions differ')
                    prepared[speaker]=selected
    real_rows={}
    for staged,plan,fakes in inputs:
        speaker=plan['speaker_id']
        if speaker not in prepared:raise ValueError('Missing saved prepared training partition for '+speaker)
        pool=sorted(prepared[speaker],key=lambda r:r['audio_path']);random.Random(42).shuffle(pool)
        if len(pool)<len(fakes):raise ValueError('Not enough distinct real optimization recordings for balance')
        real_rows[speaker]=pool[:len(fakes)]
        if any(r['speaker_id']!=speaker or r['split']!='train' or not safe(r['audio_path']) for r in real_rows[speaker]):raise ValueError('Invalid real train provenance')
    wanted={r['audio_path'] for rows in real_rows.values() for r in rows}
    missing={n for n in wanted if not (a.data_root/n).is_file()}
    # Restore only required WAV members from existing cached ZIPs.
    caches=sorted((a.run_root/'audio_chunks').glob('*.zip'))
    caches+=sorted((a.run_root/'extra_speakers').glob('*/*/audio_chunks/*.zip'))
    for source in caches:
        if not missing:break
        staged=local/'real_cache.zip';shutil.copyfile(source,staged)
        with zipfile.ZipFile(staged) as z:
            validate_zip(z)
            for name in sorted(set(z.namelist())&missing):
                dest=a.data_root/name;dest.parent.mkdir(parents=True,exist_ok=True)
                with z.open(name) as src,dest.open('wb') as target:shutil.copyfileobj(src,target)
                missing.remove(name)
    if missing:raise FileNotFoundError('Restore real-audio preparation cache; missing example: '+sorted(missing)[0])
    records=[];output_names=set()
    def convert(source,generator,speaker,identity,transcript,extra):
        stem=filename(generator,speaker,identity)
        if stem in output_names:raise ValueError('Duplicate audio or filename: '+stem)
        output_names.add(stem)
        signal,rate=sf.read(source,dtype='float64',always_2d=True)
        if not signal.size or not np.isfinite(signal).all():raise ValueError('Invalid audio')
        signal=signal.mean(axis=1)
        if rate!=16000:
            from scipy.signal import resample_poly
            divisor=gcd(rate,16000);signal=resample_poly(signal,16000//divisor,rate//divisor)
        out=dataset/'flac'/(stem+'.flac');sf.write(out,signal,16000,format='FLAC',subtype='PCM_16')
        decoded,output_rate=sf.read(out,dtype='int16')
        if output_rate!=16000 or decoded.ndim!=1 or len(decoded)!=len(signal):raise ValueError('FLAC verification failed')
        transcript_key=' '.join(unicodedata.normalize('NFC',transcript).split())
        record=dict(speaker_ID=SPEAKER_MAP[speaker],original_speaker_id=speaker,
            file_name_without_extension=stem,generator=generator,label='bonafide' if generator=='real' else 'spoof',
            transcript=transcript,transcript_group=hashlib.sha256(transcript_key.encode()).hexdigest(),
            duration=len(decoded)/16000,sample_rate=16000,source_split='train',
            intended_use='training_pool_only_NOT_independent_heldout_evaluation',audio_sha256=sha(out),**extra)
        records.append(record)
    for staged,plan,fakes in inputs:
        speaker=plan['speaker_id']
        for row in real_rows[speaker]:
            source=a.data_root/row['audio_path']
            info=sf.info(source)
            if info.samplerate!=16000 or info.channels!=1 or abs(info.duration-float(row['duration']))>.15:raise ValueError('Real audio does not match preparation')
            convert(source,'real',speaker,row['audio_path'],row['transcript'],
                dict(source_audio_path=row['audio_path'],source_sha256=sha(source),voice_identity_status='dataset_speaker'))
        with zipfile.ZipFile(staged) as z:
            for row in fakes:
                source=local/'fake_source.wav';source.write_bytes(z.read(row['audio_path']))
                convert(source,'vits',speaker,row['sha256'],row['transcript'],
                    dict(source_audio_path=row['audio_path'],source_sha256=row['sha256'],
                         adaptation_checkpoint_sha256=plan['adaptation_checkpoint_sha256'],
                         voice_identity_status='adaptation_target_NOT_independently_verified'))
        print('Packaged',speaker,len(fakes),'real +',len(fakes),'VITS',flush=True)
    records.sort(key=lambda r:r['file_name_without_extension'])
    (dataset/'manifest.txt').write_text(validate_manifest(dataset,records),encoding='utf-8')
    fields=sorted({k for r in records for k in r})
    with (dataset/'metadata.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(records)
    (dataset/'speaker_map.json').write_text(json.dumps(SPEAKER_MAP,indent=2))
    summary=dict(status='VITS_ONLY_HANDOFF',audio_extension='.flac',sample_rate=16000,channels=1,subtype='PCM_16',
        speakers={s:{'bonafide':sum(r['original_speaker_id']==s and r['label']=='bonafide' for r in records),
                     'spoof':sum(r['original_speaker_id']==s and r['label']=='spoof' for r in records)} for s in sorted(seen_speakers)},
        voice_resemblance='not_independently_verified',tacotron_status='not_ready',total_files=len(records))
    (dataset/'handoff_summary.json').write_text(json.dumps(summary,indent=2))
    (dataset/'README.txt').write_text('VITS-only detector training pool. Audio: 16 kHz mono PCM16 FLAC. Manifest: speaker_ID file_name_without_extension label. Labels: bonafide/spoof. Both classes use the same conversion. Real audio comes from selected train-speaker optimization partitions; these speakers/recordings contributed to generator training. Do NOT randomly split this pool and describe it as an independent speaker-disjoint detector test. Coordinate a fixed held-out real+fake evaluation set separately; group identical transcripts across splits and keep it identical for baseline and augmented detector experiments. Speaker IDs indicate original dataset identities for real audio and intended adaptation targets for VITS. Voice resemblance has NOT been independently verified. Do not claim verified identity cloning. Original-pretrained/teacher audio and validation samples are excluded. Preserve speaker_map.json, filenames and audio hashes when adding Tacotron and constructing mix_dataset later. No Tacotron or mixed dataset is claimed ready. Source manifests are unchanged. Model upstream/project training overlap remains unestablished. MMS teacher model license: CC-BY-NC-4.0.\n',encoding='utf-8')
    archive=local/'vits_dataset.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_STORED) as z:
        for f in sorted(dataset.rglob('*')):
            if f.is_file():z.write(f,f.relative_to(local).as_posix())
    with zipfile.ZipFile(archive) as z:
        validate_zip(z)
        if len([n for n in z.namelist() if n.endswith('.flac')])!=len(records):raise ValueError('ZIP audio count differs')
    dest=a.run_root/'detector_handoff'/'vits_dataset.zip';dest.parent.mkdir(parents=True,exist_ok=True)
    part=dest.with_name(dest.name+'.partial');shutil.copyfile(archive,part)
    if sha(part)!=sha(archive):raise RuntimeError('Drive upload verification failed')
    part.replace(dest)
    summary['zip_path']=str(dest);summary['zip_sha256']=sha(dest)
    (a.work_root/'voxauth_vits_handoff_result.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
