"""Resumable native-script Urdu teaching corpus, with separate real-audio partitions."""
import argparse
import csv
import hashlib
import json
import random
import shutil
import unicodedata
import zipfile
from pathlib import Path

MODEL='facebook/mms-tts-urd-script_arabic'
REVISION='4c4f53d52e4f0b40cb8e7f36dcef66a2a73619c5'


def key(text):return ' '.join(unicodedata.normalize('NFC',text).split())


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def publish(src,dest):
    import time
    dest.parent.mkdir(parents=True,exist_ok=True)
    for attempt in range(5):
        try:
            part=dest.with_name(dest.name+'.partial');shutil.copyfile(src,part)
            if sha(part)!=sha(src):raise OSError('Copy hash differs')
            part.replace(dest);return
        except OSError:
            if attempt==4:raise
            time.sleep(2**attempt)


def restore(archive,target):
    with zipfile.ZipFile(archive) as z:
        names=z.namelist()
        if len(names)!=len(set(names)) or any(Path(n).is_absolute() or '..' in Path(n).parts or '\\' in n for n in names):
            raise ValueError('Unsafe bundle')
        if z.testzip():raise ValueError('Corrupt bundle')
        z.extractall(target)


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def build_plan(manifests,source,count=6000,dev_count=128):
    if count<32 or dev_count<8:raise ValueError('Insufficient requested corpus size')
    tables={s:rows(manifests/('generation_'+s+'.csv')) for s in ('train','val','test')}
    if any(r['split']!=s for s,table in tables.items() for r in table):raise ValueError('Manifest split mismatch')
    reserved={key(r['transcript']) for s in ('val','test') for r in tables[s]}
    # Real internal-dev text must not enter teacher language training.
    reserved|={key(r['transcript']) for r in source['partitions']['dev']}
    pool=sorted(tables['train'],key=lambda r:r['audio_path']);random.Random(42).shuffle(pool)
    prompts=[];seen=set()
    for r in pool:
        text=key(r['transcript'])
        if text in reserved or text in seen or not 10<=len(text)<=130 or any(c.isdigit() for c in text):continue
        seen.add(text)
        prompts.append(dict(clip_id='teacher_%05d'%len(prompts),transcript=text,
            partition='dev' if len(prompts)<dev_count else 'train',seed=42+len(prompts),
            text_source_split='train',text_source_audio_path=r['audio_path']))
        if len(prompts)==count+dev_count:break
    if len(prompts)!=count+dev_count:raise ValueError('Not enough unique eligible train texts: '+str(len(prompts)))
    teacher_dev={r['transcript'] for r in prompts if r['partition']=='dev'}
    official_reserved={key(r['transcript']) for s in ('val','test') for r in tables[s]}
    manifest_train={r['audio_path']:r for r in tables['train']}
    real={}
    for part in ('train','dev'):
        real[part]=[]
        for row in source['partitions'][part]:
            original=manifest_train.get(row['audio_path'])
            if original is None or row['split']!='train' or row['speaker_id']!=source['speaker']:
                raise ValueError('Real-audio provenance differs')
            if original['transcript']!=row['transcript']:raise ValueError('Real transcript changed')
            if key(row['transcript']) in teacher_dev or key(row['transcript']) in official_reserved:continue
            if 1.5<=float(row['duration'])<=12:real[part].append(dict(row,transcript=key(row['transcript'])))
    if {r['transcript'] for r in real['train']} & {r['transcript'] for r in real['dev']}:raise ValueError('Real train/dev text overlap')
    if len(real['train'])<128 or len(real['dev'])<8:raise ValueError('Insufficient real fine-tuning data')
    return dict(version=1,model_id=MODEL,revision=REVISION,license='CC-BY-NC-4.0',
        purpose='Urdu_character_language_training_then_real_dataset_finetuning',
        pronunciation_frontend='native_Urdu_characters_no_phonemizer',seed=42,
        teacher_prompts=prompts,real_partitions=real,real_speaker=source['speaker'],
        source_manifest_sha256={s:sha(manifests/('generation_'+s+'.csv')) for s in tables},
        upstream_teacher_training_overlap='not_established',human_review='pending_for_new_corpus')


def verify_chunk(local,index,prompts):
    records=json.loads((local/('chunk_%04d.json'%index)).read_text())
    if len(records)!=len(prompts):raise ValueError('Chunk size differs')
    for record,prompt in zip(records,prompts):
        if any(record.get(k)!=v for k,v in prompt.items()):raise ValueError('Chunk prompt differs')
        if record['status']=='eligible':
            expected='audio/'+prompt['clip_id']+'.wav'
            if record['audio_path']!=expected or sha(local/expected)!=record['audio_sha256']:raise ValueError('Audio integrity failed')
    return records


def main():
    import numpy as np
    import soundfile as sf
    import torch
    from transformers import AutoTokenizer,VitsModel,set_seed
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root',type=Path,required=True)
    p.add_argument('--manifests',type=Path,default=Path('/content/VoxAuth/data/manifests'))
    p.add_argument('--count',type=int,default=6000);p.add_argument('--dev-count',type=int,default=128)
    a=p.parse_args()
    source_folder=a.run_root/'tacotron2_finetune/spk_0297_5bd7005a2f723fe0'
    source=json.loads((source_folder/'training_plan.json').read_text())
    plan=build_plan(a.manifests,source,a.count,a.dev_count)
    fingerprint=hashlib.sha256(json.dumps(plan,sort_keys=True,ensure_ascii=False).encode()).hexdigest()[:16]
    remote=a.run_root/'tacotron2_urdu_language_corpus'/fingerprint
    local=Path('/content/voxauth_urdu_language_corpus')/fingerprint;local.mkdir(parents=True,exist_ok=True)
    (local/'corpus_plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2))
    publish(local/'corpus_plan.json',remote/'corpus_plan.json')
    if not torch.cuda.is_available():raise RuntimeError('Select a GPU runtime')
    tokenizer=AutoTokenizer.from_pretrained(MODEL,revision=REVISION)
    model=VitsModel.from_pretrained(MODEL,revision=REVISION).cuda().eval()
    records=[]
    for start in range(0,len(plan['teacher_prompts']),50):
        index=start//50;prompts=plan['teacher_prompts'][start:start+50]
        name='chunk_%04d.zip'%index
        if (remote/'chunks'/name).exists():
            archive=local/name;shutil.copyfile(remote/'chunks'/name,archive);restore(archive,local);archive.unlink()
            chunk=verify_chunk(local,index,prompts)
        else:
            chunk=[]
            for prompt in prompts:
                record=dict(prompt,status='excluded',reason='')
                ids=tokenizer(prompt['transcript'])['input_ids']
                if not ids or (tokenizer.unk_token_id is not None and tokenizer.unk_token_id in ids):record['reason']='unsupported_teacher_token'
                else:
                    set_seed(prompt['seed'])
                    with torch.inference_mode():signal=model(**tokenizer(prompt['transcript'],return_tensors='pt').to('cuda')).waveform[0].float().cpu().numpy()
                    rate=int(model.config.sampling_rate)
                    duration=signal.size/rate
                    if rate!=16000:raise ValueError('Unexpected teacher sample rate')
                    if not signal.size or not np.isfinite(signal).all():record['reason']='invalid_waveform'
                    elif not 1.5<=duration<=14:record['reason']='duration_outside_1.5_to_14_seconds'
                    elif float(np.sqrt(np.mean(signal**2)))<.003:record['reason']='low_rms'
                    elif float(np.mean(np.abs(signal)>=.999))>.001:record['reason']='clipping'
                    else:
                        audio=local/'audio'/(prompt['clip_id']+'.wav');audio.parent.mkdir(exist_ok=True)
                        sf.write(audio,signal,rate,subtype='PCM_16')
                        record.update(status='eligible',duration=duration,audio_path='audio/'+audio.name,
                                      audio_sha256=sha(audio),sample_rate=rate,listener_review='pending')
                chunk.append(record)
            metadata=local/('chunk_%04d.json'%index);metadata.write_text(json.dumps(chunk,ensure_ascii=False,indent=2))
            archive=local/name
            with zipfile.ZipFile(archive,'w',zipfile.ZIP_STORED) as z:
                z.write(metadata,metadata.name)
                for r in chunk:
                    if r['status']=='eligible':z.write(local/r['audio_path'],r['audio_path'])
            publish(archive,remote/'chunks'/name);archive.unlink()
        records.extend(chunk)
        print('Corpus saved/verified:',len(records),'/',len(plan['teacher_prompts']),flush=True)
    eligible=[r for r in records if r['status']=='eligible']
    summary=dict(status='CORPUS_READY_REVIEW_PENDING',eligible_clips=len(eligible),
        hours=sum(r['duration'] for r in eligible)/3600,
        counts={part:sum(r['partition']==part for r in eligible) for part in ('train','dev')},
        pronunciation_verified=False,remote=str(remote),local=str(local))
    (local/'corpus_records.json').write_text(json.dumps(records,ensure_ascii=False))
    publish(local/'corpus_records.json',remote/'corpus_records.json')
    (local/'corpus_summary.json').write_text(json.dumps(summary,indent=2));publish(local/'corpus_summary.json',remote/'corpus_summary.json')
    Path('/content/voxauth_urdu_corpus_result.json').write_text(json.dumps(summary))
    print(json.dumps(summary,indent=2),flush=True)
    print('This is synthetic teacher audio, NOT Tacotron2 output. No training has run.',flush=True)


if __name__=='__main__':main()
