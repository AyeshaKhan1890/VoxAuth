"""Generate generic-voice Tacotron candidates and package three detector layouts honestly."""
import argparse
import csv
import hashlib
import io
import json
import random
import shutil
import zipfile
import unicodedata
from pathlib import Path

VOICE='tacotron_generic_shared_voice'
GROUPS={'01':'spk_0272','02':'spk_0297','03':'spk_0414'}


def key(text):return ' '.join(unicodedata.normalize('NFC',text).split())


def read_manifest(text,mixed=False,default_generator='vits'):
    result=[];seen=set()
    for line in text.splitlines():
        tokens=line.split()
        if len(tokens)!=(4 if mixed else 3):raise ValueError('Wrong manifest columns')
        group,stem=tokens[:2];label=tokens[-1]
        if group not in GROUPS or label not in ('bonafide','spoof') or Path(stem).name!=stem or '.' in stem:raise ValueError('Invalid manifest token')
        if stem in seen:raise ValueError('Duplicate filename')
        seen.add(stem)
        generator=tokens[2] if mixed else ('real' if label=='bonafide' else default_generator)
        if generator not in ('real','vits','tacotron'):raise ValueError('Unknown generator')
        if (generator=='real')!=(label=='bonafide'):raise ValueError('Generator and label disagree')
        result.append(dict(speaker_ID=group,file_name_without_extension=stem,generator=generator,label=label))
    return result


def select_prompts(real_rows,forbidden,per_group=500):
    selected=[]
    for group in GROUPS:
        pool=sorted([r for r in real_rows if r['speaker_ID']==group],key=lambda r:r['file_name_without_extension'])
        random.Random(42).shuffle(pool);seen=set();count=0
        for row in pool:
            text=key(row['transcript'])
            if text in forbidden or text in seen or not 8<=len(text)<=100 or any(c.isdigit() for c in text):continue
            seen.add(text);count+=1
            stem='tacotron_'+group+'_'+hashlib.sha256(text.encode()).hexdigest()[:16]
            selected.append(dict(speaker_ID=group,file_name_without_extension=stem,transcript=text,
                generator='tacotron',label='spoof',seed=9000+len(selected),
                text_source_speaker_id=GROUPS[group],actual_synthetic_voice=VOICE,
                imitated_speaker_id='',speaker_ID_semantics='dataset_group_NOT_synthetic_voice_identity'))
            if count>=per_group:break
        if count<20:raise ValueError('Fewer than twenty eligible texts for group '+group)
    return selected


def exact_generated(records,per_group):
    selected=[]
    for group in GROUPS:
        candidates=[r for r in records if r['status']=='generated' and r['speaker_ID']==group]
        if len(candidates)<per_group:raise ValueError('Insufficient completed Tacotron clips for '+group)
        selected.extend(candidates[:per_group])
    if len({r['file_name_without_extension'] for r in selected})!=len(selected):raise ValueError('Duplicate generated filename')
    if len({r['audio_sha256'] for r in selected})!=len(selected):raise ValueError('Duplicate generated audio bytes; refusing duplicate padding')
    return selected


def replacement_pool(prepared_rows,forbidden):
    pools={}
    for group,speaker in GROUPS.items():
        texts=sorted({key(r['transcript']) for r in prepared_rows if r['speaker_id']==speaker and r['split']=='train'
            and 8<=len(key(r['transcript']))<=100 and key(r['transcript']) not in forbidden
            and not any(c.isdigit() for c in r['transcript'])})
        random.Random(73).shuffle(texts)
        if not texts:raise ValueError('No replacement texts for group '+group)
        pools[group]=texts
    return pools


def topup_prompt(group,text,attempt):
    identity=group+'|'+text+'|'+str(attempt)
    return dict(speaker_ID=group,file_name_without_extension='tacotron_'+group+'_extra_'+hashlib.sha256(identity.encode()).hexdigest()[:16],
        transcript=text,generator='tacotron',label='spoof',seed=100000+int(group)*10000+attempt,
        text_source_speaker_id=GROUPS[group],actual_synthetic_voice=VOICE,imitated_speaker_id='',
        speaker_ID_semantics='dataset_group_NOT_synthetic_voice_identity',
        resynthesis_attempt=attempt,sentence_reuse_possible=True)


def lines(records,mixed=False):
    return '\n'.join(' '.join([r['speaker_ID'],r['file_name_without_extension']]+([r['generator']] if mixed else [])+[r['label']]) for r in records)+'\n'


def main():
    import torch
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    from math import gcd
    from TTS.config import load_config
    from TTS.tts.models.tacotron2 import Tacotron2
    from TTS.vocoder.models import setup_model
    from TTS.utils.audio import AudioProcessor
    import voxauth_urdu_corpus as fs
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root',type=Path,required=True)
    p.add_argument('--model-folder',type=Path,required=True)
    p.add_argument('--per-group',type=int,default=500)
    p.add_argument('--exact-count',action='store_true')
    a=p.parse_args()
    if not 20<=a.per_group<=500:raise ValueError('Choose 20–500 maximum candidates per group')
    if not torch.cuda.is_available():raise RuntimeError('Select a GPU runtime')
    work=Path('/content/voxauth_detection_bundle');work.mkdir(exist_ok=True)
    source=a.run_root/'detector_handoff/vits_dataset.zip'
    if not source.is_file():raise FileNotFoundError('Run colab_package_vits_detector.py first with the three accepted VITS batches.')
    vits=work/'vits_dataset.zip';shutil.copyfile(source,vits)
    with zipfile.ZipFile(vits) as z:
        if z.testzip() or len(z.namelist())!=len(set(z.namelist())):raise ValueError('Corrupt/duplicate VITS ZIP members')
        entries=read_manifest(z.read('vits_dataset/manifest.txt').decode())
        metadata=list(csv.DictReader(io.StringIO(z.read('vits_dataset/metadata.csv').decode('utf-8-sig'))))
        meta={r['file_name_without_extension']:r for r in metadata}
        if len(meta)!=len(entries) or set(meta)!={r['file_name_without_extension'] for r in entries}:raise ValueError('VITS metadata and manifest differ')
        for group in GROUPS:
            if {r['label'] for r in entries if r['speaker_ID']==group}!={'bonafide','spoof'}:
                raise ValueError('The VITS ZIP must contain real and fake audio for all three groups. Missing: '+group)
            if a.exact_count and sum(r['speaker_ID']==group and r['label']=='spoof' for r in entries)!=a.per_group:
                raise ValueError('VITS group '+group+' must already contain exactly '+str(a.per_group)+' accepted generated clips. Re-export its full accepted VITS batch first.')
        for row in entries:
            name=row['file_name_without_extension'];record=meta[name]
            if record['speaker_ID']!=row['speaker_ID'] or record['original_speaker_id']!=GROUPS[row['speaker_ID']]:raise ValueError('VITS speaker mapping differs')
            if hashlib.sha256(z.read('vits_dataset/flac/'+name+'.flac')).hexdigest()!=record['audio_sha256']:raise ValueError('VITS audio hash differs')
    forbidden=set()
    for split in ('val','test'):
        path=Path('/content/VoxAuth/data/manifests')/('generation_'+split+'.csv')
        with path.open(encoding='utf-8-sig',newline='') as f:forbidden.update(key(r['transcript']) for r in csv.DictReader(f))
    real=[meta[r['file_name_without_extension']] for r in entries if r['label']=='bonafide']
    prompts=select_prompts(real,forbidden,a.per_group)
    weights=work/'selected_15000.pth'
    candidate=a.model_folder/'candidates/weights_total_015000.pth'
    shutil.copyfile(candidate if candidate.is_file() else a.model_folder/'inference_weights.pth',weights)
    digest=fs.sha(weights)
    state=torch.load(weights,map_location='cpu',weights_only=False)
    if state.get('stage')!='language' or int(state.get('effective_total_steps',-1))!=15000:raise ValueError('Only the selected total-15000 checkpoint is allowed')
    plan=dict(version=1,checkpoint_sha256=digest,total_steps=15000,vits_zip_sha256=fs.sha(vits),prompts=prompts,
        same_synthetic_voice_in_all_groups=True,speaker_ID_is_dataset_group=True,
        voice=VOICE,real_audio_source='existing_vits_handoff_real_train_pool',review_status='pending')
    fingerprint=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()[:16]
    local=work/fingerprint;local.mkdir(exist_ok=True)
    remote=a.run_root/'detector_handoff'/('three_groups_'+fingerprint)
    (local/'bundle_plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2));fs.publish(local/'bundle_plan.json',remote/'bundle_plan.json')
    cf=local/'config.json';cf.write_text(json.dumps(state['config']));config=load_config(cf)
    config.r=int(state['decoder_capacity_r']);model=Tacotron2(config);model.load_state_dict(state['model'],strict=True)
    r=int(state['r']);del state
    model.config.r=r;model.decoder.set_r(r);model.gradual_training=None;model.cuda().eval()
    if model.tokenizer.use_phonemes or model.tokenizer.text_cleaner is not None:raise ValueError('Expected native-character model')
    model.decoder.prenet.dropout_at_inference=True;model.decoder.attention.windowing=False;model.decoder.stop_threshold=.5
    limit=int(15*config.audio.sample_rate/(config.audio.hop_length*r));model.decoder.max_decoder_steps=limit
    setup=local/'setup';archive=local/'setup.zip';shutil.copyfile(a.model_folder/'initialization/setup_bundle.zip',archive);fs.restore(archive,setup);archive.unlink()
    vc=load_config(setup/'vocoder_config.json');vap=AudioProcessor(vc.audio)
    vocoder=setup_model(vc);vocoder.load_checkpoint(vc,str(setup/'vocoder.pth'),eval=True);vocoder.cuda()
    def process_chunk(group,name):
        if (remote/'chunks'/name).is_file():
            archive=local/name;shutil.copyfile(remote/'chunks'/name,archive);fs.restore(archive,local);archive.unlink()
            chunk=json.loads((local/(Path(name).stem+'.json')).read_text())
            if len(chunk)!=len(group):raise ValueError('Cached candidate count differs')
            for row,prompt in zip(chunk,group):
                if any(row.get(k)!=v for k,v in prompt.items()):raise ValueError('Cached prompt differs')
                if row['status']=='generated' and (row['audio_path']!='flac/'+prompt['file_name_without_extension']+'.flac' or fs.sha(local/row['audio_path'])!=row['audio_sha256']):raise ValueError('Cached audio differs')
        else:
            chunk=[]
            for prompt in group:
                text=prompt['transcript'];row=dict(prompt,status='excluded',reason='')
                if model.tokenizer.decode(model.tokenizer.encode(text))!=text:row['reason']='unsupported_character'
                else:
                    ids=model.tokenizer.text_to_ids(text,language='ur');torch.manual_seed(prompt['seed'])
                    with torch.inference_mode():
                        output=model.inference(torch.tensor(ids,device='cuda',dtype=torch.long).unsqueeze(0))
                        mel=output['model_outputs'][0].float().cpu().numpy()
                        signal=vocoder.inference(torch.tensor(vap.normalize(model.ap.denormalize(mel.T))).unsqueeze(0).cuda()).squeeze().cpu().numpy()
                    if not signal.size or not np.isfinite(signal).all():row['reason']='invalid_waveform'
                    elif output['alignments'].shape[1]>=limit:row['reason']='duration_cap'
                    elif float(np.sqrt(np.mean(signal**2)))<.003:row['reason']='near_silence'
                    else:
                        rate=int(vc.audio.sample_rate);div=gcd(rate,16000)
                        signal=resample_poly(signal,16000//div,rate//div)
                        path=local/'flac'/(prompt['file_name_without_extension']+'.flac');path.parent.mkdir(exist_ok=True)
                        sf.write(path,signal,16000,format='FLAC',subtype='PCM_16')
                        row.update(status='generated',audio_path='flac/'+path.name,audio_sha256=fs.sha(path),duration=len(signal)/16000,
                            fraction_outside_pcm_range=float(np.mean(np.abs(signal)>=1)),sample_rate=16000,
                            checkpoint_sha256=digest,pronunciation_review='pending',original_speaker_id='',source_split='train',
                            intended_use='detector_training_pool_only_NOT_independent_test')
                chunk.append(row)
            metadata=local/(Path(name).stem+'.json');metadata.write_text(json.dumps(chunk,ensure_ascii=False,indent=2))
            archive=local/name
            with zipfile.ZipFile(archive,'w',zipfile.ZIP_STORED) as z:
                z.write(metadata,metadata.name)
                for row in chunk:
                    if row['status']=='generated':z.write(local/row['audio_path'],row['audio_path'])
            fs.publish(archive,remote/'chunks'/name);archive.unlink()
        return chunk
    records=[]
    for start in range(0,len(prompts),25):
        index=start//25;group=prompts[start:start+25];name='chunk_%04d.zip'%index
        records.extend(process_chunk(group,name))
        print('Saved/verified original Tacotron candidates:',len(records),'/',len(prompts),flush=True)
    if a.exact_count:
        prepared_rows=[]
        bundle=a.run_root/'prepared_inputs_three.zip'
        if not bundle.is_file():raise FileNotFoundError('Exact three-group generation needs the saved prepared_inputs_three.zip; no audio preprocessing is needed.')
        staged=local/'prepared_three.zip';shutil.copyfile(bundle,staged)
        with zipfile.ZipFile(staged) as z:
            for speaker in GROUPS.values():
                prepared_rows.extend(json.loads(line) for line in z.read(speaker+'/train.jsonl').decode().splitlines() if line.strip())
        pools=replacement_pool(prepared_rows,forbidden)
        seen_audio=set()
        deduplicated=[]
        for row in records:
            if row['status']=='generated':
                if row['audio_sha256'] in seen_audio:row=dict(row,status='excluded',reason='duplicate_audio_bytes')
                else:seen_audio.add(row['audio_sha256'])
            deduplicated.append(row)
        records=deduplicated
        # Reuse verified top-ups after disconnects before planning any new generation.
        chunk_index=0
        for group in GROUPS:
            pool=pools[group]
            existing={r['transcript'] for r in records if r['speaker_ID']==group}
            pool=[t for t in pool if t not in existing]+[t for t in pool if t in existing]
            attempt=0
            while sum(r['status']=='generated' and r['speaker_ID']==group for r in records)<a.per_group:
                deficit=a.per_group-sum(r['status']=='generated' and r['speaker_ID']==group for r in records)
                group_prompts=[topup_prompt(group,pool[(attempt+i)%len(pool)],attempt+i) for i in range(min(25,deficit))]
                name='topup_exact_%04d.zip'%chunk_index
                chunk=process_chunk(group_prompts,name)
                for row in chunk:
                    if row['status']=='generated':
                        if row['audio_sha256'] in seen_audio:
                            row=dict(row,status='excluded',reason='duplicate_audio_bytes')
                        else:seen_audio.add(row['audio_sha256'])
                    records.append(row)
                attempt+=len(group_prompts);chunk_index+=1
                print('Tacotron exact counts:',{g:sum(r['status']=='generated' and r['speaker_ID']==g for r in records) for g in GROUPS},flush=True)
                if attempt>5000:raise RuntimeError('Too many generation failures for '+group+'; completed chunks remain. No short-count ZIP exported.')
    generated=exact_generated(records,a.per_group) if a.exact_count else [r for r in records if r['status']=='generated']
    if any(not any(r['speaker_ID']==g for r in generated) for g in GROUPS):raise ValueError('At least one group has no generated clips')
    readme='Manifest IDs 01/02/03 are DATASET GROUPS. ALL TACOTRON FAKES USE THE SAME GENERIC SYNTHETIC VOICE; these IDs do not denote three cloned people. Real recordings retain original identities in metadata. VITS IDs identify adaptation targets, with resemblance not independently verified. The prior teammate requirement that fake ID identify an imitated person is NOT satisfied for Tacotron; this is an explicitly disclosed revised grouping convention. Do not claim speaker-disjoint evaluation by separating these three Tacotron groups: their actual synthetic voice is identical. All audio is 16 kHz mono PCM16 FLAC. Real filenames and bytes are identical across all folders; VITS filenames are identical in VITS/mix and Tacotron filenames in Tacotron/mix. This is a train-only pool with generator-training exposure; coordinate a separate fixed detector evaluation set. Group identical transcripts across splits and keep the evaluation set unchanged across baseline and augmented experiments. Generated Tacotron clips are pending pronunciation review; rejection of duration-cap/silence is not semantic quality certification. Tacotron uses the selected total-15000 checkpoint and paired HiFi-GAN. The rejected real-data and later continuation checkpoints are not used. No real-dataset fine-tuning success or speaker cloning is claimed.\n'
    review=local/('tacotron_exact_listening_review.csv' if a.exact_count else 'tacotron_listening_review.csv')
    if (remote/review.name).is_file():shutil.copyfile(remote/review.name,review)
    else:
        with review.open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['speaker_ID','file_name_without_extension','transcript','complete_words','pronunciation_acceptable','decision']);writer.writeheader()
            for r in generated:writer.writerow({k:r.get(k,'pending') for k in writer.fieldnames})
        fs.publish(review,remote/review.name)
    archive=local/('detection_datasets_exact.zip' if a.exact_count else 'detection_datasets.zip')
    with zipfile.ZipFile(vits) as source_zip,zipfile.ZipFile(archive,'w',zipfile.ZIP_STORED) as z:
        for dataset in ('vits_dataset','tacotron_dataset','mix_dataset'):
            selected=(entries if dataset=='vits_dataset' else [r for r in entries if r['label']=='bonafide'])
            if dataset=='mix_dataset':selected=entries
            combined=selected+([] if dataset=='vits_dataset' else generated)
            text=lines(combined,dataset=='mix_dataset');read_manifest(text,dataset=='mix_dataset','tacotron' if dataset=='tacotron_dataset' else 'vits')
            z.writestr(dataset+'/manifest.txt',text);z.writestr(dataset+'/README.txt',readme)
            metadata_rows=[]
            for row in selected:
                stem=row['file_name_without_extension'];audio=source_zip.read('vits_dataset/flac/'+stem+'.flac')
                z.writestr(dataset+'/flac/'+stem+'.flac',audio)
                metadata_rows.append(dict(meta[stem],speaker_ID_semantics='dataset_group',actual_synthetic_voice='' if row['label']=='bonafide' else 'vits_adaptation_target_unverified'))
            if dataset!='vits_dataset':
                for row in generated:
                    z.write(local/row['audio_path'],dataset+'/'+row['audio_path']);metadata_rows.append(row)
                z.write(review,dataset+'/'+review.name)
            columns=sorted({k for r in metadata_rows for k in r});stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(metadata_rows)
            z.writestr(dataset+'/metadata.csv',stream.getvalue());z.writestr(dataset+'/speaker_map.json',json.dumps(dict(group_to_real_speaker=GROUPS,tacotron_actual_voice=VOICE),indent=2))
        if 'vits_dataset/README.txt' in source_zip.namelist():z.writestr('SOURCE_VITS_README.txt',source_zip.read('vits_dataset/README.txt'))
        z.writestr('bundle_plan.json',json.dumps(plan,ensure_ascii=False,indent=2))
        z.writestr('excluded_tacotron.json',json.dumps([r for r in records if r['status']!='generated'],ensure_ascii=False,indent=2))
    with zipfile.ZipFile(archive) as z:
        if z.testzip():raise ValueError('Final bundle CRC failed')
        for dataset in ('vits_dataset','tacotron_dataset','mix_dataset'):
            manifest=read_manifest(z.read(dataset+'/manifest.txt').decode(),dataset=='mix_dataset','tacotron' if dataset=='tacotron_dataset' else 'vits')
            expected_names={dataset+'/flac/'+r['file_name_without_extension']+'.flac' for r in manifest}
            actual_names={n for n in z.namelist() if n.startswith(dataset+'/flac/')}
            if actual_names!=expected_names:raise ValueError('Final manifest/audio mismatch in '+dataset)
            if a.exact_count:
                for group in GROUPS:
                    expected=a.per_group*(2 if dataset=='mix_dataset' else 1)
                    if sum(r['speaker_ID']==group and r['label']=='spoof' for r in manifest)!=expected:
                        raise ValueError('Final generated count differs in '+dataset+' group '+group)
    fs.publish(archive,remote/archive.name)
    result=dict(zip_path=str(remote/archive.name),local=str(local),tacotron_generated=len(generated),tacotron_excluded=len(records)-len(generated),
        per_group={g:sum(r['speaker_ID']==g for r in generated) for g in GROUPS},audio_extension='.flac',tacotron_actual_distinct_voices=1,review='pending',exact_generated_counts=bool(a.exact_count),
        generated_counts={'vits_dataset':sum(r['label']=='spoof' for r in entries),'tacotron_dataset':len(generated),'mix_dataset':sum(r['label']=='spoof' for r in entries)+len(generated)},
        real_clips_per_dataset=sum(r['label']=='bonafide' for r in entries))
    Path('/content/voxauth_detection_bundle_result.json').write_text(json.dumps(result))
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
