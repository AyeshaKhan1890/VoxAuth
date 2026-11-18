"""Tacotron2-DDC English-to-Urdu transfer setup and separate pipeline smoke run."""
import argparse
import copy
import csv
import hashlib
import json
import math
import os
import random
import shutil
import time
import zipfile
from pathlib import Path
os.environ['MPLBACKEND']='Agg'

TTS_ID='tts_models/en/ljspeech/tacotron2-DDC'
VOCODER_ID='vocoder_models/en/ljspeech/hifigan_v2'
SPEAKERS=('spk_0272','spk_0297','spk_0414')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def publish(source,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    for attempt in range(5):
        try:
            part=dest.with_name(dest.name+'.partial')
            shutil.copyfile(source,part)
            if sha(part)!=sha(source):raise OSError('Backup SHA mismatch')
            part.replace(dest)
            print('DRIVE BACKUP VERIFIED:',dest.name,flush=True)
            return
        except OSError:
            if attempt==4:raise
            time.sleep(min(2**(attempt+1),16))


def jsonl(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]


def build_plan(inputs,repo,speaker):
    if speaker not in SPEAKERS:raise ValueError('Select one of the three training speakers')
    experiment=json.loads((inputs/'experiment.json').read_text())
    if not experiment.get('audio_verified') or experiment.get('training_source_split')!='train':
        raise ValueError('Verified training-only preparation required')
    for name,digest in experiment['manifest_sha256'].items():
        if Path(name).name!=name or sha(repo/'data/manifests'/name)!=digest:
            raise ValueError('Source manifest mismatch')
    with (repo/'data/manifests/generation_train.csv').open(encoding='utf-8',newline='') as f:
        original={r['audio_path']:r for r in csv.DictReader(f)}
    vocabulary=set()
    partitions={}
    for selected in SPEAKERS:
        parts={p:jsonl(inputs/selected/(p+'.jsonl')) for p in ('train','dev')}
        flat=parts['train']+parts['dev']
        if len({r['audio_path'] for r in flat})!=len(flat):raise ValueError('Duplicate or overlapping audio')
        if {r['transcript'] for r in parts['train']} & {r['transcript'] for r in parts['dev']}:
            raise ValueError('Internal holdout transcript overlap')
        if any(r!=original.get(r['audio_path']) or r['speaker_id']!=selected or r['split']!='train' for r in flat):
            raise ValueError('Prepared row is not from the target training speaker')
        if len(flat)!=sum(r['speaker_id']==selected for r in original.values()):raise ValueError('Incomplete speaker partition')
        vocabulary.update(c for r in parts['train'] for c in r['transcript'])
        partitions[selected]=parts
    chosen={}
    for part,count in [('train',32),('dev',4)]:
        rows=[r for r in partitions[speaker][part] if 1<=float(r['duration'])<=6 and set(r['transcript'])<=vocabulary]
        random.Random(42).shuffle(rows)
        if len(rows)<count:raise ValueError('Not enough short compatible clips')
        chosen[part]=rows[:count]
    for rows in chosen.values():
        for r in rows:
            p=Path(r['audio_path'])
            if p.is_absolute() or '..' in p.parts or '\\' in r['audio_path']:raise ValueError('Unsafe audio path')
    return {'version':1,'target_speaker':speaker,'seed':42,'source_tts':TTS_ID,'vocoder':VOCODER_ID,
            'source_language':'English','target_language':'Urdu','vocabulary_policy':'pooled_three_speaker_training_text_only',
            'characters':sorted(vocabulary),'train':chosen['train'],'dev':chosen['dev'],
            'manifest_sha256':experiment['manifest_sha256'],'purpose':'transfer_setup_and_16_update_pipeline_smoke_not_quality_training'}


def transfer_state(source,target,old_vocab,new_vocab):
    """Copy every acoustic tensor exactly; map embedding rows by symbol, never by position."""
    if set(source)!=set(target):
        raise ValueError('Checkpoint architecture keys differ: '+str(sorted(set(source)^set(target))[:12]))
    result={}
    for name,value in target.items():
        if name=='embedding.weight':continue
        if value.shape!=source[name].shape:raise ValueError('Acoustic parameter shape mismatch: '+name)
        result[name]=source[name]
    embedding=target['embedding.weight'].clone() if hasattr(target['embedding.weight'],'clone') else target['embedding.weight'].copy()
    previous=source['embedding.weight']
    if previous.shape[0]!=len(old_vocab) or embedding.shape[0]!=len(new_vocab) or previous.shape[1]!=embedding.shape[1]:
        raise ValueError('Embedding vocabulary shape mismatch')
    old={c:i for i,c in enumerate(old_vocab)}
    mapped=[]
    for i,c in enumerate(new_vocab):
        if c in old:
            embedding[i]=previous[old[c]]
            mapped.append(c)
    result['embedding.weight']=embedding
    return result,{'copied_acoustic_tensors':len(result)-1,'mapped_symbols':mapped,
                   'new_symbols':[c for c in new_vocab if c not in old]}


def restore_bundle(archive,target):
    with zipfile.ZipFile(archive) as z:
        if any(Path(n).is_absolute() or '..' in Path(n).parts or '\\' in n for n in z.namelist()) or z.testzip() is not None:
            raise ValueError('Invalid setup bundle')
        z.extractall(target)


def setup(args,plan,local,remote):
    import importlib.metadata
    import torch
    import numpy as np
    import soundfile as sf
    import librosa
    from TTS.config import load_config
    from TTS.tts.configs.shared_configs import CharactersConfig
    from TTS.tts.models.tacotron2 import Tacotron2
    from TTS.utils.manage import ModelManager
    from TTS.utils.audio import AudioProcessor
    from TTS.vocoder.models import setup_model
    from TTS.tts.utils.text.tokenizer import TTSTokenizer
    if importlib.metadata.version('coqui-tts')!='0.28.0':raise ValueError('This recipe targets coqui-tts 0.28.0')
    if not torch.cuda.is_available():raise RuntimeError('Select a GPU runtime')
    report_path=local/'setup_report.json'
    bundle=remote/'setup_bundle.zip'
    if bundle.exists() and not report_path.exists():
        archive=local/'restore.zip'
        shutil.copyfile(bundle,archive)
        restore_bundle(archive,local)
        archive.unlink()
    if report_path.exists():
        report=json.loads(report_path.read_text())
        if all((local/name).is_file() and sha(local/name)==digest for name,digest in report['artifact_sha256'].items()):
            if not bundle.exists():backup_setup(local,remote)
            return
        raise ValueError('Existing setup artifacts failed integrity checks')
    torch.manual_seed(42)
    manager=ModelManager(output_prefix='/content/voxauth_tacotron_downloads',progress_bar=True)
    tts_path,tts_config,tts_item=manager.download_model(TTS_ID)
    voc_path,voc_config,voc_item=manager.download_model(VOCODER_ID)
    original=load_config(tts_config)
    source_tokenizer,_=TTSTokenizer.init_from_config(copy.deepcopy(original))
    if original.use_phonemes:raise ValueError('Expected grapheme-based source checkpoint')
    old_chars=source_tokenizer.characters
    config=copy.deepcopy(original)
    punctuation=old_chars.punctuations or ''
    characters=''.join(sorted((set(old_chars.characters)|set(plan['characters']))-set(punctuation)))
    config.characters=CharactersConfig(characters_class='TTS.tts.utils.text.characters.Graphemes',
        characters=characters,punctuations=punctuation,phonemes='',pad=old_chars.pad,
        eos=old_chars.eos,bos=old_chars.bos,blank=old_chars.blank,is_unique=True,is_sorted=True)
    config.use_phonemes=False
    config.text_cleaner=None
    config.phoneme_language=None
    config.add_blank=False
    # Keep all acoustic settings and decoder structure from the pretrained source.
    if config.audio.sample_rate!=22050:raise ValueError('Unexpected source sample rate; review resampling')
    model=Tacotron2(config)
    checkpoint=torch.load(tts_path,map_location='cpu',weights_only=False)
    weights,transfer=transfer_state(checkpoint['model'],model.state_dict(),old_chars.vocab,model.tokenizer.characters.vocab)
    model.load_state_dict(weights,strict=True)
    runtime_r=int(checkpoint.get('r',checkpoint.get('config',{}).get('r',config.r)))
    config.gradual_training=None
    model.decoder.set_r(runtime_r)
    for r in plan['train']+plan['dev']:
        if model.tokenizer.decode(model.tokenizer.encode(r['transcript']))!=r['transcript']:
            raise ValueError('Urdu tokenization lost characters')
    # Bundle any normalization statistics rather than keeping stale download paths.
    for conf,prefix in [(config,'tts')]:
        if conf.audio.stats_path:
            target=local/(prefix+'_scale_stats.npy')
            shutil.copyfile(conf.audio.stats_path,target)
            conf.audio.stats_path=str(target)
    config.save_json(local/'config.json')
    torch.save({'model':weights,'r':runtime_r,'config':config.to_dict()},local/'warmstart.pth')
    vc=load_config(voc_config)
    if vc.audio.stats_path:
        target=local/'vocoder_scale_stats.npy';shutil.copyfile(vc.audio.stats_path,target);vc.audio.stats_path=str(target)
    shutil.copyfile(voc_path,local/'vocoder.pth')
    vc.save_json(local/'vocoder_config.json')
    raw_keys=['sample_rate','fft_size','win_length','hop_length','num_mels','mel_fmin','mel_fmax','preemphasis','log_func','spec_gain']
    mismatched={k:[getattr(config.audio,k,None),getattr(vc.audio,k,None)] for k in raw_keys if getattr(config.audio,k,None)!=getattr(vc.audio,k,None)}
    if mismatched:raise ValueError('Mel/vocoder mismatch: '+json.dumps(mismatched))
    ap=AudioProcessor(config.audio)
    vap=AudioProcessor(vc.audio)
    vocoder=setup_model(vc)
    vocoder.load_checkpoint(vc,str(local/'vocoder.pth'),eval=True)
    vocoder.to('cuda')
    for i,row in enumerate(plan['train']+plan['dev'],1):
        source=args.data_root/row['audio_path']
        signal,rate=sf.read(source,dtype='float32')
        if rate!=16000 or signal.ndim!=1 or abs(len(signal)/rate-float(row['duration']))>0.15:
            raise ValueError('Source audio format/duration mismatch')
        resampled=librosa.resample(signal,orig_sr=16000,target_sr=config.audio.sample_rate)
        dest=local/'audio'/Path(row['audio_path']).name
        dest.parent.mkdir(exist_ok=True)
        sf.write(dest,resampled,config.audio.sample_rate,subtype='PCM_16')
        if i==1:
            sf.write(local/'real_reference.wav',resampled,config.audio.sample_rate,subtype='PCM_16')
            mel=ap.melspectrogram(resampled)
            voc_input=vap.normalize(ap.denormalize(mel))
            with torch.inference_mode():reconstructed=vocoder.inference(torch.tensor(voc_input).unsqueeze(0).to('cuda')).squeeze().cpu().numpy()
            if not reconstructed.size or not np.isfinite(reconstructed).all():raise ValueError('Invalid vocoder reconstruction')
            sf.write(local/'vocoder_reconstruction.wav',reconstructed,vc.audio.sample_rate,subtype='PCM_16')
        print('Resampled local smoke audio:',i,'/ 36',flush=True)
    artifacts={p.relative_to(local).as_posix():sha(p) for p in local.rglob('*') if p.is_file() and p.suffix not in ('.zip','.partial')}
    report={'status':'TACOTRON2_TRANSFER_SETUP_COMPLETE','target_speaker':plan['target_speaker'],
            'source_checkpoint_sha256':sha(Path(tts_path)),'source_tts':TTS_ID,'source_language':'English',
            'transfer':transfer,'vocoder':VOCODER_ID,'mel_settings_checked':raw_keys,'sample_rate':config.audio.sample_rate,'decoder_capacity_r':config.r,'runtime_r':runtime_r,
            'source_tts_license':tts_item.get('license'),'vocoder_license':voc_item.get('license'),
            'reference_text':plan['train'][0]['transcript'],'vocoder_reconstruction':'real_audio_mel_to_wave_NOT_text_generation',
            'urdu_training':'not_started','artifact_sha256':artifacts}
    report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    backup_setup(local,remote)


def backup_setup(local,remote):
    archive=local.parent/(local.name+'_setup.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_STORED) as z:
        for path in sorted(local.rglob('*')):
            if path.is_file() and path.suffix not in ('.zip','.partial'):z.write(path,path.relative_to(local).as_posix())
    publish(archive,remote/'setup_bundle.zip')
    archive.unlink()


def smoke(args,plan,local,remote):
    import torch
    from trainer import Trainer,TrainerArgs
    from TTS.config import load_config
    from TTS.tts.models.tacotron2 import Tacotron2
    result_path=remote/'smoke_result.json'
    if result_path.exists():
        print(result_path.read_text(),flush=True);return
    config=load_config(local/'config.json')
    config.run_name='tacotron2_urdu_smoke'
    config.output_path=str(local/'smoke_training')
    config.batch_size=2;config.eval_batch_size=2;config.epochs=1
    config.num_loader_workers=0;config.num_eval_loader_workers=0
    config.run_eval=True;config.test_delay_epochs=999999;config.test_sentences=[]
    config.mixed_precision=False;config.training_seed=42
    config.lr=1e-5;config.lr_scheduler=None;config.gradual_training=None
    config.print_step=1;config.plot_step=100000;config.log_model_step=100000
    config.save_step=8;config.save_n_checkpoints=1;config.save_checkpoints=True
    config.save_all_best=False;config.save_on_interrupt=True
    config.dashboard_logger='tensorboard'
    model=Tacotron2(config)
    initial=torch.load(local/'warmstart.pth',map_location='cpu',weights_only=False)
    model.load_state_dict(initial['model'],strict=True)
    runtime_r=int(initial['r'])
    del initial
    model.decoder.set_r(runtime_r)
    # Fail on non-finite losses before an optimizer update.
    original_step=model.train_step
    def guarded_step(*a,**kw):
        outputs,losses=original_step(*a,**kw)
        if any(not torch.isfinite(v).all().item() for v in losses.values() if torch.is_tensor(v)):
            raise RuntimeError('Non-finite Tacotron2 loss; update refused')
        return outputs,losses
    model.train_step=guarded_step
    train_dir=Path(config.output_path);train_dir.mkdir(parents=True,exist_ok=True)
    backup=remote/'smoke_resume.zip'
    if backup.exists() and not list(train_dir.rglob('checkpoint_*.pth')):
        archive=local/'smoke_restore.zip';shutil.copyfile(backup,archive);restore_bundle(archive,train_dir);archive.unlink()
    checkpoints=list(train_dir.rglob('checkpoint_*.pth'))
    latest=max(checkpoints,key=lambda p:int(p.stem.split('_')[-1])) if checkpoints else None
    class BackupTrainer(Trainer):
        def save_checkpoint(self):
            super().save_checkpoint()
            archive=local/'smoke_upload.zip'
            with zipfile.ZipFile(archive,'w',zipfile.ZIP_STORED) as z:
                for path in [self.output_path/'config.json',self.output_path/('checkpoint_%s.pth'%self.total_steps_done)]:
                    z.write(path,path.relative_to(train_dir).as_posix())
            publish(archive,backup);archive.unlink()
        def save_best_model(self):
            pass  # This short pipeline test does not select a best speech model.
    def samples(rows):
        return [{'text':r['transcript'],'audio_file':str(local/'audio'/Path(r['audio_path']).name),
                 'speaker_name':plan['target_speaker'],'language':'ur','root_path':str(local/'audio'),
                 'audio_unique_name':r['audio_path']} for r in rows]
    trainer=BackupTrainer(TrainerArgs(continue_path=str(latest.parent) if latest else ''),config,str(train_dir),model=model,
        train_samples=samples(plan['train']),eval_samples=samples(plan['dev']),parse_command_line_args=False)
    model.decoder.set_r(runtime_r)
    before=model.embedding.weight.detach().cpu().clone()
    trainer.fit()
    if torch.equal(before,model.embedding.weight.detach().cpu()):raise RuntimeError('No embedding updates detected')
    metrics={k:float(v) for k,v in trainer.keep_avg_eval.avg_values.items()}
    if not metrics or any(not math.isfinite(v) for v in metrics.values()):raise RuntimeError('Missing or non-finite evaluation metrics')
    if any(not torch.isfinite(p).all().item() for p in model.parameters()):raise RuntimeError('Non-finite model parameters')
    trainer.save_checkpoint()
    result={'status':'TACOTRON2_SMOKE_PASSED','speaker':plan['target_speaker'],'steps':trainer.total_steps_done,
            'internal_dev_metrics':metrics,'speech_quality':'not_evaluated','usable_synthetic_voice':False,
            'next_step':'longer_Urdu_transfer_training_after_pipeline_review'}
    result_path.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,required=True);p.add_argument('--run-root',type=Path,required=True)
    p.add_argument('--speaker',choices=SPEAKERS,default='spk_0297')
    p.add_argument('--repo',type=Path,default=Path('/content/VoxAuth'))
    p.add_argument('--data-root',type=Path,default=Path('/content/voxauth_data'))
    p.add_argument('--action',choices=['setup','smoke'],default='setup')
    args=p.parse_args()
    plan=build_plan(args.inputs,args.repo,args.speaker)
    fingerprint=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()[:16]
    local=Path('/content/voxauth_tacotron2')/(args.speaker+'_'+fingerprint)
    remote=args.run_root/'tacotron2_transfer'/(args.speaker+'_'+fingerprint)
    local.mkdir(parents=True,exist_ok=True);remote.mkdir(parents=True,exist_ok=True)
    (local/'plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
    setup(args,plan,local,remote)
    if args.action=='smoke':smoke(args,plan,local,remote)
    Path('/content/voxauth_tacotron2_result.json').write_text(json.dumps({'local':str(local),'remote':str(remote)}))
    print('TACOTRON2',args.action.upper(),'COMPLETE:',remote,flush=True)


if __name__=='__main__':main()
