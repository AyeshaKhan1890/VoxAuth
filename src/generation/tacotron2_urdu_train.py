"""Native-script Urdu language training followed by real-dataset fine-tuning."""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import tempfile
import unicodedata
import zipfile
from pathlib import Path
os.environ['MPLBACKEND']='Agg'


def may_update(step,budget):
    return step<budget


def checkpoint_due(step,budget,real_trial=False):
    return (step>0 and step%(250 if real_trial else 500)==0) or step>=budget


def restore_real_inputs(rows,data_root,run_root):
    """Restore missing original WAVs from existing caches; never rerun preprocessing."""
    wanted=set()
    for row in rows:
        relative=Path(row['audio_path'])
        if relative.is_absolute() or '..' in relative.parts or '\\' in row['audio_path']:
            raise ValueError('Unsafe real audio path')
        if not (data_root/relative).is_file():wanted.add(relative.as_posix())
    for source in sorted((run_root/'audio_chunks').glob('*.zip')):
        if not wanted:break
        with zipfile.ZipFile(source) as z:
            names=z.namelist()
            if len(names)!=len(set(names)) or any(Path(n).is_absolute() or '..' in Path(n).parts or '\\' in n for n in names):
                raise ValueError('Unsafe original audio cache')
            for name in sorted(wanted.intersection(names)):
                target=data_root/name;target.parent.mkdir(parents=True,exist_ok=True)
                part=target.with_name(target.name+'.partial')
                with z.open(name) as src,part.open('wb') as dest:shutil.copyfileobj(src,dest)
                part.replace(target);wanted.remove(name)
        print('Restoring real audio: remaining',len(wanted),flush=True)
    if wanted:raise FileNotFoundError('Saved audio cache is missing '+sorted(wanted)[0])


def main():
    import torch
    import numpy as np
    import soundfile as sf
    import librosa
    import matplotlib.pyplot as plt
    from trainer import Trainer,TrainerArgs
    from TTS.config import load_config
    from TTS.tts.models.tacotron2 import Tacotron2
    from TTS.vocoder.models import setup_model
    from TTS.utils.audio import AudioProcessor
    import voxauth_tacotron2_pilot as pilot
    import voxauth_urdu_corpus as corpus
    from types import SimpleNamespace
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root',type=Path,required=True)
    parser.add_argument('--corpus-folder',type=Path,required=True)
    parser.add_argument('--stage',choices=['language','real'],default='language')
    parser.add_argument('--max-updates',type=int,default=10000)
    parser.add_argument('--language-folder',type=Path)
    parser.add_argument('--real-trial',action='store_true')
    a=parser.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('Select a GPU runtime')
    if not 500<=a.max_updates<=50000:raise ValueError('Choose a bounded block of 500–50000 updates')
    if a.real_trial and (a.stage!='real' or a.max_updates!=500):raise ValueError('Real trial is exactly 500 updates in the real stage')
    corpus_plan=json.loads((a.corpus_folder/'corpus_plan.json').read_text())
    for split,digest in corpus_plan['source_manifest_sha256'].items():
        if split not in ('train','val','test') or pilot.sha(Path('/content/VoxAuth/data/manifests')/('generation_'+split+'.csv'))!=digest:
            raise ValueError('Restore immutable original manifests')
    corpus_fp=pilot.sha(a.corpus_folder/'corpus_plan.json')[:16]
    data=Path('/content/voxauth_urdu_full_data')/corpus_fp;data.mkdir(parents=True,exist_ok=True)
    records=[]
    if a.stage=='language':
        for start in range(0,len(corpus_plan['teacher_prompts']),50):
            index=start//50;name='chunk_%04d.zip'%index;archive=data/name
            shutil.copyfile(a.corpus_folder/'chunks'/name,archive);corpus.restore(archive,data);archive.unlink()
            records.extend(corpus.verify_chunk(data,index,corpus_plan['teacher_prompts'][start:start+50]))
    if a.stage=='language':
        partitions={part:[dict(transcript=r['transcript'],audio_path=r['audio_path'],duration=r['duration'],
            speaker_id='urdu_generator',split='train') for r in records if r['status']=='eligible' and r['partition']==part] for part in ('train','dev')}
        if len(partitions['train'])<2048 or len(partitions['dev'])<64:raise ValueError('Too few eligible teacher clips')
    else:
        partitions=corpus_plan['real_partitions']
        if corpus_plan['real_speaker']!='spk_0297':raise ValueError('Expected the saved female real-data partition')
        restore_real_inputs([r for rows in partitions.values() for r in rows],Path('/content/voxauth_data'),a.run_root)
        for part,rows in partitions.items():
            for row in rows:
                relative=Path(row['audio_path'])
                if relative.is_absolute() or '..' in relative.parts:raise ValueError('Unsafe real audio path')
                source=Path('/content/voxauth_data')/relative
                if not source.is_file():raise FileNotFoundError('Restore your real-audio cache: '+str(source))
                info=sf.info(source)
                if info.samplerate!=16000 or info.channels!=1 or abs(info.duration-float(row['duration']))>.15:raise ValueError('Real audio format/duration differs from prepared manifest')
                dest=data/relative;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest)
    # Keep a stable folder identity across disconnects or a later larger update target.
    identity={'version':1,'corpus_plan_sha256':pilot.sha(a.corpus_folder/'corpus_plan.json'),
        'stage':a.stage,'initial_language_weights_sha256':None,'attention':'original_location_sensitive'}
    if a.stage=='real':
        if a.language_folder is None:raise ValueError('Specify the reviewed Urdu-language model folder')
        identity['initial_language_weights_sha256']=pilot.sha(a.language_folder/'inference_weights.pth')
    if a.real_trial:identity['experiment']='real_500_matched_v1'
    fingerprint=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    remote=a.run_root/'tacotron2_urdu_generator'/(a.stage+'_'+fingerprint)
    local=Path('/content/voxauth_urdu_generator')/(a.stage+'_'+fingerprint)
    remote.mkdir(parents=True,exist_ok=True);local.mkdir(parents=True,exist_ok=True)
    if a.real_trial and (remote/'probe_previews.zip').is_file() and not list(local.glob('step_*')):
        archive=local/'previews_restore.zip';shutil.copyfile(remote/'probe_previews.zip',archive)
        corpus.restore(archive,local);archive.unlink()
    plan=dict(identity,speaker='urdu_generator',partitions=partitions,max_updates=a.max_updates,
        batch_size=4,learning_rate=1e-4 if a.stage=='language' else 1e-5,
        target_voice_resemblance_required=False,phonemizer=None,
        encoder_trainable=a.stage=='language',attention='original_location_sensitive',quality_status='independent_listening_required')
    (local/'probe_plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2))
    pilot.publish(local/'probe_plan.json',remote/'probe_plan.json')
    setup=local/'setup';setup.mkdir(exist_ok=True)
    setup_remote=remote/'initialization';setup_remote.mkdir(exist_ok=True)
    if a.stage=='language':
        with Path('/content/VoxAuth/data/manifests/generation_train.csv').open(encoding='utf-8-sig',newline='') as stream:
            vocabulary=sorted(set(''.join(corpus.key(r['transcript']) for r in csv.DictReader(stream))))
        # Bundle only two initialization references; the corpus has its own chunks.
        setup_plan={'characters':vocabulary,'train':partitions['train'][:1],
            'dev':partitions['dev'][:1],'target_speaker':'urdu_generator'}
        pilot.setup(SimpleNamespace(data_root=data),setup_plan,setup,setup_remote)
        initial=setup/'warmstart.pth'
    else:
        archive=local/'setup_restore.zip';shutil.copyfile(a.language_folder/'initialization/setup_bundle.zip',archive)
        corpus.restore(archive,setup);archive.unlink()
        if not (setup_remote/'setup_bundle.zip').exists():
            pilot.publish(a.language_folder/'initialization/setup_bundle.zip',setup_remote/'setup_bundle.zip')
        initial=local/'language_weights.pth';shutil.copyfile(a.language_folder/'inference_weights.pth',initial)
    state=torch.load(initial,map_location='cpu',weights_only=False)
    if a.real_trial and (state.get('stage')!='language' or int(state['step'])!=10000):raise ValueError('Trial requires the saved 10000-update Urdu language model')
    capacity=int(state.get('decoder_capacity_r',state['config']['r']));runtime_r=int(state['r'])
    config=load_config(setup/'config.json')
    if config.attention_type!='original':raise ValueError('This probe requires the supported original attention implementation')
    config.r=capacity
    config.use_forward_attn=False;config.forward_attn_mask=False
    config.attention_win=False;config.windowing=False
    config.prenet_dropout_at_inference=True
    config.lr=plan['learning_rate'];config.lr_scheduler=None;config.gradual_training=None
    config.batch_size=4;config.eval_batch_size=2
    config.run_name='tacotron2_urdu_'+a.stage;config.output_path=str(local/'training')
    config.epochs=math.ceil(plan['max_updates']/max(1,len(partitions['train'])//4))+4
    config.num_loader_workers=0;config.num_eval_loader_workers=0
    config.run_eval=False;config.test_delay_epochs=999999;config.test_sentences=[]
    config.mixed_precision=False;config.training_seed=42;config.cudnn_benchmark=False
    config.print_step=25;config.plot_step=100000;config.log_model_step=100000
    config.save_step=100000;config.save_n_checkpoints=1;config.save_checkpoints=True
    config.save_all_best=False;config.save_on_interrupt=True;config.dashboard_logger='tensorboard'
    torch.manual_seed(42);random.seed(42);np.random.seed(42)
    model=Tacotron2(config);model.load_state_dict(state['model'],strict=True);del state
    if model.tokenizer.use_phonemes or model.tokenizer.text_cleaner is not None:raise ValueError('Expected direct native-character tokenizer')
    # The projection retains its original capacity; loader and stop targets use active r.
    config.r=runtime_r;model.decoder.set_r(runtime_r)
    model.gradual_training=None;model.config.gradual_training=None
    if model.config.r!=model.decoder.r:raise ValueError('Data-loader and decoder reduction factors differ')
    if a.stage=='real':
        model.embedding.requires_grad_(False);model.encoder.requires_grad_(False)
    original_step=model.train_step
    def guarded_step(*args,**kwargs):
        if a.stage=='real':model.encoder.eval()
        outputs,losses=original_step(*args,**kwargs)
        if any(not torch.isfinite(v).all().item() for v in losses.values() if torch.is_tensor(v)):
            raise RuntimeError('Non-finite probe loss; optimizer update refused')
        return outputs,losses
    model.train_step=guarded_step
    for part,rows in plan['partitions'].items():
        for row in rows:
            if model.tokenizer.decode(model.tokenizer.encode(row['transcript']))!=row['transcript']:
                raise ValueError('Tokenizer changed transcript')
            dest=local/'audio'/Path(row['audio_path']).name
            if dest.exists():continue
            previous=setup/'audio'/dest.name
            dest.parent.mkdir(exist_ok=True)
            if previous.is_file():shutil.copyfile(previous,dest)
            else:
                src=data/row['audio_path']
                signal,rate=sf.read(src,dtype='float32')
                if rate!=16000 or signal.ndim!=1:raise ValueError('Unexpected original audio format')
                signal=librosa.resample(signal,orig_sr=rate,target_sr=config.audio.sample_rate)
                sf.write(dest,signal,config.audio.sample_rate,subtype='PCM_16')
    vc=load_config(setup/'vocoder_config.json');vap=AudioProcessor(vc.audio)
    vocoder=setup_model(vc);vocoder.load_checkpoint(vc,str(setup/'vocoder.pth'),eval=True);vocoder.cuda()
    backup=remote/'probe_resume.zip'
    continue_path='';restored_step=0
    if backup.exists():
        archive=local/'restore.zip';shutil.copyfile(backup,archive)
        resume=Path(tempfile.mkdtemp(prefix='resume_',dir=local));pilot.restore_bundle(archive,resume);archive.unlink()
        previous=json.loads((resume/'probe_plan.json').read_text(encoding='utf-8'))
        if {k:v for k,v in previous.items() if k!='max_updates'}!={k:v for k,v in plan.items() if k!='max_updates'}:raise ValueError('Resume plan differs')
        resume_cfg=load_config(resume/'config.json');resume_cfg.epochs=config.epochs;resume_cfg.save_json(resume/'config.json')
        checkpoints=list(resume.glob('checkpoint_*.pth'))
        if len(checkpoints)!=1:raise ValueError('Expected one probe resume checkpoint')
        saved=torch.load(checkpoints[0],map_location='cpu',weights_only=False)
        model.load_state_dict(saved['model'],strict=True);restored_step=int(saved['step']);del saved
        continue_path=str(resume)
        if restored_step>plan['max_updates']:raise ValueError('Checkpoint exceeds requested update target')
    frozen_reference={k:v.detach().cpu().clone() for k,v in model.state_dict().items() if k.startswith(('embedding.','encoder.'))} if a.real_trial else {}
    preview_rows=[dict(r,partition=part) for part in ('train','dev') for r in sorted(plan['partitions'][part],key=lambda r:abs(float(r['duration'])-4))[:2]]
    def preview(step):
        was_training=model.training;model.eval();model.decoder.set_r(runtime_r)
        folder=local/('step_%04d'%step);folder.mkdir(exist_ok=True)
        records=[]
        limit=max(1,int(12*config.audio.sample_rate/(config.audio.hop_length*runtime_r)))
        old_limit=model.decoder.max_decoder_steps;model.decoder.max_decoder_steps=limit
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            for i,row in enumerate(preview_rows,1):
                torch.manual_seed(42+i)
                ids=model.tokenizer.text_to_ids(row['transcript'],language='ur')
                with torch.inference_mode():
                    prediction=model.inference(torch.tensor(ids,device='cuda',dtype=torch.long).unsqueeze(0))
                    mel=prediction['model_outputs'][0].float().cpu().numpy()
                    signal=vocoder.inference(torch.tensor(vap.normalize(model.ap.denormalize(mel.T))).unsqueeze(0).cuda()).squeeze().cpu().numpy()
                if not signal.size or not np.isfinite(signal).all():raise ValueError('Invalid preview waveform')
                name='probe_%s_%02d.wav'%(row['partition'],i)
                sf.write(folder/name,signal,vc.audio.sample_rate,subtype='PCM_16')
                alignment=prediction['alignments'][0].float().cpu().numpy()
                fig,ax=plt.subplots(figsize=(10,3));ax.imshow(alignment.T,origin='lower',aspect='auto')
                ax.set_xlabel('Decoder step');ax.set_ylabel('Text token');ax.set_title('Urdu character model; '+row['partition'])
                fig.tight_layout();fig.savefig(folder/(Path(name).stem+'_alignment.png'));plt.close(fig)
                records.append({'audio_path':name,'transcript':row['transcript'],'partition':row['partition'],
                                'conditioning_audio_used':False,'duration':round(signal.size/vc.audio.sample_rate,3),
                                'reached_duration_cap':alignment.shape[0]>=limit,'listener_review':'pending',
                                'purpose':'probe_evaluation_not_detector_training'})
        model.decoder.max_decoder_steps=old_limit;model.train(was_training)
        report={'step':step,'samples':records,'quality_status':'unverified','target_speaker':plan['speaker']}
        (folder/'preview_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        archive=local/'probe_previews.zip'
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_STORED) as z:
            for path in sorted(local.glob('step_*/*')):
                if path.is_file():z.write(path,path.relative_to(local).as_posix())
        pilot.publish(archive,remote/'probe_previews.zip')
        print('PROBE_PREVIEW_READY: '+str(folder/'preview_report.json'),flush=True)
    class ProbeTrainer(Trainer):
        def train_step(self,*args,**kwargs):
            if not may_update(self.total_steps_done,plan['max_updates']):
                self.skip_train_epoch=True
                return None,{}
            return super().train_step(*args,**kwargs)
        def save_best_model(self):pass
        def save_checkpoint(self):
            super().save_checkpoint()
            archive=local/'resume_upload.zip'
            with zipfile.ZipFile(archive,'w',zipfile.ZIP_STORED) as z:
                for path,name in [(self.output_path/'config.json','config.json'),
                    (self.output_path/('checkpoint_%s.pth'%self.total_steps_done),'checkpoint_%s.pth'%self.total_steps_done),
                    (local/'probe_plan.json','probe_plan.json')]:z.write(path,name)
            pilot.publish(archive,backup);archive.unlink()
    def checkpoint_interval(trainer):
        step=trainer.total_steps_done
        if checkpoint_due(step,plan['max_updates'],a.real_trial):
            trainer.save_checkpoint()
            trainer.keep_avg_eval=None;trainer.eval_epoch()
            metrics={k:float(v) for k,v in trainer.keep_avg_eval.avg_values.items()}
            if any(not math.isfinite(v) for v in metrics.values()):raise RuntimeError('Invalid probe evaluation metrics')
            print('PROBE EVALUATION:',json.dumps({'step':step,'internal_dev_metrics':metrics}),flush=True)
            preview(step)
            inference=local/'inference_weights.pth'
            torch.save({'model':model.state_dict(),'config':config.to_dict(),'r':runtime_r,
                'decoder_capacity_r':capacity,'step':step,'stage':a.stage,'identity':identity},inference)
            pilot.publish(inference,remote/'inference_weights.pth')
            if a.stage=='real' or step in (1000,2500,5000,10000):
                pilot.publish(inference,remote/'candidates'/('weights_%06d.pth'%step))
            # eval_epoch switches to eval; restore training before the next update.
            model.train()
            if a.stage=='real':model.encoder.eval()
            if step>=plan['max_updates']:trainer.skip_train_epoch=True
    def samples(rows):
        return [{'text':r['transcript'],'audio_file':str(local/'audio'/Path(r['audio_path']).name),
                 'speaker_name':plan['speaker'],'language':'ur','root_path':str(local/'audio'),
                 'audio_unique_name':r['audio_path']} for r in rows]
    if restored_step<plan['max_updates']:
        trainer=ProbeTrainer(TrainerArgs(continue_path=continue_path),config,str(local/'training'),model=model,
            train_samples=samples(plan['partitions']['train']),eval_samples=samples(plan['partitions']['dev']),
            parse_command_line_args=False,callbacks={'on_train_step_end':checkpoint_interval})
        model.gradual_training=None;model.config.gradual_training=None;config.gradual_training=None
        model.decoder.set_r(runtime_r)
        if model.config.r!=runtime_r:raise ValueError('Trainer restored a different data reduction factor')
        preview(restored_step)
        if a.real_trial and restored_step==0:
            initial_weights=local/'baseline_weights.pth'
            torch.save({'model':model.state_dict(),'config':config.to_dict(),'r':runtime_r,
                'decoder_capacity_r':capacity,'step':0,'stage':a.stage,'identity':identity},initial_weights)
            pilot.publish(initial_weights,remote/'candidates/weights_000000.pth')
        print('BOUNDED PROBE START: at most',plan['max_updates'],'counted updates; corpus train/dev clips:',len(partitions['train']),len(partitions['dev']),flush=True)
        trainer.fit()
        if trainer.total_steps_done<plan['max_updates']:raise RuntimeError('Probe ended before its budget; inspect filtered loader inputs')
        if trainer.total_steps_done>plan['max_updates']:raise RuntimeError('Update budget exceeded')
        step=trainer.total_steps_done
    else:
        model.cuda();step=restored_step;preview(step)
    if a.real_trial:
        current=model.state_dict()
        if any(not torch.equal(v,current[k].detach().cpu()) for k,v in frozen_reference.items()):raise RuntimeError('Frozen text encoder or embeddings changed')
        print('FROZEN URDU ENCODER VERIFIED',flush=True)
    inference=local/'inference_weights.pth'
    torch.save({'model':model.state_dict(),'config':config.to_dict(),'r':runtime_r,
        'decoder_capacity_r':capacity,'step':step,'stage':a.stage,'identity':identity},inference)
    pilot.publish(inference,remote/'inference_weights.pth')
    result={'status':'PROBE_BUDGET_COMPLETE_LISTENING_REVIEW_PENDING','step':step,'speaker':plan['speaker'],
            'independent_generation_success':'not_established','next_action':'Review train vs internal-dev previews before any expansion'}
    (local/'probe_result.json').write_text(json.dumps(result,indent=2));pilot.publish(local/'probe_result.json',remote/'probe_result.json')
    print(json.dumps(result,indent=2),flush=True)
    Path('/content/voxauth_urdu_training_result.json').write_text(json.dumps({'folder':str(local),'remote':str(remote)}))
    print('Pilot folder:',remote,flush=True)


if __name__=='__main__':main()
