"""Bounded full-teacher-corpus continuation from the original 10,000-update model."""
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
    parser.add_argument('--language-folder',type=Path,required=True)
    a=parser.parse_args();a.stage='language';a.real_trial=False;a.max_updates=5000
    if not torch.cuda.is_available():raise RuntimeError('Select a GPU runtime')
    root=a.language_folder.parent.parent
    source_plan=json.loads((a.language_folder/'probe_plan.json').read_text())
    matches=[f.parent for f in (root/'tacotron2_urdu_language_corpus').glob('*/corpus_plan.json') if corpus.sha(f)==source_plan['corpus_plan_sha256']]
    if len(matches)!=1:raise ValueError('Expected the original full teacher corpus plan')
    corpus_folder=matches[0];corpus_plan=json.loads((corpus_folder/'corpus_plan.json').read_text())
    for split,digest in corpus_plan['source_manifest_sha256'].items():
        if split not in ('train','val','test') or corpus.sha(Path('/content/VoxAuth/data/manifests')/('generation_'+split+'.csv'))!=digest:
            raise ValueError('Restore the unchanged source manifests')
    identity={'version':1,'source_weights_sha256':corpus.sha(a.language_folder/'inference_weights.pth'),
        'source_language_step':10000,'source_corpus_plan_sha256':source_plan['corpus_plan_sha256'],
        'additional_update_budget':5000,'learning_rate':1e-5,'optimizer_policy':'fresh_RAdam_for_lower_learning_rate'}
    fingerprint=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    remote=root/'tacotron2_full_corpus_continuation'/fingerprint
    local=Path('/content/voxauth_full_corpus_continuation')/fingerprint
    local.mkdir(parents=True,exist_ok=True);remote.mkdir(parents=True,exist_ok=True)
    data=local/'corpus';data.mkdir(exist_ok=True);records=[]
    for start in range(0,len(corpus_plan['teacher_prompts']),50):
        index=start//50;name='chunk_%04d.zip'%index;prompts=corpus_plan['teacher_prompts'][start:start+50]
        if not (data/('chunk_%04d.json'%index)).is_file():
            archive=local/name;shutil.copyfile(corpus_folder/'chunks'/name,archive);corpus.restore(archive,data);archive.unlink()
        try:chunk=corpus.verify_chunk(data,index,prompts)
        except (ValueError,OSError):
            archive=local/name;shutil.copyfile(corpus_folder/'chunks'/name,archive);corpus.restore(archive,data);archive.unlink()
            chunk=corpus.verify_chunk(data,index,prompts)
        records.extend(chunk)
        if index%20==0:print('Restored/verified teacher prompts:',len(records),flush=True)
    partitions={part:[dict(transcript=r['transcript'],audio_path=r['audio_path'],duration=r['duration'],speaker_id='urdu_generator',split='train')
        for r in records if r['status']=='eligible' and r['partition']==part] for part in ('train','dev')}
    if partitions!=source_plan['partitions']:raise ValueError('Original train/dev teaching partitions differ')
    plan=dict(identity,speaker='urdu_generator',partitions=partitions,max_updates=5000,learning_rate=1e-5,
        encoder_trainable=True,purpose='full_teacher_corpus_continuation_quality_unverified')
    (local/'probe_plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2));pilot.publish(local/'probe_plan.json',remote/'probe_plan.json')
    if (remote/'probe_previews.zip').is_file() and not list(local.glob('step_*')):
        archive=local/'previews_restore.zip';shutil.copyfile(remote/'probe_previews.zip',archive);corpus.restore(archive,local);archive.unlink()
    setup=local/'setup';archive=local/'setup_restore.zip'
    shutil.copyfile(a.language_folder/'initialization/setup_bundle.zip',archive);corpus.restore(archive,setup);archive.unlink()
    if not (remote/'initialization/setup_bundle.zip').is_file():pilot.publish(a.language_folder/'initialization/setup_bundle.zip',remote/'initialization/setup_bundle.zip')
    initial=local/'initial_weights.pth';shutil.copyfile(a.language_folder/'inference_weights.pth',initial)
    state=torch.load(initial,map_location='cpu',weights_only=False)
    if state.get('stage')!='language' or int(state['step'])!=10000:raise ValueError('Trial requires the saved 10000-update Urdu language model')
    capacity=int(state.get('decoder_capacity_r',state['config']['r']));runtime_r=int(state['r'])
    cf=local/'initial_config.json';cf.write_text(json.dumps(state['config']))
    config=load_config(cf)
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
    diagnostics=('مجھے پانی چاہیے۔','آپ کا نام کیا ہے؟','آج موسم اچھا ہے۔',
        'دروازہ بند کر دیں۔','میری بہن ہر صبح اسکول جاتی ہے۔')
    training_text={r['transcript'] for r in partitions['train']}
    preview_rows=[dict(transcript=text,partition='diagnostic',seen_in_training=text in training_text) for text in diagnostics]
    preview_rows += [dict(r,partition='internal_dev',seen_in_training=False) for r in sorted(partitions['dev'],key=lambda r:abs(float(r['duration'])-4))[:2]]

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
                                'purpose':'listening_only_not_detector_training','text_seen_in_optimization':row['seen_in_training']})
        model.decoder.max_decoder_steps=old_limit;model.train(was_training)
        report={'additional_step':step,'effective_total_steps':10000+step,'step':step,'samples':records,'quality_status':'unverified','target_speaker':plan['speaker']}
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
        if step>0 and (step%1000==0 or step>=plan['max_updates']):
            trainer.save_checkpoint()
            trainer.keep_avg_eval=None;trainer.eval_epoch()
            metrics={k:float(v) for k,v in trainer.keep_avg_eval.avg_values.items()}
            if any(not math.isfinite(v) for v in metrics.values()):raise RuntimeError('Invalid probe evaluation metrics')
            print('PROBE EVALUATION:',json.dumps({'step':step,'internal_dev_metrics':metrics}),flush=True)
            preview(step)
            inference=local/'inference_weights.pth'
            torch.save({'model':model.state_dict(),'config':config.to_dict(),'r':runtime_r,
                'decoder_capacity_r':capacity,'step':step,'stage':a.stage,'identity':identity,'source_language_step':10000,'effective_total_steps':10000+step},inference)
            pilot.publish(inference,remote/'inference_weights.pth')
            if step%1000==0:
                pilot.publish(inference,remote/'candidates'/('weights_total_%06d.pth'%(10000+step)))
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
        if restored_step==0:
            initial_weights=local/'baseline_weights.pth'
            torch.save({'model':model.state_dict(),'config':config.to_dict(),'r':runtime_r,
                'decoder_capacity_r':capacity,'step':0,'stage':a.stage,'identity':identity,'source_language_step':10000,'effective_total_steps':10000},initial_weights)
            pilot.publish(initial_weights,remote/'candidates/weights_total_010000.pth')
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
        'decoder_capacity_r':capacity,'step':step,'stage':a.stage,'identity':identity,'source_language_step':10000,'effective_total_steps':10000+step},inference)
    pilot.publish(inference,remote/'inference_weights.pth')
    result={'status':'PROBE_BUDGET_COMPLETE_LISTENING_REVIEW_PENDING','step':step,'effective_total_steps':10000+step,'speaker':plan['speaker'],
            'independent_generation_success':'not_established','next_action':'Review train vs internal-dev previews before any expansion'}
    (local/'probe_result.json').write_text(json.dumps(result,indent=2));pilot.publish(local/'probe_result.json',remote/'probe_result.json')
    print(json.dumps(result,indent=2),flush=True)
    Path('/content/voxauth_full_continuation_result.json').write_text(json.dumps({'folder':str(local),'remote':str(remote)}))
    print('Pilot folder:',remote,flush=True)


if __name__=='__main__':main()
