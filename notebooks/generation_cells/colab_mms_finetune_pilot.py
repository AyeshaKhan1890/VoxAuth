# Run this new cell only after MMS FINETUNE SETUP COMPLETE.
from pathlib import Path
import subprocess
import os
import json
from IPython.display import Audio, display

if 'RUN_ROOT' not in globals() or 'OUTPUT' not in globals():
    raise RuntimeError('Restore persistent preparation first.')
MMS_PYTHON='/content/voxauth_mms_finetune_env/bin/python'
if not Path(MMS_PYTHON).is_file():
    raise RuntimeError('Run colab_mms_finetune_setup.py first.')

WORKER = '''
"""Build and run a 50-update MMS/VITS pilot on prepared training-only data."""
import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import subprocess
import zipfile
from pathlib import Path

MAS_ADAPTER_SOURCE = \'\'\'from monotonic_alignment_search import maximum_path as _maximum_path_text_audio

def maximum_path(value, mask):
    # MMS: [batch, audio_frames, text_tokens]; replacement: [batch, text, audio].
    if value.ndim != 3 or value.shape != mask.shape:
        raise ValueError("Unexpected MMS alignment inputs")
    path = _maximum_path_text_audio(
        value.transpose(1, 2).contiguous(),
        mask.transpose(1, 2).contiguous(),
    ).transpose(1, 2).contiguous()
    expected_frames = mask.any(dim=-1).to(path.dtype)
    if not torch.equal(path.sum(dim=-1), expected_frames):
        raise RuntimeError("Invalid MAS alignment: each valid audio frame must map to one text token")
    if torch.any(path * (1 - mask)):
        raise RuntimeError("MAS alignment crossed padding")
    return path
\'\'\'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def publish(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + '.partial')
    expected = sha(source)
    print('DRIVE UPLOAD START:', destination.name, flush=True)
    shutil.copyfile(source, partial)
    if sha(partial) != expected:
        raise RuntimeError('Backup verification failed; old completed backup retained')
    partial.replace(destination)
    print('DRIVE UPLOAD VERIFIED:', destination.name, flush=True)


def patch_single_speaker_recipe(source):
    """No speaker-conditioning tensor is needed for this one-speaker model."""
    old = 'speaker_id=batch["speaker_id"]'
    if source.count(old) != 3:
        raise RuntimeError('Unexpected upstream speaker-ID call sites')
    return source.replace(old, 'speaker_id=batch.get("speaker_id")')


def modernize_plotting(source):
    """Keep RGB image output with current Matplotlib's RGBA canvas interface."""
    old = 'data = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)'
    new = 'data = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)[..., :3].copy()'
    if source.count(old) == 2:
        return source.replace(old, new)
    if old not in source and source.count(new) == 2:
        return source
    raise RuntimeError('Unexpected upstream plot helper; refusing an ambiguous patch')


def build_pilot(inputs, repo, tokenizer):
    experiment = json.loads((inputs/'experiment.json').read_text())
    if not experiment['audio_verified']:
        raise ValueError('Verified preparation is required')
    for name, digest in experiment['manifest_sha256'].items():
        if Path(name).name != name or sha(repo/'data/manifests'/name) != digest:
            raise ValueError('Source manifest mismatch')
    with (repo/'data/manifests/generation_train.csv').open(encoding='utf-8',newline='') as stream:
        original = {r['audio_path']:r for r in csv.DictReader(stream)}
    partitions = {}
    exclusions = []
    for part, count in [('train',128),('dev',8)]:
        rows = [json.loads(line) for line in (inputs/'spk_0272'/f'{part}.jsonl').read_text(encoding='utf-8').splitlines()]
        random.Random(42).shuffle(rows)
        eligible = []
        for row in rows:
            if row != original.get(row['audio_path']) or row['speaker_id'] != 'spk_0272' or row['split'] != 'train':
                raise ValueError('Prepared input differs from original train data')
            relative = Path(row['audio_path'])
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError('Unsafe audio path')
            if not 1 <= float(row['duration']) <= 6:
                continue
            ids = tokenizer(row['transcript'])['input_ids']
            unknown = tokenizer.unk_token_id is not None and tokenizer.unk_token_id in ids
            if not ids or len(ids)>500 or unknown:
                exclusions.append({'audio_path':row['audio_path'],'reason':'unsupported_or_excessive_tokens'})
                continue
            eligible.append(row)
        if len(eligible)<count:
            raise ValueError(f'Not enough compatible {part} clips for pilot')
        partitions[part]=eligible[:count]
    if {r['audio_path'] for r in partitions['train']} & {r['audio_path'] for r in partitions['dev']}:
        raise ValueError('Pilot audio overlap')
    if {r['transcript'] for r in partitions['train']} & {r['transcript'] for r in partitions['dev']}:
        raise ValueError('Pilot transcript overlap')
    return {'partitions':partitions,'token_exclusions':exclusions,
            'manifest_sha256':experiment['manifest_sha256'],
            'generator_revision':'4c4f53d52e4f0b40cb8e7f36dcef66a2a73619c5',
            'upstream_revision':'6f3f51f4d667f5c3eef89484d151ffd39d2c2b89',
            'seed':42,'max_steps':50,'learning_rate':0.00001,'integration_revision':2,
            'purpose':'MMS_finetuning_pipeline_pilot_not_final_quality_claim'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--run-root',type=Path,required=True)
    args=parser.parse_args()
    from datasets import Dataset,DatasetDict,Audio
    from transformers import AutoTokenizer,VitsModel
    import torch
    import soundfile as sf
    import numpy as np
    import sys

    recipe=Path('/content/voxauth_hf_vits_recipe')
    plot_path=recipe/'utils/plot.py'
    plot_path.write_text(modernize_plotting(plot_path.read_text()))
    base=Path('/content/voxauth_mms_training_base')
    if not (base/'voxauth_conversion_complete.json').is_file():
        raise RuntimeError('Complete MMS fine-tuning setup first')
    tokenizer=AutoTokenizer.from_pretrained(base)
    assert tokenizer.is_uroman is False
    plan=build_pilot(args.inputs,Path('/content/VoxAuth'),tokenizer)
    fingerprint=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()[:12]
    remote=args.run_root/'mms_finetune_spk_0272_pilot'/fingerprint
    remote.mkdir(parents=True,exist_ok=True)
    if (remote/'pilot_complete.json').exists():
        print((remote/'pilot_complete.json').read_text(),flush=True)
        Path('/content/voxauth_mms_pilot_result.json').write_text(json.dumps({'output_folder':str(remote)}))
        return
    (remote/'pilot_plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
    local=Path('/content')/('voxauth_mms_pilot_'+fingerprint)
    local.mkdir(exist_ok=True)
    output=local/'training'
    dataset_dir=local/'dataset'
    if not dataset_dir.exists():
        splits={}
        for part,rows in plan['partitions'].items():
            items=[]
            for r in rows:
                path=Path('/content/voxauth_data')/r['audio_path']
                samples,sr=sf.read(path,dtype='float32')
                if sr!=16000 or samples.ndim!=1 or abs(len(samples)/sr-float(r['duration']))>0.15:
                    raise ValueError(f'Audio validation failed: {path}')
                items.append({'audio':str(path),'text':r['transcript']})
            splits[part]=Dataset.from_list(items).cast_column('audio',Audio(sampling_rate=16000))
        DatasetDict(splits).save_to_disk(dataset_dir)

    latest=remote/'latest_training_state.zip'
    if not list(output.glob('checkpoint-*')) and latest.exists():
        print('Restoring completed fine-tuning state from Drive...',flush=True)
        archive=local/'restore.zip'
        shutil.copyfile(latest,archive)
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                p=Path(name)
                if p.is_absolute() or '..' in p.parts or not p.parts[0].startswith('checkpoint-'):
                    raise ValueError('Unexpected recovery archive member')
            if z.testzip() is not None:
                raise ValueError('Recovery ZIP is corrupt')
            z.extractall(output)
    checkpoints=sorted(output.glob('checkpoint-*'),key=lambda p:int(p.name.split('-')[-1]))
    resume=str(checkpoints[-1]) if checkpoints else None

    # Adapt only local dataset loading, the compiled MAS import, and checkpoint backup.
    original=(recipe/'run_vits_finetuning.py').read_text()
    changes={
      'from datasets import DatasetDict, load_dataset': \'\'\'from datasets import DatasetDict, load_dataset as hf_load_dataset, load_from_disk

def load_dataset(name, *args, split=None, **kwargs):
    if os.path.isdir(name) and os.path.isfile(os.path.join(name, 'dataset_dict.json')):
        return load_from_disk(name)[split]
    return hf_load_dataset(name, *args, split=split, **kwargs)
\'\'\',
      'from monotonic_align import maximum_path':MAS_ADAPTER_SOURCE,
      '\\n                mel_scaled_labels = batch["mel_scaled_input_features"]':\'\'\'
                # Fail before optimizer updates if pretrained forward/alignment produces invalid statistics.
                for name in ("prior_latents", "posterior_log_variances", "prior_means", "prior_log_variances", "log_duration", "waveform"):
                    if not torch.isfinite(getattr(model_outputs, name)).all():
                        raise RuntimeError("Non-finite pretrained forward tensor: " + name)
                kl_probe = kl_loss(model_outputs.prior_latents, model_outputs.posterior_log_variances,
                                   model_outputs.prior_means, model_outputs.prior_log_variances,
                                   model_outputs.labels_padding_mask)
                if not torch.isfinite(kl_probe):
                    raise RuntimeError("Non-finite KL before optimizer updates; refusing corrupted training")
                mel_scaled_labels = batch["mel_scaled_input_features"]\'\'\',
      'accelerator.backward(total_generator_loss)':\'\'\'if not torch.isfinite(total_generator_loss):
                    raise RuntimeError("Non-finite generator loss; refusing optimizer update")
                accelerator.backward(total_generator_loss)\'\'\',
      'accelerator.save_state(save_path)':\'\'\'accelerator.save_state(save_path)
                        from voxauth_checkpoint_backup import publish_checkpoint
                        publish_checkpoint(save_path)\'\'\',
    }
    patched=patch_single_speaker_recipe(original)
    for before,after in changes.items():
        if patched.count(before)!=1:
            raise RuntimeError('Pinned upstream recipe changed unexpectedly')
        patched=patched.replace(before,after)
    script=recipe/'run_vits_finetuning_voxauth.py'
    script.write_text(patched)
    # Importable backup hook runs only AFTER Accelerate completes a local save.
    helper_source = Path(__file__).read_text()
    hook = """
import os, zipfile
from pathlib import Path
from voxauth_mms_pilot_worker import publish

def publish_checkpoint(folder):
    folder=Path(folder)
    local=folder.parent/'upload_training_state.zip'
    with zipfile.ZipFile(local,'w',zipfile.ZIP_STORED) as z:
        for p in sorted(folder.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(folder.parent).as_posix())
    publish(local,Path(os.environ['VOXAUTH_MMS_BACKUP_DIR'])/'latest_training_state.zip')
    local.unlink()
"""
    (recipe/'voxauth_checkpoint_backup.py').write_text(hook)
    (recipe/'voxauth_mms_pilot_worker.py').write_text(helper_source)
    config={
      'model_name_or_path':str(base),'output_dir':str(output),'overwrite_output_dir':True,
      'dataset_name':str(dataset_dir),'train_split_name':'train','eval_split_name':'dev',
      'audio_column_name':'audio','text_column_name':'text',
      'do_train':True,'do_eval':True,'max_steps':50,'num_train_epochs':1,
      'per_device_train_batch_size':2,'per_device_eval_batch_size':2,
      'gradient_accumulation_steps':1,'learning_rate':1e-5,'adam_beta1':0.8,'adam_beta2':0.99,
      'warmup_steps':5,'do_step_schedule_per_epoch':False,
      'max_duration_in_seconds':6.1,'min_duration_in_seconds':0.9,'max_tokens_length':500,
      'preprocessing_num_workers':1,'dataloader_num_workers':0,'group_by_length':False,
      'max_train_samples':128,'max_eval_samples':8,
      'save_steps':25,'save_total_limit':2,'eval_steps':25,'logging_steps':5,
      'report_to':[],'push_to_hub':False,'fp16':False,'seed':42,
      'weight_disc':3.0,'weight_fmaps':1.0,'weight_gen':1.0,
      'weight_kl':1.5,'weight_duration':1.0,'weight_mel':35.0,
      'full_generation_sample_text':plan['partitions']['train'][0]['transcript'],
      'project_name':'voxauth_mms_urdu_pilot',
    }
    if resume:config['resume_from_checkpoint']=resume
    config_path=local/'pilot_config.json'
    config_path.write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    shutil.copyfile(config_path,remote/'pilot_config.json')
    shutil.copyfile(script,remote/'upstream_recipe_adapted.py')
    env=os.environ.copy()
    env['VOXAUTH_MMS_BACKUP_DIR']=str(remote)
    env['MPLBACKEND']='Agg'
    env['HF_HUB_DISABLE_TELEMETRY']='1'
    # Only official converted models and this experiment's own training states load here.
    env['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD']='1'
    print('Starting 50-update fine-tuning pilot. Resume:',resume or 'pretrained model',flush=True)
    subprocess.run([sys.executable,'-u',str(script),str(config_path)],cwd=recipe,env=env,check=True)

    # Export inference-only weights separately from optimizer-containing resume states.
    export=local/'inference'
    model=VitsModel.from_pretrained(output).to('cuda').eval()
    if any(not torch.isfinite(parameter).all().item() for parameter in model.parameters()):
        raise RuntimeError('Non-finite model parameters after pilot; refusing export')
    model.save_pretrained(export)
    tokenizer.save_pretrained(export)
    archive=local/'finetuned_inference.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_STORED) as z:
        for path in sorted(export.rglob('*')):
            if path.is_file():z.write(path,path.relative_to(export).as_posix())
    publish(archive,remote/'finetuned_inference.zip')
    # Compare these same reserved validation prompts with the pretrained reference.
    prompts=[json.loads(s) for s in (args.inputs/'quality_prompts_val.jsonl').read_text(encoding='utf-8').splitlines()][:3]
    samples=[]
    for i,row in enumerate(prompts,1):
        assert row['text_source_split']=='val'
        torch.manual_seed(41+i)
        batch=tokenizer(row['transcript'],return_tensors='pt')
        batch={k:v.to(model.device) for k,v in batch.items()}
        with torch.inference_mode():audio=model(**batch).waveform[0].cpu().numpy()
        if not np.isfinite(audio).all():raise ValueError('Non-finite synthesis after pilot')
        name=f'pilot_val_{i:02d}.wav'
        sf.write(remote/name,audio,model.config.sampling_rate,subtype='PCM_16')
        samples.append({'audio_path':name,'transcript':row['transcript'],'text_source_split':'val',
                        'listener_review':'pending','purpose':'quality_evaluation_not_detector_training'})
    result={'status':'MMS_PILOT_TRAINING_COMPLETE_QUALITY_REVIEW_PENDING','max_steps':50,
            'training_clips':128,'internal_dev_clips':8,'samples':samples,
            'output_folder':str(remote),'upstream_training_overlap':'not_established',
            'source_model':'facebook/mms-tts-urd-script_arabic','license':'CC-BY-NC-4.0'}
    (remote/'pilot_complete.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    Path('/content/voxauth_mms_pilot_result.json').write_text(json.dumps({'output_folder':str(remote)}))
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
'''

worker=Path('/content/voxauth_mms_pilot.py')
worker.write_text(WORKER,encoding='utf-8')
backup=RUN_ROOT/'mms_finetune_spk_0272_pilot'
backup.mkdir(parents=True,exist_ok=True)
(backup/'pilot_worker.py').write_text(WORKER,encoding='utf-8')
env=os.environ.copy()
env['MPLBACKEND']='Agg'
env['HF_HUB_DISABLE_TELEMETRY']='1'
env['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD']='1'
process=subprocess.Popen([MMS_PYTHON,'-u',str(worker),'--inputs',str(OUTPUT),'--run-root',str(RUN_ROOT)],
                         text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=env)
with (backup/'pilot_console.log').open('a') as log:
    try:
        for line in process.stdout:
            print(line,end='',flush=True)
            log.write(line)
            log.flush()
        status=process.wait()
    except KeyboardInterrupt:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        raise
if status:
    raise RuntimeError('MMS pilot stopped. Share the final error lines. Do not start a full run yet.')
folder=Path(json.loads(Path('/content/voxauth_mms_pilot_result.json').read_text())['output_folder'])
report=json.loads((folder/'pilot_complete.json').read_text(encoding='utf-8'))
for sample in report['samples']:
    print(sample['transcript'])
    display(Audio(filename=str(folder/sample['audio_path']),normalize=False))
print('Pilot finished: assess intelligibility against the untouched pretrained baseline before extending training.')
