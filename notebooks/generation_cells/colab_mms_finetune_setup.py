# MMS fine-tuning setup: separate from the scratch-trained Coqui model/environment.
from pathlib import Path
import os
import subprocess
import sys
import json

if 'RUN_ROOT' not in globals() or 'OUTPUT' not in globals():
    raise RuntimeError('Run persistent preparation first.')
BASE_PYTHON = '/content/voxauth_tts_env/bin/python'
if not Path(BASE_PYTHON).is_file():
    raise RuntimeError('Restore the existing TTS environment first.')
MMS_ROOT = RUN_ROOT / 'mms_finetune_spk_0272_pilot'
MMS_ROOT.mkdir(parents=True, exist_ok=True)


def run_mms(command, **kwargs):
    with (MMS_ROOT/'setup.log').open('a') as log:
        process = subprocess.Popen(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **kwargs)
        try:
            for line in process.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            status = process.wait()
        except KeyboardInterrupt:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
    if status:
        raise RuntimeError('MMS setup stopped; share the last error lines. Old environments/checkpoints are preserved.')


# A dedicated virtual environment, with read-only fallback access to the already
# installed CUDA/PyTorch packages, avoids downloading another complete CUDA stack.
ENV = Path('/content/voxauth_mms_finetune_env')
MMS_PYTHON = str(ENV/'bin/python')
if not (ENV/'.bootstrap_complete').exists():
    bootstrap = Path('/content/voxauth_virtualenv_bootstrap')
    if not (bootstrap/'virtualenv').is_dir():
        run_mms([sys.executable,'-m','pip','install','--target',str(bootstrap),'virtualenv>=20.35,<21'])
    bootstrap_env = os.environ.copy()
    bootstrap_env['PYTHONPATH'] = str(bootstrap)
    run_mms([sys.executable,'-m','virtualenv','--python',sys.executable,str(ENV)],env=bootstrap_env)
    site_dirs = json.loads(subprocess.check_output([MMS_PYTHON,'-c','import site,json;print(json.dumps(site.getsitepackages()))'],text=True))
    parent_sites = json.loads(subprocess.check_output([BASE_PYTHON,'-c','import site,json;print(json.dumps(site.getsitepackages()))'],text=True))
    parent_site = next(p for p in parent_sites if p.startswith('/content/voxauth_tts_env/'))
    (Path(site_dirs[0])/'voxauth_shared_torch.pth').write_text(parent_site+'\n')
    (ENV/'.bootstrap_complete').touch()
constraints = Path('/content/voxauth_mms_constraints.txt')
constraints.write_text('torch==2.11.0+cu130\ntorchaudio==2.11.0+cu130\n')
run_mms([MMS_PYTHON,'-m','pip','install','-c',str(constraints),
         'transformers==4.46.3','tokenizers==0.20.3','huggingface-hub==0.26.5',
         'datasets[audio]==2.21.0','accelerate==0.34.2',
         'numpy==2.2.6','librosa==0.11.0','soundfile==0.13.1'])

UPSTREAM_COMMIT = '6f3f51f4d667f5c3eef89484d151ffd39d2c2b89'
MMS_REPO = Path('/content/voxauth_hf_vits_recipe')
if not (MMS_REPO/'.git').exists():
    MMS_REPO.mkdir(parents=True,exist_ok=True)
    run_mms(['git','init',str(MMS_REPO)])
    run_mms(['git','-C',str(MMS_REPO),'remote','add','origin','https://github.com/ylacombe/finetune-hf-vits.git'])
run_mms(['git','-C',str(MMS_REPO),'fetch','--depth','1','origin',UPSTREAM_COMMIT])
run_mms(['git','-C',str(MMS_REPO),'checkout','--detach',UPSTREAM_COMMIT])
# Use the compiled MAS package already verified in the Coqui smoke test.
recipe = (MMS_REPO/'run_vits_finetuning.py').read_text()
old = 'from monotonic_align import maximum_path'
assert recipe.count(old) == 1
recipe = recipe.replace(old,'from monotonic_alignment_search import maximum_path')
(MMS_REPO/'run_vits_finetuning_voxauth.py').write_text(recipe)

# Create the training checkpoint with the official Urdu discriminator. No Hub upload.
CONVERT = r'''
import sys, inspect, json
from pathlib import Path
import torch
from huggingface_hub import snapshot_download, hf_hub_download, HfApi
from transformers import VitsModel, AutoTokenizer
from transformers.utils import is_torch_available
from utils import VitsModelForPreTraining
from convert_original_discriminator_checkpoint import convert_checkpoint

base = Path(sys.argv[1])
base.mkdir(exist_ok=True)
model_id='facebook/mms-tts-urd-script_arabic'
revision='4c4f53d52e4f0b40cb8e7f36dcef66a2a73619c5'
generator=snapshot_download(model_id,revision=revision,
                           allow_patterns=['*.json','*.safetensors','pytorch_model.bin'])
tokenizer=AutoTokenizer.from_pretrained(generator)
assert tokenizer.is_uroman is False, 'Recipe must be reviewed if romanization requirements change'
# This is the official training discriminator, not our failed scratch checkpoint.
discriminator_revision=HfApi().model_info('facebook/mms-tts').sha
disc=hf_hub_download('facebook/mms-tts',revision=discriminator_revision,filename='full_models/urd-script_arabic/D_100000.pth')
# The upstream trusted conversion checkpoint contains training metadata. Modern
# torch defaults weights_only=True, so set False only for this conversion call.
original=torch.load
try:
    def load_conversion(*args,**kwargs):
        kwargs.setdefault('weights_only',False)
        return original(*args,**kwargs)
    torch.load=load_conversion
    convert_checkpoint(None,str(base),checkpoint_path=disc,generator_checkpoint_path=generator)
finally:
    torch.load=original
model=VitsModelForPreTraining.from_pretrained(base)
assert torch.cuda.is_available()
model.to('cuda')
print('MMS TRAINING MODEL IMPORT/CUDA CHECK PASSED')
Path('/content/voxauth_mms_training_base_source.json').write_text(json.dumps({
 'generator_id':model_id,'generator_revision':revision,
 'discriminator_source':'facebook/mms-tts/full_models/urd-script_arabic/D_100000.pth',
 'discriminator_revision':discriminator_revision,
 'romanization':False,'license':'CC-BY-NC-4.0'}))
'''
MMS_BASE = Path('/content/voxauth_mms_training_base')
env = os.environ.copy()
env['MPLBACKEND']='Agg'
env['HF_HUB_DISABLE_TELEMETRY']='1'
if not (MMS_BASE/'voxauth_conversion_complete.json').exists():
    run_mms([MMS_PYTHON,'-c',CONVERT,str(MMS_BASE)],cwd=MMS_REPO,env=env)
    import shutil
    shutil.copyfile('/content/voxauth_mms_training_base_source.json',MMS_BASE/'voxauth_conversion_complete.json')
# Validate recipe arguments/imports before spending time in the training cell.
run_mms([MMS_PYTHON,str(MMS_REPO/'run_vits_finetuning_voxauth.py'),'--help'],cwd=MMS_REPO,env=env)
freeze=subprocess.check_output([MMS_PYTHON,'-m','pip','freeze'],text=True)
(MMS_ROOT/'environment_freeze.txt').write_text(freeze)
(MMS_ROOT/'upstream_revision.txt').write_text(UPSTREAM_COMMIT+'\n')
print('MMS FINETUNE SETUP COMPLETE. No fine-tuning updates have run yet.')
