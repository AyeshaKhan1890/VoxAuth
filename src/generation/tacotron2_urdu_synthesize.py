"""Generate native-script Urdu from a saved Tacotron2 language or real-data model."""
import argparse
import json
import os
from pathlib import Path
os.environ['MPLBACKEND']='Agg'


def main():
    import tempfile
    import shutil
    import numpy as np
    import soundfile as sf
    import torch
    from TTS.config import load_config
    from TTS.tts.models.tacotron2 import Tacotron2
    from TTS.utils.audio import AudioProcessor
    from TTS.vocoder.models import setup_model
    import voxauth_urdu_corpus as io
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-folder',type=Path,required=True);p.add_argument('--text',required=True)
    a=p.parse_args()
    text=io.key(a.text)
    if not 1<=len(text)<=180:raise ValueError('Use one sentence of at most 180 characters')
    if not torch.cuda.is_available():raise RuntimeError('Use a GPU runtime')
    local=Path(tempfile.mkdtemp(prefix='voxauth_urdu_tts_',dir='/content'))
    weights=local/'weights.pth';shutil.copyfile(a.model_folder/'inference_weights.pth',weights)
    state=torch.load(weights,map_location='cpu',weights_only=False)
    cf=local/'config.json';cf.write_text(json.dumps(state['config']))
    config=load_config(cf);config.r=int(state['decoder_capacity_r'])
    model=Tacotron2(config);model.load_state_dict(state['model'],strict=True)
    runtime_r=int(state['r']);model.decoder.set_r(runtime_r);model.config.r=runtime_r
    model.gradual_training=None;model.cuda().eval()
    if model.tokenizer.use_phonemes or model.tokenizer.text_cleaner is not None:raise ValueError('Expected direct character input')
    missing=set(text)-set(model.tokenizer.characters.characters)-set(model.tokenizer.characters.punctuations)
    if missing:raise ValueError('Unsupported characters: '+repr(sorted(missing)))
    ids=model.tokenizer.text_to_ids(text,language='ur')
    archive=local/'setup.zip';shutil.copyfile(a.model_folder/'initialization/setup_bundle.zip',archive)
    setup=local/'setup';io.restore(archive,setup)
    vc=load_config(setup/'vocoder_config.json');vap=AudioProcessor(vc.audio)
    vocoder=setup_model(vc);vocoder.load_checkpoint(vc,str(setup/'vocoder.pth'),eval=True);vocoder.cuda()
    limit=int(20*config.audio.sample_rate/(config.audio.hop_length*runtime_r))
    model.decoder.max_decoder_steps=limit;torch.manual_seed(42)
    with torch.inference_mode():
        outputs=model.inference(torch.tensor(ids,device='cuda',dtype=torch.long).unsqueeze(0))
        mel=outputs['model_outputs'][0].float().cpu().numpy()
        audio=vocoder.inference(torch.tensor(vap.normalize(model.ap.denormalize(mel.T))).unsqueeze(0).cuda()).squeeze().cpu().numpy()
    if not audio.size or not np.isfinite(audio).all():raise ValueError('Invalid generated waveform')
    capped=outputs['alignments'].shape[1]>=limit
    wav=local/'generated.wav';sf.write(wav,audio,vc.audio.sample_rate,subtype='PCM_16')
    digest=io.sha(weights);name=io.hashlib.sha256((text+digest).encode()).hexdigest()[:16]
    remote=a.model_folder/'text_to_speech'/name
    io.publish(wav,remote/'generated.wav')
    report=dict(text=text,stage=state['stage'],step=int(state['step']),checkpoint_sha256=digest,
        duration=audio.size/vc.audio.sample_rate,reached_duration_cap=capped,
        quality_status='needs_listening_review',generator='Tacotron2_plus_paired_HiFiGAN',
        conditioning_audio_used=False,voice_resemblance_required=False)
    (local/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));io.publish(local/'report.json',remote/'report.json')
    Path('/content/voxauth_urdu_synthesis_result.json').write_text(json.dumps({'wav':str(wav),'remote':str(remote),'report':report}))
    print(json.dumps(report,ensure_ascii=False,indent=2))
    print('Saved:',remote)


if __name__=='__main__':main()
