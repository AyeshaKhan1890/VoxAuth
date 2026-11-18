import csv
import hashlib
import io
import json
import zipfile
import pytest
from src.generation.detector_handoff import accepted_rows,filename,validate_manifest


def test_manifest_exact_case_flat_audio_and_both_classes(tmp_path):
    (tmp_path/'flac').mkdir()
    records=[]
    for generator,label in [('real','bonafide'),('vits','spoof')]:
        name=filename(generator,'spk_0297','stable-source')
        (tmp_path/'flac'/(name+'.flac')).touch()
        records.append(dict(speaker_ID='02',file_name_without_extension=name,label=label))
    manifest=validate_manifest(tmp_path,records)
    assert len(manifest.splitlines())==2
    assert all(len(line.split())==3 for line in manifest.splitlines())
    assert filename('real','spk_0297','stable-source')==records[0]['file_name_without_extension']
    with pytest.raises(ValueError,match='both classes'):validate_manifest(tmp_path,records[:1])
    (tmp_path/'flac'/'unexpected.FLAC').touch()
    with pytest.raises(ValueError,match='mismatch'):validate_manifest(tmp_path,records)


def make_accepted(path,adapted=True,accepted=True):
    audio=b'fake-audio-test'
    prompt=dict(clip_id='vits_1',transcript='اردو متن',seed=42,text_source_split='train')
    plan=dict(speaker_id='spk_0297',fine_tuned_on_project_data=adapted,adaptation_checkpoint_sha256='abc',prompts=[prompt])
    row=dict(prompt,speaker_id='spk_0297',split='train',listener_review='accepted' if accepted else 'pending',audio_path='audio/vits_1.wav',sha256=hashlib.sha256(audio).hexdigest())
    stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=list(row));writer.writeheader();writer.writerow(row)
    with zipfile.ZipFile(path,'w') as z:
        z.writestr('plan.json',json.dumps(plan));z.writestr('synthetic_train.csv',stream.getvalue());z.writestr(row['audio_path'],audio)


def test_unadapted_or_unaccepted_audio_cannot_masquerade_as_target_voice(tmp_path):
    path=tmp_path/'batch.zip';make_accepted(path)
    plan,rows=accepted_rows(path);assert len(rows)==1
    make_accepted(path,adapted=False)
    with pytest.raises(ValueError,match='speaker-adapted'):accepted_rows(path)
    make_accepted(path,accepted=False)
    with pytest.raises(ValueError,match='accepted'):accepted_rows(path)


def test_end_to_end_flac_handoff_includes_real_and_fake(tmp_path,monkeypatch):
    import numpy as np
    import soundfile as sf
    import sys
    from src.generation.detector_handoff import main
    root=tmp_path/'run';root.mkdir();data=tmp_path/'data';data.mkdir()
    real=data/'original.wav';sf.write(real,np.sin(np.arange(3200)*.1)*.1,16000,subtype='PCM_16')
    fake=tmp_path/'generated.wav';sf.write(fake,np.sin(np.arange(3200)*.15)*.1,16000,subtype='PCM_16')
    real_row=dict(audio_path='original.wav',speaker_id='spk_0297',transcript='اصل اردو متن',duration=.2,split='train')
    with zipfile.ZipFile(root/'prepared_inputs.zip','w') as z:z.writestr('spk_0297/train.jsonl',json.dumps(real_row)+'\n')
    prompt=dict(clip_id='vits_1',transcript='اردو متن',seed=42,text_source_split='train')
    plan=dict(speaker_id='spk_0297',fine_tuned_on_project_data=True,adaptation_checkpoint_sha256='abc',prompts=[prompt])
    row=dict(prompt,speaker_id='spk_0297',split='train',listener_review='accepted',audio_path='audio/vits_1.wav',sha256=hashlib.sha256(fake.read_bytes()).hexdigest())
    stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=list(row));writer.writeheader();writer.writerow(row)
    archive=tmp_path/'accepted.zip'
    with zipfile.ZipFile(archive,'w') as z:
        z.writestr('plan.json',json.dumps(plan));z.writestr('synthetic_train.csv',stream.getvalue());z.write(fake,row['audio_path'])
    monkeypatch.setattr(sys,'argv',['handoff','--run-root',str(root),'--data-root',str(data),'--archive',str(archive),'--work-root',str(tmp_path)])
    original_bytes=real.read_bytes();main();assert real.read_bytes()==original_bytes
    with zipfile.ZipFile(root/'detector_handoff/vits_dataset.zip') as z:
        lines=z.read('vits_dataset/manifest.txt').decode().splitlines()
        assert len(lines)==2 and {line.split()[-1] for line in lines}=={'bonafide','spoof'}
        for line in lines:
            speaker,stem,label=line.split();assert speaker=='02'
            audio,rate=sf.read(io.BytesIO(z.read('vits_dataset/flac/'+stem+'.flac')))
            assert rate==16000 and len(audio)==3200
