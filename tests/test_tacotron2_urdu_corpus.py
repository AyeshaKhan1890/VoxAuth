import csv
import json
import ast
from pathlib import Path
import pytest
from src.generation.tacotron2_urdu_corpus import build_plan,verify_chunk,sha,restore


def make_manifests(path):
    def text(i):return 'یہ اردو کا جملہ '+''.join('ا' if c=='0' else 'ب' for c in format(i,'010b'))
    train=[dict(audio_path='processed/%s.wav'%i,speaker_id='spk_0297',transcript=text(i),duration='4',split='train') for i in range(500)]
    tables={'train':train,'val':[dict(train[0],split='val')],'test':[dict(train[1],split='test')]}
    for split,rows in tables.items():
        with (path/('generation_'+split+'.csv')).open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return dict(speaker='spk_0297',partitions={'train':train[:200],'dev':train[200:225]})


def test_language_and_real_holdouts_stay_out_of_optimization(tmp_path):
    source=make_manifests(tmp_path)
    original={p.name:sha(p) for p in tmp_path.iterdir()}
    plan=build_plan(tmp_path,source,count=32,dev_count=8)
    prompts=plan['teacher_prompts']
    language_train={r['transcript'] for r in prompts if r['partition']=='train'}
    language_dev={r['transcript'] for r in prompts if r['partition']=='dev'}
    real_train={r['transcript'] for r in plan['real_partitions']['train']}
    real_dev={r['transcript'] for r in source['partitions']['dev']}
    assert len(language_train)==32 and len(language_dev)==8
    assert not language_train & (language_dev|real_dev)
    assert not real_train & (real_dev|language_dev)
    assert all(r['text_source_split']=='train' for r in prompts)
    assert original=={p.name:sha(p) for p in tmp_path.iterdir()}


def test_corrupt_chunk_audio_cannot_be_reused(tmp_path):
    prompt=dict(clip_id='one',transcript='اردو',partition='train')
    (tmp_path/'audio').mkdir();audio=tmp_path/'audio/one.wav';audio.write_bytes(b'first')
    record=dict(prompt,status='eligible',audio_path='audio/one.wav',audio_sha256=sha(audio))
    (tmp_path/'chunk_0000.json').write_text(json.dumps([record]))
    assert verify_chunk(tmp_path,0,[prompt])==[record]
    audio.write_bytes(b'corrupted')
    with pytest.raises(ValueError,match='integrity'):verify_chunk(tmp_path,0,[prompt])


def test_restore_rejects_parent_path(tmp_path):
    import zipfile
    archive=tmp_path/'bad.zip'
    with zipfile.ZipFile(archive,'w') as z:z.writestr('../escaped','bad')
    with pytest.raises(ValueError,match='Unsafe'):restore(archive,tmp_path/'out')


def test_full_training_actually_guards_optimizer_budget():
    tree=ast.parse(Path('src/generation/tacotron2_urdu_train.py').read_text())
    cls=next(n for n in ast.walk(tree) if isinstance(n,ast.ClassDef) and n.name=='ProbeTrainer')
    calls=[]
    class Base:
        def train_step(self,*a,**k):calls.append(1);return 1
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='train_step')
    stub=ast.ClassDef(name='ProbeTrainer',bases=[ast.Name(id='Base',ctx=ast.Load())],keywords=[],body=[method],decorator_list=[])
    module=ast.fix_missing_locations(ast.Module(body=[stub],type_ignores=[]))
    ns=dict(Base=Base,plan={'max_updates':10000},may_update=lambda step,budget:step<budget)
    exec(compile(module,'<guard>','exec'),ns)
    trainer=ns['ProbeTrainer']();trainer.total_steps_done=9999
    trainer.train_step();assert len(calls)==1
    trainer.total_steps_done=10000;trainer.train_step();assert len(calls)==1 and trainer.skip_train_epoch
