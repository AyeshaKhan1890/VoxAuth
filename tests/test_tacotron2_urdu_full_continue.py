import ast
from pathlib import Path


def test_full_continuation_optimizer_stops_after_5000_additional_updates():
    tree=ast.parse(Path('src/generation/tacotron2_urdu_full_continue.py').read_text())
    cls=next(n for n in ast.walk(tree) if isinstance(n,ast.ClassDef) and n.name=='ProbeTrainer')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='train_step')
    stub=ast.ClassDef(name='ProbeTrainer',bases=[ast.Name(id='Base',ctx=ast.Load())],keywords=[],body=[method],decorator_list=[])
    calls=[]
    class Base:
        def train_step(self,*args,**kwargs):calls.append(1);return 'updated'
    namespace=dict(Base=Base,plan={'max_updates':5000},may_update=lambda step,budget:step<budget)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[stub],type_ignores=[])),'<guard>','exec'),namespace)
    trainer=namespace['ProbeTrainer']();trainer.total_steps_done=4999
    trainer.train_step();assert len(calls)==1
    trainer.total_steps_done=5000;trainer.train_step();assert len(calls)==1 and trainer.skip_train_epoch


def test_checkpoint_cadence_includes_each_thousand_and_no_zero_checkpoint_loop():
    tree=ast.parse(Path('src/generation/tacotron2_urdu_full_continue.py').read_text())
    fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='checkpoint_interval')
    condition=next(n.test for n in fn.body if isinstance(n,ast.If))
    expression=compile(ast.Expression(condition),'<checkpoint cadence>','eval')
    due=[step for step in range(5001) if eval(expression,{'step':step,'plan':{'max_updates':5000}})]
    assert due==[1000,2000,3000,4000,5000]


def test_colab_embeds_current_continuation():
    tree=ast.parse(Path('notebooks/generation_cells/colab_tacotron2_urdu_full_continue.py').read_text())
    source=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='TRAIN_SOURCE' for t in n.targets))
    assert source==Path('src/generation/tacotron2_urdu_full_continue.py').read_text()
