import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from src.generation.prepare import ROOT,load_and_audit,prepare
from src.generation.tacotron2_pilot import build_plan,transfer_state


class Tacotron2PilotTests(unittest.TestCase):
    def test_embeddings_are_mapped_by_symbol_and_acoustic_weights_preserved(self):
        source={'embedding.weight':np.array([[10.,11.],[20.,21.]]),'encoder.weight':np.ones((2,2))}
        target={'embedding.weight':np.full((3,2),-1.),'encoder.weight':np.zeros((2,2))}
        state,report=transfer_state(source,target,['a','b'],['b','new_urdu','a'])
        np.testing.assert_equal(state['embedding.weight'],[[20.,21.],[-1.,-1.],[10.,11.]])
        self.assertIs(state['encoder.weight'],source['encoder.weight'])
        self.assertEqual(report['new_symbols'],['new_urdu'])
        self.assertEqual(report['copied_acoustic_tensors'],1)
        target['encoder.weight']=np.zeros((4,2))
        with self.assertRaisesRegex(ValueError,'shape mismatch'):
            transfer_state(source,target,['a','b'],['b','new_urdu','a'])

    def test_three_speaker_training_only_vocabulary_and_disjoint_smoke_samples(self):
        data,audit=load_and_audit(ROOT/'data/manifests')
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)/'inputs'
            prepare(data,audit,out,['spk_0272','spk_0297','spk_0414'])
            with self.assertRaisesRegex(ValueError,'Verified'):
                build_plan(out,ROOT,'spk_0297')
            meta=json.loads((out/'experiment.json').read_text());meta['audio_verified']=True
            (out/'experiment.json').write_text(json.dumps(meta))
            plan=build_plan(out,ROOT,'spk_0297')
            self.assertEqual(len(plan['train']),32);self.assertEqual(len(plan['dev']),4)
            self.assertTrue(all(r['speaker_id']=='spk_0297' and r['split']=='train' for r in plan['train']+plan['dev']))
            self.assertFalse({r['audio_path'] for r in plan['train']} & {r['audio_path'] for r in plan['dev']})
            allowed={c for speaker in ('spk_0272','spk_0297','spk_0414')
                     for line in (out/speaker/'train.jsonl').read_text().splitlines()
                     for c in json.loads(line)['transcript']}
            self.assertEqual(set(plan['characters']),allowed)
            self.assertEqual(plan,build_plan(out,ROOT,'spk_0297'))
