import json
import tempfile
import unittest
from pathlib import Path

from src.generation.prepare import ROOT,load_and_audit,prepare
from src.generation.mms_pilot import build_pilot, patch_single_speaker_recipe, modernize_plotting
from src.generation.mms_finetune import build_full


class TokenizerFixture:
    unk_token_id=999
    def __call__(self,text):return {'input_ids':[1,2,3] if text else []}


class MMSPilotTests(unittest.TestCase):
    def test_plot_patch_preserves_rgb_and_can_be_reapplied(self):
        old = 'data = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)'
        source = '\n'.join([old, old])
        patched = modernize_plotting(source)
        self.assertNotIn('tostring_rgb', patched)
        self.assertEqual(patched.count('[..., :3].copy()'), 2)
        self.assertEqual(modernize_plotting(patched), patched)
        with self.assertRaisesRegex(RuntimeError, 'Unexpected upstream'):
            modernize_plotting(old)

    def test_single_speaker_calls_accept_missing_conditioning(self):
        source = '\n'.join(['model(speaker_id=batch["speaker_id"])'] * 3)
        patched = patch_single_speaker_recipe(source)
        self.assertEqual(patched.count('speaker_id=batch.get("speaker_id")'), 3)
        with self.assertRaisesRegex(RuntimeError, 'Unexpected upstream'):
            patch_single_speaker_recipe('unrecognized recipe')

    def test_reproducible_small_train_only_pilot(self):
        data,report=load_and_audit(ROOT/'data/manifests')
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)/'inputs'
            prepare(data,report,out,['spk_0272','spk_0297'])
            with self.assertRaisesRegex(ValueError,'Verified preparation'):
                build_pilot(out,ROOT,TokenizerFixture())
            meta=json.loads((out/'experiment.json').read_text())
            meta['audio_verified']=True
            (out/'experiment.json').write_text(json.dumps(meta))
            plan=build_pilot(out,ROOT,TokenizerFixture())
            self.assertEqual(plan,build_pilot(out,ROOT,TokenizerFixture()))
            self.assertEqual(len(plan['partitions']['train']),128)
            self.assertEqual(len(plan['partitions']['dev']),8)
            self.assertEqual(plan['max_steps'],50)
            for rows in plan['partitions'].values():
                self.assertTrue(all(r['split']=='train' and r['speaker_id']=='spk_0272' for r in rows))
            self.assertFalse({r['audio_path'] for r in plan['partitions']['train']}
                             & {r['audio_path'] for r in plan['partitions']['dev']})
            full = build_full(out, ROOT, TokenizerFixture())
            self.assertEqual(len(full['partitions']['train']), 1859)
            self.assertEqual(len(full['partitions']['dev']), 98)
            self.assertEqual(full['max_steps'], 500)
            self.assertEqual(full['gradient_accumulation_steps'], 2)
            self.assertEqual(full, build_full(out, ROOT, TokenizerFixture()))
