import ast
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from src.generation.pretrained_batch import unpack_adapted
from src.generation.speaker_adaptation import build_worker
from src.generation.prepare import ROOT, load_and_audit, prepare


class AdaptedBatchTests(unittest.TestCase):
    def test_checkpoint_identity_and_zip_paths_checked_before_loading(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'full_complete.json').write_text(json.dumps({'target_speaker':'spk_0297', 'status':'MMS_ADAPTATION_BLOCK_COMPLETE_CLARITY_AND_VOICE_REVIEW_PENDING'}))
            (root/'full_plan.json').write_text(json.dumps({'partitions':{'train':[{'speaker_id':'spk_0297','split':'train'}]}}))
            archive=root/'finetuned_inference.zip'
            with zipfile.ZipFile(archive,'w') as z:z.writestr('config.json','{}')
            path,digest=unpack_adapted(archive,'spk_0297',root/'cache')
            self.assertEqual(len(digest),64)
            self.assertTrue((Path(path)/'config.json').exists())
            with self.assertRaisesRegex(ValueError,'metadata'):
                unpack_adapted(archive,'spk_0272',root/'cache')
            with zipfile.ZipFile(archive,'w') as z:z.writestr('../unsafe','invalid')
            with self.assertRaisesRegex(ValueError,'Unsafe'):
                unpack_adapted(archive,'spk_0297',root/'cache')

    def test_third_speaker_recipe_reads_only_that_speakers_training_partitions(self):
        class Tokenizer:
            unk_token_id=None
            def __call__(self,text):return {'input_ids':[1,2,3]}
        source=build_worker('spk_0414')
        ast.parse(source)
        namespace={'__name__':'test_worker'}
        exec(compile(source,'third_worker','exec'),namespace)
        data,audit=load_and_audit(ROOT/'data/manifests')
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)/'inputs'
            prepare(data,audit,out,['spk_0272','spk_0297','spk_0414'])
            meta=json.loads((out/'experiment.json').read_text())
            meta['audio_verified']=True
            (out/'experiment.json').write_text(json.dumps(meta))
            plan=namespace['build_full'](out,ROOT,Tokenizer())
            self.assertTrue(all(r['speaker_id']=='spk_0414' and r['split']=='train'
                                for rows in plan['partitions'].values() for r in rows))
            self.assertEqual(sum(map(len,plan['partitions'].values())),1952)
            self.assertEqual(plan['frozen_modules'],['text_encoder'])
