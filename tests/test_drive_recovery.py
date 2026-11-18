import ast
import json
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from src.generation import pretrained_batch as batch
from src.generation.staged_acceptance import stage_and_accept, retry


class DriveRecoveryTests(unittest.TestCase):
    def test_local_staged_export_contains_reviewed_audio(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            remote=root/'remote'/'adapted_spk_0297_example'
            (remote/'audio').mkdir(parents=True)
            prompt={'clip_id':'clip_1','transcript':'example'}
            plan={'prompts':[prompt], 'speaker_id':'spk_0297', 'fine_tuned_on_project_data':True,'adaptation_checkpoint_sha256':'example_hash'}
            (remote/'plan.json').write_text(json.dumps(plan))
            audio=remote/'audio/clip_1.wav';audio.write_bytes(b'audio bytes')
            (remote/'clip_1.json').write_text(json.dumps(dict(prompt,audio_path='audio/clip_1.wav',sha256=batch.sha(audio))))
            (remote/'README.txt').write_text('source')
            (remote/'environment.json').write_text('{}')
            batch.write_csv(remote/'listening_review.csv',[{'clip_id':'clip_1','decision':'pending','comments':''}])
            functions={n:getattr(batch,n) for n in ('verified_record','read_csv','write_csv','publish','finalize')}
            stage_and_accept([{'folder':str(remote),'speaker':'spk_0297'}],functions,1,root/'stage')
            self.assertTrue((remote/'vits_spk_0297_adapted_accepted_train.zip').is_file())
            self.assertEqual(batch.read_csv(remote/'listening_review.csv')[0]['decision'],'accept')
            self.assertEqual(len(list(remote.glob('listening_review_before_accept_all_*.csv'))),1)

    def test_transient_io_failure_retries(self):
        calls=[]
        def operation():
            calls.append(1)
            if len(calls)<2:raise TimeoutError('temporary')
            return 'ok'
        with patch('src.generation.staged_acceptance.time.sleep'):
            self.assertEqual(retry(operation,'test'),'ok')
        self.assertEqual(len(calls),2)

    def test_third_preparation_resolves_folder_shortcut(self):
        source=Path('notebooks/generation_cells/colab_prepare_third_speaker.py').read_text()
        tree=ast.parse(source)
        definitions=ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef)],type_ignores=[])
        namespace={}
        exec(compile(definitions,'third_preparation_functions','exec'),namespace)
        namespace['list_api']=lambda query:[{'id':'shortcut','name':'cv_ur','mimeType':'application/vnd.google-apps.shortcut','shortcutDetails':{'targetId':'actual_folder'}}]
        self.assertEqual(namespace['resolve_api_folder']('cv_ur','root'),'actual_folder')
        self.assertEqual(namespace['escaped']("a'b"),"a\\'b")
