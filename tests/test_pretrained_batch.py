import tempfile
import unittest
import json
import zipfile
from pathlib import Path

from src.generation.pretrained_batch import build_plan, publish, read_csv, write_csv, finalize, sha
from src.generation.prepare import ROOT, text_key


class Tokenizer:
    unk_token_id = 99

    def __call__(self, text):
        return {'input_ids': [1, 2]}


class PretrainedBatchTests(unittest.TestCase):
    def test_handoff_omits_unreviewed_and_rejected_audio_and_detects_corruption(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            prompts = [dict(clip_id='clip_%s' % i, transcript='text %s' % i) for i in range(3)]
            (folder/'plan.json').write_text(json.dumps({'prompts': prompts}))
            (folder/'audio').mkdir()
            for prompt in prompts:
                audio = folder/'audio'/(prompt['clip_id']+'.wav')
                audio.write_bytes(b'example audio bytes')
                record = dict(prompt, audio_path='audio/'+audio.name, sha256=sha(audio), listener_review='pending')
                (folder/(prompt['clip_id']+'.json')).write_text(json.dumps(record))
            write_csv(folder/'listening_review.csv', [dict(clip_id=p['clip_id'], decision=d)
                      for p,d in zip(prompts, ['accept','reject','pending'])])
            (folder/'environment.json').write_text('{}')
            (folder/'README.txt').write_text('provenance')
            finalize(folder)
            with zipfile.ZipFile(folder/'vits_pretrained_accepted_train.zip') as z:
                self.assertEqual([n for n in z.namelist() if n.endswith('.wav')], ['audio/clip_0.wav'])
                self.assertIn('accepted', z.read('synthetic_train.csv').decode())
            (folder/'audio/clip_0.wav').write_bytes(b'corrupted')
            with self.assertRaisesRegex(ValueError, 'failed verification'):
                finalize(folder)

    def test_real_manifest_batch_excludes_heldout_text_and_labels_true_voice(self):
        manifests = ROOT / 'data/manifests'
        plan = build_plan(manifests, 500, Tokenizer())
        heldout = {text_key(r['transcript']) for split in ('val', 'test')
                   for r in read_csv(manifests / ('generation_' + split + '.csv'))}
        texts = [text_key(r['transcript']) for r in plan['prompts']]
        self.assertEqual(len(set(texts)), 500)
        self.assertFalse(set(texts) & heldout)
        self.assertTrue(all(r['text_source_split'] == 'train' for r in plan['prompts']))
        self.assertEqual(plan['speaker_id'], 'mms_urdu_pretrained_voice')
        self.assertFalse(plan['fine_tuned_on_project_data'])
        self.assertEqual(plan, build_plan(manifests, 500, Tokenizer()))

    def test_selection_deduplicates_and_rejects_unknown_tokens(self):
        class SelectiveTokenizer(Tokenizer):
            def __call__(self, text):
                return {'input_ids': [99] if text == 'unknown' else [1]}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fields = ['audio_path', 'speaker_id', 'transcript', 'split']
            train = [dict(audio_path=str(i), speaker_id='source', transcript=t, split='train')
                     for i, t in enumerate(['held out', 'unknown', 'valid text', 'valid   text'])]
            write_csv(root/'generation_train.csv', train)
            write_csv(root/'generation_val.csv', [dict(audio_path='val', speaker_id='other', transcript='held out', split='val')])
            write_csv(root/'generation_test.csv', [], fields)
            plan = build_plan(root, 1, SelectiveTokenizer())
            self.assertEqual(plan['prompts'][0]['transcript'], 'valid text')
            with self.assertRaisesRegex(ValueError, 'Only 1 eligible'):
                build_plan(root, 2, SelectiveTokenizer())

    def test_verified_publish_replaces_completed_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, dest = root/'source', root/'remote'/'dest'
            source.write_bytes(b'complete new contents')
            publish(source, dest)
            self.assertEqual(dest.read_bytes(), source.read_bytes())
            self.assertFalse(dest.with_name('dest.partial').exists())
