"""Safety properties for generation inputs; run with unittest or pytest."""
import copy
import hashlib
import json
import tempfile
import unittest
import wave
from pathlib import Path

from src.generation.prepare import ROOT, check_audio, load_and_audit, partition_speaker, prepare, safe_relative, text_key


class GenerationPreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.report = load_and_audit(ROOT / "data/manifests")

    def test_sources_are_unchanged_and_exports_are_train_only(self):
        manifest_dir = ROOT / "data/manifests"
        before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in manifest_dir.glob('*.csv')}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "experiment"
            result = prepare(self.data, self.report, out, ["spk_0272", "spk_0297"])
            self.assertFalse(result["audio_verified"])
            for speaker in ("spk_0272", "spk_0297"):
                rows = {}
                for part in ("train", "dev"):
                    rows[part] = [json.loads(line) for line in (out / speaker / f"{part}.jsonl").read_text().splitlines()]
                    self.assertTrue(all(r["split"] == "train" and r["speaker_id"] == speaker for r in rows[part]))
                self.assertFalse({r['audio_path'] for r in rows['train']} & {r['audio_path'] for r in rows['dev']})
                self.assertFalse({text_key(r['transcript']) for r in rows['train']}
                                 & {text_key(r['transcript']) for r in rows['dev']})
                self.assertEqual(len(rows['train']) + len(rows['dev']),
                                 sum(r['speaker_id'] == speaker for r in self.data['train']))
            prompts = [json.loads(line) for line in (out / 'quality_prompts_val.jsonl').read_text().splitlines()]
            train_text = {text_key(r['transcript']) for r in self.data['train']}
            self.assertTrue(all(text_key(r['transcript']) not in train_text for r in prompts))
            self.assertTrue(all(r['text_source_split'] == 'val' for r in prompts))
            with self.assertRaises(ValueError):
                prepare(self.data, self.report, out, ["spk_0272"])
        after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in manifest_dir.glob('*.csv')}
        self.assertEqual(before, after)

    def test_rejects_validation_speaker(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                prepare(self.data, self.report, Path(tmp)/'out', [self.data['val'][0]['speaker_id']])

    def test_reproducible_grouped_partition(self):
        rows = [{'transcript': s} for s in ('الف', 'الف', 'ب', 'ج', 'د')]
        a, b = partition_speaker(rows, 42, .25)
        c, d = partition_speaker(list(reversed(rows)), 42, .25)
        self.assertEqual({r['transcript'] for r in a}, {r['transcript'] for r in c})
        self.assertEqual({r['transcript'] for r in b}, {r['transcript'] for r in d})
        self.assertFalse({r['transcript'] for r in a} & {r['transcript'] for r in b})

    def test_rejects_path_traversal(self):
        for path in ('../secret.wav', '/tmp/secret.wav', 'C:/audio.wav', 'processed/../../secret.wav', 'a\\b.wav'):
            with self.subTest(path=path), self.assertRaises(ValueError):
                safe_relative(path)

    def test_audio_check_fails_missing_or_wrong_sample_rate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [{'audio_path': 'clip.wav', 'duration': '1.0'}]
            with self.assertRaises(ValueError):
                check_audio(rows, root)
            with wave.open(str(root/'clip.wav'), 'wb') as f:
                f.setnchannels(1)
                f.setsampwidth(2)
                f.setframerate(16000)
                f.writeframes(b'\0\0' * 16000)
            check_audio(rows, root)
            bad = copy.deepcopy(rows)
            bad[0]['duration'] = '2.0'
            with self.assertRaises(ValueError):
                check_audio(bad, root)


if __name__ == '__main__':
    unittest.main()
