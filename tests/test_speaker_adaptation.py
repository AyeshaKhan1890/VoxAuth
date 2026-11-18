import ast
import unittest
from src.generation.speaker_adaptation import build_worker


class SpeakerAdaptationTests(unittest.TestCase):
    def test_each_target_has_isolated_outputs_and_preserved_text_encoder(self):
        for speaker in ('spk_0272', 'spk_0297'):
            source = build_worker(speaker)
            ast.parse(source)
            self.assertIn('mms_adaptation_' + speaker + '_frozen_text', source)
            self.assertIn("inputs/'" + speaker + "'", source)
            self.assertIn("'learning_rate':5e-6", source)
            self.assertIn("'integration_revision':4", source)
            self.assertIn('model.text_encoder.requires_grad_(False)', source)
            self.assertNotIn('    verify_pilot_weights(args.run_root)', source)
            self.assertIn("'speaker_similarity':'not_yet_evaluated'", source)
            self.assertIn("'model_name_or_path':str(base)", source)
        with self.assertRaises(ValueError):
            build_worker('test_speaker')
