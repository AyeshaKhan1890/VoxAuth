"""Build an isolated speaker-adaptation experiment from the verified MMS recipe."""
from pathlib import Path


def build_worker(speaker):
    if speaker not in ('spk_0272', 'spk_0297', 'spk_0414'):
        raise ValueError('Use a selected training speaker')
    source = Path(__file__).with_name('mms_finetune.py').read_text()
    source = source.replace('    verify_pilot_weights(args.run_root)\n', '')
    source = source.replace('spk_0272', speaker)
    source = source.replace('mms_finetune_' + speaker + '_full', 'mms_adaptation_' + speaker + '_frozen_text')
    source = source.replace("'learning_rate':0.00001,'integration_revision':3", "'learning_rate':0.000005,'integration_revision':4,'frozen_modules':['text_encoder']")
    source = source.replace("'learning_rate':1e-5", "'learning_rate':5e-6")
    source = source.replace('MMS_full_partition_initial_500_updates_not_final_quality_claim', 'speaker_adaptation_frozen_text_500_update_experiment_quality_and_identity_unverified')
    anchor = "    script=recipe/'run_vits_finetuning_voxauth.py'"
    insertion = '''    optimizer_anchor = '    gen_optimizer = torch.optim.AdamW('
    if patched.count(optimizer_anchor) != 1:
        raise RuntimeError('Unexpected generator optimizer site')
    freeze = "    model.text_encoder.requires_grad_(False)\\n    print('ADAPTATION: text encoder frozen; remaining generator modules trainable', flush=True)\\n"
    patched = patched.replace(optimizer_anchor, freeze + optimizer_anchor)
'''
    if source.count(anchor) != 1:
        raise RuntimeError('Unexpected worker script site')
    source = source.replace(anchor, insertion + anchor)
    source = source.replace("'source_model':'facebook/mms-tts-urd-script_arabic'", "'target_speaker':'" + speaker + "','speaker_similarity':'not_yet_evaluated','source_model':'facebook/mms-tts-urd-script_arabic'")
    source = source.replace('MMS_FULL_BLOCK_COMPLETE_QUALITY_REVIEW_PENDING', 'MMS_ADAPTATION_BLOCK_COMPLETE_CLARITY_AND_VOICE_REVIEW_PENDING')
    return source
