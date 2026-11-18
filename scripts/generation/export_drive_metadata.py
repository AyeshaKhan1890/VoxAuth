"""Export small Drive summaries for review before adding them to Git; no audio/weights."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

KEEP_KEYS={
    'version','status','purpose','seed','learning_rate','batch_size','model_id',
    'revision','source_tts','vocoder','source_language_step','effective_total_steps',
    'additional_update_budget','encoder_trainable','quality_status',
    'checkpoint_sha256','source_weights_sha256','source_manifest_sha256',
    'same_synthetic_voice_in_all_groups','speaker_ID_is_dataset_group','voice',
    'review_status','independent_quality_verification','counts','decision',
    'quality_verification','tacotron_actual_distinct_voices','speaker_ID_semantics',
}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=Path('/content/drive_metadata_snapshot.zip'))
    args=parser.parse_args()
    candidates=[]
    for pattern in [
        'environment/*environment.json',
        'tacotron2_full_corpus_continuation/*/probe_plan.json',
        'tacotron2_full_corpus_continuation/*/probe_result.json',
        'detector_handoff/three_groups_*/bulk_acceptance.json',
        'detector_handoff/three_groups_*/bundle_plan.json',
    ]:candidates.extend(args.run_root.glob(pattern))
    if not candidates:raise FileNotFoundError('No small metadata summaries found; check the mounted Drive root.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(args.output,'w',zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(set(candidates)):
            if path.stat().st_size>16*1024**2:raise ValueError('Unexpectedly large metadata file: '+path.name)
            raw=path.read_bytes();data=json.loads(raw)
            clean={k:v for k,v in data.items() if k in KEEP_KEYS}
            if 'partitions' in data:clean['partition_counts']={k:len(v) for k,v in data['partitions'].items()}
            if 'prompts' in data:clean['prompt_count']=len(data['prompts'])
            clean['source_metadata_sha256']=hashlib.sha256(raw).hexdigest()
            archive.writestr(path.relative_to(args.run_root).as_posix(),json.dumps(clean,ensure_ascii=False,indent=2))
    print(args.output)
    print('Review these small summaries before copying to results/generation/drive_metadata/. No audio, weights, tokens, or full transcripts were exported.')


if __name__=='__main__':main()
