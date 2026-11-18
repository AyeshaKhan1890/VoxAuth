from src.generation.tacotron_detector_bundle import read_manifest,lines,select_prompts,GROUPS,VOICE
import pytest


def test_manifests_have_exact_requested_columns_and_case_sensitive_names():
    rows=[dict(speaker_ID='01',file_name_without_extension='real_01_ABC',generator='real',label='bonafide'),dict(speaker_ID='01',file_name_without_extension='tacotron_01_xyz',generator='tacotron',label='spoof')]
    plain=lines(rows);mixed=lines(rows,True)
    assert plain=='01 real_01_ABC bonafide\n01 tacotron_01_xyz spoof\n'
    assert mixed=='01 real_01_ABC real bonafide\n01 tacotron_01_xyz tacotron spoof\n'
    assert read_manifest(mixed,True)==rows
    assert read_manifest(plain,False,'tacotron')==rows
    with pytest.raises(ValueError):read_manifest(mixed+mixed,True)


def test_three_groups_keep_one_voice_and_never_claim_three_imitated_people():
    real=[]
    for group in GROUPS:
        for i in range(30):
            suffix=''.join('ا' if x=='0' else 'ب' for x in format(i,'05b'))
            real.append(dict(speaker_ID=group,file_name_without_extension='real_'+group+'_'+suffix,transcript='یہ ایک عام اردو جملہ ہے '+suffix))
    forbidden={real[0]['transcript']}
    rows=select_prompts(real,forbidden,20)
    assert len(rows)==60
    assert {r['speaker_ID'] for r in rows}==set(GROUPS)
    assert {r['actual_synthetic_voice'] for r in rows}=={VOICE}
    assert {r['imitated_speaker_id'] for r in rows}=={''}
    assert not {r['transcript'] for r in rows}&forbidden
    assert len({r['file_name_without_extension'] for r in rows})==60


def test_exact_selection_refuses_short_counts_or_duplicate_audio_padding():
    from src.generation.tacotron_detector_bundle import exact_generated
    rows=[dict(speaker_ID=g,status='generated',file_name_without_extension=g+'_'+str(i),audio_sha256=g+'hash'+str(i)) for g in GROUPS for i in range(3)]
    assert len(exact_generated(rows,2))==6
    with pytest.raises(ValueError,match='Insufficient'):exact_generated(rows,4)
    rows[-2]['audio_sha256']=rows[0]['audio_sha256']
    with pytest.raises(ValueError,match='Duplicate generated audio'):exact_generated(rows,2)


def test_replacement_sentences_exclude_heldout_and_unsupported_text_and_seeds_vary():
    from src.generation.tacotron_detector_bundle import replacement_pool,topup_prompt
    rows=[]
    for g,speaker in GROUPS.items():
        for text in ['یہ عام اردو متن ہے','یہ محفوظ اردو متن ہے','متن 123']:
            rows.append(dict(speaker_id=speaker,split='train',transcript=text))
    pools=replacement_pool(rows,{'یہ محفوظ اردو متن ہے'})
    assert all(texts==['یہ عام اردو متن ہے'] for texts in pools.values())
    first=topup_prompt('01',pools['01'][0],0);second=topup_prompt('01',pools['01'][0],1)
    assert first['seed']!=second['seed']
    assert first['file_name_without_extension']!=second['file_name_without_extension']
    assert first['actual_synthetic_voice']==second['actual_synthetic_voice']==VOICE
