# Record the user's explicit bulk acceptance, then extract the three dataset folders.
# No training/generation. Original ZIP stays unchanged. Rerun to resume extraction.
from pathlib import Path
from datetime import datetime, timezone
import csv, hashlib, io, json, os, shutil, tempfile, zipfile
from google.colab import drive

drive.mount('/content/drive')
RUN_ROOT=Path('/content/drive/MyDrive/VoxAuth_generation/pilot_e8b3a419403acad1')
SOURCE_ZIP='' # Optional: paste the full detection_datasets_exact.zip path here.
if SOURCE_ZIP:
    source=Path(SOURCE_ZIP)
else:
    matches=sorted((RUN_ROOT/'detector_handoff').glob('three_groups_*/detection_datasets_exact.zip'))
    if len(matches)!=1:
        print('Exact-count ZIPs found:')
        for path in matches:print(path)
        raise RuntimeError('Set SOURCE_ZIP to the completed exact-count ZIP you want to accept.')
    source=matches[0]
if not source.is_file():raise FileNotFoundError(str(source))
local=Path(tempfile.mkdtemp(prefix='voxauth_accept_extract_',dir='/content'))
input_zip=local/'source.zip';shutil.copyfile(source,input_zip)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def csv_text(rows,fields):
    stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    return stream.getvalue()
source_sha=sha(input_zip)
acceptance_path=source.parent/'bulk_acceptance.json'
if acceptance_path.is_file():
    acceptance=json.loads(acceptance_path.read_text())
    if acceptance['source_zip_sha256']!=source_sha:raise RuntimeError('Source ZIP changed since acceptance; choose the intended source explicitly.')
else:
    acceptance=dict(source_zip=str(source),source_zip_sha256=source_sha,
        accepted_at_utc=datetime.now(timezone.utc).isoformat(),decision='accept_all',
        authority='explicit_user_instruction_in_conversation',
        quality_verification='user_bulk_acceptance_NOT_independent_pronunciation_or_speaker_identity_verification',
        tacotron_actual_distinct_voices=1,speaker_ID_semantics='dataset_groups_for_Tacotron_not_three_cloned_people')
with zipfile.ZipFile(input_zip) as z:
    names=z.namelist()
    if len(names)!=len(set(names)) or any(Path(n).is_absolute() or '..' in Path(n).parts or '\\' in n for n in names):raise RuntimeError('Unsafe ZIP members.')
    if z.testzip() is not None:raise RuntimeError('ZIP integrity check failed.')
    counts={}
    for dataset,mixed in [('vits_dataset',False),('tacotron_dataset',False),('mix_dataset',True)]:
        rows=[line.split() for line in z.read(dataset+'/manifest.txt').decode('utf-8').splitlines() if line.strip()]
        if any(len(r)!=(4 if mixed else 3) for r in rows):raise RuntimeError('Invalid manifest format in '+dataset)
        stems=[r[1] for r in rows]
        if len(stems)!=len(set(stems)):raise RuntimeError('Duplicate filenames in '+dataset)
        expected={dataset+'/flac/'+stem+'.flac' for stem in stems}
        actual={name for name in names if name.startswith(dataset+'/flac/') and not name.endswith('/')}
        if actual!=expected:raise RuntimeError('Manifest/audio mismatch in '+dataset)
        group_counts={}
        for group in ('01','02','03'):
            spoof=sum(r[0]==group and r[-1]=='spoof' for r in rows)
            real=sum(r[0]==group and r[-1]=='bonafide' for r in rows)
            if spoof!=(1000 if mixed else 500) or real<1:raise RuntimeError('Unexpected real/fake count in '+dataset+' group '+group)
            group_counts[group]=dict(bonafide=real,spoof=spoof)
        counts[dataset]=group_counts
    acceptance['counts']=counts
    acceptance_path.write_text(json.dumps(acceptance,ensure_ascii=False,indent=2))
    output=local/'detection_datasets_exact_accepted.zip'
    with zipfile.ZipFile(output,'w',zipfile.ZIP_STORED) as dest:
        for name in names:
            if name.endswith('/'):continue
            content=z.read(name)
            if name.endswith('listening_review.csv'):
                reader=csv.DictReader(io.StringIO(content.decode('utf-8-sig')))
                fields=list(reader.fieldnames or []);review_rows=list(reader)
                for field in ('decision','acceptance_basis'):
                    if field not in fields:fields.append(field)
                for row in review_rows:
                    row['decision']='accept'
                    row['acceptance_basis']='explicit_user_bulk_acceptance; independent_quality_verification_not_performed'
                    # Existing word-level assessments are preserved, never invented.
                content=csv_text(review_rows,fields).encode('utf-8')
            elif name.endswith('/metadata.csv'):
                reader=csv.DictReader(io.StringIO(content.decode('utf-8-sig')))
                fields=list(reader.fieldnames or []);metadata=list(reader)
                for field in ('handoff_acceptance','acceptance_basis'):
                    if field not in fields:fields.append(field)
                for row in metadata:
                    row['handoff_acceptance']='accepted_by_user'
                    row['acceptance_basis']='explicit_bulk_instruction'
                    if row.get('generator')=='tacotron':row['pronunciation_review']='accepted_by_user_bulk_NOT_independently_verified'
                if any('pronunciation_review' in r for r in metadata) and 'pronunciation_review' not in fields:fields.append('pronunciation_review')
                content=csv_text(metadata,fields).encode('utf-8')
            elif name.endswith('README.txt'):
                text=content.decode('utf-8')
                text=text.replace('Generated Tacotron clips are pending pronunciation review','Tacotron clips were accepted by the user in bulk; independent pronunciation verification was not performed')
                text+='\nHANDOFF STATUS: all included audio accepted by explicit user instruction. This does not establish perfect transcripts, intelligibility, or three distinct Tacotron voices. See bulk_acceptance.json.\n'
                content=text.encode('utf-8')
            elif name=='bundle_plan.json':
                plan=json.loads(content);plan['review_status']='accepted_by_user_bulk';plan['independent_quality_verification']=False
                content=json.dumps(plan,ensure_ascii=False,indent=2).encode('utf-8')
            info=zipfile.ZipInfo(name,date_time=z.getinfo(name).date_time)
            info.compress_type=zipfile.ZIP_STORED
            dest.writestr(info,content)
        dest.writestr(zipfile.ZipInfo('bulk_acceptance.json',date_time=(2026,1,1,0,0,0)),json.dumps(acceptance,ensure_ascii=False,indent=2))
accepted=source.parent/output.name
if not accepted.is_file() or sha(accepted)!=sha(output):
    partial=accepted.with_name(accepted.name+'.partial');shutil.copyfile(output,partial)
    if sha(partial)!=sha(output):raise RuntimeError('Accepted ZIP upload failed verification.')
    partial.replace(accepted)
acceptance_path.write_text(json.dumps(acceptance,ensure_ascii=False,indent=2))
print('ACCEPTED ZIP:',accepted,flush=True)
# Only this new folder receives extracted files. Original data and ZIPs are untouched.
extracted=source.parent/'extracted_accepted'
with zipfile.ZipFile(output) as archive:
    members=[n for n in archive.namelist() if not n.endswith('/')]
    copied=reused=0
    for i,name in enumerate(members,1):
        content=archive.read(name);target=extracted/name;target.parent.mkdir(parents=True,exist_ok=True)
        if target.is_file() and target.stat().st_size==len(content) and sha(target)==hashlib.sha256(content).hexdigest():
            reused+=1
        else:
            partial=target.with_name(target.name+'.partial');partial.write_bytes(content)
            if sha(partial)!=hashlib.sha256(content).hexdigest():raise RuntimeError('Extracted-file verification failed: '+name)
            partial.replace(target);copied+=1
        if i%100==0 or i==len(members):print('Extracted/verified',i,'/',len(members),'| copied',copied,'| reused',reused,flush=True)
print('EXTRACTED THREE-DATASET FOLDER:',extracted)
print(json.dumps(counts,indent=2))
print('Share the extracted_accepted folder, including README and metadata. No model training or generation was repeated.')
