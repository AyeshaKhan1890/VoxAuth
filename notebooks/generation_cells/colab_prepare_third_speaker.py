# Run AFTER the existing persistent preparation cell. Adds only spk_0414 audio.
from pathlib import Path
import csv, hashlib, json, shutil, subprocess, sys, tempfile, time, wave, zipfile

if 'RUN_ROOT' not in globals() or 'OUTPUT' not in globals():
    raise RuntimeError('Restore existing persistent preparation first.')
RUN_ROOT = Path(RUN_ROOT)
REPO = Path('/content/VoxAuth')
DATA_ROOT = Path('/content/voxauth_data')
SOURCE_CLIPS = Path('/content/drive/MyDrive/cv_ur/clips')
# API mode avoids mounted-Drive reads from the very large shared clips folder.
SOURCE_MODE = 'api'  # Use 'mount' only if API access is unavailable.
SOURCE_CLIPS_FOLDER_ID = ''  # Usually resolved automatically through MyDrive/cv_ur.
SPEAKERS_THREE = ('spk_0272', 'spk_0297', 'spk_0414')
with (REPO/'data/manifests/generation_train.csv').open(encoding='utf-8',newline='') as f:
    rows = sorted([r for r in csv.DictReader(f) if r['speaker_id']=='spk_0414'],key=lambda r:r['audio_path'])
if len(rows)!=1952 or any(r['split']!='train' for r in rows):
    raise RuntimeError('Third-speaker source manifest changed; review selection.')
for r in rows:
    p=Path(r['audio_path'])
    if p.is_absolute() or '..' in p.parts or p.parts[:3]!=('processed','cv_ur','clips'):
        raise ValueError('Unexpected audio path')
fingerprint=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()[:16]
cache=RUN_ROOT/'extra_speakers'/'spk_0414'/fingerprint/'audio_chunks'

def valid(path,duration):
    try:
        with wave.open(str(path),'rb') as w:
            n=w.getnframes()
            return w.getnchannels()==1 and w.getsampwidth()==2 and w.getframerate()==16000 and abs(n/16000-float(duration))<=0.15 and len(w.readframes(n))==n*2
    except (OSError,wave.Error,EOFError):
        return False

def checksum(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def retry_drive(operation,label):
    for attempt in range(5):
        try:return operation()
        except OSError as exc:
            if attempt==4:
                raise RuntimeError('Drive access failed at '+label+'. Local audio and completed chunks remain; rerun this cell. Last error: '+str(exc)) from exc
            delay=min(2**(attempt+1),16)
            print('Drive retry %s/5: %s: %s'%(attempt+1,label,exc),flush=True)
            time.sleep(delay)

def upload(source,dest):
    part=dest.with_name(dest.name+'.partial')
    expected=checksum(source)
    def transfer():
        shutil.copyfile(source,part)
        if expected!=checksum(part):raise OSError('Drive backup failed verification')
        part.replace(dest)
    print('DRIVE UPLOAD START:',dest.name,flush=True)
    retry_drive(transfer,'upload '+dest.name)
    print('DRIVE UPLOAD VERIFIED:',dest.name,flush=True)

api_service=None
api_folder=None
api_files={}

def escaped(value):
    return value.replace('\\','\\\\').replace("'", "\\'")

def list_api(query):
    found=[]
    token=None
    while True:
        result=api_service.files().list(q=query,pageSize=1000,pageToken=token,
            fields='nextPageToken,files(id,name,mimeType,shortcutDetails)',
            supportsAllDrives=True,includeItemsFromAllDrives=True).execute(num_retries=5)
        found.extend(result.get('files',[]))
        token=result.get('nextPageToken')
        if not token:return found

def resolve_api_folder(name,parent):
    found=list_api("'"+escaped(parent)+"' in parents and trashed=false and name='"+escaped(name)+"'")
    found=[f for f in found if f['mimeType'] in ('application/vnd.google-apps.folder','application/vnd.google-apps.shortcut')]
    if len(found)!=1:
        raise RuntimeError('Could not uniquely find '+name+' in the authenticated Drive. Set SOURCE_CLIPS_FOLDER_ID to the actual clips folder ID, or check the authenticated account.')
    return found[0].get('shortcutDetails',{}).get('targetId',found[0]['id'])

def initialize_api():
    global api_service,api_folder
    if api_service is not None:return
    from google.colab import auth
    import google.auth
    from googleapiclient.discovery import build
    auth.authenticate_user()
    credentials,_=google.auth.default()
    api_service=build('drive','v3',credentials=credentials,cache_discovery=False)
    account=api_service.about().get(fields='user(emailAddress)').execute(num_retries=5)
    print('Audio download API account:',account['user']['emailAddress'],flush=True)
    api_folder=SOURCE_CLIPS_FOLDER_ID or resolve_api_folder('clips',resolve_api_folder('cv_ur','root'))
    print('Audio API folder:',api_folder,flush=True)

def index_api_chunk(chunk):
    initialize_api()
    names=[Path(r['audio_path']).name for r in chunk if not valid(DATA_ROOT/r['audio_path'],r['duration'])]
    for offset in range(0,len(names),25):
        group=names[offset:offset+25]
        query="'"+escaped(api_folder)+"' in parents and trashed=false and ("+' or '.join("name='"+escaped(n)+"'" for n in group)+')'
        for item in list_api(query):
            if item['name'] in api_files and api_files[item['name']]!=item['id']:
                raise ValueError('Duplicate source audio filename: '+item['name'])
            api_files[item['name']]=item['id']
    missing=[n for n in names if n not in api_files]
    if missing:raise FileNotFoundError('Missing source audio in API folder: '+missing[0])

def download_source(name,part):
    if SOURCE_MODE=='mount':
        retry_drive(lambda:shutil.copyfile(SOURCE_CLIPS/name,part),'source audio '+name)
        return
    from googleapiclient.http import MediaIoBaseDownload
    request=api_service.files().get_media(fileId=api_files[name],supportsAllDrives=True)
    with part.open('wb') as stream:
        downloader=MediaIoBaseDownload(stream,request,chunksize=1024*1024)
        done=False
        while not done:
            _,done=downloader.next_chunk(num_retries=5)

retry_drive(lambda:cache.mkdir(parents=True,exist_ok=True),'create third-speaker cache')
print('Third-speaker source mode:',SOURCE_MODE,flush=True)
for start in range(0,len(rows),100):
    chunk=rows[start:start+100]
    saved=cache/('chunk_%04d.zip'%(start//100))
    local=Path('/content')/('voxauth_third_chunk_%04d.zip'%(start//100))
    print('Starting third-speaker chunk %s/20'%(start//100+1),flush=True)
    saved_exists=retry_drive(lambda:saved.exists(),'check '+saved.name)
    if not all(valid(DATA_ROOT/r['audio_path'],r['duration']) for r in chunk) and saved_exists:
        retry_drive(lambda:shutil.copyfile(saved,local),'restore '+saved.name)
        with zipfile.ZipFile(local) as z:
            names={r['audio_path'] for r in chunk}
            if set(z.namelist())!=names or len(z.namelist())!=len(names) or z.testzip() is not None:
                raise ValueError('Third-speaker cached ZIP failed verification')
            z.extractall(DATA_ROOT)
    if SOURCE_MODE=='api' and any(not valid(DATA_ROOT/r['audio_path'],r['duration']) for r in chunk):
        print('Indexing missing source filenames through Drive API...',flush=True)
        index_api_chunk(chunk)
    for position,r in enumerate(chunk,1):
        dest=DATA_ROOT/r['audio_path']
        if valid(dest,r['duration']):continue
        dest.parent.mkdir(parents=True,exist_ok=True)
        part=dest.with_name(dest.name+'.partial')
        for attempt in range(5):
            try:
                print('Downloading clip %s/%s: %s'%(start+position,len(rows),dest.name),flush=True)
                download_source(dest.name,part)
                if not valid(part,r['duration']):raise OSError('Invalid or incomplete WAV')
                part.replace(dest)
                break
            except OSError:
                if attempt==4:raise
                time.sleep(2*(attempt+1))
    if not all(valid(DATA_ROOT/r['audio_path'],r['duration']) for r in chunk):
        raise ValueError('Third-speaker audio verification failed')
    if not saved_exists:
        with zipfile.ZipFile(local,'w',zipfile.ZIP_STORED) as z:
            for r in chunk:z.write(DATA_ROOT/r['audio_path'],r['audio_path'])
        upload(local,saved)
    local.unlink(missing_ok=True)
    print('Third speaker saved/verified: %s/%s'%(min(start+100,len(rows)),len(rows)),flush=True)
# New prepared inputs include all three speakers. Existing Drive experiment is preserved.
OUTPUT_THREE=Path(tempfile.mkdtemp(prefix='voxauth_three_inputs_',dir='/content'))/'pilot'
subprocess.run([sys.executable,'-m','src.generation.prepare','prepare','--data-root',str(DATA_ROOT),
                '--output',str(OUTPUT_THREE),'--speakers',*SPEAKERS_THREE],cwd=REPO,check=True)
with tempfile.TemporaryDirectory() as temp:
    local=Path(temp)/'prepared_inputs_three.zip'
    with zipfile.ZipFile(local,'w',zipfile.ZIP_STORED) as z:
        for p in sorted(OUTPUT_THREE.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(OUTPUT_THREE))
    upload(local,RUN_ROOT/'prepared_inputs_three.zip')
print('THREE-SPEAKER INPUTS READY:', OUTPUT_THREE)
print('Original OUTPUT and RUN_ROOT preserved. New third-speaker training cell uses OUTPUT_THREE.')
