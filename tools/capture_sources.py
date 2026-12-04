import os,sys,stat,pathlib,posixpath,time,json,gzip,base64,hashlib,tarfile,zipfile,io,collections

os.nice(15)
ROOTS=['/root/autodl-tmp','/root/ARBoids-six-paper','/root/ARBoids-stage-checkpoints',
 '/root/arboids-formal-20261005','/root/channel-evidence-20261005','/root/citf-native-formal-20261109',
 '/root/mhr-mappo-B','/tmp/arboids-128-active-data','/tmp/arboids-root-correction-development',
 '/tmp/citf-temporal-stat-hN7dKXiO','/tmp/temporal-portable-dSTacEV5']
LOOSE=['/root/mhr-deploy-de4c8a0eb2201122.tar.gz','/tmp/citf-fusion-capture-core.tar.gz',
 '/tmp/citf-live-role-core.tar.gz','/tmp/citf-live-role-final-core.tar.gz','/tmp/citf_propulsor_review_source.zip']
ENVROOTS=['/root/miniconda3','/root/mhr-runtime','/root/autodl-tmp/ARBoids/.venv',
 '/root/autodl-tmp/ARBoids/.vrx-venv','/root/autodl-tmp/ARBoids/.vrx-cuda-venv',
 '/root/autodl-tmp/usv_marine_monitoring/usv_marine_monitoring_base/.venv']
CACHEROOTS=['/root/autodl-tmp/citf-v2-unified-20261202/final_delivery/stage1/cache',
 '/root/autodl-tmp/citf-v2-unified-20261202/cache','/root/autodl-tmp/.autodl']
SKIPDIRS={'.git','__pycache__','.pytest_cache','.mypy_cache','.ruff_cache','node_modules'}
SOURCE_EXT={'.py','.pyi','.pyx','.pxd','.pxi','.c','.cc','.cpp','.cxx','.h','.hh','.hpp','.hxx',
 '.cu','.cuh','.f','.f90','.f95','.rs','.go','.java','.kt','.js','.mjs','.cjs','.ts','.tsx','.jsx',
 '.sh','.bash','.zsh','.fish','.ps1','.bat','.cmd','.m','.r','.jl','.lua','.sql','.ipynb',
 '.tex','.bib','.sty','.cls','.cmake','.xacro','.urdf','.sdf','.world','.msg','.srv','.action',
 '.xml','.xsd','.html','.css','.scss','.yaml','.yml','.toml','.cfg','.ini','.conf','.config',
 '.launch','.rviz','.params','.json','.md','.rst','.txt','.patch','.diff','.csv','.tsv',
 '.lock','.in','.proto','.gitattributes','.gitignore','.gitmodules','.dockerignore','.qrc','.dsv',
 '.dae','.stl','.obj','.mtl','.dds','.svg','.sha256','.sha1','.sum',
 '.glsl','.vert','.frag','.geom','.make','.rc','.env'}
SPECIAL={'makefile','cmakelists.txt','dockerfile','license','licence','copying','notice','readme',
 'pkg-info','manifest.in','requirements','setup.cfg','pipfile','environment','citation.cff',
 '.gitignore','.gitattributes','.gitmodules','.dockerignore'}
ARCHIVES=('.tar','.tar.gz','.tgz','.zip','.tar.xz','.tar.bz2')
PAYLOAD_LIMIT=95*2**20
out=gzip.GzipFile(fileobj=sys.stdout.buffer,mode='wb',compresslevel=4)
def emit(r):out.write((json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n').encode())
seen_blobs=set(); visited=set(); errors=[]; counts=collections.Counter(); excluded=collections.Counter()
def repo(path):
 return 'usv' if path.startswith('/root/autodl-tmp/usv_') or '/usv_' in path else 'arboids'
def emit_error(path,exc):
 e={'kind':'error','path':path,'error':str(exc)};errors.append(e);emit(e)
def excluded_path(path):
 for p in ENVROOTS+CACHEROOTS:
  if path==p or path.startswith(p+'/'):return 'environment_or_generated_cache'
 if any(v in SKIPDIRS for v in path.split('/')):return 'vcs_or_generated_cache'
 if any(v.startswith(('torchinductor','triton_cache')) for v in path.split('/')):return 'generated_compiler_cache'
 return None
def wanted(path):
 name=posixpath.basename(path);low=name.lower().rstrip('\r');ext=posixpath.splitext(low)[1]
 if low in {'.env','.netrc','.pypirc','credentials','id_rsa','id_ed25519'} or '/.ssh/' in path:return False
 if ext in SOURCE_EXT or low in SPECIAL or low.startswith(('requirements','dockerfile','license','launch_params_')):return True
 if low in {'.env.example','.env.template','.env.sample'}:return True
 if any(x in low for x in ['.py.','.json.','.yaml.','.yml.','.sh.','.md.']):return True
 if low=='recovery.sqlite' and '/cleanup_recovery_' in path:return True
 if ext=='.jsonl' and any(s in low for s in ['manifest','index','provenance','receipt','source']):return True
 if ext in {'.png','.jpg','.jpeg','.tif','.tiff','.bmp','.gif'} and any(s in path.split('/') for s in ['assets','.vrx-assets','meshes','textures','resources','urdf']):return True
 return False
def add_bytes(path,data,mode,origin='file',extra=None):
 sha=hashlib.sha256(data).hexdigest()
 if sha not in seen_blobs:
  emit({'kind':'blob','sha256':sha,'bytes':len(data),'data':base64.b64encode(data).decode()});seen_blobs.add(sha)
 row={'kind':'source','path':path,'repo':repo(path),'sha256':sha,'bytes':len(data),'mode':mode,'origin':origin}
 if extra:row.update(extra)
 emit(row);counts['source_entries']+=1;counts['source_logical_bytes']+=len(data)
def archive(path):
 try:
  s=os.stat(path); archive_sha=hashlib.sha256()
  with open(path,'rb') as f:
   for chunk in iter(lambda:f.read(1024*1024),b''):archive_sha.update(chunk)
  aid=archive_sha.hexdigest(); counts['archives']+=1; members=[]
  def consider(name,size,mode,typ,read,target=None):
   norm=posixpath.normpath(name)
   if norm.startswith('/') or norm=='..' or norm.startswith('../'):
    emit_error(path+'!'+name,'unsafe archive member path');return
   key=path+'!/'+norm
   reason=excluded_path('/'+norm)
   select=not reason and wanted('/'+norm)
   m={'name':norm,'bytes':size,'type':typ,'selected':select,'mode':mode}
   if target is not None:m['target']=target
   if typ=='f' and select:
    if size>PAYLOAD_LIMIT:emit_error(key,'source member exceeds Git payload limit');return
    data=read();m['sha256']=hashlib.sha256(data).hexdigest()
    add_bytes(key,data,mode,'archive_member',{'archive':path,'archive_sha256':aid,'member':norm,'repo':repo(path)})
   elif typ=='l' and select:
    emit({'kind':'archive_link','path':key,'archive':path,'member':norm,'target':target,'repo':repo(path)})
   members.append(m)
  if path.lower().endswith('.zip'):
   with zipfile.ZipFile(path) as z:
    for m in z.infolist():
     if m.is_dir():continue
     mode=m.external_attr>>16
     islink=stat.S_ISLNK(mode)
     if islink:consider(m.filename,m.file_size,mode,'l',None,z.read(m).decode(errors='replace'))
     else:consider(m.filename,m.file_size,mode or 0o644,'f',lambda m=m:z.read(m))
  else:
   with tarfile.open(path,'r:*') as t:
    for m in t:
     if m.isfile():consider(m.name,m.size,m.mode,'f',lambda m=m:t.extractfile(m).read())
     elif m.islnk():
      payload=t.extractfile(m).read()
      consider(m.name,len(payload),m.mode,'f',lambda payload=payload:payload)
      members[-1]['original_hardlink_target']=m.linkname
     elif m.issym():consider(m.name,0,m.mode,'l',None,m.linkname)
  emit({'kind':'archive','path':path,'repo':repo(path),'sha256':aid,'bytes':s.st_size,'mtime_ns':s.st_mtime_ns,'members':members})
 except Exception as exc:emit_error(path,exc)
def file(path):
 try:
  st=os.lstat(path);mode=st.st_mode
  if stat.S_ISLNK(mode):
   target=os.readlink(path)
   emit({'kind':'link','path':path,'target':target,'repo':repo(path),'mode':mode,'mtime_ns':st.st_mtime_ns})
   counts['links']+=1;return
  if not stat.S_ISREG(mode):return
  reason=excluded_path(path)
  if reason:excluded[reason]+=1;return
  if path.lower().endswith(ARCHIVES):archive(path);return
  selected=wanted(path)
  # Extensionless executable/text scripts and metadata are not silently dropped.
  if not selected and '.' not in posixpath.basename(path) and st.st_size<2*2**20:
   with open(path,'rb') as f:head=f.read(4096)
   selected=head.startswith(b'#!') or (b'\0' not in head and bool(head))
  if not selected:
   excluded[posixpath.splitext(path)[1] or '<no_extension>']+=1;return
  if st.st_size>PAYLOAD_LIMIT:emit_error(path,'source exceeds Git payload limit');return
  with open(path,'rb') as f:data=f.read()
  after=os.stat(path)
  stable=st.st_size==after.st_size and st.st_mtime_ns==after.st_mtime_ns and len(data)==st.st_size
  add_bytes(path,data,mode,extra={'mtime_ns':st.st_mtime_ns,'stable_during_read':stable,'dev':st.st_dev,'ino':st.st_ino,'nlink':st.st_nlink})
  if not stable:counts['changed_during_read']+=1
 except Exception as exc:emit_error(path,exc)
emit({'kind':'header','schema':'autodl-source-preservation-v1','time':time.time(),'hostname':os.uname().nodename,
 'roots':ROOTS,'loose':LOOSE,'excluded_environments':ENVROOTS,'excluded_caches':CACHEROOTS,
 'selection':'all recognized source/config/document text, all JSON/CSV, source assets, extensionless scripts; all archives inspected for source members; all non-environment symlinks recorded'})
for root in ROOTS:
 if not os.path.exists(root):continue
 stack=[root]
 while stack:
  path=stack.pop()
  if path in visited:continue
  visited.add(path)
  reason=excluded_path(path)
  if reason:
   emit({'kind':'excluded_root','path':path,'reason':reason});continue
  try:
   if os.path.islink(path):file(path)
   elif os.path.isdir(path):
    with os.scandir(path) as it:stack.extend(e.path for e in it)
   else:file(path)
  except OSError as exc:emit_error(path,exc)
for path in LOOSE:
 if os.path.isfile(path):file(path)
for p in pathlib.Path('/tmp').glob('launch_params_*'):
 if p.is_file():file(str(p))
for root in ENVROOTS:
 if not os.path.isdir(root):continue
 packages=[]
 for p in pathlib.Path(root).glob('lib/python*/site-packages/*.dist-info/METADATA'):
  try:
   name=version=None
   with p.open(errors='replace') as f:
    for line in f:
     if line.startswith('Name: '):name=line[6:].strip()
     if line.startswith('Version: '):version=line[9:].strip()
     if name and version:break
   if name and version:packages.append({'name':name,'version':version})
  except OSError:pass
 conda=[]
 for p in pathlib.Path(root).glob('conda-meta/*.json'):
  try:
   d=json.loads(p.read_text());conda.append({k:d.get(k) for k in ['name','version','build','subdir']})
  except Exception:pass
 cfg=pathlib.Path(root)/'pyvenv.cfg'
 emit({'kind':'environment','path':root,'packages':sorted(packages,key=lambda p:p['name'].lower()),'conda':conda,
       'pyvenv_cfg':cfg.read_text(errors='replace') if cfg.exists() else None})
emit({'kind':'end','time':time.time(),'counts':dict(counts),'unique_blobs':len(seen_blobs),'excluded_file_counts':dict(excluded),'errors':len(errors)})
out.close()
