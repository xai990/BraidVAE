"""Run one isolated, network-disabled reproduction; never overwrite a run."""
from pathlib import Path
import argparse, csv, datetime, hashlib, json, subprocess, sys, time
W=Path(__file__).resolve().parent
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('workflow',choices=['python','r','informer'],nargs='?',default='python')
ap.add_argument('--run-name',default='run_01')
ap.add_argument('--counts',type=Path,help='Directory containing the three original RSEM expected-count files; required for R.')
ap.add_argument('--docker',default='docker',help='Docker executable (defaults to the active Docker context).')
a=ap.parse_args()
if not a.run_name.replace('_','').replace('-','').isalnum():ap.error('Use letters, digits, underscores or hyphens for --run-name.')
out=W/'runs'/a.workflow/a.run_name
if out.exists() and any(out.iterdir()):ap.error(f'Refusing to overwrite {out}')
if a.workflow=='r' and (a.counts is None or not a.counts.is_dir()):ap.error('--counts must be an existing directory for R.')
raw_checks={}
if a.workflow=='r':
 for row in csv.DictReader((W/'r/package/required_raw_inputs.csv').open()):
  path=a.counts/row['filename']
  if not path.is_file():ap.error(f'Missing required raw input: {path}')
  h=hashlib.sha256()
  with path.open('rb') as f:
   for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
  if h.hexdigest()!=row['sha256']:ap.error(f'Raw input differs from the verified source: {path}')
  raw_checks[path.name]=h.hexdigest()
out.mkdir(parents=True,exist_ok=True)
docker=[a.docker]
tag={'python':'braid-python:ridge-1se','informer':'braid-python:frozen-latent-20261206','r':'braid-deseq2:curated1123-20261206'}[a.workflow]
image=json.loads(subprocess.check_output(docker+['image','inspect',tag]))[0]
cmd=docker+['run','--rm','--platform','linux/arm64','--network','none','--read-only',
 '--tmpfs','/tmp:rw,exec,size=1g','--cap-drop','ALL','--security-opt','no-new-privileges',
 '-v',f'{out}:/outputs']
if a.workflow=='r':cmd+=['-v',f'{a.counts.resolve()}:/counts:ro']
cmd += [tag]
if a.workflow=='r':cmd += ['/outputs/results']
elif a.workflow=='informer':cmd += ['--outdir','/outputs/results']
# For Ridge use the image's own ENTRYPOINT and CMD without overrides.
started=datetime.datetime.now(datetime.timezone.utc).isoformat();t=time.monotonic()
log=out/'container.log'
print('Starting',a.workflow,'image',image['Id'],flush=True)
with log.open('w') as f: result=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
if a.workflow == 'python' and result.returncode == 0:
 verification = json.loads((out/'results'/'verification.json').read_text())
 if (verification.get('predictor') != 'one-standard-error Ridge'
     or not verification.get('all_five_gene_lists_identical')
     or not verification.get('all_4630_gene_dimension_entries_identical')):
  sys.exit('1-SE Ridge verification failed. Check the image and results/verification.json.')
record={'workflow':a.workflow,'started_utc':started,'elapsed_seconds':time.monotonic()-t,
 'exit_code':result.returncode,'image_id':image['Id'],'architecture':image['Architecture'],
 'os':image['Os'],'command':cmd,'network':'none','root_filesystem':'read-only',
 'outputs':str(out),'count_input_read_only':a.workflow=='r','raw_input_sha256':raw_checks}
(out/'execution.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record,indent=2),flush=True)
sys.exit(result.returncode)
