import subprocess,json,pathlib,sys
root=pathlib.Path(__file__).resolve().parents[1]
commands=json.loads((root/'results/foundation/evaluation_commands.json').read_text())
for i,command in enumerate(commands):
 with (root/f'results/foundation/evaluation_{i}.log').open('w') as log:
  p=subprocess.run(command,cwd=root,stdout=log,stderr=subprocess.STDOUT)
 print(json.dumps({'index':i,'returncode':p.returncode}),flush=True)
 if p.returncode: sys.exit(p.returncode)
