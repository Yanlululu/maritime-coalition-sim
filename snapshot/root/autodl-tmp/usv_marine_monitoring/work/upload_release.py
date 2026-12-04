from pathlib import Path
import json,sys,tarfile,urllib.request,urllib.error,urllib.parse,os,time
credential=sys.stdin.readline().strip()
if not credential:raise RuntimeError("Missing ephemeral GitHub authentication")
root=Path(__file__).resolve().parent.parent
base=root/"usv_marine_monitoring_base"
repository="Yanlululu/maritime-coalition-sim"
tag="apf-ring-base-20261201"
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
class ProgressFile:
    def __init__(self,path):
        self.file=path.open("rb");self.sent=0;self.reported=0
    def read(self,size=-1):
        block=self.file.read(size)
        self.sent+=len(block)
        if self.sent-self.reported>=16*1024*1024 or not block:
            self.reported=self.sent
            print(json.dumps({"sent_bytes":self.sent}),flush=True)
        return block
def request(route,body=None,method=None,asset_path=None):
    url=route if route.startswith("https://") else "https://api.github.com/repos/"+repository+route
    headers={"Authorization":"Bearer "+credential,"User-Agent":"multi-usv-delivery","Accept":"application/vnd.github+json","X-GitHub-Api-Version":"2022-11-28"}
    payload=None
    if asset_path:
        headers.update({"Content-Type":"application/gzip","Content-Length":str(asset_path.stat().st_size)})
        payload=ProgressFile(asset_path)
    elif body is not None:
        headers["Content-Type"]="application/json";payload=json.dumps(body).encode()
    req=urllib.request.Request(url,data=payload,headers=headers,method=method)
    with opener.open(req,timeout=240) as response:
        raw=response.read()
        return json.loads(raw) if raw else {}
try:
    package=root/"work/usv-marine-monitoring-artifacts.tar.gz"
    with tarfile.open(package,"w:gz",compresslevel=4) as a:
        a.add(base/"results",arcname="results")
    release=request("/releases/tags/"+tag)
    for asset in release.get("assets",[]):
        if asset["name"]==package.name:
            if asset["state"]=="uploaded" and asset["size"]>0:
                print(json.dumps({"already_uploaded":True,"asset":asset["browser_download_url"],"bytes":asset["size"]}),flush=True)
                raise SystemExit(0)
            request("/releases/assets/"+str(asset["id"]),method="DELETE")
    print(json.dumps({"upload_bytes":package.stat().st_size,"transport":"direct_https_from_compute"}),flush=True)
    url=release["upload_url"].split("{",1)[0]+"?"+urllib.parse.urlencode({"name":package.name})
    asset=request(url,method="POST",asset_path=package)
    if asset["state"]!="uploaded" or asset["size"]!=package.stat().st_size:
        raise RuntimeError("Incomplete uploaded artifact")
    delivery=json.loads((base/"results/github_delivery.json").read_text())
    receipt={"release":release["html_url"],"asset":asset["browser_download_url"],"bytes":asset["size"],"commit":delivery["commit"],"asset_id":asset["id"]}
    (base/"results/github_release.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt),flush=True)
except Exception as e:
    print(str(e).replace(credential,"[REDACTED]"),file=sys.stderr,flush=True)
    raise SystemExit(1)
