"""Remote GitHub binary upload; credential exists only in stdin/memory."""
import http.client
import json
from pathlib import Path
import sys
from urllib.parse import quote


def main():
    credential = sys.stdin.buffer.readline().strip().decode('ascii')
    release_id = int(sys.argv[1])
    path = Path(sys.argv[2]).resolve()
    intended = Path('/root/autodl-tmp/usv_foundation_v11_release/assets').resolve()
    if not path.is_relative_to(intended) or not path.is_file():
        raise ValueError('Invalid prepared asset path')
    connection = http.client.HTTPSConnection('uploads.github.com', timeout=600)
    url = f'/repos/Yanlululu/maritime-coalition-sim/releases/{release_id}/assets?name={quote(path.name)}'
    connection.putrequest('POST', url)
    connection.putheader('Authorization', 'Bearer ' + credential)
    connection.putheader('Accept', 'application/vnd.github+json')
    connection.putheader('User-Agent', 'foundation-release')
    connection.putheader('Content-Type', 'application/octet-stream')
    connection.putheader('Content-Length', str(path.stat().st_size))
    connection.endheaders()
    with path.open('rb') as stream:
        while block := stream.read(1024 * 1024):
            connection.send(block)
    response = connection.getresponse()
    status = response.status
    body = response.read()
    connection.close()
    if status != 201:
        print(json.dumps({'status': status, 'name': path.name}))
        return 1
    value = json.loads(body)
    print(json.dumps({'status': status, **{k: value.get(k) for k in ('id', 'name', 'size', 'digest')}}))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps({'error_type': type(exc).__name__}))
        raise SystemExit(1)
