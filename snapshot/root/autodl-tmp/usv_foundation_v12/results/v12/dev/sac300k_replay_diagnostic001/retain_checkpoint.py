"""Retain an already-diagnosed immutable checkpoint inode, without loading it."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os

root = Path('/root/autodl-tmp/usv_foundation_v12')
source = root/'results/v12/main_training_attempt002/sac_seed_41/lower.pt'
out = root/'results/v12/dev/sac300k_replay_diagnostic001'
target = out/'source_checkpoint.pt'
expected = 'c14ce7251b400f6ed6105b9e90e4546ceea731fe55a275adb5ca14245b2fd8a5'
out.mkdir(parents=True, exist_ok=True)
if target.exists() or (out/'checkpoint_retention.json').exists():
    raise FileExistsError('Preserve existing evidence; no retry/replacement')
# control/train.py saves to a temporary inode and uses os.replace; future saves
# cannot mutate this retained inode. No optimizer, deserialization or replay read.
os.link(source, target)
digest = hashlib.sha256()
with target.open('rb') as stream:
    stat = os.fstat(stream.fileno())
    for block in iter(lambda: stream.read(1 << 20), b''):
        digest.update(block)
actual = digest.hexdigest()
matched = actual == expected
record = dict(retained_at_utc=datetime.now(timezone.utc).isoformat(), source=str(source),
              archive=str(target), expected_sha256=expected, observed_sha256=actual,
              size=stat.st_size, inode=stat.st_ino, expected_step=300000,
              sha256_matched=matched, retained=matched, storage='hardlink to atomically replaced checkpoint inode',
              model_loaded=False, optimizer_updates=0, rollout_steps=0)
if not matched:
    target.unlink()  # only the just-created owned link; original checkpoint stays intact
with (out/'checkpoint_retention.json').open('x', encoding='utf8') as stream:
    json.dump(record, stream, indent=2, allow_nan=False)
    stream.write('\n')
print(json.dumps(record, allow_nan=False))
