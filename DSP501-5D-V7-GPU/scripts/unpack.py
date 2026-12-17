"""Verify original Git blobs and unpack only WAV recordings."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

base = Path(__file__).resolve().parent
items = json.loads((base / 'recordings.json').read_text('utf-8-sig'))
raw = base / 'recordings'
for entry in items:
    src = base / 'zips' / entry['name']
    if not src.is_file() or src.stat().st_size != entry['size'] or src.stem == 'invalid':
        continue
    digest = hashlib.sha1(b'blob %d\0' % src.stat().st_size)
    with src.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            digest.update(chunk)
    if digest.hexdigest() != entry['sha']:
        raise ValueError(str(src))
    directory = raw / src.stem
    directory.mkdir(parents=True, exist_ok=True)
    with ZipFile(src) as z:
        names = [n for n in z.namelist() if n.lower().endswith('.wav') and not Path(n).name.startswith('._')]
        assert len(set(Path(n).name for n in names)) == len(names) > 0
        for name in names:
            wav = directory / Path(name).name
            if not wav.exists() or wav.stat().st_size != z.getinfo(name).file_size:
                wav.write_bytes(z.read(name))
        print(src.stem, len(names), 'verified', flush=True)
