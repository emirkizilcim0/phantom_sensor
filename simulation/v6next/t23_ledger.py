"""T23 GPU ledger. Every process that touches the GPU (CUDA renders, CUDA training) wraps its work in
`with gpu('tag', est_s):`. Wall time of the whole block is charged, failures included. A crashed block
(start without end) is charged its estimate on the next start. Hard cap 180 min. One GPU job at a time."""
import json, os, time, uuid
from contextlib import contextmanager
from pathlib import Path

LEDGER = Path(__file__).resolve().parents[2] / 'slam_out/v6_next/transfer_23/GPU_LEDGER.json'
CAP_S = 180 * 60.0
LOCK = Path('D:/kiroshi_cache/v6_next/transfer_23/.gpu_lock')


def _read():
    return json.loads(LEDGER.read_text()) if LEDGER.exists() else dict(cap_minutes=180, entries=[])


def _write(book):
    tmp = LEDGER.with_suffix('.tmp')
    tmp.write_text(json.dumps(book, indent=1))
    tmp.replace(LEDGER)


def used_s(book=None):
    book = book or _read()
    total = 0.
    for e in book['entries']:
        total += e['seconds'] if 'seconds' in e else e['estimate_s']     # unfinished: charge estimate
    return total


@contextmanager
def gpu(tag, est_s):
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)       # no concurrent GPU jobs
    except FileExistsError:
        raise RuntimeError(f'another GPU job holds {LOCK}')
    os.write(fd, tag.encode()); os.close(fd)
    try:
        book = _read()
        if used_s(book) + est_s > CAP_S:
            raise RuntimeError(f'GPU budget: used {used_s(book)/60:.1f} min + est {est_s/60:.1f} > 180')
        eid = uuid.uuid4().hex[:8]
        book['entries'].append(dict(id=eid, tag=tag, start=time.strftime('%Y-%m-%d %H:%M:%S'), estimate_s=est_s))
        _write(book)
        tic = time.time()
        status = 'failed'
        try:
            yield
            status = 'ok'
        finally:
            book = _read()
            for e in book['entries']:
                if e['id'] == eid:
                    e['seconds'] = round(time.time() - tic, 1)
                    e['status'] = status
            book['used_minutes'] = round(used_s(book) / 60, 2)
            _write(book)
    finally:
        LOCK.unlink(missing_ok=True)
