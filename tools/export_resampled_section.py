"""Atomic physical 1 µm export of a completed ownership section."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import tempfile

from algorithms.tracing import physical_resample as engine


def sha(path):
    return engine.digest(Path(path).read_bytes())


def identity():
    files = [Path(p) for p in (engine.pylib.__file__, engine.__file__, __file__)]
    return dict(version=engine.VERSION, step_um=engine.STEP_UM, max_arc_loss=engine.MAX_ARC_LOSS,
                sha256={p.name: sha(p) for p in files})


def export(previous, output, rows, workers, signature):
    if signature != identity():
        raise ValueError('Unexpected resampling engine')
    old = json.loads((previous/'audit.json').read_text())
    inputs = {r['id']:r['sha256'] for r in old['cells']}
    if set(inputs) != {r['id'] for r in rows} or len(inputs) != len(rows) or workers < 1:
        raise ValueError('Invalid or incomplete pre-resampling registry')
    with tempfile.TemporaryDirectory(dir=output.parent, prefix='.step1-') as td:
        stage = Path(td)/'stage'
        dest = stage/'swc'
        dest.mkdir(parents=True)

        def one(row):
            cid = row['id']
            if not cid.isdigit():
                raise ValueError('Invalid neuron ID')
            name = cid+'.swc'
            pitch = [float(x)*float(y) for x,y in zip(row['spacing_xyz'], row['scale'])]
            data = engine.process(previous/'swc'/name, dest/name, pitch)
            if data['input_sha256'] != inputs[cid] or sha(dest/name) != data['sha256']:
                raise ValueError(f'Changed input or output for {cid}')
            return dict(id=cid, um_per_swc_xyz=pitch, **data)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            records = list(pool.map(one,rows))
        audit = dict(version=engine.VERSION, resampling=signature, previous=str(previous),
                     previous_audit_sha256=sha(previous/'audit.json'), cells=records,
                     selection='length_um > 20', section=old['section'],
                     registry_sha256=old['registry_sha256'])
        for k in ('cut_edge_reentry','foreign_soma_guard','body_manifest_sha256'):
            if k in old:
                audit[k] = old[k]
        (stage/'audit.json').write_text(json.dumps(audit, indent=1, allow_nan=False)+'\n')
        stage.rename(output)
