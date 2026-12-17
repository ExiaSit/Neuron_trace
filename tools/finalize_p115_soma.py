"""Export a fresh P00115 SWC directory with audited soma-interior topology."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from algorithms.tracing.soma_root_topology import VERSION, measured_component, normalize, tree_index


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finalize_cell(args):
    row, src, dst, expected = args
    cid = row['id']
    name = cid + '.swc'
    source = src / name
    checksum = digest(source)
    if checksum != expected:
        raise ValueError(f'{cid}: input tree disagrees with q04 export')
    table = np.loadtxt(source, usecols=range(7), ndmin=2)
    tree_index(table)
    component, provenance = measured_component(row)
    if component is None:
        audit = dict(removed_ids=[], reparented=[], internal_fork_ids=[], deferred_arms=[], bent_exit_paths=[])
    else:
        table, audit = normalize(table, component)
        provenance['mask_sha256'] = digest(provenance['mask'])
    dest = dst / name
    if audit.get('status') == 'corrected':
        np.savetxt(dest, table, fmt=['%d','%d','%.8f','%.8f','%.8f','%.5f','%d'])
        assert np.array_equal(np.loadtxt(dest, ndmin=2), table)
    else:
        shutil.copyfile(source, dest)
    return dict(id=cid, **provenance, **audit, input_sha256=checksum, sha256=digest(dest))


def finalize_section(section, output, workers=4, *, q04_dir=None, published_source=None):
    section, output = Path(section).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads((section/'input/cells.json').read_text())
    q04_dir = Path(q04_dir) if q04_dir is not None else section/'final'
    prior = json.loads((q04_dir/'audit.json').read_text())
    src = q04_dir/'swc'
    hashes = {r['id']:r['sha256'] for r in prior['cells']}
    if set(hashes) != {r['id'] for r in rows} or set(hashes) != {p.stem for p in src.glob('*.swc')}:
        raise ValueError('Cell IDs disagree across the pipeline manifest, audit and export')
    with TemporaryDirectory(dir=output.parent, prefix='.p115-soma-') as temp:
        stage = Path(temp)/'result'
        dst = stage/'swc'
        dst.mkdir(parents=True)
        with ProcessPoolExecutor(workers) as pool:
            result = list(pool.map(finalize_cell, [(r,src,dst,hashes[r['id']]) for r in rows]))
        report = dict(version=VERSION, section=str(section), source=str(published_source or src),
                      algorithm_sha256=digest(Path(__file__).resolve().parents[1]/'algorithms/tracing/soma_root_topology.py'),
                      cells=result)
        (stage/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
        stage.rename(output)
    return report


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('section',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    finalize_section(args.section,args.output,args.workers)
