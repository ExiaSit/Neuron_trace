"""Refine a sealed v2 surface export using matched XZ and YZ observations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.filter_p115_surface import load_raw, read, sha
from algorithms.tracing.soma_root_topology import measured_component, tree_index
from algorithms.tracing.tissue_surface import BrightSurface
from algorithms.tracing.tissue_surface_residual import NativeEvidence, VERSION as PREVIOUS
from algorithms.tracing.tissue_surface_orthogonal import VERSION, decide, measure, side_profiles


def table(path):
    return np.loadtxt(path, ndmin=2, usecols=range(7))


def target_distances(base, samples, pitch):
    points = base[:, 2:5] * pitch
    lookup = {int(row[0]): i for i, row in enumerate(base)}
    cloud = [points]
    for i, row in enumerate(base):
        if row[6] == -1:
            continue
        start = points[lookup[int(row[6])]]
        delta = points[i] - start
        n = int(np.ceil(np.linalg.norm(delta)))
        if n > 1:
            cloud.append(start + np.arange(1, n)[:, None] * delta / n)
    return cKDTree(np.concatenate(cloud)).query(samples * pitch)[0]


def partition(path, dest, components, actions):
    groups = {node: i for i, action in enumerate(actions) for node in action['removed_ids']}
    if len(groups) != sum(len(a['removed_ids']) for a in actions):
        raise ValueError('Overlapping components')
    fragments = [[] for _ in actions]
    with path.open('rb') as src, dest.open('wb') as out:
        for line in src:
            parts = line.split()
            if not parts or parts[0].startswith(b'#'):
                out.write(line)
                continue
            uid = int(float(parts[0]))
            if uid not in groups:
                out.write(line)
                continue
            i = groups[uid]
            if uid == actions[i]['child']:
                assert int(float(parts[6])) == actions[i]['parent']
                parts[6] = b'-1'
                line = b' '.join(parts) + b'\n'
            fragments[i].append(line)
    tree_index(table(dest))
    for a, lines in zip(actions, fragments):
        rel = Path('components') / path.stem / f"edge_{a['parent']}_{a['child']}.swc"
        output = components / rel
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b''.join(lines))
        frag = table(output)
        root, _ = tree_index(frag)
        assert int(frag[root, 0]) == a['child'] and set(frag[:, 0]) == set(a['removed_ids'])
        a.update(component=str(rel), component_sha256=sha(output))


def process(job):
    row, pitch, section, previous, extension, result, info, digest = job
    cid = row['id']
    path = previous/'swc'/(cid+'.swc')
    dest = result/'swc'/path.name
    if sha(path) != digest:
        raise ValueError(f'{cid}: v2 SWC checksum')
    a = table(path)
    tree_index(a)
    record = dict(id=cid, input_sha256=digest, cuts=[], removed_ids=[], removed_um=0.,
                  surface_before_um=None, surface_after_um=None, native_blocks=[])
    def retain(status):
        shutil.copyfile(path, dest)
        return dict(record, status=status, sha256=sha(dest))
    if row.get('registration_status') not in {'verified', 'image_ncc_verified'}:
        return retain('unverified_registration')
    if len(a) < 2:
        record.update(surface_before_um=0., surface_after_um=0.)
        return retain('singleton')
    if not info or not Path(info['h5']).is_file():
        return retain('missing_native_image')
    soma, provenance = measured_component(row)
    record['soma_status'] = provenance.get('status','measured')
    base = table(section/'model/swc'/path.name)
    reference = {int(q[0]): q for q in base}
    base_ids = {int(q[0]) for q in a if int(q[0]) in reference and np.array_equal(q, reference[int(q[0])])}
    hist = extension/'audit'/(cid+'.json')
    allowed = set()
    if hist.is_file():
        for entry in read(hist)['reach2']:
            if entry['source']=='neighbor' and entry['owner']<=.60 and entry['endpoint_owner']<=.50:
                allowed.update(range(entry['first'], entry['last']+1))
        allowed.difference_update(reference)
        if allowed:
            trace = {int(q[0]):q for q in table(extension/'reach2'/path.name)}
            allowed = {int(q[0]) for q in a if int(q[0]) in allowed and int(q[0]) in trace
                       and np.array_equal(q, trace[int(q[0])])}
    if not allowed and (soma is None or not base_ids):
        return retain('no_editable_source')
    raw = load_raw(row['image'])
    pitch = pitch * row['scale']
    if raw.shape != tuple(row['shape_zyx']) or not np.all(np.isfinite(pitch) & (pitch>0)):
        raise ValueError(f'{cid}: crop registration mismatch')
    surface = BrightSurface(raw, pitch)
    m = measure(a,surface,np.asarray(row['seed_local_xyz']),soma,None)
    mask = np.zeros(len(m.rows), bool)
    distance = target_distances(base, m.xyz, pitch)
    args = (a,m,allowed,base_ids,soma is not None,pitch,distance)
    decide(*args, request=mask)
    take = np.flatnonzero(mask)
    if len(take):
        lookup = {int(q[0]): i for i,q in enumerate(a)}
        ix = m.rows[take]
        parents = [lookup[int(p)] for p in a[ix,6]]
        directions = (a[ix,2:5]-a[parents,2:5])*pitch
        native = NativeEvidence(info, row, surface)
        for ii, block, pos in native.registered_blocks(m.xyz[take], [8.,8.,8.]):
            m.native[take[ii]] = side_profiles(block,pos,native.pitch,directions[ii])
        record['native_blocks'] = native.checked
    cuts, removed = decide(*args)
    at_surface = np.ones(len(a),bool)
    np.logical_and.at(at_surface,m.rows,m.near)
    at_surface[a[:,6]<0] = False
    lengths = np.bincount(m.rows,weights=m.lengths,minlength=len(a))
    surface_total = lengths[at_surface].sum()
    for action in cuts:
        group = np.isin(a[:,0],action['removed_ids'])
        action.update(length_um=float(lengths[group].sum()),surface_um=float(lengths[group & at_surface].sum()))
    record.update(cuts=cuts, removed_ids=a[removed,0].astype(int).tolist(), removed_um=float(lengths[removed].sum()),
                  surface_before_um=float(surface_total),surface_after_um=float(lengths[at_surface & ~removed].sum()),
                  retained_surface_child_ids=a[at_surface & ~removed,0].astype(int).tolist(),
                  requested_stations=len(take), native_stations=int(np.isfinite(m.native[take,0,0]).sum()))
    if not cuts:
        return retain('retained')
    partition(path,dest,result,cuts)
    if not np.array_equal(table(dest),a[~removed]):
        raise ValueError(f'{cid}: node conservation')
    return dict(record,status='corrected',sha256=sha(dest))


def export(section, previous, out, workers=4):
    section, previous, out = (Path(p).resolve() for p in (section,previous,out))
    if out.exists():
        raise FileExistsError(out)
    prev = read(previous/'audit.json')
    rows = read(section/'input/cells.json')
    digests = {r['id']: r['sha256'] for r in prev['cells']}
    ids = {r['id'] for r in rows}
    if (prev['version']!=PREVIOUS or Path(prev['section']).resolve()!=section or len(rows)!=len(ids) or
            set(digests)!=ids or {p.stem for p in (previous/'swc').glob('*.swc')}!=ids):
        raise ValueError('v2 manifests disagree')
    extension = Path(prev['extension'])
    pool_file = section/'optical/pool.json'
    info = read(pool_file) if pool_file.is_file() else None
    pitch = np.array(read(section/'input/section.json')['spacing_xyz'])
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent,prefix='.sides-') as temp:
        result = Path(temp)/'result'
        (result/'swc').mkdir(parents=True)
        jobs = [(r,pitch,section,previous,extension,result,info,digests[r['id']]) for r in rows]
        with ProcessPoolExecutor(workers) as pool:
            cells = list(pool.map(process,jobs))
        report = dict(version=VERSION,section=str(section),previous=str(previous),previous_audit_sha256=sha(previous/'audit.json'),
                      native_image=info and info['h5'], algorithm_sha256=sha(Path(__file__).resolve().parents[1]/
                      'algorithms/tracing/tissue_surface_orthogonal.py'),exporter_sha256=sha(__file__),cells=cells)
        (result/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        result.rename(out)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('section','previous','out'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--workers',type=int,default=4)
    export(**vars(parser.parse_args()))
