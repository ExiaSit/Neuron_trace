"""Apply the terminal surface check to a P00115 export without overwriting its inputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from algorithms.tracing.soma_root_topology import tree_index
from algorithms.tracing.tissue_surface import BrightSurface, filter_additions, VERSION as V1, BAND_UM, MIN_RUN_UM, MAX_GAP_SUPPORT


from algorithms.tracing.tissue_surface_residual import VERSION, SHORT_GAP_UM, NativeEvidence, inspect_residual


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_raw(path):
    try:
        return tifffile.memmap(path, mode="r")
    except ValueError:
        return tifffile.imread(path,maxworkers=1)


def process(job):
    row, section_pitch, source, base, extension, output, pool_info, v1 = job
    cid = row['id']
    name = cid+'.swc'
    path = source/name
    table = np.loadtxt(path,ndmin=2,usecols=range(7))
    tree_index(table)
    native = np.loadtxt(base/name,ndmin=2,usecols=range(7))
    history = extension/'audit'/(cid+'.json')
    novel = set(table[:,0].astype(int))-set(native[:,0].astype(int))
    audit = dict(removed_um=0.,removed_ids=[],cuts=[],near_surface_um=0.,retained_near_surface_um=0.)
    state = 'no_eligible_addition'
    if novel and not history.is_file():
        state = 'no_extension_provenance'
    elif novel:
        actions = read(history)['reach2']
        allowed = set()
        for record in actions:
            if record['source']=='neighbor' and record['owner']<=.60 and record['endpoint_owner']<=.50:
                allowed.update(range(record['first'],record['last']+1))
        allowed &= novel
        registered = row.get('registration_status') in {'verified','image_ncc_verified'}
        if allowed and not registered:
            state = 'unverified_image_registration'
        elif allowed:
            trace = np.loadtxt(extension/'reach2'/name,ndmin=2,usecols=range(7))
            original = {int(r[0]):r for r in trace}
            for r in table:
                uid = int(r[0])
                if uid not in original or not np.array_equal(r[:6],original[uid][:6]):
                    raise ValueError(f'{cid} node {uid}: wrong extension input')
                if r[6] != original[uid][6]:
                    allowed.discard(uid)
            raw = load_raw(row['image'])
            pitch = np.asarray(row['scale'])*section_pitch
            if raw.shape!=tuple(row['shape_zyx']) or not np.all(np.isfinite(pitch) & (pitch>0)):
                raise ValueError(f'{cid}: registered grid does not match raw stack')
            surface = BrightSurface(raw,pitch)
            table,audit = filter_additions(table,allowed,surface,np.asarray(row['seed_local_xyz']))
            if not v1:
                first = audit
                passes = []
                all_ids = list(first['removed_ids'])
                checks = list(first['cuts'])
                length = first['removed_um']
                while True:
                    native_views = NativeEvidence(pool_info,row,surface) if pool_info is not None else None
                    table, step = inspect_residual(table,allowed,surface,np.asarray(row['seed_local_xyz']),native_views)
                    passes.append({k:v for k,v in step.items() if k!='residual_groups'})
                    if not step['removed_ids']:
                        break
                    all_ids.extend(step['removed_ids'])
                    checks.extend(step['cuts'])
                    length += step['removed_um']
                audit = dict(cuts=checks,removed_ids=all_ids,removed_um=length,v1=first,residual_passes=passes,
                             residual_groups=step['residual_groups'])
            state = 'corrected' if audit['cuts'] else 'retained'
            if not set(audit['removed_ids']) <= allowed:
                raise ValueError('Surface edits exceeded the registered donor edges')
    dest = output/name
    if audit['cuts']:
        tree_index(table)
        # Copy retained rows verbatim, including the original coordinate precision.
        removed = set(audit['removed_ids'])
        with path.open('rb') as src, dest.open('wb') as dst:
            for line in src:
                raw_line = line.strip()
                if not raw_line or raw_line.startswith(b'#') or int(float(raw_line.split()[0])) not in removed:
                    dst.write(line)
    else:
        shutil.copyfile(path,dest)
    return dict(id=cid,status=state,image=row['image'],extension_audit=str(history),input_sha256=sha(path),
                sha256=sha(dest),**audit)


def export(section,source,extension,out,workers=4,v1=False):
    section,source,extension,out = (Path(p).resolve() for p in (section,source,extension,out))
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    rows = read(section/'input/cells.json')
    ids = [r['id'] for r in rows]
    if len(set(ids))!=len(ids) or set(ids)!={f.stem for f in source.glob('*.swc')}:
        raise ValueError('Source SWCs and registered cells do not match')
    pitch = np.array(read(section/'input/section.json')['spacing_xyz'])
    pool_path = section/'optical/pool.json'
    pool_info = read(pool_path) if pool_path.is_file() and not v1 else None
    with TemporaryDirectory(dir=out.parent,prefix='.surface-') as tmp:
        result = Path(tmp)/'result'
        dst = result/'swc'
        dst.mkdir(parents=True)
        jobs = [(r,pitch,source,section/'model/swc',extension,dst,pool_info,v1) for r in rows]
        with ProcessPoolExecutor(workers) as pool:
            cells = list(pool.map(process,jobs))
        report = dict(version=V1 if v1 else VERSION,section=str(section),source=str(source),extension=str(extension),
                      band_um=BAND_UM,min_parallel_gap_um=MIN_RUN_UM,max_gap_ridge_fraction=MAX_GAP_SUPPORT,
                      algorithm_sha256=sha(Path(__file__).resolve().parents[1]/'algorithms/tracing/tissue_surface.py'),
                      cells=cells)
        if not v1:
            report.update(short_gap_um=SHORT_GAP_UM,native_image=pool_info and pool_info['h5'],
                          native_group=pool_info and pool_info['h5_group'],
                          residual_algorithm_sha256=sha(Path(__file__).resolve().parents[1]/'algorithms/tracing/tissue_surface_residual.py'))
        (result/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
        result.rename(out)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('section','source','extension','out'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--v1',action='store_true',help='Replay the original 18 µm check only')
    args=parser.parse_args()
    export(**vars(args))
