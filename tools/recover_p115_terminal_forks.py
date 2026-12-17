"""Review original APP2 endpoints with a competing trace of a fork, using registered image data."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from algorithms.tracing import terminal_fork as optics
from algorithms.tracing.soma_root_topology import tree_index, measured_component
from algorithms.tracing.tissue_surface import BrightSurface, BAND_UM
from algorithms.tracing.tissue_surface_residual import NativeEvidence, LocalSheet
from tools.filter_p115_surface import load_raw, read, sha
from tools.refine_p115_surface_sides import table


def point_cloud(a, pitch):
    lookup={r[0]:i for i,r in enumerate(a)}
    child=np.flatnonzero(a[:,6]!=-1)
    parent=np.array([lookup[p] for p in a[child,6]],int)
    x=a[:,2:5]*pitch
    delta=x[child]-x[parent]
    n=np.maximum(1,np.ceil(np.linalg.norm(delta,axis=1)).astype(int))
    i=np.repeat(np.arange(len(n)),n)
    t=(np.arange(len(i))-np.repeat(n.cumsum()-n,n)+.5)/n[i]
    return np.vstack([x, x[parent[i]]+delta[i]*t[:,None]])


def upstream(a, parents, children, i, pitch, distance=7.):
    pos=a[i,2:5]*pitch
    remaining=distance
    while parents[i]>=0:
        j=parents[i]
        before=a[j,2:5]*pitch
        step=np.linalg.norm(a[i,2:5]*pitch-before)
        if remaining<=step:
            delta=pos-(a[i,2:5]*pitch+(before-a[i,2:5]*pitch)*remaining/step)
            length=np.linalg.norm(delta)
            return delta/length if length>=distance*.75 else None
        if len(children[j])!=1:
            break
        remaining-=step
        i=j
    return None


def check(job):
    index,row,previous,section,info,previous_audit=job
    cid=row['id']; name=cid+'.swc'
    path=previous/'swc'/name
    if sha(path)!=previous_audit['sha256']:
        raise ValueError(f'Input hash changed for {cid}')
    a=table(path);root,kids=tree_index(a)
    record=dict(id=cid, input_sha256=previous_audit['sha256'], tips=sum(not x for x in kids), cases=[])
    neighbor=section/'neighbor/swc'/name
    if row.get('registration_status') not in {'verified','image_ncc_verified'} or not neighbor.is_file() or not info:
        return {**record, 'status':'missing_registered_evidence'}
    primary=table(Path(row['input'])); donor=table(neighbor)
    source_tips={r[0]:r for r in primary[~np.isin(primary[:,0],primary[:,6])]}
    par,count=np.unique(donor[:,6],return_counts=True)
    bif=donor[np.isin(donor[:,0],par[count>=2]) & (donor[:,6]>=0)]
    if not len(bif):
        return {**record, 'status':'no_donor_fork'}
    pitch=np.array(row['spacing_xyz'])*row['scale']
    fork_tree=cKDTree(bif[:,2:5]*pitch)
    lookup={int(n):i for i,n in enumerate(a[:,0])}
    parents=[lookup.get(int(p),-1) for p in a[:,6]]
    donor_rows={int(q[0]):q for q in donor}
    donor_children={}
    for q in donor:
        donor_children.setdefault(int(q[6]),[]).append(int(q[0]))
    vol=None
    for i,children in enumerate(kids):
        uid=int(a[i,0]);p=a[i,2:5]
        if children or uid not in source_tips or not np.array_equal(p,source_tips[uid][2:5]):
            continue
        distance,idx=fork_tree.query(p*pitch)
        if distance>2.75:
            continue
        case=dict(tip=uid, xyz=p.tolist(), donor_fork=int(bif[idx,0]), donor_distance_um=float(distance))
        record['cases'].append(case)
        axis=upstream(a,parents,kids,i,pitch)
        if axis is None or np.linalg.norm((p-a[root,2:5])*pitch)<18:
            case['status']='short_upstream_or_near_soma';continue
        if vol is None:
            vol=load_raw(row['image'])
            if tuple(row['shape_zyx'])!=vol.shape:
                raise ValueError(f'Registered image dimensions disagree for {cid}')
            surface=BrightSurface(vol,pitch); sheet=LocalSheet(surface)
            body,body_record=measured_component(row)
            native=NativeEvidence(info,row,surface)
            own=cKDTree(point_cloud(a,pitch))
        if body is None or body.contains(p[None])[0]:
            case['status']='unverified_or_internal_soma';continue
        half=np.ceil(19/pitch).astype(int);lo=np.floor(p).astype(int)-half;hi=np.ceil(p).astype(int)+half+1
        if np.any(lo<0) or np.any(hi>vol.shape[::-1]):
            case['status']='image_boundary';continue
        cut=vol[tuple(slice(l,h) for l,h in zip(lo[::-1],hi[::-1]))]
        local=optics.observe(cut,p-lo,pitch,axis)
        if len(optics.forward(local))<2:
            case['status']='no_two_crop_ridges';continue
        block=next(native.registered_blocks(p[None],[19.,19.,19.]),None)
        case['native_check']=native.checked[-1] if native.checked else None
        if block is None:
            case['status']='unregistered_native';continue
        _,smooth,pos=block
        high=optics.observe(smooth,pos[0],native.pitch,axis)
        pair,reason=optics.match_pair(local,high)
        case['crop_peaks']=[int(j) for j in optics.forward(local)]
        case['native_peaks']=[int(j) for j in optics.forward(high)]
        if not pair:
            case['status']=reason;continue
        daughters=optics.donor_daughters(donor_rows,donor_children,case['donor_fork'],pitch,axis,optics.DIRECTIONS[pair])
        if daughters is None:
            case['status']='donor_directions_disagree';continue
        paths=[]
        for j in pair:
            offset=optics.centerline(high,j)
            good=(optics.supported_prefix(high,offset,optics.DIRECTIONS[j]) &
                  optics.supported_prefix(local,offset,optics.DIRECTIONS[j]))
            gaps=np.flatnonzero(~good[:-1] & ~good[1:])
            end=int(gaps[0]) if len(gaps) else len(good)
            while end and not good[end-1]:end-=1
            paths.append(offset[:end]/pitch+p)
        if min(map(len,paths))<8:
            case['status']='short_confirmed_image_prefix';continue
        case['matched_donor_children']=daughters
        all_points=np.concatenate(paths)
        distal=np.concatenate([path[4:] for path in paths])
        if body.contains(all_points).any() or np.any(abs(sheet.depths(all_points[:,:2])-all_points[:,2,None])*pitch[2]<=BAND_UM):
            case['status']='soma_or_surface_overlap';continue
        if own.query(distal*pitch)[0].min()<2.75:
            case['status']='overlap_existing_tree';continue
        shift=(np.array(row['offset'])-.5)*row['spacing_xyz']+.5*pitch
        nearby=GLOBAL.query_ball_point(all_points*pitch+shift,3.3)
        if any(np.any(OWNERS[ids]!=index) for ids in nearby):
            case['status']='near_competing_tree';continue
        case.update(status='proposed', paths_xyz=[path.tolist() for path in paths],native_direction_ids=list(map(int,pair)),
                    native_contrast_z=high['z'][pair].tolist())
    return {**record,'status':'checked'}


def export(section,previous,out,workers=4, *, body_manifest=None):
    global GLOBAL,OWNERS
    section,previous,out=[Path(p).resolve() for p in (section,previous,out)]
    if out.exists():raise FileExistsError(out)
    # The step exporter writes audit.json. The P00115 finish command publishes
    # the same surface record beside the final SWCs under surface_audit.json.
    source_audit=previous/'surface_audit.json'
    if not source_audit.is_file():
        source_audit=previous/'audit.json'
    old=read(source_audit)
    if Path(old['section']).resolve()!=section or old['version']!='p115-tissue-surface-v3':
        raise ValueError('Expected the registered v3 surface export for this section')
    rows=read(section/'input/cells.json')
    bodies = None
    if body_manifest is not None:
        from algorithms.tracing.foreign_soma import guard, guard_reentry, REENTRY_VERSION, VERSION as body_version
        frozen = read(body_manifest)
        if frozen["foreign_soma_guard"] != body_version:
            raise ValueError("Mismatched foreign soma guard")
        bodies = {r["id"]: r for r in frozen["cells"]}
    audits={r['id']:r for r in old['cells']}
    ids={r['id'] for r in rows}
    if len(rows)!=len(ids) or set(audits)!=ids or {p.stem for p in (previous/'swc').glob('*.swc')}!=ids:
        raise ValueError('Input manifest disagrees with exported SWCs')
    pool=section/'optical/pool.json'
    info=read(pool) if pool.exists() else None
    clouds=[];shifts=[];pitches=[]
    for r in rows:
        pitch=np.array(r['scale'])*r['spacing_xyz']
        shift=(np.asarray(r['offset'])-.5)*r['spacing_xyz']+.5*pitch
        clouds.append(point_cloud(table(previous/'swc'/(r['id']+'.swc')),pitch)+shift)
        shifts.append(shift);pitches.append(pitch)
    OWNERS=np.repeat(np.arange(len(rows)),[len(x) for x in clouds])
    GLOBAL=cKDTree(np.vstack(clouds));del clouds
    jobs=[(i,r,previous,section,info,audits[r['id']]) for i,r in enumerate(rows)]
    with ProcessPoolExecutor(workers,mp_context=get_context('fork')) as pool:
        records=list(pool.map(check,jobs))
    # Reject both sides of any collision between simultaneous proposals.
    proposals=[(i,c) for i,r in enumerate(records) for c in r['cases'] if c['status']=='proposed']
    if proposals:
        clouds=[np.concatenate(c['paths_xyz'])*pitches[i]+shifts[i] for i,c in proposals]
        owner=np.repeat(np.arange(len(clouds)),[len(x) for x in clouds])
        pairs=cKDTree(np.vstack(clouds)).query_pairs(3.3,output_type='ndarray')
        for j in np.unique(owner[pairs[np.diff(owner[pairs],axis=1).ravel()!=0]]):
            proposals[j][1]['status']='overlapping_proposals'
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent,prefix='.terminal-forks-') as tmp:
        stage=Path(tmp)/'result'; dst=stage/'swc';dst.mkdir(parents=True)
        for row, r in zip(rows, records):
            assert row["id"] == r["id"]
            name=r['id']+'.swc';src=previous/'swc'/name
            if sha(src)!=r['input_sha256']:raise ValueError(f'Input changed during execution: {src}')
            shutil.copyfile(src,dst/name)
            edits=[c for c in r['cases'] if c['status']=='proposed']
            if edits:
                a=table(src);lookup={n[0]:n for n in a}
                uid=int(max(a[:,0]));new=[]
                for c in edits:
                    old_tip=lookup[c['tip']];c['first_id']=uid+1
                    for path in c['paths_xyz']:
                        parent=c['tip']
                        for pt in path:
                            uid+=1;new.append([uid,old_tip[1],*pt,old_tip[5],parent]);parent=uid
                    c.update(last_id=uid,status='applied')
                with (dst/name).open('ab') as f:
                    f.write(b'\n');np.savetxt(f,new,fmt=['%d','%d','%.8f','%.8f','%.8f','%.8f','%d'])
                result=table(dst/name);tree_index(result)
                np.testing.assert_array_equal(result[:len(a)],a)
                assert len(result)==len(a)+len(new)
            if bodies is not None:
                result = table(dst/name)
                entry = bodies[r["id"]]
                keep, cuts = guard(result, row, entry["foreign_bodies"])
                reentry = []
                if entry["source_cuts"]:
                    source = Path(row["input"])
                    base = Path(body_manifest).parent / "swc" / name
                    if sha(source) != entry["source_sha256"] or sha(base) != entry["swc_sha256"]:
                        raise ValueError(f"Changed cut-edge reference for {name}")
                    allowed, reentry = guard_reentry(result[keep], table(source), table(base), row, entry)
                    keep[np.flatnonzero(keep)] = allowed
                r["cut_edge_reentry"] = reentry
                r["foreign_body_cuts"] = cuts
                if cuts or reentry:
                    r["removed_by_body_guard"] = result[~keep, 0].astype(int).tolist()
                    tree_index(result[keep])
                    np.savetxt(dst/name, result[keep], fmt=["%d","%d","%.12g","%.12g","%.12g","%.12g","%d"])
                    np.testing.assert_array_equal(table(dst/name), result[keep])
            r['sha256']=sha(dst/name)
        meta=dict(version=optics.VERSION, section=str(section), previous=str(previous),
                  previous_audit=str(source_audit), previous_audit_sha256=sha(source_audit), registry_sha256=sha(section/'input/cells.json'),
                  algorithm_sha256=sha(optics.__file__), exporter_sha256=sha(__file__), cells=records)
        if body_manifest is not None:
            meta.update(cut_edge_reentry=REENTRY_VERSION, foreign_soma_guard=body_version, body_manifest_sha256=sha(body_manifest))
        (stage/'audit.json').write_text(json.dumps(meta,indent=1,allow_nan=False)+'\n')
        stage.rename(out)
    return meta


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('section','previous','out'):parser.add_argument(arg,type=Path)
    parser.add_argument('--workers',type=int,default=4)
    export(**vars(parser.parse_args()))
