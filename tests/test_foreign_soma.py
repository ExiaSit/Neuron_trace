import numpy as np
from algorithms.tracing.foreign_soma import guard, candidates
import tifffile


def test_crossing_edge_guard_leaves_projected_overlap_and_sibling():
    # Interior is crossed by a long edge with both endpoints outside; a second
    # arm crosses the same XY coordinates at another depth.
    sw = np.asarray([[10,1,0,0,0,2,-1], [20,3,10,0,0,1,10],
                     [30,3,65,0,0,1,20], [40,3,75,0,0,1,30],
                     [50,3,10,0,20,1,20], [60,3,65,0,20,1,50]])
    row = dict(scale=[1]*3,spacing_xyz=[1]*3)
    body = dict(xyz=[40,0,0],radius_um=10.)
    keep, cuts = guard(sw,row,[body,body])
    assert sw[keep,0].tolist()==[10,20,50,60]
    assert [(c['parent'],c['child'],c['removed_nodes']) for c in cuts]==[(20,30,2)]
    keep, _ = guard(sw,row,[dict(xyz=[2,0,0],radius_um=10.)])
    assert keep.all()


def test_detector_distinguishes_target_compact_neighbor_and_flat_sheet(tmp_path):
    img=np.zeros((96,96,120),np.uint8)
    z,y,x=np.ogrid[:96,:96,:120]
    for cx in [27,79]:
        img[(x-cx)**2+(y-52)**2+(z-48)**2 <= 11**2]=220
    img[19:22,15:75,55:95]=230
    path=tmp_path/'raw.tif'
    tifffile.imwrite(path,img,photometric='minisblack')
    row=dict(image=str(path),shape_zyx=list(img.shape),scale=[1]*3,spacing_xyz=[1]*3,
             seed_local_xyz=[27,52,48],id='synthetic')
    bodies=candidates(row)
    assert len(bodies)==1 and np.linalg.norm(np.array(bodies[0]['xyz'])-[79,52,48])<=2


def test_only_extension_replaying_a_blocked_source_edge_is_removed():
    from algorithms.tracing.foreign_soma import guard_reentry
    base = np.array([[1,1,0,0,0,1,-1],[2,3,20,0,0,1,1]])
    source = np.vstack([base, [3,3,29,0,0,1,2]])
    sw = np.vstack([base,[10,3,24,1,0,1,2],[11,3,29,1,0,1,10],[12,3,48,3,0,1,11],
                    [13,3,24,1,9,1,2],[14,3,29,1,11,1,13]])
    row = dict(scale=[1]*3, spacing_xyz=[1]*3)
    record = dict(source_cuts=[dict(parent=2,child=3,center_xyz=[40,0,0])],
                  foreign_bodies=[dict(xyz=[40,0,0],radius_um=10.)])
    keep, cuts = guard_reentry(sw, source, base, row, record)
    assert sw[keep,0].tolist()==[1,2,13,14]
    assert [(r['parent'], r['child'], r['matched_node']) for r in cuts]==[(2,10,11)]
    keep, _ = guard_reentry(sw, source, sw, row, record)
    assert keep.all()
