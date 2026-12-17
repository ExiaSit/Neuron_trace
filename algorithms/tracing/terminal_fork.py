"""Look for two resolved outgoing ridges beyond a registered SWC terminal in physical units."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter
from scipy.spatial import cKDTree

VERSION = 'p115-terminal-fork-v2'
# A short local observation only. No extrapolation beyond the measured stations.
DISTANCE = np.arange(2., 14.)
i = np.arange(720)
z = 1 - 2 * (i + .5) / len(i)
r = np.sqrt(1 - z*z)
DIRECTIONS = np.column_stack((r*np.cos(2.39996322972865*i), r*np.sin(2.39996322972865*i), z))
NEAR = cKDTree(DIRECTIONS).query_ball_point(DIRECTIONS, 2*np.sin(np.deg2rad(10)))


def normals(d):
    n = np.cross(np.eye(3)[np.argmin(abs(d), axis=1)], d)
    n /= np.linalg.norm(n, axis=1)[:, None]
    return n, np.cross(d, n)


def sample(volume, xyz):
    return map_coordinates(volume, xyz.reshape(-1, 3)[:, ::-1].T, order=1,
                           mode='constant', cval=np.nan).reshape(xyz.shape[:-1])


def observe(volume, origin, pitch, axis):
    d = DIRECTIONS
    u,v = normals(d)
    phi = np.arange(8)*np.pi/4
    ring = np.cos(phi)[None,:,None]*u[:,None] + np.sin(phi)[None,:,None]*v[:,None]
    xyz = origin + DISTANCE[None,:,None]*d[:,None]/pitch
    mean = gaussian_filter(volume.astype(np.float32, copy=False), (.48/pitch)[::-1])
    radius_px = np.floor(.75 / pitch[::-1]).astype(int)
    core = maximum_filter(mean, size=2*radius_px+1)
    contrast = sample(core, xyz) - np.quantile(sample(mean, xyz[:,:,None]+2.8*ring[:,None]/pitch), .7, axis=2)
    score = contrast.reshape(len(d),3,4).mean(2).min(1)
    median = np.median(score)
    spread = max(1e-6, 1.4826*np.median(abs(score-median)))
    zscore = (score-median)/spread
    good = (score>0) & (zscore>=3) & ((contrast>0).sum(1)>=10)
    peaks = [i for i in np.flatnonzero(good) if i == NEAR[i][np.argmax(score[NEAR[i]])]]
    return dict(score=score, z=zscore, peaks=peaks, mean=mean, axis=axis, origin=origin, pitch=pitch)


def forward(o):
    return [i for i in o['peaks'] if DIRECTIONS[i]@o['axis'] > 0]


def match_pair(coarse, native):
    """Require agreement across scales, two separate lobes and an observed incoming ridge."""
    d = DIRECTIONS
    def candidates(i, others, angle):
        return [j for j in others if d[i]@d[j] >= np.cos(np.deg2rad(angle))]
    aligned = [i for i in forward(native) if native['z'][i]>=4 and candidates(i,forward(coarse),18)]
    if not any((-d[i])@native['axis'] >= np.cos(np.deg2rad(30)) for i in native['peaks']):
        return [], 'unresolved_incoming_ridge'
    if len(aligned)!=2:
        return [], 'unresolved_outgoing_count'
    a,b = aligned
    if d[a]@d[b] > np.cos(np.deg2rad(40)) or d[a]@d[b] < np.cos(np.deg2rad(140)):
        return [], 'unresolved_opening_angle'
    # A broad sheet or a fan of nearly equivalent directions has no resolved gap.
    middle = np.argmax(d @ (d[a]+d[b]))
    if native['score'][middle] > .5*min(native['score'][a],native['score'][b]):
        return [], 'unresolved_separation'
    for i in native['peaks']:
        if d[i]@native['axis']<0 and (-d[i])@native['axis']<np.cos(np.deg2rad(35)):
            if native['z'][i]>=4 and candidates(i,coarse['peaks'],18):
                return [], 'additional_incoming_ridge'
    return aligned, 'two_ridges'


def centerline(o, direction):
    """Follow local cross-section maxima inside a 1.25-µm tube; return offsets in µm."""
    d = DIRECTIONS[direction]
    u,v = normals(d[None,:])
    uv = np.arange(-1.25,1.26,.25)
    s,t=np.meshgrid(uv,uv)
    take=s*s+t*t<=1.25**2
    off=s[take,None]*u+t[take,None]*v
    stations=np.arange(1., DISTANCE[-1]+1)[:,None]*d
    positions=stations[:,None]+off
    intensity=sample(o['mean'],o['origin']+positions/o['pitch'])
    # Anchor the first sample at the measured tip and limit lateral drift to one
    # micron per micron advanced. Backtrack a continuous path through real voxels.
    gap=np.linalg.norm(off[:,None]-off[None,:],axis=2)
    trans=np.where(gap<=1.,gap**2,np.inf)
    scale=max(1e-5,np.median(np.ptp(intensity,axis=1)))
    cost=np.where(np.linalg.norm(off,axis=1)<=1.,np.sum(off*off,axis=1),np.inf)
    prev=[]
    for level in intensity:
        trial=cost[:,None]+trans
        best=trial.argmin(0)
        cost=trial[best,np.arange(len(off))]-(level-level.max())/scale
        prev.append(best)
    at=int(cost.argmin());indices=[]
    for best in reversed(prev):
        indices.append(at);at=int(best[at])
    return positions[np.arange(len(stations)),indices[::-1]]


def donor_daughters(donor, children, fork, pitch, axis, directions):
    """Match two separate original donor edges, preserving the incoming orientation."""
    children_here = children.get(fork, [])
    par = int(donor[fork][6])
    if par not in donor or len(children_here) < 2:
        return None
    pos = donor[fork][2:5] * pitch
    incoming = pos - donor[par][2:5] * pitch
    if np.linalg.norm(incoming) < .5 or incoming @ axis < .5*np.linalg.norm(incoming):
        return None
    matches = []
    for direction in directions:
        options = []
        for first in children_here:
            node = first
            while len(children.get(node, [])) == 1 and np.linalg.norm(donor[node][2:5]*pitch-pos)<3:
                node = children[node][0]
            delta = donor[node][2:5]*pitch-pos
            length = np.linalg.norm(delta)
            if length < 1:
                continue
            cosine = float(direction @ delta / length)
            if cosine >= np.cos(np.deg2rad(35)):
                options.append((first, cosine))
        matches.append(options)
    options = [(min(a[1], b[1]), a, b) for a in matches[0] for b in matches[1] if a[0]!=b[0]]
    if not options:
        return None
    _, a, b = max(options)
    return [[int(k), float(s)] for k,s in (a,b)]


def supported_prefix(observation, offsets, direction):
    """Stop at a sustained loss of local contrast on the traced positions."""
    u,v = normals(direction[None,:])
    phi = np.arange(8)*np.pi/4
    ring = 2.8*(np.cos(phi)[:,None]*u + np.sin(phi)[:,None]*v)
    xyz = observation['origin'] + offsets / observation['pitch']
    image = observation['mean']
    core = sample(image, xyz)
    side = sample(image, xyz[:,None]+ring/observation['pitch'])
    return core > np.quantile(side,.7,axis=1)
