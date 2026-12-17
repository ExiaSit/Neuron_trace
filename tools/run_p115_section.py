"""Finish a registered section using the frozen P00115 scorer and release morphology stages."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from tools.finalize_p115_soma import finalize_section
from tools.filter_p115_surface import export as surface
from tools.refine_p115_surface_sides import export as orthogonal
from tools.recover_p115_terminal_forks import export as terminal
from tools.filter_p115_surface import sha
from tools import export_resampled_section as step1


def main(args=None, *, body_manifest=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--section', required=True, type=Path, help='Registered section with model, neighbor and optical evidence')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--q04', type=Path, help='Reuse a frozen q04 export from this section')
    parser.add_argument('--workers', type=int, default=4)
    opt = parser.parse_args(args)
    sec, dest = opt.section.resolve(), opt.output.resolve()
    rows = json.loads((sec / 'input/cells.json').read_text())
    ids = {row['id'] for row in rows}
    if len(rows) != len(ids) or not ids:
        raise ValueError('Expected unique registered cells')
    dest.mkdir(parents=True, exist_ok=True)
    binding = {'section': str(sec), 'registry_sha256': sha(sec / 'input/cells.json'),
               'q04': str(opt.q04.resolve()) if opt.q04 else None}
    if body_manifest is not None:
        from algorithms.tracing.foreign_soma import REENTRY_VERSION
        binding.update(body_manifest_sha256=sha(body_manifest), cut_edge_reentry=REENTRY_VERSION)
    origin = dest / 'source.json'
    if origin.exists():
        if json.loads(origin.read_text()) != binding:
            raise ValueError('Output already bound to other inputs')
    else:
        with origin.open('x') as f:
            json.dump(binding, f, indent=2)
    q = opt.q04.resolve() if opt.q04 else dest / 'q04'
    if not opt.q04 and not (q / 'audit.json').exists():
        subprocess.run([sys.executable, str(sec / 'transfer_final.py'), '--out', str(q)], check=True)
    qa = json.loads((q / 'audit.json').read_text())
    if Path(qa['base']).resolve() != (sec / 'model/swc').resolve() or {r['id'] for r in qa['cells']} != ids:
        raise ValueError('q04 export belongs to another registry')
    signature = step1.identity()
    final = dest/'final'
    if final.exists():
        saved = json.loads((final/'audit.json').read_text())
        if saved.get('resampling') != signature or not (dest/'pre_resample/audit.json').is_file():
            raise ValueError('Previous output predates this resampling stage or uses another engine. Use a new output directory.')
    stages = [('soma', lambda: finalize_section(sec, dest/'soma', opt.workers, q04_dir=q)),
              ('surface_v2', lambda: surface(sec, dest/'soma/swc', q/'extension', dest/'surface_v2', opt.workers)),
              ('surface_v3', lambda: orthogonal(sec, dest/'surface_v2', dest/'surface_v3', opt.workers)),
              ('pre_resample', lambda: terminal(sec, dest/'surface_v3', dest/'pre_resample', opt.workers, body_manifest=body_manifest)),
              ('final', lambda: step1.export(dest/'pre_resample', final, rows, opt.workers, signature))]
    previous = {r['id']:r['sha256'] for r in qa['cells']}
    for name, execute in stages:
        folder = dest/name
        if not (folder/'audit.json').is_file():
            execute()
        audit = json.loads((folder/'audit.json').read_text())
        if name == 'final' and (audit.get('resampling') != signature or
                                audit.get('previous_audit_sha256') != sha(dest/'pre_resample/audit.json')):
            raise ValueError('Stored physical resampling result does not match its input or engine')
        if name in ('pre_resample','final') and body_manifest is not None and audit.get('cut_edge_reentry') != REENTRY_VERSION:
            raise ValueError('Stored final trees predate the cut-edge reentry check')
        if {r['id'] for r in audit['cells']} != ids:
            raise ValueError(f'Incomplete output at {folder}')
        for r in audit['cells']:
            cid = r['id']
            if previous[cid] != r['input_sha256'] or sha(folder/'swc'/(cid+'.swc')) != r['sha256']:
                raise ValueError(f'{name}: hash mismatch for {cid}')
        previous = {r['id']:r['sha256'] for r in audit['cells']}
    print(dest/'final/swc', flush=True)
    return 0
