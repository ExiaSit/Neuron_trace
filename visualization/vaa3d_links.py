"""Wire offline review links to the installed Vaa3D open-set desktop protocol."""
from html import escape, unescape
from pathlib import Path
import re
from urllib.parse import unquote, urlencode

import numpy as np
import tifffile

NOTE = ('<p data-vaa3d-help="1">点击“在 Vaa3D 中打开”会请求本机 Vaa3D 加载原图和骨架。'
        '浏览器询问时选择“打开 Vaa3D”。需要在可访问这些服务器路径的桌面浏览器中使用。'
        '“手动加载清单”可在 Vaa3D 的 File → Open 中打开。</p>')


def open_url(ano, converted):
    ano = Path(ano).resolve()
    entries = []
    for line in ano.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        key, value = line.split('=', 1)
        path = (ano.parent / value.strip()).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        entries.append((key.strip(), path))
    images = [p for key, p in entries if key == 'RAWIMG']
    skeletons = [p for key, p in entries if key == 'SWCFILE']
    if len(images) != 1 or not skeletons or any(k not in ('RAWIMG', 'SWCFILE') for k, _ in entries):
        raise ValueError(f'Expected one raw volume and SWC overlays in {ano}')
    raw = images[0]
    # The installed handler accepts TIFF and v3dpbd for image sets.
    if raw.suffix.lower() == '.v3draw':
        if raw not in converted:
            from v3dpy.loaders import Raw
            volume = Raw().load(str(raw))
            if volume.ndim != 4 or volume.shape[0] != 1:
                raise ValueError(f'Expected single-channel CZYX data in {raw}')
            # Keep the launch copy with the review even when RAWIMG links to
            # an immutable acquisition or a previous experiment.
            tiff = ano.parent / (raw.stem + '_vaa3d.tif')
            if not tiff.exists():
                temp = tiff.with_suffix('.tmp.tif')
                tifffile.imwrite(temp, volume[0], photometric='minisblack', metadata={'axes': 'ZYX'})
                temp.replace(tiff)
            if not np.array_equal(tifffile.imread(tiff), volume[0]):
                raise ValueError(f'Existing display TIFF differs from {raw}')
            converted[raw] = tiff
        raw = converted[raw]
    return image_url(raw, skeletons)


def image_url(image, skeletons=()):
    """Build a desktop open-set URL for a volume and optional overlays."""
    raw = Path(image).resolve()
    skeletons = [Path(p).resolve() for p in skeletons]
    for path in (raw, *skeletons):
        if not path.is_file():
            raise FileNotFoundError(path)
    if raw.suffix.lower() not in ('.tif', '.tiff', '.v3dpbd'):
        raise ValueError(f'Unsupported image for installed Vaa3D handler: {raw}')
    if any(p.suffix.lower() not in ('.swc', '.eswc') for p in skeletons):
        raise ValueError('Unsupported skeleton suffix')
    return 'vaa3d://open?' + urlencode([('image', str(raw))] + [('swc', str(p)) for p in skeletons])


def wire_review_links(root):
    """Upgrade ANO links in generated pages, preserving manual file access."""
    converted = {}
    count = 0
    pattern = re.compile(r'<a\b([^>]*?)href=(["\'])([^"\']+\.ano)\2([^>]*)>(.*?)</a>', re.I | re.S)
    for page in sorted(Path(root).rglob('*.html')):
        if page.is_symlink():
            continue
        text = page.read_text()
        replacements = 0
        def replace(match):
            nonlocal replacements
            prefix, quote, href, suffix, label = match.groups()
            if 'download' in prefix + suffix or label == '手动加载清单':
                return match.group(0)
            ano = (page.parent / unquote(unescape(href))).resolve()
            url = open_url(ano, converted)
            replacements += 1
            title = re.sub('<[^>]+>', '', unescape(label)).replace('Vaa3D', '').strip()
            title = re.sub(r'^(查看|加载|打开)', '', title)
            return (f'<a href="{escape(url, quote=True)}">在 Vaa3D 中打开{escape(title)}</a>'
                    f' · <a href="{escape(unescape(href), quote=True)}" download>手动加载清单</a>')
        updated = pattern.sub(replace, text)
        if replacements:
            if 'data-vaa3d-help' not in updated:
                updated = re.sub(r'(<h1\b[^>]*>.*?</h1>)', lambda m: m[0]+NOTE, updated, count=1, flags=re.I | re.S)
            page.write_text(updated)
            count += replacements
    return count


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directories', nargs='+', type=Path)
    for directory in parser.parse_args().directories:
        print(directory, wire_review_links(directory), 'launch links')
