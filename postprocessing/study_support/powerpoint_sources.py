"""Extract embedded PowerPoint sources for the optional manuscript panels."""
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree as ET
from zipfile import ZipFile
import hashlib
import json
import posixpath
import re

NS = {'p': 'http://schemas.openxmlformats.org/presentationml/2006/main',
      'a': 'http://schemas.openxmlformats.org/drawingml/2006/main',
      'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
RELATIONSHIPS = 'http://schemas.openxmlformats.org/package/2006/relationships'


def prepare_sources(powerpoint, review, root):
    """Write local image sources and XML inventory without changing the presentation."""
    from PIL import Image
    powerpoint = Path(powerpoint).expanduser().resolve()
    root = Path(root).resolve()
    review = Path(review).resolve()
    if not powerpoint.is_file():
        raise FileNotFoundError(powerpoint)
    if not review.is_relative_to(root):
        raise ValueError('Extracted sources must remain within the project.')
    review.mkdir(parents=True, exist_ok=True)
    inventory = {'source': str(powerpoint),
                 'sha256': hashlib.sha256(powerpoint.read_bytes()).hexdigest(),
                 'slides': {}}
    with ZipFile(powerpoint) as archive:
        names = set(archive.namelist())
        for member in names:
            if member.startswith('ppt/media/') and not member.endswith('/'):
                target = review / PurePosixPath(member).name
                target.write_bytes(archive.read(member))
        slides = sorted((name for name in names if re.fullmatch(r'ppt/slides/slide\d+\.xml', name)),
                        key=lambda name: int(re.search(r'slide(\d+)\.xml', name).group(1)))
        for name in slides:
            number = re.search(r'slide(\d+)\.xml', name).group(1)
            document = ET.fromstring(archive.read(name))
            relationships = 'ppt/slides/_rels/' + PurePosixPath(name).name + '.rels'
            links = {}
            if relationships in names:
                for item in ET.fromstring(archive.read(relationships)):
                    if item.get('TargetMode') != 'External':
                        target = item.get('Target', '')
                        links[item.get('Id')] = (target.lstrip('/') if target.startswith('/') else
                                                posixpath.normpath(posixpath.join('ppt/slides', target)))
            shapes = []
            tree = document.find('p:cSld/p:spTree', NS)
            if tree is None:
                continue
            for element in tree:
                kind = element.tag.rsplit('}', 1)[-1]
                if kind not in ('pic', 'sp', 'cxnSp', 'graphicFrame', 'grpSp'):
                    continue
                identity = element.find('.//p:cNvPr', NS)
                texts = [node.text for node in element.findall('.//a:t', NS) if node.text]
                row = {'type': kind, 'id': '' if identity is None else identity.get('id', ''),
                       'name': '' if identity is None else identity.get('name', ''),
                       'texts': texts, 'xml': ET.tostring(element, encoding='unicode')}
                blip = element.find('.//a:blip', NS)
                if blip is not None:
                    media = links.get(blip.get('{' + NS['r'] + '}embed'))
                    if media in names:
                        target = review / PurePosixPath(media).name
                        row.update(media=media, extracted=target.relative_to(root).as_posix(),
                                   sha256=hashlib.sha256(target.read_bytes()).hexdigest())
                        with Image.open(target) as image:
                            row.update(size_px=list(image.size), mode=image.mode)
                shapes.append(row)
            inventory['slides'][number] = {
                'texts': [node.text for node in document.findall('.//a:t', NS) if node.text],
                'shapes': shapes}
    target = review / 'inventory.json'
    target.write_text(json.dumps(inventory, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return inventory
