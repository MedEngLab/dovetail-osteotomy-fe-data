"""Shared display settings; never used by numerical integration or ROI selection."""
from pathlib import Path
import json, os, struct, zlib
import numpy as np

DPI = 300
ISO_DIRECTION = np.array([1., 1., 1.]) / np.sqrt(3.)


def settings():
    explicit = os.environ.get('FEMUR_FIGURE_STYLE')
    candidates = [Path(explicit)] if explicit else []
    candidates += [p / 'figure_style.json' for p in Path(__file__).resolve().parents]
    for path in candidates:
        if path.is_file():
            return json.loads(path.read_text(encoding='utf-8'))
    return {'pressure_max_MPa': 10., 'stress_max_MPa': 200.,
            'normal_abs_max_mm': 1., 'tangent_max_mm': 1.}


def camera(plotter, mode='isometric', normal=None):
    center = np.asarray(plotter.center)
    direction = ISO_DIRECTION if mode == 'isometric' else np.asarray(normal, float)
    up = (0., 0., 1.) if mode == 'isometric' or abs(direction[2]) < .8 else (0., 1., 0.)
    plotter.camera_position = [center + direction * max(plotter.length, 1.) * 3, center, up]
    plotter.enable_parallel_projection()
    plotter.reset_camera()


def stamp_png(path):
    """Set PNG physical resolution losslessly: retain every IDAT byte/pixel."""
    path = Path(path)
    data = path.read_bytes()
    if data[:8] != b'\x89PNG\r\n\x1a\n':
        raise ValueError(f'Not a PNG: {path}')
    ppm = round(DPI / .0254)
    payload = struct.pack('>IIB', ppm, ppm, 1)
    chunk = struct.pack('>I', 9) + b'pHYs' + payload + struct.pack('>I', zlib.crc32(b'pHYs' + payload))
    output = bytearray(data[:8]); offset = 8
    while offset < len(data):
        size = struct.unpack('>I', data[offset:offset + 4])[0]
        kind = data[offset + 4:offset + 8]
        end = offset + size + 12
        if kind != b'pHYs':
            output.extend(data[offset:end])
        if kind == b'IHDR':
            output.extend(chunk)
        offset = end
    if bytes(output) != data:
        temporary = path.with_name(path.name + '.tmp')
        temporary.write_bytes(output); os.replace(temporary, path)


def nice_upper(value):
    if value <= 0: return 1.
    decade = 10. ** np.floor(np.log10(value))
    return float(np.ceil(value / decade * 2) / 2 * decade)


def stress_cmap():
    """Allocate more colour variation to low stresses; retain physical MPa axes."""
    from matplotlib import colormaps
    from matplotlib.colors import ListedColormap
    return ListedColormap(colormaps['turbo'](np.sqrt(np.linspace(0.,1.,256))),name='stress_turbo_low_range')
