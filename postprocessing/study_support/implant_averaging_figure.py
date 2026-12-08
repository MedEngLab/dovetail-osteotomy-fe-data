"""Draw the supplementary implant-numbering/averaging illustration from real meshes.

Run from the suite root with: python -m study_support.implant_averaging_figure
This presentation-only command reads mesh geometry and fitted region definitions;
it never reads stress values, selects averaging elements, or reruns an analysis.
"""
from pathlib import Path
import argparse
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image
import pyvista as pv

DPI = 300
RED = '#d02028'
VIEW = np.array([1.0, 0.50, 0.18])
VIEW /= np.linalg.norm(VIEW)
RIGHT = np.cross([0.0, 0.0, 1.0], VIEW)
RIGHT /= np.linalg.norm(RIGHT)
UP = np.cross(VIEW, RIGHT)
NAME = 'implant_hole_numbering_and_volume_averaging_regions'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_geometry(root, kind):
    model = root / ('transverse ' + kind + ' analysis')
    config_path = model / 'run_state/torsion/holes_fitted.json'
    if not config_path.is_file():
        config_path = model / 'config/holes_fitted.json'
    config = json.loads(config_path.read_text(encoding='utf-8'))
    profile = json.loads((model / 'analysis_config.json').read_text(encoding='utf-8'))
    mesh_path = model / profile['load_cases']['torsion']['studies'] / 'A/plate_results.vtu'
    holes = sorted(config['holes'], key=lambda hole: int(hole['id']))
    assert [int(hole['id']) for hole in holes] == profile['hole_ids']
    for hole in holes:
        assert np.isclose(hole['diameter_mm'], profile['roi']['diameter_mm'])
        assert np.isclose(hole['height_mm'], profile['roi']['height_mm'])
        assert np.isfinite(hole['center_mm']).all()
        assert np.isclose(np.linalg.norm(hole['axis']), 1.0)
    expected = list(range(1, 9)) if kind == 'plate' else [2, 3]
    assert [int(hole['id']) for hole in holes] == expected
    labels = config.get('hole_labels') or holes
    assert sorted(int(label['id']) for label in labels) == (list(range(1, 9)) if kind == 'plate' else [1, 2, 3, 4])
    # Remove all result arrays before rendering. Only the actual surface is used.
    geometry = pv.read(mesh_path).extract_surface(algorithm='dataset_surface', nonlinear_subdivision=2)
    geometry.clear_data()
    return dict(kind=kind, surface=geometry, holes=holes, labels=labels,
                mesh_path=mesh_path, config_path=config_path,
                source_hashes={str(path.relative_to(root)): digest(path) for path in (mesh_path, config_path)})


def cylinder(plotter, hole):
    center = np.asarray(hole['center_mm'], float)
    axis = np.asarray(hole['axis'], float)
    axis /= np.linalg.norm(axis)
    radius = float(hole['diameter_mm']) / 2.0
    half_height = float(hole['height_mm']) / 2.0
    geometry = pv.Cylinder(center=center, direction=axis, radius=radius,
                           height=2 * half_height, resolution=128, capping=True)
    plotter.add_mesh(geometry, color=RED, opacity=0.14, show_scalar_bar=False,
                     lighting=False, smooth_shading=True)
    u = np.cross(axis, [0, 0, 1])
    if np.linalg.norm(u) < 1e-8:
        u = np.cross(axis, [0, 1, 0])
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    angles = np.linspace(0, 2 * np.pi, 129)
    ring = radius * (np.cos(angles)[:, None] * u + np.sin(angles)[:, None] * v)
    for sign in (-1, 1):
        plotter.add_mesh(pv.lines_from_points(center + sign * half_height * axis + ring),
                         color=RED, line_width=2.5, lighting=False)
    for angle in (0, np.pi / 2, np.pi, 3 * np.pi / 2):
        offset = radius * (np.cos(angle) * u + np.sin(angle) * v)
        plotter.add_lines(np.array([center - half_height * axis + offset,
                                   center + half_height * axis + offset]),
                         color=RED, width=2.0)


def render(item, path, detail=False):
    width, height = (1150, 950) if detail else (850, 2100)
    surface = item['surface']
    holes = item['holes']
    if detail:
        holes = [next(h for h in holes if int(h['id']) == 3)]
        center = np.asarray(holes[0]['center_mm'], float)
        # Crop a continuous piece of implant surface, never the selected FE elements.
        surface = surface.clip(normal=(0, 0, 1), origin=center + [0, 0, -10.5], invert=False)
        surface = surface.clip(normal=(0, 0, 1), origin=center + [0, 0, 10.5], invert=True)
    points = np.asarray(surface.points)
    projected = np.column_stack((points @ RIGHT, points @ UP))
    bounds = np.array([projected.min(axis=0), projected.max(axis=0)])
    center = points.mean(axis=0)
    target = bounds.mean(axis=0)
    center += (target[0] - center @ RIGHT) * RIGHT + (target[1] - center @ UP) * UP
    half_height = max(np.ptp(projected[:, 1]) / 2, np.ptp(projected[:, 0]) / 2 * height / width)
    half_height *= 1.15 if detail else 1.055
    # Leave a clear column for the hole numbers to the right of the implant.
    if not detail:
        center += RIGHT * (0.11 * 2 * half_height * width / height)
    plotter = pv.Plotter(off_screen=True, window_size=(width, height))
    plotter.set_background('white')
    plotter.enable_anti_aliasing('ssaa')
    plotter.enable_depth_peeling(number_of_peels=12, occlusion_ratio=0)
    plotter.add_mesh(surface, color='#aeb6bc', opacity=0.78 if detail else 0.88,
                     smooth_shading=True, show_edges=False, show_scalar_bar=False,
                     ambient=0.35, diffuse=0.65, specular=0.12)
    for hole in holes:
        cylinder(plotter, hole)
    plotter.camera_position = [center + VIEW * max(item['surface'].length * 4, 100), center, UP]
    plotter.enable_parallel_projection()
    plotter.camera.parallel_scale = half_height
    plotter.reset_camera_clipping_range()
    plotter.screenshot(str(path))
    plotter.close()
    with Image.open(path) as image:
        image.save(path, dpi=(DPI, DPI))

    def image_coordinates(world):
        world = np.asarray(world, float) - center
        return np.array([width / 2 + (world @ RIGHT) * height / (2 * half_height),
                         height / 2 - (world @ UP) * height / (2 * half_height)])
    return dict(width=width, height=height, project=image_coordinates,
                camera_center_mm=center.tolist(), parallel_scale_mm=float(half_height),
                implant_right_px=float(image_coordinates(points[np.argmax(points @ RIGHT)])[0]))


def label_overview(ax, item, info, label_records):
    label_x = min(info['width'] * 0.91, info['implant_right_px'] + info['width'] * 0.19)
    for label in item['labels']:
        x, y = info['project'](label['center_mm'])
        ax.plot([x + 14, label_x - 26], [y, y], color='#525b63', linewidth=0.8, zorder=2)
        text = ax.text(label_x, y, str(int(label['id'])), va='center', ha='left',
                       fontsize=20, fontweight='bold', color='#1e252b', zorder=3)
        label_records.append((item['kind'], int(label['id']), text))


def coordinate_system(fig):
    ax = fig.add_axes([0.49, 0.395, 0.11, 0.13])
    ax.set_xlim(-0.63, 1.13)
    ax.set_ylim(-0.6, 1.2)
    ax.set_aspect('equal')
    ax.axis('off')
    for name, direction in zip(('X', 'Y', 'Z'), np.eye(3)):
        end = np.array([direction @ RIGHT, direction @ UP])
        ax.annotate('', end, (0, 0), arrowprops=dict(arrowstyle='-|>', color='#303941', lw=1.35, mutation_scale=11))
        end += end / np.linalg.norm(end) * 0.16
        ax.text(*end, name, fontsize=12, ha='center', va='center')
    ax.text(0.45, -0.55, 'Global axes', fontsize=10, ha='center', va='center')


def build(root):
    root = Path(root).resolve()
    out = root / 'final_manuscript_figures'
    panel_dir = out / 'panel_sources/implant_averaging_regions'
    panel_dir.mkdir(parents=True, exist_ok=True)
    font_path = font_manager.findfont('Arial', fallback_to_default=False)
    items = [load_geometry(root, kind) for kind in ('plate', 'nail')]
    provenance = {'figure': NAME, 'dpi': DPI, 'font': 'Arial', 'font_file': font_path,
                  'camera_direction': VIEW.tolist(), 'camera_up': UP.tolist(),
                  'coordinate_system': 'one global XYZ triad; identical orientation in all four views',
                  'overview_scale': 'each overview fitted separately; not a common physical length scale',
                  'geometry': 'original exported undeformed implant surface; no stress arrays or selected elements rendered',
                  'regions': [], 'sources': {}, 'views': {}}
    with plt.rc_context({'font.family': 'Arial', 'font.size': 12, 'pdf.fonttype': 42, 'ps.fonttype': 42}):
        fig = plt.figure(figsize=(10.8, 8.4), facecolor='white')
        fig.suptitle('Implant hole numbering and volume-averaging regions',
                     x=0.5, y=0.976, fontsize=20, fontweight='bold', color='#1e252b')
        axes = []
        labels = []
        for item, x in zip(items, (0.025, 0.30)):
            path = panel_dir / (item['kind'] + '_overview.png')
            info = render(item, path)
            ax = fig.add_axes([x, 0.115, 0.265, 0.785])
            ax.imshow(plt.imread(path), aspect='equal')
            ax.set_xlim(0, info['width'])
            ax.set_ylim(info['height'], 0)
            ax.axis('off')
            ax.set_title(('(a) Plate' if item['kind'] == 'plate' else '(b) Nail'),
                         fontsize=17, fontweight='bold', pad=10)
            label_overview(ax, item, info, labels)
            axes.append(ax)
            provenance['sources'].update(item['source_hashes'])
            provenance['regions'].extend({'implant': item['kind'], **hole} for hole in item['holes'])
            provenance['views'][item['kind'] + '_overview'] = {key: value for key, value in info.items() if key != 'project'}
        for item, y in zip(items, (0.545, 0.155)):
            path = panel_dir / (item['kind'] + '_hole_3_detail.png')
            info = render(item, path, detail=True)
            ax = fig.add_axes([0.635, y, 0.335, 0.295])
            ax.imshow(plt.imread(path), aspect='equal')
            ax.axis('off')
            ax.set_title(item['kind'].capitalize() + ' region: hole 3', fontsize=15, fontweight='bold', pad=8)
            hole = item['holes'][0]
            ax.text(0.5, -0.035, f"Diameter {hole['diameter_mm']:g} mm; height {hole['height_mm']:g} mm",
                    transform=ax.transAxes, ha='center', va='top', fontsize=12)
            axes.append(ax)
            provenance['views'][item['kind'] + '_detail'] = {key: value for key, value in info.items() if key != 'project'}
        coordinate_system(fig)
        fig.legend([Line2D([0], [0], color=RED, lw=2.5)], ['Cylindrical averaging region'],
                   loc='lower center', bbox_to_anchor=(0.77, 0.025), frameon=False, fontsize=12)
        fig.text(0.245, 0.031, 'Overview scales fitted separately', ha='center', fontsize=10, color='#59616a')
        fig.canvas.draw()
        assert all(axis.get_aspect() == 1.0 for axis in axes), 'Geometry must retain its true projected proportions'
        renderer = fig.canvas.get_renderer()
        # Confirm every requested number fits and cannot overlap another number.
        boxes = []
        for kind, hole_id, text in labels:
            box = text.get_window_extent(renderer)
            assert fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1)
            assert not any(box.overlaps(previous) for previous in boxes), 'Hole labels overlap'
            assert text.get_fontfamily() == ['Arial']
            boxes.append(box)
        assert len(labels) == 12
        # Include titles, dimensions, legend and coordinate-system labels.
        texts = list(fig.texts)
        for axis in fig.axes:
            texts.extend(axis.texts)
            texts.append(axis.title)
        for legend in fig.legends:
            texts.extend(legend.get_texts())
        texts = [text for text in texts if text.get_visible() and text.get_text().strip()]
        for index, text in enumerate(texts):
            box = text.get_window_extent(renderer)
            assert fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1), text.get_text()
            for other in texts[index + 1:]:
                assert not box.overlaps(other.get_window_extent(renderer)), (text.get_text(), other.get_text())
        provenance['validation'] = {'hole_labels': {kind: [hole_id for k, hole_id, _ in labels if k == kind] for kind in ('plate', 'nail')},
                                    'cylinder_count': len(provenance['regions']), 'number_font_size_pt': 20,
                                    'label_overlap_check': 'PASS (all text, including coordinates, titles and legend)', 'no_stress_scale': True,
                                    'no_selected_elements': True, 'source_geometry_unmodified': True, 'undistorted_geometry_aspect': True}
        png = out / 'supplementary' / (NAME + '.png')
        png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png, dpi=DPI, facecolor='white')
        fig.savefig(png.with_suffix('.pdf'), dpi=DPI, facecolor='white')
        plt.close(fig)
    with Image.open(png) as image:
        assert image.size == (3240, 2520)
        assert all(abs(value - DPI) < 0.02 for value in image.info['dpi'])
        provenance['validation'].update(image_size_px=list(image.size), png_dpi=list(image.info['dpi']))
    for source, expected_hash in provenance['sources'].items():
        assert digest(root / source) == expected_hash, 'Scientific input changed'
    (panel_dir / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n', encoding='utf-8')
    (png.with_suffix('.md')).write_text(
        'Supplementary figure. Implant hole numbering and cylindrical regions used for regional implant volume-mean von Mises stress. '
        'The actual transverse plate and nail geometries illustrate the numbering convention: plate holes 1-8 and nail holes 1-4, '
        'ordered proximal to distal. Red cylinders show all predefined averaging regions: diameter 5.5 mm and height 8 mm at plate holes 1-8; '
        'diameter 5.5 mm and height 12 mm at nail holes 2 and 3. Nail holes 1 and 4 are numbered but have no averaging cylinder. '
        'Hole 3 is enlarged for each implant. All four views use the same camera orientation and the shared global XYZ coordinate system. '
        'Overview scales are fitted separately. Cylinders are geometric selection regions; the numerical method uses full volumes of intersecting '
        'implant elements, so the averaging volume is not the cylinder volume. No stress field, stress scale, mesh edges, or selected elements are shown.\n\n'
        'Regenerate from the project root: `python -B -m study_support.implant_averaging_figure`\n',
        encoding='utf-8')
    print(png, flush=True)
    print('Verified: 12 hole numbers, 10 exact configured cylinders, Arial, 300 dpi, unchanged source files.', flush=True)
    return png


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    build(parser.parse_args().root)