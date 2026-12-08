"""Additional A4 implant-stress comparisons with readable, linked peak-ROI insets.

Run: python -B -m study_support.implant_stress_roi_figure
Only presentation is regenerated; all legacy manuscript figures are preserved.
"""
from pathlib import Path
import argparse
import gc
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager, patheffects
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import ConnectionPatch
import numpy as np
from PIL import Image
import pyvista as pv

from .manuscript import MODELS, load_model, peak_roi, write_csv
from .figure_style import stress_cmap, settings

DPI = 300
WIDTH_MM, HEIGHT_MM = 180, 230
HIGHLIGHT = '#d000b8'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sources(root, loads):
    groups = {}
    for load in loads:
        items = []
        for key in MODELS:
            item = load_model(root, key, load)
            if not item['available']:
                raise ValueError(f"{load} {key}: {item['reason']}")
            best = peak_roi(item['roi_rows'])
            hole = next(hole for hole in item['config']['holes'] if int(hole['id']) == int(best['hole_id']))
            selected = item['folder'] / 'output' / f"hole_{int(best['hole_id']):02d}_selected.vtu"
            if not selected.is_file():
                raise FileNotFoundError(selected)
            item.update(best=best, peak=hole, selected=selected)
            items.append(item)
        groups[load] = items
    return groups


def protect(root, groups):
    paths = {root / 'figure_style.json', root / 'final_manuscript_figures/shared_stress_scale.json'}
    for load, items in groups.items():
        paths.add(root / 'final_manuscript_figures/main' / f'{load}_implant_stress_comparison.png')
        paths.add(root / 'final_manuscript_figures' / f'{load}_peak_volume_average_regions.csv')
        for item in items:
            paths.update((item['vtu'], item['selected'], item['folder'] / 'output/hole_stress_summary.csv',
                          item['folder'] / 'plate_results.metadata.json', item['model_root'] / 'analysis_config.json',
                          item['model_root'] / 'run_state' / load / 'run_status.json'))
            config = item['model_root'] / 'run_state' / load / 'holes_fitted.json'
            paths.add(config if config.is_file() else item['model_root'] / 'config/holes_fitted.json')
            legacy = root / 'final_manuscript_figures/panel_sources'
            for suffix in ('_stress.png', '_stress_peak_roi.png'):
                path = legacy / (load + '_' + item['key'] + suffix)
                if path.is_file():
                    paths.add(path)
    return {str(path.relative_to(root)): sha256(path) for path in sorted(paths)}


def cylinder_lines(hole):
    center = np.asarray(hole['center_mm'], float)
    axis = np.asarray(hole['axis'], float)
    axis /= np.linalg.norm(axis)
    radius = float(hole['diameter_mm']) / 2
    half_height = float(hole['height_mm']) / 2
    u = np.cross(axis, [0, 0, 1])
    if np.linalg.norm(u) < 1e-8:
        u = np.cross(axis, [0, 1, 0])
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    angle = np.linspace(0, 2 * np.pi, 97)
    ring = radius * (np.cos(angle)[:, None] * u + np.sin(angle)[:, None] * v)
    lines = [center + sign * half_height * axis + ring for sign in (-1, 1)]
    for angle in (0, np.pi / 2, np.pi, 3 * np.pi / 2):
        offset = radius * (np.cos(angle) * u + np.sin(angle) * v)
        lines.append(np.array([center - half_height * axis + offset, center + half_height * axis + offset]))
    return lines


def render(item, path, clim, detail=False):
    width, height = (950, 950) if detail else (650, 1750)
    mesh = pv.read(item['selected'] if detail else item['vtu'])
    stress = np.asarray(mesh.cell_data['von_mises_MPa'], float)
    if not np.isfinite(stress).all() or (stress < 0).any():
        raise ValueError('Stress export must contain finite nonnegative MPa values')
    if detail:
        assert mesh.n_cells == int(item['best']['number_of_elements'])
    before = stress.copy()
    lines = cylinder_lines(item['peak'])
    center = np.asarray(item['peak']['center_mm'] if detail else mesh.center, float)
    xyz = np.vstack([mesh.points, *lines]) if detail else np.asarray(mesh.points)
    half_y = np.max(np.abs(xyz[:, 1] - center[1]))
    half_z = np.max(np.abs(xyz[:, 2] - center[2]))
    scale = max(half_z, half_y * height / width) * (1.16 if detail else 1.045)
    p = pv.Plotter(off_screen=True, window_size=(width, height))
    p.set_background('white')
    p.enable_anti_aliasing('ssaa')
    p.add_mesh(mesh, scalars='von_mises_MPa', preference='cell', cmap=stress_cmap(),
               clim=clim, show_scalar_bar=False, show_edges=False)
    # Exact configured cylinder, using sparse rims/generators instead of a dense wire cage.
    # White underlay keeps the magenta distinguishable against both hot and cool stresses.
    for points in lines:
        line = pv.lines_from_points(points)
        p.add_mesh(line, color='white', line_width=5.5, lighting=False)
        p.add_mesh(line, color=HIGHLIGHT, line_width=2.7, lighting=False)
    camera_position = center + [max(mesh.length, 20) * 4, 0, 0]
    p.camera_position = [camera_position, center, (0, 0, 1)]
    p.enable_parallel_projection()
    p.camera.parallel_scale = scale
    p.reset_camera_clipping_range()
    p.screenshot(str(path))
    p.close()
    np.testing.assert_array_equal(mesh.cell_data['von_mises_MPa'], before)
    with Image.open(path) as image:
        image.save(path, dpi=(DPI, DPI))
    peak = np.asarray(item['peak']['center_mm'], float)
    pixel = [width / 2 + (peak[1] - center[1]) * height / (2 * scale),
             height / 2 - (peak[2] - center[2]) * height / (2 * scale)]
    assert 0 < pixel[0] < width and 0 < pixel[1] < height
    del mesh
    gc.collect()
    return {'size_px': [width, height], 'peak_center_pixel': pixel,
            'camera_position_mm': camera_position.tolist(),
            'projected_cylinder_lines': [np.column_stack((width / 2 + (points[:, 1] - center[1]) * height / (2 * scale), height / 2 - (points[:, 2] - center[2]) * height / (2 * scale))).tolist() for points in lines],
            'camera_target_mm': center.tolist(), 'view_direction': [1, 0, 0],
            'view_up': [0, 0, 1], 'parallel_scale_mm': float(scale),
            'stress_arrays_unchanged': True}


def overlay_cylinder(ax, info, detail=False):
    """Exact orthographic projection as a vector outline with an opaque white halo."""
    for points in info['projected_cylinder_lines']:
        points = np.asarray(points, float)
        line, = ax.plot(points[:, 0], points[:, 1], color=HIGHLIGHT,
                        linewidth=1.15 if detail else 0.85, zorder=8)
        line.set_path_effects([patheffects.Stroke(linewidth=2.6 if detail else 2.0, foreground='white'),
                               patheffects.Normal()])


def global_axes(fig):
    ax = fig.add_axes([0.025, 0.035, 0.14, 0.078])
    ax.set_xlim(-0.28, 1.15)
    ax.set_ylim(-0.27, 1.15)
    ax.set_aspect('equal')
    ax.axis('off')
    for end, label in (((0.9, 0), 'Y'), ((0, 0.9), 'Z')):
        ax.annotate('', end, (0, 0), arrowprops=dict(arrowstyle='-|>', color='#424a51', lw=1.1, mutation_scale=9))
        ax.text(end[0] + (0.15 if label == 'Y' else 0), end[1] + (0.15 if label == 'Z' else 0),
                label, ha='center', va='center', fontsize=10)
    ax.plot(0, 0, marker='o', markerfacecolor='white', markeredgecolor='#424a51', markersize=5.5)
    ax.plot(0, 0, marker='.', color='#424a51', markersize=2.3)
    ax.text(-0.20, -0.21, 'X', fontsize=10, ha='center', va='center')


def validate_text(fig, insets, overview_axes, targets):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = [text for text in fig.texts if text.get_text().strip()]
    for ax in fig.axes:
        texts.extend(text for text in ax.texts if text.get_text().strip())
        texts.extend(text for text in (ax.title, ax.xaxis.label, ax.yaxis.label) if text.get_text().strip())
        if ax.axison:
            texts.extend(text for text in ax.get_xticklabels() + ax.get_yticklabels()
                         if text.get_visible() and text.get_text().strip())
    for index, text in enumerate(texts):
        box = text.get_window_extent(renderer)
        assert fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1), ('clipped', text.get_text())
        assert text.get_fontfamily() == ['Arial']
        for other in texts[index + 1:]:
            assert not box.overlaps(other.get_window_extent(renderer)), ('overlap', text.get_text(), other.get_text())
    for inset, overview, target in zip(insets, overview_axes, targets):
        assert not inset.bbox.overlaps(overview.bbox), 'Inset must not cover any part of the full implant view'
        pixel = overview.transData.transform(target)
        assert overview.bbox.contains(*pixel), 'Arrow must land on the actual ROI center'
    return len(texts)


def draw(root, items, out, render_dir, clim):
    load = items[0]['load_case']
    rows = []
    views = []
    style = {'font.family': 'Arial', 'font.size': 11, 'pdf.fonttype': 42, 'ps.fonttype': 42}
    with plt.rc_context(style):
        fig = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4), facecolor='white')
        fig.suptitle(load.capitalize() + ': implant von Mises stress', x=0.5, y=0.974,
                     ha='center', fontsize=15.5, fontweight='bold')
        fig.text(0.5, 0.938, 'Highlighted cylinder: highest regional volume-weighted mean',
                 ha='center', fontsize=10.5)
        insets, overviews, targets = [], [], []
        for index, item in enumerate(items):
            print('Rendering', load, item['key'], 'hole', item['best']['hole_id'], flush=True)
            x = (0.025, 0.52)[index % 2]
            y = (0.55, 0.155)[index // 2]
            w, h = 0.455, 0.33
            fig.text(x + w / 2, y + h + 0.028, f"({chr(97 + index)}) {item['name']}",
                     ha='center', va='center', fontsize=12, fontweight='bold')
            overview_file = render_dir / f"{load}_{item['key']}_overview.png"
            overview = render(item, overview_file, clim)
            ax = fig.add_axes([x + 0.005, y + 0.005, w * 0.40, h * 0.95])
            ax.imshow(plt.imread(overview_file), aspect='equal')
            overlay_cylinder(ax, overview)
            ax.axis('off')
            overviews.append(ax)
            targets.append(overview['peak_center_pixel'])
            fraction = 1 - overview['peak_center_pixel'][1] / overview['size_px'][1]
            center_y = y + h * np.clip(fraction, 0.40, 0.62)
            inset_width = w * 0.49
            inset_height = inset_width * WIDTH_MM / HEIGHT_MM
            inset_file = render_dir / f"{load}_{item['key']}_peak_roi.png"
            detail = render(item, inset_file, clim, detail=True)
            roi = fig.add_axes([x + w * 0.48, center_y - inset_height / 2, inset_width, inset_height])
            roi.imshow(plt.imread(inset_file), aspect='equal')
            overlay_cylinder(roi, detail, detail=True)
            roi.set_xticks([])
            roi.set_yticks([])
            for spine in roi.spines.values():
                spine.set_color(HIGHLIGHT)
                spine.set_linewidth(1.6)
            roi.set_title(f"Peak ROI: hole {int(item['best']['hole_id'])}", fontsize=11.5, fontweight='bold', pad=7)
            roi.text(0.5, -0.09, f"Mean: {float(item['best']['volume_weighted_mean_MPa']):.2f} MPa",
                     transform=roi.transAxes, ha='center', va='top', fontsize=11)
            insets.append(roi)
            arrow = ConnectionPatch(xyA=(0, 0.50), coordsA=roi.transAxes,
                                    xyB=overview['peak_center_pixel'], coordsB=ax.transData,
                                    arrowstyle='-|>', mutation_scale=11, linewidth=1.5,
                                    color=HIGHLIGHT, shrinkA=3, shrinkB=0, zorder=20)
            arrow.set_path_effects([patheffects.Stroke(linewidth=3.5, foreground='white'), patheffects.Normal()])
            fig.add_artist(arrow)
            rows.append({'model': item['key'], 'load_case': load, 'mesh_case': item['case'],
                         **item['best'], 'center_x_mm': item['peak']['center_mm'][0],
                         'center_y_mm': item['peak']['center_mm'][1], 'center_z_mm': item['peak']['center_mm'][2],
                         'criterion': 'largest predefined regional volume-weighted mean',
                         'source_mesh': str(item['vtu'].relative_to(root)),
                         'source_selected_mesh': str(item['selected'].relative_to(root))})
            views.append({'model': item['key'], 'hole_id': int(item['best']['hole_id']),
                          'overview': overview, 'detail': detail, 'inset_size_mm': [inset_width * WIDTH_MM] * 2,
                          'cylinder_overlay': 'exact projected cylinder rims and generators; magenta vector line with white halo',
                          'arrow_target': 'fitted cylinder center in the actual full-implant camera projection'})
        cax = fig.add_axes([0.245, 0.080, 0.65, 0.013])
        colorbar = fig.colorbar(ScalarMappable(norm=Normalize(*clim), cmap=stress_cmap()), cax=cax,
                               orientation='horizontal', extend='max', ticks=np.arange(clim[0], clim[1] + 1e-8, 25))
        colorbar.ax.tick_params(labelsize=10.5, length=3, pad=3)
        colorbar.set_label('von Mises stress (MPa)', fontsize=11, labelpad=5)
        global_axes(fig)
        text_count = validate_text(fig, insets, overviews, targets)
        for ax in overviews + insets:
            assert ax.get_aspect() == 1.0, 'Keep true projected geometric proportions'
        stem = out / f'{load}_implant_stress_comparison_readable_roi'
        fig.savefig(stem.with_suffix('.png'), dpi=DPI, facecolor='white')
        fig.savefig(stem.with_suffix('.pdf'), dpi=DPI, facecolor='white')
        plt.close(fig)
    write_csv(stem.with_suffix('.csv'), rows)
    with Image.open(stem.with_suffix('.png')) as image:
        assert all(abs(value - DPI) < 0.02 for value in image.info['dpi'])
        assert all(abs(px - mm / 25.4 * DPI) < 1 for px, mm in zip(image.size, (WIDTH_MM, HEIGHT_MM)))
        pixels, dpi = list(image.size), list(image.info['dpi'])
    print('Saved', stem.with_suffix('.png'), flush=True)
    return {'load_case': load, 'figure': str(stem.with_suffix('.png').relative_to(root)),
            'figure_size_mm': [WIDTH_MM, HEIGHT_MM], 'dpi': dpi, 'size_px': pixels,
            'stress_limits_MPa': list(clim), 'highlight_color': HIGHLIGHT, 'views': views,
            'validation': {'font': 'Arial', 'visible_texts_checked': text_count, 'text_overlap_and_clipping': 'PASS',
                           'insets_clear_of_full_implants': 'PASS', 'arrows_land_on_actual_roi_centers': 'PASS',
                           'four_linked_peak_insets': len(insets) == 4, 'equal_geometry_aspect': 'PASS'}}


def build(root, loads=('torsion', 'compression')):
    root = Path(root).resolve()
    font_file = font_manager.findfont('Arial', fallback_to_default=False)
    groups = sources(root, loads)
    before = protect(root, groups)
    old_style = json.loads((root / 'final_manuscript_figures/shared_stress_scale.json').read_text())
    clim = (float(old_style['min_MPa']), float(old_style['max_MPa']))
    assert clim == (0.0, float(settings()['stress_max_MPa']))
    out = root / 'final_manuscript_figures/main'
    render_dir = root / 'final_manuscript_figures/panel_sources/readable_implant_stress_roi'
    render_dir.mkdir(parents=True, exist_ok=True)
    results = [draw(root, items, out, render_dir, clim) for items in groups.values()]
    assert before == protect(root, groups), 'An original scientific source or original manuscript figure was modified'
    for result in results:
        load = result['load_case']
        audit = {'purpose': 'Additional readable presentation; original figures preserved',
                 'font_file': font_file, 'original_source_hashes_unchanged': before,
                 'colormap': 'unchanged stress_turbo_low_range with linear physical MPa limits and over-range extension',
                 'scientific_convention': 'Peak ROI is the highest predefined cylinder volume-mean; no element maximum substituted',
                 'numerical_computations': 'none; read current final stress exports, original selected meshes and original regional means',
                 **result}
        (render_dir / f'{load}_provenance.json').write_text(json.dumps(audit, indent=2) + '\n', encoding='utf-8')
        caption = (f'{load.capitalize()} implant von Mises stress and enlarged peak regional averaging volumes. '
                   'The finest configured mesh is shown for each reconstruction. Panels: (a) transverse plate, (b) dovetail plate, '
                   '(c) transverse nail, and (d) dovetail nail. Magenta cylinders identify the predefined region with the highest '
                   'volume-weighted mean implant stress; labels give its actual hole number and mean in MPa. '
                   'Arrows link each enlarged region to its fitted center on the full implant. Enlargements show the original selected '
                   'implant elements and the exact configured cylinder, whose projected outlines are overlaid for visibility. Full views and close-ups use global +X viewing with global Z up. '
                   'Each implant overview is fitted separately, and enlarged regions have their own scale. '
                   'All eight panels across both load cases retain the same original 0-150 MPa display range, contrast-enhanced colormap '
                   'and upper over-range colour. Numerical stresses and regional means are unchanged. '
                   'A peak regional mean is not a peak individual-element stress. Existing scientific quality flags remain applicable.\n\n'
                   '180 x 230 mm; insert at 180 mm width on portrait A4. PNG: 300 dpi; PDF: embedded Arial text. '
                   'This is an additional figure; the original implant stress comparison is preserved.\n\n'
                   f'Regenerate: `python -B -m study_support.implant_stress_roi_figure --load-case {load}`\n')
        (out / f'{load}_implant_stress_comparison_readable_roi.md').write_text(caption, encoding='utf-8')
    print('Verified: original figures and inputs unchanged; exact ROI centers and means; no text overlap; 300 dpi.', flush=True)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--load-case', choices=('torsion', 'compression', 'both'), default='both')
    args = parser.parse_args()
    build(args.root, ('torsion', 'compression') if args.load_case == 'both' else (args.load_case,))