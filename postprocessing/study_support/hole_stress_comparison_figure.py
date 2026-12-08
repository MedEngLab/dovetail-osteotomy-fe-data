"""Combine finest-mesh regional stress results into A4-friendly supplementary figures.

Presentation only: reads existing validated CSV exports and redraws the original
blue stress-by-hole bar style with a shared, zero-based y-axis for each load case.
Run: python -B -m study_support.hole_stress_comparison_figure
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
import numpy as np
from PIL import Image

from .manuscript import MODELS, load_model

DPI = 300
WIDTH_MM, HEIGHT_MM = 180, 205
METRIC = 'volume_weighted_mean_MPa'
BLUE = '#1f77b4'


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, rows):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def select_sources(root, load):
    items = []
    for key in MODELS:
        item = load_model(root, key, load)
        if not item['available']:
            raise ValueError(f"{load} {key}: {item['reason']}")
        sizes = item['profile']['mesh_sizes_mm']
        assert item['case'] == min(sizes, key=sizes.get), 'Use the finest configured screw-hole refinement'
        rows = sorted(item['roi_rows'], key=lambda row: int(row['hole_id']))
        ids = [int(row['hole_id']) for row in rows]
        expected = list(range(1, 9)) if item['profile']['implant_kind'] == 'plate' else [2, 3]
        assert ids == expected, 'Keep the physical hole numbers; no zero bars for unaveraged nail holes'
        means = np.array([float(row[METRIC]) for row in rows])
        assert np.isfinite(means).all() and (means >= 0).all()
        assert all(int(row['number_of_elements']) > 0 and float(row['selected_element_volume_mm3']) > 0 for row in rows)
        image = item['folder'] / 'output/figures/05_volume_weighted_stress_by_hole_clean.png'
        if not image.is_file():
            raise FileNotFoundError(image)
        item.update(roi_rows=rows, original_figure=image)
        items.append(item)
    return items


def protect_sources(root, groups):
    paths = {root / 'final_manuscript_figures/availability.csv'}
    for items in groups.values():
        for item in items:
            paths.update((item['folder'] / 'output/hole_stress_summary.csv', item['original_figure'],
                          item['folder'] / 'plate_results.metadata.json', item['model_root'] / 'analysis_config.json',
                          item['model_root'] / 'run_state' / item['load_case'] / 'run_status.json'))
    return {str(path.relative_to(root)): sha256(path) for path in sorted(paths)}


def shared_y_axis(items):
    maximum = max(float(row[METRIC]) for item in items for row in item['roi_rows'])
    ticks = MaxNLocator(nbins=6, steps=[1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]).tick_values(0, max(maximum * 1.16, 1))
    return float(ticks[-1]), ticks


def validate_layout(fig, axes, value_texts):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = list(fig.texts)
    for ax in axes:
        texts.extend([ax.title, *ax.get_xticklabels(), *ax.get_yticklabels()])
    texts.extend(value_texts)
    texts = [text for text in texts if text.get_visible() and text.get_text().strip()]
    for index, text in enumerate(texts):
        box = text.get_window_extent(renderer)
        assert fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1), ('Text clipped', text.get_text())
        assert text.get_fontfamily() == ['Arial']
        for other in texts[index + 1:]:
            assert not box.overlaps(other.get_window_extent(renderer)), ('Text overlap', text.get_text(), other.get_text())
    for text in value_texts:
        box = text.get_window_extent(renderer)
        assert box.y1 < text.axes.bbox.y1, 'Bar label exceeds common y-axis'
    return len(texts)


def draw(root, items, out):
    load = items[0]['load_case']
    upper, ticks = shared_y_axis(items)
    rows_out = []
    style = {'font.family': 'Arial', 'font.size': 11, 'axes.titlesize': 12.5,
             'axes.labelsize': 11.5, 'xtick.labelsize': 10.5, 'ytick.labelsize': 10.5,
             'pdf.fonttype': 42, 'ps.fonttype': 42}
    with plt.rc_context(style):
        fig, grid = plt.subplots(2, 2, figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4),
                                 sharey=True, facecolor='white')
        fig.subplots_adjust(left=0.115, right=0.985, bottom=0.085, top=0.875,
                            hspace=0.32, wspace=0.21)
        axes = list(grid.flat)
        fig.suptitle(load.capitalize() + ': regional implant stress',
                     fontsize=16, fontweight='bold', x=0.5, y=0.965, ha='center')
        fig.text(0.5, 0.923, 'Volume-weighted mean von Mises stress by screw hole',
                 ha='center', fontsize=11)
        fig.supxlabel('Screw hole (proximal → distal)', x=0.55, y=0.025, fontsize=12)
        fig.supylabel('Volume-weighted mean von Mises stress (MPa)', x=0.018, fontsize=11.5)
        value_texts = []
        for letter, ax, item in zip('abcd', axes, items):
            rows = item['roi_rows']
            values = np.array([float(row[METRIC]) for row in rows])
            x = np.arange(len(rows))
            bars = ax.bar(x, values, width=0.72, color=BLUE, linewidth=0, zorder=3)
            # Numerical heights are the unchanged volume-weighted means, not image estimates.
            np.testing.assert_array_equal([bar.get_height() for bar in bars], values)
            ax.set_xticks(x, [row['hole_id'] for row in rows])
            ax.set_xlim(-0.6, len(rows) - 0.4)
            ax.set_ylim(0, upper)
            ax.set_yticks(ticks)
            ax.set_title(f"({letter}) {item['name']}", fontweight='bold', pad=10)
            ax.set_axisbelow(True)
            ax.grid(axis='y', color='#dce1e5', linewidth=0.65, alpha=0.8)
            for spine in ax.spines.values():
                spine.set_linewidth(0.75)
                spine.set_color('#434b51')
            ax.tick_params(axis='both', length=3.3, width=0.75, pad=4)
            for bar, row, value in zip(bars, rows, values):
                value_texts.append(ax.annotate(f'{value:.1f}',
                    (bar.get_x() + bar.get_width() / 2, value),
                    xytext=(0, 4), textcoords='offset points', ha='center', va='bottom',
                    fontsize=10.5, color='#1f252a'))
                rows_out.append({'load_case': load, 'model': item['key'], 'model_name': item['name'],
                    'finest_mesh': item['case'], 'refinement_hole_id': item['profile']['convergence_hole_id'],
                    'refinement_size_mm': item['profile']['mesh_sizes_mm'][item['case']],
                    'hole_id': row['hole_id'], 'volume_weighted_mean_MPa': row[METRIC],
                    'display_label_MPa': f'{value:.1f}', 'diameter_mm': row['diameter_mm'],
                    'height_mm': row['height_mm'], 'selected_element_volume_mm3': row['selected_element_volume_mm3'],
                    'number_of_elements': row['number_of_elements'],
                    'source_csv': str((item['folder'] / 'output/hole_stress_summary.csv').relative_to(root)),
                    'source_figure': str(item['original_figure'].relative_to(root))})
        assert len(value_texts) == 20
        assert all(ax.get_ylim() == (0, upper) for ax in axes)
        text_count = validate_layout(fig, axes, value_texts)
        stem = out / f'{load}_volume_weighted_stress_by_hole_finest_mesh'
        fig.savefig(stem.with_suffix('.png'), dpi=DPI, facecolor='white')
        fig.savefig(stem.with_suffix('.pdf'), dpi=DPI, facecolor='white')
        plt.close(fig)
    write_csv(stem.with_suffix('.csv'), rows_out)
    reloaded = read_csv(stem.with_suffix('.csv'))
    assert len(reloaded) == 20
    for exported, original in zip(reloaded, rows_out):
        assert float(exported[METRIC]) == float(original[METRIC])
    with Image.open(stem.with_suffix('.png')) as image:
        assert all(abs(value - DPI) < 0.02 for value in image.info['dpi'])
        assert all(abs(actual - expected) < 1 for actual, expected in zip(image.size, (WIDTH_MM / 25.4 * DPI, HEIGHT_MM / 25.4 * DPI)))
        validation = {'size_px': list(image.size), 'dpi': list(image.info['dpi'])}
    print(f'{load}: {stem.with_suffix(".png")} | shared y-axis 0-{upper:g} MPa', flush=True)
    return {'load_case': load, 'png': str(stem.with_suffix('.png').relative_to(root)),
            'pdf': str(stem.with_suffix('.pdf').relative_to(root)),
            'source_data_csv': str(stem.with_suffix('.csv').relative_to(root)),
            'finest_meshes': {item['key']: item['case'] for item in items},
            'y_limits_MPa': [0, upper], 'y_ticks_MPa': ticks.tolist(),
            'bar_count': len(rows_out), 'labels': 'all 20 bars labelled to 0.1 MPa',
            'exact_csv_and_bar_heights': 'PASS', 'all_text_Arial': 'PASS',
            'visible_text_count': text_count, 'no_text_overlap_or_clipping': 'PASS', **validation}


def build(root, load_cases=('torsion', 'compression')):
    root = Path(root).resolve()
    font_path = font_manager.findfont('Arial', fallback_to_default=False)
    groups = {load: select_sources(root, load) for load in load_cases}
    before = protect_sources(root, groups)
    out = root / 'final_manuscript_figures/supplementary'
    out.mkdir(parents=True, exist_ok=True)
    results = [draw(root, items, out) for items in groups.values()]
    after = protect_sources(root, groups)
    assert before == after, 'Original analysis or figure input changed'
    audit_dir = root / 'final_manuscript_figures/panel_sources/volume_weighted_stress_by_hole'
    audit_dir.mkdir(parents=True, exist_ok=True)
    for result in results:
        load = result['load_case']
        audit = {'purpose': 'Presentation-only combination of the existing finest-mesh stress-by-hole plots',
                 'source_metric': METRIC, 'font': 'Arial', 'font_file': font_path,
                 'font_sizes_pt': {'title': 16, 'panel_title': 12.5, 'axes': 11.5, 'ticks_and_bar_values': 10.5},
                 'physical_size_mm': [WIDTH_MM, HEIGHT_MM], 'A4_placement': '180 mm wide; fits portrait A4 with 15 mm side margins and space for a caption',
                 'common_y_axis_scope': 'all four models within this load case; loads have separate common ranges',
                 'no_fabricated_nail_holes': 'Only averaged nail holes 2 and 3 are plotted',
                 'numerical_convention': 'Existing full-element-volume-weighted means; no stresses recalculated',
                 'source_hashes_unchanged': before, 'validation': result}
        (audit_dir / f'{load}_provenance.json').write_text(json.dumps(audit, indent=2) + '\n', encoding='utf-8')
        finest = ', '.join(key.replace('_', ' ') + ' ' + case for key, case in result['finest_meshes'].items())
        caption = (f"Supplementary figure. {load.capitalize()} volume-weighted mean implant von Mises stress by screw hole at the finest configured local screw-hole mesh refinement. "
                   'Panels show (a) transverse plate, (b) dovetail plate, (c) transverse nail, and (d) dovetail nail. '
                   'All four panels use the same zero-based linear y-axis. Values above the bars are in MPa and rounded to one decimal place; '
                   'the accompanying CSV preserves the original numerical precision. Plate regions have diameter 5.5 mm and height 8 mm; '
                   'nail regions have diameter 5.5 mm and height 12 mm. Only nail holes 2 and 3 are averaged. '
                   'The mean is weighted by the full volumes of implant elements intersecting each predefined cylinder. '
                   f'Finest source meshes: {finest}. Existing numerical quality flags remain applicable.\n\n'
                   'PNG: 300 dpi. PDF: embedded Arial text and vector bars. Physical figure size: 180 x 205 mm. '
                   'Insert at 180 mm width on a portrait A4 page; leave the remaining page height for the caption.\n\n'
                   f'Regenerate: `python -B -m study_support.hole_stress_comparison_figure --load-case {load}`\n')
        (out / f'{load}_volume_weighted_stress_by_hole_finest_mesh.md').write_text(caption, encoding='utf-8')
    print('Verified: exact original means, current finest meshes, common scales, every bar labelled, Arial, 300 dpi, unchanged sources.', flush=True)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--load-case', choices=('torsion', 'compression', 'both'), default='both')
    args = parser.parse_args()
    build(args.root, ('torsion', 'compression') if args.load_case == 'both' else (args.load_case,))