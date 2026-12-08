"""A4-friendly four-model mesh-convergence figures from existing numerical exports.

Run: python -B -m study_support.mesh_convergence_comparison_figure
Presentation only: no ANSYS results are recalculated and original figures remain intact.
"""
from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image

from .manuscript import MODELS, load_model
from .hole_stress_comparison_figure import (
    DPI, WIDTH_MM, HEIGHT_MM, METRIC, BLUE,
    read_csv, write_csv, sha256, shared_y_axis, validate_layout,
)


def select_series(root, load):
    items = []
    for key in MODELS:
        item = load_model(root, key, load)
        if not item['available']:
            raise ValueError(f"{load} {key}: {item['reason']}")
        profile = item['profile']
        hole_id = int(profile['convergence_hole_id'])
        expected_hole = 8 if load == 'compression' and profile['implant_kind'] == 'plate' else 3
        assert hole_id == expected_hole
        source = item['studies'] / 'convergence' / f'hole_{hole_id:02d}_mesh_convergence.csv'
        original = source.with_name(f'hole_{hole_id:02d}_volume_weighted_mean_mesh_size_only.png')
        if not original.is_file():
            raise FileNotFoundError(original)
        rows = read_csv(source)
        sizes = profile['mesh_sizes_mm']
        assert [row['study'] for row in rows] == list(sizes), 'Keep every configured stage in coarse-to-fine order'
        assert len(rows) >= 3
        values = np.array([float(row[METRIC]) for row in rows])
        assert np.isfinite(values).all() and (values >= 0).all()
        source_files = [source, original, item['model_root'] / 'analysis_config.json',
                        item['model_root'] / 'run_state' / load / 'run_status.json']
        for row in rows:
            case = row['study']
            assert int(row['hole_id']) == hole_id
            assert float(row['contact_mesh_size_mm']) == sizes[case]
            assert float(row['cylinder_diameter_mm']) == profile['roi']['diameter_mm']
            assert float(row['cylinder_height_mm']) == profile['roi']['height_mm']
            assert int(row['number_of_elements']) > 0 and float(row['selected_volume_mm3']) > 0
            summary_path = item['studies'] / case / 'output/hole_stress_summary.csv'
            summary = next(value for value in read_csv(summary_path) if int(value['hole_id']) == hole_id)
            # Independent existing per-case export must agree; allow serialization roundoff only.
            for convergence_field, summary_field in (
                (METRIC, METRIC), ('selected_volume_mm3', 'selected_element_volume_mm3'),
                ('cylinder_diameter_mm', 'diameter_mm'), ('cylinder_height_mm', 'height_mm'),
            ):
                np.testing.assert_allclose(float(row[convergence_field]), float(summary[summary_field]),
                                           rtol=1e-12, atol=1e-12)
            assert int(row['number_of_elements']) == int(summary['number_of_elements'])
            metadata_path = item['studies'] / case / 'plate_results.metadata.json'
            metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
            assert metadata['export_length_unit'] == 'mm' and metadata['export_stress_unit'] == 'MPa'
            assert abs(metadata['time_value'] - profile['final_time']) < 1e-6
            source_files.extend((summary_path, metadata_path))
        item.update(convergence_rows=rows, roi_rows=rows, convergence_csv=source,
                    original_figure=original, source_files=source_files, hole_id=hole_id)
        items.append(item)
    return items


def source_hashes(root, groups):
    files = {root / 'final_manuscript_figures/availability.csv'}
    for items in groups.values():
        for item in items:
            files.update(item['source_files'])
    return {str(path.relative_to(root)): sha256(path) for path in sorted(files)}


def draw(root, items, folder):
    load = items[0]['load_case']
    upper, ticks = shared_y_axis(items)
    rows_out = []
    style = {'font.family': 'Arial', 'font.size': 11, 'axes.titlesize': 12.5,
             'axes.labelsize': 11.5, 'xtick.labelsize': 10, 'ytick.labelsize': 10.5,
             'pdf.fonttype': 42, 'ps.fonttype': 42}
    with plt.rc_context(style):
        fig, grid = plt.subplots(2, 2, sharey=True,
                                 figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4), facecolor='white')
        fig.subplots_adjust(left=0.115, right=0.975, bottom=0.10, top=0.84,
                            hspace=0.43, wspace=0.23)
        axes = list(grid.flat)
        title = fig.suptitle(load.capitalize() + ': implant stress mesh convergence',
                             x=0.5, y=0.973, ha='center', fontsize=15, fontweight='bold')
        subtitle = fig.text(0.5, 0.931, 'Volume-weighted mean von Mises stress at the refined screw hole',
                            ha='center', fontsize=10.5)
        fig.supxlabel('Local mesh-size target (mm), coarse → fine', x=0.54, y=0.028, fontsize=11.5)
        fig.supylabel('Volume-weighted mean von Mises stress (MPa)', x=0.018, fontsize=11.5)
        value_texts = []
        for letter, ax, item in zip('abcd', axes, items):
            rows = item['convergence_rows']
            x = np.arange(len(rows))
            values = np.array([float(row[METRIC]) for row in rows])
            line, = ax.plot(x, values, '-o', color=BLUE, linewidth=1.8,
                            markersize=5.2, markeredgewidth=0.7, zorder=3)
            np.testing.assert_array_equal(line.get_xdata(), x)
            np.testing.assert_array_equal(line.get_ydata(), values)
            size_labels = [f"{float(row['contact_mesh_size_mm']):g}" for row in rows]
            ax.set_xticks(x, size_labels)
            ax.set_xlim(-0.40, len(rows) - 0.60)
            ax.set_ylim(0, upper)
            ax.set_yticks(ticks)
            ax.set_title(f"({letter}) {item['name']}\nHole {item['hole_id']}",
                         fontweight='bold', pad=10, linespacing=1.4)
            ax.set_axisbelow(True)
            ax.grid(color='#dce1e5', linewidth=0.65, alpha=0.8)
            ax.tick_params(axis='both', length=3.3, width=0.75, pad=4)
            for spine in ax.spines.values():
                spine.set_color('#434b51')
                spine.set_linewidth(0.75)
            for index, row, value in zip(x, rows, values):
                value_texts.append(ax.annotate(f'{value:.1f}', (index, value), xytext=(0, 7),
                    textcoords='offset points', ha='center', va='bottom', fontsize=10.5, color='#1f252a'))
                rows_out.append({'load_case': load, 'model': item['key'], 'model_name': item['name'],
                    'hole_id': row['hole_id'], 'mesh_stage': row['study'],
                    'refinement_target_mm': row['contact_mesh_size_mm'],
                    'volume_weighted_mean_MPa': row[METRIC], 'display_label_MPa': f'{value:.1f}',
                    'cylinder_diameter_mm': row['cylinder_diameter_mm'],
                    'cylinder_height_mm': row['cylinder_height_mm'],
                    'selected_volume_mm3': row['selected_volume_mm3'],
                    'number_of_elements': row['number_of_elements'],
                    'source_csv': str(item['convergence_csv'].relative_to(root)),
                    'source_figure': str(item['original_figure'].relative_to(root))})
        assert len(value_texts) == sum(len(item['profile']['mesh_sizes_mm']) for item in items)
        assert all(ax.get_ylim() == (0, upper) for ax in axes)
        text_count = validate_layout(fig, axes, value_texts)
        renderer = fig.canvas.get_renderer()
        for heading in (title, subtitle):
            box = heading.get_window_extent(renderer)
            assert abs((box.x0 + box.x1) / 2 - fig.bbox.width / 2) < 0.01
        stem = folder / f'{load}_volume_weighted_mean_mesh_convergence_comparison'
        fig.savefig(stem.with_suffix('.png'), dpi=DPI, facecolor='white')
        fig.savefig(stem.with_suffix('.pdf'), dpi=DPI, facecolor='white')
        plt.close(fig)
    write_csv(stem.with_suffix('.csv'), rows_out)
    exported = read_csv(stem.with_suffix('.csv'))
    for saved, row in zip(exported, rows_out):
        assert saved[METRIC] == row[METRIC], 'Retain original CSV precision'
        assert saved['refinement_target_mm'] == row['refinement_target_mm']
    assert len(exported) == len(rows_out)
    with Image.open(stem.with_suffix('.png')) as image:
        assert all(abs(dpi - DPI) < 0.02 for dpi in image.info['dpi'])
        assert all(abs(pixels - mm / 25.4 * DPI) < 1 for pixels, mm in zip(image.size, (WIDTH_MM, HEIGHT_MM)))
        pixels, dpi = list(image.size), list(image.info['dpi'])
    print(f"{load}: {stem.with_suffix('.png')} | common y-axis 0-{upper:g} MPa", flush=True)
    return {'load_case': load, 'figure_png': str(stem.with_suffix('.png').relative_to(root)),
            'figure_pdf': str(stem.with_suffix('.pdf').relative_to(root)),
            'data_csv': str(stem.with_suffix('.csv').relative_to(root)),
            'refined_holes': {item['key']: item['hole_id'] for item in items},
            'stages': {item['key']: list(item['profile']['mesh_sizes_mm']) for item in items},
            'y_limits_MPa': [0, upper], 'y_ticks_MPa': ticks.tolist(),
            'point_count': len(rows_out), 'size_px': pixels, 'dpi': dpi,
            'original_values_and_mesh_targets': 'PASS', 'original_per_case_summary_agreement': 'PASS (serialization roundoff only)',
            'mean_csv_precision': 'unchanged', 'title_and_subtitle_centered': 'PASS',
            'every_point_labelled': 'PASS', 'all_text_Arial': 'PASS',
            'visible_text_count': text_count, 'text_overlap_and_clipping_check': 'PASS'}


def build(root, load_cases=('torsion', 'compression')):
    root = Path(root).resolve()
    font_file = font_manager.findfont('Arial', fallback_to_default=False)
    groups = {load: select_series(root, load) for load in load_cases}
    before = source_hashes(root, groups)
    out = root / 'final_manuscript_figures/supplementary'
    out.mkdir(parents=True, exist_ok=True)
    results = [draw(root, items, out) for items in groups.values()]
    assert before == source_hashes(root, groups), 'Original numerical or figure input changed'
    audit_dir = root / 'final_manuscript_figures/panel_sources/mesh_convergence_comparison'
    audit_dir.mkdir(parents=True, exist_ok=True)
    for result in results:
        load = result['load_case']
        audit = {'purpose': 'Supplementary four-panel comparison of the existing volume-weighted mean mesh-size-only series',
                 'source_metric': METRIC, 'font': 'Arial', 'font_file': font_file,
                 'font_sizes_pt': {'title': 15, 'panel_title': 12.5, 'axis': 11.5, 'x_ticks': 10, 'y_ticks_and_values': 10.5},
                 'physical_size_mm': [WIDTH_MM, HEIGHT_MM],
                 'y_axis': 'one zero-based linear stress range across all four models within each load case',
                 'x_axis': 'successive mesh targets equally spaced, as in original figures; tick labels are exact supplied targets in mm',
                 'no_smoothing_or_extrapolation': True, 'no_convergence_threshold_imposed': True,
                 'source_hashes_unchanged': before, 'validation': result}
        (audit_dir / f'{load}_provenance.json').write_text(json.dumps(audit, indent=2) + '\n', encoding='utf-8')
        hole_note = ('All panels assess hole 3.' if load == 'torsion' else
                     'The plate panels assess hole 8, the prescribed compression refinement site; the nail panels assess hole 3.')
        caption = (
            f'Supplementary figure. {load.capitalize()} mesh-refinement sensitivity of regional implant volume-weighted mean von Mises stress. '
            'Panels: (a) transverse plate, (b) dovetail plate, (c) transverse nail, and (d) dovetail nail. '
            + hole_note + ' All supplied refinement stages are retained. '
            'The x-axis lists the configured local mesh-size targets in coarse-to-fine order; successive stages are equally spaced, '
            'matching the source plots. All four panels share the same zero-based linear y-axis. '
            'Labels above the points show stress in MPa rounded to one decimal place; the accompanying CSV retains the original precision. '
            'The same predefined cylinder is used across refinement stages within each reconstruction: diameter 5.5 mm and height 8 mm for '
            'plates, diameter 5.5 mm and height 12 mm for nails. Means use full volumes of intersecting implant elements. '
            'Straight segments connect the original data points; no smoothing, extrapolation, or convergence acceptance threshold is imposed. '
            'Existing scientific quality flags remain applicable.\n\n'
            'Figure size: 180 x 205 mm, suitable for portrait A4 at 180 mm width with 15 mm side margins and space for a caption. '
            'PNG: 300 dpi. PDF: vector curves and embedded Arial text.\n\n'
            f'Regenerate: `python -B -m study_support.mesh_convergence_comparison_figure --load-case {load}`\n'
        )
        (out / f'{load}_volume_weighted_mean_mesh_convergence_comparison.md').write_text(caption, encoding='utf-8')
    print('Verified original convergence and per-case CSVs, all stages and actual hole IDs, common scales, centered headings, Arial, 300 dpi and unchanged sources.', flush=True)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--load-case', choices=('torsion', 'compression', 'both'), default='both')
    args = parser.parse_args()
    build(args.root, ('torsion', 'compression') if args.load_case == 'both' else (args.load_case,))