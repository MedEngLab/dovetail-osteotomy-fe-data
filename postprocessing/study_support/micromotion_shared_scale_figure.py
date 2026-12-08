"""Additional micromotion maxima figures with shared axes and two-decimal display.

Run: python -B -m study_support.micromotion_shared_scale_figure
Original figures and full-precision numerical exports are preserved.
"""
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP, ROUND_CEILING
import argparse
import json
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FormatStrFormatter
import numpy as np
from PIL import Image

from .manuscript import MODELS, load_model
from .figure_style import nice_upper
from .hole_stress_comparison_figure import read_csv, write_csv, sha256, validate_layout

DPI = 300
QUANTUM = Decimal('0.01')
COLORS = ('#4c78a8', '#f58518', '#54a24b', '#b279a2')
METRICS = (
    ('max_normal_opening_increment_mm', 'Maximum normal opening (mm)'),
    ('max_tangential_displacement_increment_mm', 'Maximum relative tangential motion (mm)'),
)


def display_value(raw):
    if raw is None or str(raw).strip() == '':
        return None
    value = Decimal(str(raw))
    if not value.is_finite() or value < 0:
        raise ValueError('Motion maxima must be finite and nonnegative')
    return value.quantize(QUANTUM, rounding=ROUND_HALF_UP)


def load_sources(root, load):
    source_csv = root / 'final_manuscript_figures' / f'{load}_micromotion_maxima.csv'
    original = root / 'final_manuscript_figures/main' / f'{load}_interface_micromotion_maxima.png'
    rows = read_csv(source_csv)
    expected = {(key, junction, metric) for key in MODELS
                for junction in ('proximal', 'distal') for metric, _ in METRICS}
    keys = [(row['model'], row['junction'], row['metric']) for row in rows]
    assert len(rows) == 16 and len(set(keys)) == 16 and set(keys) == expected
    files = [source_csv, original]
    items = {}
    for key in MODELS:
        item = load_model(root, key, load)
        if not item['available']:
            raise ValueError(f"{load} {key}: {item['reason']}")
        native_summary = item['studies'] / 'interface_micromotion/micromotion_summary.csv'
        native_rows = read_csv(native_summary)
        for row in (row for row in rows if row['model'] == key):
            assert row['mesh_case'] == item['case']
            assert float(row['reference_time']) == item['profile']['preload_time']
            assert float(row['final_time']) == item['profile']['final_time']
            native = [native for native in native_rows if native['model'] == item['case']
                      and native['junction'] == row['junction']]
            assert len(native) == 1
            if str(row['value_mm']).strip():
                assert float(row['value_mm']) == float(native[0][row['metric']])
            display_value(row['value_mm'])
        items[key] = item
        files.extend((native_summary, item['model_root'] / 'analysis_config.json',
                      item['model_root'] / 'run_state' / load / 'run_status.json'))
    return rows, items, files


def common_scale(rows):
    values = [display_value(row['value_mm']) for row in rows]
    maximum = max([float(value) for value in values if value is not None] or [0])
    upper = float(Decimal(str(nice_upper(max(maximum * 1.18, 0.02)))).quantize(QUANTUM, rounding=ROUND_CEILING))
    step = max(0.01, nice_upper(upper / 5))
    upper = round(np.ceil(upper / step - 1e-10) * step, 2)
    ticks = np.round(np.arange(int(round(upper / step)) + 1) * step, 2)
    assert len({f'{tick:.2f}' for tick in ticks}) == len(ticks)
    return upper, ticks


def draw(root, load, rows, items):
    upper, ticks = common_scale(rows)
    lookup = {(row['model'], row['junction'], row['metric']): row for row in rows}
    out = root / 'final_manuscript_figures/main'
    stem = out / f'{load}_interface_micromotion_maxima_shared_y_2dp'
    exported = []
    label_checks = []
    style = {'font.family': 'Arial', 'font.size': 11, 'axes.labelsize': 12,
             'axes.titlesize': 13, 'xtick.labelsize': 11, 'ytick.labelsize': 11,
             'pdf.fonttype': 42, 'ps.fonttype': 42}
    with plt.rc_context(style):
        fig, grid = plt.subplots(2, 2, figsize=(13, 9), sharey=True, facecolor='white')
        texts = []
        for r, (metric, label) in enumerate(METRICS):
            for c, junction in enumerate(('proximal', 'distal')):
                ax = grid[r, c]
                for index, key in enumerate(MODELS):
                    row = lookup[(key, junction, metric)]
                    rounded = display_value(row['value_mm'])
                    record = {**row, 'load_case': load, 'plotted_value_mm': '' if rounded is None else f'{rounded:.2f}',
                              'rounding_increment_mm': '0.01', 'rounding_rule': 'decimal nearest, half up',
                              'display_zero_from_positive_value': rounded == 0 and Decimal(str(row['value_mm'])) > 0 if rounded is not None else False}
                    exported.append(record)
                    if rounded is None:
                        texts.append(ax.text(index, 0.02, 'N/A', ha='center', va='bottom', transform=ax.get_xaxis_transform()))
                        continue
                    value = float(rounded)
                    bar = ax.bar(index, value, color=COLORS[index], width=0.8)[0]
                    assert bar.get_height() == value
                    text = ax.annotate(f'{rounded:.2f}', (index, value), ha='center', va='bottom',
                                       xytext=(0, 5), textcoords='offset points', fontsize=10.5)
                    assert re.fullmatch(r'\d+\.\d{2}', text.get_text())
                    assert Decimal(text.get_text()) == rounded
                    texts.append(text)
                    label_checks.append({'model': key, 'junction': junction, 'metric': metric,
                                         'label': text.get_text(), 'height_mm': bar.get_height()})
                ax.set_xticks(range(4), [items[key]['name'].replace(' ', '\n', 1) for key in MODELS])
                ax.set_ylabel(label)
                ax.set_title(junction.capitalize())
                ax.set_ylim(0, upper)
                ax.set_yticks(ticks)
                ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
                ax.tick_params(axis='y', labelleft=True)
                ax.set_axisbelow(True)
                ax.grid(axis='y', alpha=0.2)
        title = fig.suptitle(f'{load.capitalize()} | finest-mesh host–graft relative motion maxima',
                             x=0.5, y=0.98, ha='center', fontsize=15)
        subtitle = fig.text(0.5, 0.938, 'Common y-axis across all panels; values and bar heights rounded to 0.01 mm',
                            ha='center', fontsize=10.5)
        fig.text(0.5, 0.014,
                 'Paired-point displacement increments; not accumulated frictional sliding or ANSYS GAP.\n'
                 'Reference: saved preload for plates; user-defined unloaded initial state for nails. Existing quality flags remain in the CSV.',
                 ha='center', fontsize=8.5)
        fig.tight_layout(rect=(0, 0.085, 1, 0.915))
        axes = list(grid.flat)
        assert all(ax.get_ylim() == (0, upper) for ax in axes)
        text_count = validate_layout(fig, axes, texts)
        renderer = fig.canvas.get_renderer()
        for heading in (title, subtitle):
            box = heading.get_window_extent(renderer)
            assert abs((box.x0 + box.x1) / 2 - fig.bbox.width / 2) < 0.01
        for ax in axes:
            for tick in ax.get_yticklabels():
                assert re.fullmatch(r'\d+\.\d{2}', tick.get_text())
        fig.savefig(stem.with_suffix('.png'), dpi=DPI, facecolor='white')
        fig.savefig(stem.with_suffix('.pdf'), dpi=DPI, facecolor='white')
        plt.close(fig)
    write_csv(stem.with_suffix('.csv'), exported)
    with Image.open(stem.with_suffix('.png')) as image:
        assert image.size == (3900, 2700)
        assert all(abs(dpi - DPI) < 0.02 for dpi in image.info['dpi'])
        pixels, dpi = list(image.size), list(image.info['dpi'])
    result = {'load_case': load, 'figure_png': str(stem.with_suffix('.png').relative_to(root)),
              'figure_pdf': str(stem.with_suffix('.pdf').relative_to(root)),
              'common_y_limits_mm': [0, upper], 'common_y_ticks_mm': ticks.tolist(),
              'bar_labels_and_heights': label_checks, 'size_px': pixels, 'dpi': dpi,
              'visible_texts_checked': text_count, 'text_overlap_and_clipping': 'PASS',
              'all_tick_labels_and_bar_labels_have_two_decimals': True,
              'all_bar_heights_match_rounded_labels': True,
              'full_precision_values_retained_in_sources_and_companion_csv': True,
              'positive_values_rounded_to_zero': sum(row['display_zero_from_positive_value'] for row in exported)}
    print(f"{load}: common y-axis 0.00–{upper:.2f} mm; {len(label_checks)} rounded bars; {stem.with_suffix('.png')}", flush=True)
    return result


def build(root, loads=('torsion', 'compression')):
    root = Path(root).resolve()
    font_file = font_manager.findfont('Arial', fallback_to_default=False)
    sources = {load: load_sources(root, load) for load in loads}
    paths = {path for _, _, files in sources.values() for path in files}
    before = {str(path.relative_to(root)): sha256(path) for path in sorted(paths)}
    results = [draw(root, load, rows, items) for load, (rows, items, _) in sources.items()]
    assert before == {str(path.relative_to(root)): sha256(path) for path in sorted(paths)}
    audit_folder = root / 'final_manuscript_figures/panel_sources/micromotion_shared_y_2dp'
    audit_folder.mkdir(parents=True, exist_ok=True)
    for result in results:
        load = result['load_case']
        audit = {'purpose': 'Additional figures only; original manuscript figures and numerical data unchanged',
                 'font': 'Arial', 'font_file': font_file, 'source_hashes_unchanged': before,
                 'rounding': 'Only the new plotted bars and labels are rounded; full-precision source values are preserved',
                 **result}
        (audit_folder / f'{load}_provenance.json').write_text(json.dumps(audit, indent=2) + '\n', encoding='utf-8')
        caption = (
            f'{load.capitalize()} finest-mesh host–graft relative motion maxima with one shared linear y-axis across all four panels. '
            'Columns show proximal and distal interfaces; rows show maximum normal opening and maximum relative tangential micromotion. '
            'Models remain in transverse plate, dovetail plate, transverse nail and dovetail nail order, using the original colour scheme. '
            'Values are rounded to two decimal places in millimetres using decimal rounding to nearest with ties rounded up. '
            'Bar heights represent these rounded display values, and all y-axis tick labels also have two decimals. '
            'A displayed 0.00 mm can represent a small positive value below 0.005 mm; it must not be interpreted as an exact numerical zero. '
            'Full-precision original values, rounding indicators and original quality flags are retained in the companion CSV. '
            'These quantities are paired-point displacement increments; they are not accumulated frictional sliding or ANSYS GAP. '
            'The reference is the saved preload state for plates and the unloaded initial configuration for nails. '
            'Existing numerical quality flags remain applicable. This is a display revision, not a new analysis.\n\n'
            'PNG: 300 dpi, 3900 x 2700 pixels. PDF: vector bars and embedded Arial text. '
            'The original figures are preserved.\n\n'
            f'Regenerate: `python -B -m study_support.micromotion_shared_scale_figure --load-case {load}`\n'
        )
        (root / 'final_manuscript_figures/main' / f'{load}_interface_micromotion_maxima_shared_y_2dp.md').write_text(caption, encoding='utf-8')
    print('Verified: original PNGs and numerical exports unchanged, shared axes, exact two-decimal bar heights/labels, 300 dpi.', flush=True)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--load-case', choices=('torsion', 'compression', 'both'), default='both')
    args = parser.parse_args()
    build(args.root, ('torsion', 'compression') if args.load_case == 'both' else (args.load_case,))