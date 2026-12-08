"""Inspect an ANSYS Mechanical RST without exporting results.

Run:
    python inspect_rst.py --rst load_cases/torsion/studies/A/file.rst

Prints mesh size, result sets, units and available named selections.
No ANSYS files are modified.
"""
import argparse
from pathlib import Path
from ansys.dpf import core as dpf


def main():
    parser = argparse.ArgumentParser(description='Inspect ANSYS .rst metadata')
    parser.add_argument('--rst', type=Path, required=True, help='Path to ANSYS result file')
    args = parser.parse_args()
    if not args.rst.is_file():
        parser.error(f'File not found: {args.rst}')
    model = dpf.Model(str(args.rst.resolve()))
    mesh = model.metadata.meshed_region
    print('\nANSYS DPF RESULT FILE INSPECTION')
    print('File:', args.rst.resolve())
    print('Nodes:', mesh.nodes.n_nodes)
    print('Elements:', mesh.elements.n_elements)
    print('Mesh length unit:', mesh.unit)
    print('\nAvailable named selections:')
    names = list(model.metadata.available_named_selections)
    if not names:
        print('  (none found)')
    for name in names:
        try:
            scope = model.metadata.named_selection(name)
            print(f'  {name}: {scope.location}, {len(scope.ids)} entities')
        except Exception as exc:
            print(f'  {name}: cannot inspect scoping ({exc})')
    support = model.metadata.time_freq_support
    print('\nNumber of result sets:', support.n_sets)
    try:
        print('Result time/frequency values:', list(support.time_frequencies.data))
    except Exception as exc:
        print('Could not read time/frequency values:', exc)
    print('\nPlease verify which result set corresponds to final torsional loading.')
    print('For an elemental plate extraction, PLATE_STRESS should identify only plate elements.')


if __name__ == '__main__':
    main()
