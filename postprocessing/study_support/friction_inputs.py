"""Conservative APDL evidence extraction for a simultaneous-friction experiment.

Only literal numeric scalar parameters and constant MP,MU / TB,FRIC definitions
are resolved. Unsupported expressions remain unverified; no APDL is executed.
Load-command/table equality is evidence of consistency, not proof of resultant.
Workbench's three reserved directory strings are retained as provenance but
excluded from the mechanical comparison; physical commands remain checked.
"""
from __future__ import annotations
import hashlib
import re
from pathlib import Path
from .friction_sensitivity import finite

WORKBENCH_DIRECTORY_PARAMETERS = frozenset({
    '_WB_PROJECTSCRATCH_DIR', '_WB_SOLVERFILES_DIR', '_WB_USERFILES_DIR',
})


def workbench_directory_metadata(fields, text):
    """Recognize only reserved STRING declarations and their literal path value.

    Do not ignore arbitrary strings, all _WB_* parameters, numeric assignments
    or tables: those may carry real load/boundary definitions.
    """
    if (len(fields) >= 3 and fields[0] == '*DIM' and
            fields[1] in WORKBENCH_DIRECTORY_PARAMETERS and fields[2] == 'STRING'):
        return True
    assignment = re.fullmatch(r"([A-Z_]\w*)\(1\)\s*=\s*'[^']*'", text)
    return bool(assignment and assignment[1] in WORKBENCH_DIRECTORY_PARAMETERS)


def input_lines(path):
    """Stream large solver inputs while closing their handles deterministically."""
    with Path(path).open(encoding='latin-1', errors='replace') as stream:
        yield from enumerate(stream, 1)


def apdl_evidence(path):
    parameters, friction, materials, load_program, warnings = {}, {}, [], [], []
    raw_load_program, ignored_metadata = [], []
    friction_table = None
    in_friction = False
    number = r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EDed][-+]?\d+)?'

    def resolve(token):
        token = token.strip().upper()
        return parameters.get(token, finite(token.replace('D', 'E')))

    for line_number, line in input_lines(path):
        text = line.split('!', 1)[0].strip().upper()
        if not text:
            continue
        fields = [part.strip() for part in text.split(',')]
        command = fields[0]
        assignment = re.fullmatch(r'([A-Z_]\w*)\s*=\s*('+number+r')\s*', text)
        if assignment:
            parameters[assignment[1]] = finite(assignment[2].replace('D', 'E'))
        if command == '*SET' and len(fields) >= 3:
            value = resolve(fields[2])
            if value is not None:
                parameters[fields[1]] = value
        if command in ('MP', 'MPDATA') and len(fields) >= 4:
            prop, mat = fields[1], resolve(fields[2])
            if prop == 'MU':
                index = 3 if command == 'MP' else 4
                value = resolve(fields[index]) if len(fields) > index else None
                # Multiple temperature-dependent values require a dedicated decoder.
                extras = [x for x in fields[index+1:] if x]
                if mat is None or value is None or extras:
                    warnings.append(f'Line {line_number}: unresolved or nonconstant friction definition')
                else:
                    friction.setdefault(str(int(mat)), []).append(value)
            elif prop != 'UVID':
                materials.append(','.join(fields).rstrip(','))
        if command in ('MPTEMP', 'MPAMOD'):
            materials.append(','.join(fields).rstrip(','))
        if command == '/TITLE':
            title = ','.join(fields[1:])
        if command == 'TB':
            in_friction = len(fields) > 1 and fields[1] == 'FRIC'
            friction_table = resolve(fields[2]) if in_friction and len(fields) > 2 else None
            if not in_friction:
                materials.append(','.join(fields).rstrip(','))
        if command in ('TBDATA', 'TBTEMP'):
            if in_friction:
                if command == 'TBDATA' and len(fields) >= 3 and fields[1] == '1' and friction_table is not None:
                    values = [resolve(x) for x in fields[2:] if x]
                    if len(values) == 1 and values[0] is not None:
                        friction.setdefault(str(int(friction_table)), []).append(values[0])
                    else:
                        warnings.append(f'Line {line_number}: nonconstant/unsupported TB,FRIC')
                elif command == 'TBTEMP':
                    warnings.append(f'Line {line_number}: temperature-dependent TB,FRIC requires verification')
                else:
                    warnings.append(f'Line {line_number}: unsupported TB,FRIC entry')
            else:
                materials.append(','.join(fields).rstrip(','))
        # Include table definitions/values as well as load and selection commands.
        # This covers Mechanical time tables without evaluating symbolic APDL.
        if command in ('F', 'FDELE', 'M', 'SF', 'SFE', 'SFDELE', 'SFEDELE', 'SLOAD',
                       'D', 'DDELE', 'CE', 'CP', 'CERIG', 'ACEL', 'BF', 'BFE',
                       'TIME', 'SOLVE', 'ANTYPE', 'NLGEOM', 'NSUBST', 'KBC',
                       'OUTRES', '*DIM', '*TAXIS', 'NSEL', 'ESEL', 'CMSEL', 'ALLSEL') or re.match(r'\w+\([^)]*\)\s*=', text):
            normalized = re.sub(r'\s+', '', text)
            raw_load_program.append(normalized)
            if workbench_directory_metadata(fields, text):
                ignored_metadata.append({'line':line_number, 'command':text})
            else:
                load_program.append(normalized)
        if command == '/UNITS' and len(fields) > 1:
            units = fields[1]
    payload = '\n'.join(load_program).encode()
    return {'units_declaration': locals().get('units'), 'title':locals().get('title',''), 'friction_by_material': friction,
            'material_commands': materials, 'load_program_sha256': hashlib.sha256(payload).hexdigest(),
            'load_program': load_program, 'warnings': warnings,
            'raw_load_program':raw_load_program,
            'raw_load_program_sha256':hashlib.sha256('\n'.join(raw_load_program).encode()).hexdigest(),
            'ignored_workbench_directory_metadata':ignored_metadata,
            'comparison_policy':'Exclude only reserved Workbench directory STRING metadata; retain raw commands and check all other captured load/boundary/table commands.',
            'interpretation': 'Literal APDL inventory only; total applied torque requires saved support-RF comparison.'}


def compare_evidence(reference, other):
    errors = []
    for key, label in (('units_declaration', 'unit declarations'),
                       ('material_commands', 'nonfriction material definitions'),
                       ('load_program_sha256', 'load/boundary/table commands')):
        if reference[key] != other[key]:
            errors.append('Cases differ in '+label+'; identical-except-friction comparison withheld')
    if not reference['material_commands'] or not reference['load_program']:
        errors.append('Material or load history evidence absent')
    return errors


def verify_interface_friction(friction, groups, expected_mu):
    """Verify each contact material on both named interface groups, not any MU line."""
    errors = []
    for name in ('osteotomy', 'plate_bone'):
        ids = groups.get(name, [])
        if not ids:
            errors.append(name+': no contact materials identified from original body memberships')
        for material in ids:
            values = friction.get(str(material), [])
            if not values or any(abs(value-expected_mu) > 1e-9 for value in values):
                errors.append(f'{name}: material {material} does not have verified constant mu={expected_mu:g}')
    return errors
