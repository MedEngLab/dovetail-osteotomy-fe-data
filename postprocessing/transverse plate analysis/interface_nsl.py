"""Read saved ANSYS nodal translations from the original RST (no solver).

The strict grouped-window fallback is adapted only from the user-supplied
``robust_nsl.py`` (Subbu), which documented this compression layout for
PyMAPDL Reader 0.56.0. Other formats use the official reader API and must
pass the same finite/coordinate-frame checks. Unsupported layouts raise.
"""
from __future__ import annotations

import struct
from pathlib import Path
import numpy as np

UNDEFINED = float(2 ** 100)


def decode_group_windowed(payload, *, expected_nodes, expected_dofs):
    """Decode version-specific grouped window-sparse doubles with strict guards."""
    if len(payload) % 4:
        raise ValueError('Sparse NSL payload is not word-aligned')
    nwords = len(payload)//4
    def integer(pos):
        if pos < 0 or pos >= nwords:
            raise ValueError('Truncated NSL integer')
        return struct.unpack_from('<i', payload, 4*pos)[0]
    total, groups = integer(0), integer(1)
    if total != expected_nodes*expected_dofs or groups < 1 or groups > expected_dofs:
        raise ValueError('Grouped NSL prefix inconsistent with node/DOF counts')
    widths = [integer(2+i) for i in range(groups)]
    if not widths or min(widths) < 1 or sum(widths) != expected_dofs:
        raise ValueError('Invalid grouped NSL widths')
    result = np.empty((expected_nodes, expected_dofs), dtype=float)
    pos = 2+groups
    column = 0
    for width in widths:
        logical = expected_nodes*width
        nwin = integer(pos)
        pos += 1
        if nwin < 0 or nwin > logical:
            raise ValueError('Invalid number of NSL windows')
        data = np.zeros(logical)
        previous = 0
        for _ in range(nwin):
            location = integer(pos)
            pos += 1
            if location > 0:
                start, count, stored = location, 1, 1
            else:
                start = -location
                encoded = integer(pos)
                pos += 1
                if encoded == 0:
                    raise ValueError('Zero-length NSL window')
                count = abs(encoded)
                stored = 1 if encoded < 0 else count
            if start < previous or start < 0 or start + count > logical:
                raise ValueError('Overlapping/out-of-range NSL window')
            if pos + 2*stored > nwords:
                raise ValueError('Truncated NSL doubles')
            values = np.frombuffer(payload, dtype='<f8', count=stored, offset=4*pos)
            data[start:start+count] = values
            pos += 2*stored
            previous = start+count
        if not np.all(np.isfinite(data)):
            raise ValueError('Nonfinite NSL payload')
        data[data == UNDEFINED] = np.nan
        result[:, column:column+width] = data.reshape(expected_nodes, width)
        column += width
    if pos != nwords:
        raise ValueError('Unused bytes remain in grouped NSL payload')
    return result


def strict_sparse_nodal_solution(result, set_index, *, max_bytes=512*1024**2):
    """Decode grouped NSL observed by Subbu; row-to-node map is RST _neqv."""
    h = result._result_solution_header(set_index)
    nn = int(h['nnod'])
    nd = int(h['numdof']) + int(h['nfldof'])
    pointer = int(result._resultheader['rpointers'][set_index]) + int(h['ptrNSL'])
    with Path(result.filename).open('rb') as stream:
        stream.seek(4*pointer)
        header = stream.read(8)
        if len(header) != 8:
            raise ValueError('Truncated NSL header')
        words = struct.unpack('<i', header[:4])[0]
        flag = header[7]
        if words <= 0 or words*4 > max_bytes:
            raise ValueError('NSL record too large for bounded reader')
        if flag != 0x18:
            raise NotImplementedError(f'Grouped-window NSL fallback supports only flag 0x18, not {hex(flag)}')
        payload = stream.read(4*words)
        if len(payload) != 4*words:
            raise ValueError('Truncated NSL payload')
    values = decode_group_windowed(payload, expected_nodes=nn, expected_dofs=nd)
    ids = np.asarray(result._neqv, dtype=np.int64)
    if len(ids) != nn or len(np.unique(ids)) != nn:
        raise ValueError('Decoded NSL node map does not match saved rows')
    order = np.argsort(ids)
    return ids[order], values[order]


def _validate_and_select(nnum, values, length_factor, required_nodes, source):
    """Select contact-surface nodes and reject invalid raw numbers BEFORE scaling.

    A large result file can contain valid DOFs for the host/graft contact nodes
    and undefined values for unrelated nodes. Only the requested nodes are used
    in micromotion. Missing/undefined required values are always fatal.
    """
    ids = np.asarray(nnum, dtype=np.int64)
    vals = np.asarray(values, dtype=float)
    if vals.ndim != 2 or len(ids) != vals.shape[0] or vals.shape[1] < 3:
        raise ValueError(f'{source}: expected one row per node and at least UX,UY,UZ')
    if len(np.unique(ids)) != len(ids):
        raise ValueError(f'{source}: duplicate nodal solution IDs')
    order = np.argsort(ids)
    ids = ids[order]
    vals = vals[order]
    if required_nodes is not None:
        desired = np.unique(np.asarray(required_nodes, dtype=np.int64))
        if not len(desired):
            raise ValueError('No host/graft contact nodes requested')
        positions = np.searchsorted(ids, desired)
        valid = positions < len(ids)
        matched = np.zeros(len(desired), dtype=bool)
        matched[valid] = ids[positions[valid]] == desired[valid]
        if not np.all(matched):
            missing = desired[~matched]
            raise ValueError(f'{source}: missing required interface node(s), sample={missing[:8].tolist()}')
        ids, vals = desired, vals[positions]

    # 2**100 is an ANSYS undefined-value sentinel. Some incompatible reader
    # decoders instead produce much larger arbitrary floating-point values.
    # Reject the unscaled inputs before any m->mm multiplication/overflow.
    xyz = np.array(vals[:, :3], dtype=np.float64, copy=True)
    bad = ~np.isfinite(xyz) | (np.abs(xyz) > 1e18)
    if bad.any():
        rows = np.flatnonzero(np.any(bad, axis=1))
        raise ValueError(
            f'{source}: {len(rows)} of {len(ids)} required node(s) have undefined '
            f'or impossible UX,UY,UZ; examples={ids[rows[:8]].tolist()}'
        )
    mm = xyz * float(length_factor)
    if not np.all(np.isfinite(mm)) or np.any(np.abs(mm) > 1e10):
        raise ValueError(f'{source}: unit conversion produced impossible displacements')
    return ids.copy(), mm


def _record_flag(result, set_index):
    """Read only the saved NSL record header; do not load the full RST."""
    header = result._result_solution_header(set_index)
    ptr = int(result._resultheader['rpointers'][set_index]) + int(header['ptrNSL'])
    with Path(result.filename).open('rb') as stream:
        stream.seek(4 * ptr)
        record_header = stream.read(8)
    if len(record_header) != 8:
        raise ValueError('Truncated NSL record header')
    return record_header[7]


def load_translations(result, set_index, length_factor, required_nodes=None):
    """Read global UX,UY,UZ [mm] for required host/graft interface nodes.

    The grouped-window layout observed in Subbu's RSTs can be reported as a
    successful but corrupted result by some versions of PyMAPDL Reader. For the
    recognized 0x18 record, try the strictly validated grouped decoder first.
    If the layout is NOT grouped, try the official API and validate its values.
    A grouped record with invalid REQUIRED node DOFs must fail rather than be
    replaced with fabricated zeros or results from an incompatible decoder.
    """
    names = list(result.result_dof(set_index))
    if names[:3] != ['UX', 'UY', 'UZ']:
        raise ValueError(f'Unexpected DOF order {names[:6]}; expected UX,UY,UZ')
    if np.max(np.abs(result.mesh.node_angles)) > 1e-10:
        raise NotImplementedError('Non-global nodal coordinate axes: conversion not validated')
    flag = _record_flag(result, set_index)
    strict_error = None
    if flag == 0x18:
        try:
            nnum, values = strict_sparse_nodal_solution(result, set_index)
        except (ValueError, NotImplementedError, struct.error) as exc:
            strict_error = f'{type(exc).__name__}: {exc}'
        else:
            # If the sparse record is structurally decoded, its required
            # displacements must be valid. Never mask or replace them.
            nodes, translations = _validate_and_select(
                nnum, values, length_factor, required_nodes,
                'Subbu strict grouped-window decoder'
            )
            print(f'NSL set {set_index}: strict grouped-window decoder; '
                  f'validated {len(nodes)} contact nodes', flush=True)
            return nodes, translations, 'Subbu strict grouped-window decoder'

    official_error = None
    try:
        nnum, values = result.nodal_solution(set_index)
        nodes, translations = _validate_and_select(
            nnum, values, length_factor, required_nodes,
            'official ansys.mapdl.reader nodal_solution'
        )
    except (ValueError, RuntimeError, OverflowError, IndexError) as exc:
        official_error = f'{type(exc).__name__}: {exc}'
    else:
        if strict_error:
            print(f'WARNING NSL set {set_index}: strict grouped decoder did not '
                  f'match this record ({strict_error}); official reader accepted. '
                  'Verify a few contact-node displacements against Mechanical.', flush=True)
        else:
            print(f'NSL set {set_index}: official reader; validated '
                  f'{len(nodes)} contact nodes', flush=True)
        return nodes, translations, 'official ansys.mapdl.reader nodal_solution'

    raise ValueError(
        f'Could not decode valid contact-node displacements at result set {set_index}. '
        f'NSL record flag={hex(flag)}; strict decoder={strict_error or "not applicable"}; '
        f'official reader={official_error or "unknown error"}. '
        'Do not replace invalid values with zeros. Check the RST compression '
        'format, reader version, and nodal output saved by ANSYS.'
    )
