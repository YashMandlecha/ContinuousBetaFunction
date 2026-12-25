"""Provisional physical-mass scale from the MILC 2+1+1 raw flow ZIP.

This is NOT a chiral-scale determination. GFLOW column convention is checked
against MILC wilson_flow/integrate.c: t, Et_C, Es_C, Et_W, Es_W, Et_S, Es_S, Q.
The clover energy is Et_C+Es_C. Only one step-size variant is selected; streams
and missing configuration labels remain explicit in ReplicaBartlett.
"""
from collections import defaultdict
from pathlib import Path
import math
import re
import zipfile
import numpy as np
import gvar as gv


def parse_energy_history(text, *, observable='c', final_pair='symanzik'):
    """Read raw energy; final_pair declares the producer's last-pair convention.

    Native Ep/Er inputs use Es=5/3 Ep-2/3 Er BEFORE operator-specific TLN.
    GFLOW outputs whose last pair already is Es must not be combined again.
    This parser returns unnormalized energies; it does not perform TLN.
    """
    if observable not in ('c', 'p', 's') or final_pair not in ('symanzik', 'rectangle'):
        raise ValueError('Declare observable c/p/s and final_pair symanzik/rectangle')
    rows, geometry = {}, {}
    for line in text.splitlines():
        # Some archived logs contain NUL padding before an otherwise intact
        # record (e.g. wil40 lat.300 at t=5.15). Strip only leading padding;
        # never repair numeric fields or silently drop that measured row.
        line = line.lstrip('\x00 \t')
        parts = line.split()
        if len(parts) == 2 and parts[0] in ('nx', 'ny', 'nz', 'nt'):
            geometry[parts[0]] = int(parts[1])
        if not parts or parts[0] not in ('GFLOW:', 'performWFlowQuda:'):
            continue
        # QUDA's observable header precedes its numeric rows. In both formats
        # the first two observables are temporal/spatial clover energy.
        if parts[0] == 'performWFlowQuda:' and ' '.join(parts[1:]).startswith('flow t,'):
            continue
        values = np.asarray(parts[1:], dtype=float)
        if len(values) != 8 or not np.isfinite(values).all():
            raise ValueError('Malformed GFLOW row')
        t = round(float(values[0]), 10)
        clover, plaquette, final = values[1]+values[2], values[3]+values[4], values[5]+values[6]
        if observable != 'c' and t >= 1.0 and plaquette > 1.5:
            # The production MILC/QUDA flow logs carry average Re Tr of plaquettes and
            # 1x2 rectangles in these pairs (-> 6 resp. 2 at large flow time), NOT
            # energies. Reading them as energies is wrong; the verified conversion is
            # physical_point_projection/build_projection.py::parse_history.
            raise ValueError('The plaquette/rectangle pairs of this log are loop traces, not energies; '
                             'use observable="c" or build_projection.parse_history')
        symanzik = final if final_pair == 'symanzik' else (5*plaquette-2*final)/3
        energy = float({'c':clover, 'p':plaquette, 's':symanzik}[observable])
        if t in rows and not np.isclose(rows[t], energy, rtol=1e-10, atol=1e-12):
            raise ValueError('Conflicting repeated flow time')
        rows[t] = energy
    if len(rows) < 7 or set(geometry) != {'nx', 'ny', 'nz', 'nt'}:
        raise ValueError('Incomplete GFLOW history or lattice geometry')
    times = np.array(sorted(rows))
    if times[0] < 0:
        raise ValueError('Negative flow time')
    return times, np.array([rows[t] for t in times]), tuple(geometry[k] for k in ('nx','ny','nz','nt'))


def parse_clover_history(text):
    return parse_energy_history(text, observable='c')


def archive_inventory(archive, variant='wil40'):
    if variant not in ('wil20', 'wil40', 'sym20', 'sym40'):
        raise ValueError('Use one integration variant: wil20/wil40/sym20/sym40')
    partitions = defaultdict(list)
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            bits = info.filename.split('/')
            if len(bits) != 5 or bits[0] != 'flow_data' or bits[3] != variant:
                continue
            match = re.fullmatch(r'wflow.*_dt([0-9.]+)\.lat\.(\d+)', bits[4])
            if match:
                partitions[(bits[1], bits[2])].append((int(match[2]), float(match[1]), info.filename))
    if not partitions:
        raise ValueError('No requested raw histories in archive')
    for key, entries in partitions.items():
        entries.sort()
        if len({e[0] for e in entries}) != len(entries):
            raise ValueError(f'Duplicate configurations in {key}')
        if len({e[1] for e in entries}) != 1:
            raise ValueError(f'Mixed integration steps in {key}')
    return dict(sorted(partitions.items()))


def extract_physical_scales(archive, gf, *, variant='wil40', ensembles=None,
                            maximum_lag=32, discard_fraction=0., cadences=None,
                            half_window=3):
    """Read one ensemble at a time; never extract the ZIP or combine variants."""
    if not 0 <= discard_fraction < 1:
        raise ValueError('discard_fraction must lie in [0,1)')
    inventory = archive_inventory(archive, variant)
    available = sorted({key[0] for key in inventory})
    chosen = available if ensembles is None else list(ensembles)
    if not chosen or len(set(chosen)) != len(chosen) or not set(chosen) <= set(available):
        raise ValueError('Requested physical ensembles are absent or duplicated')
    results = {}
    with zipfile.ZipFile(archive) as z:
        for index, ensemble in enumerate(chosen, 1):
            print(f'[physical scales {index}/{len(chosen)}] {ensemble}: reading {variant}', flush=True)
            arrays, replicas, times, geometry, step = [], [], None, None, None
            end_times = set()
            for (name, stream), entries in inventory.items():
                if name != ensemble:
                    continue
                entries = entries[int(len(entries)*discard_fraction):]
                if len(entries) < 2:
                    raise ValueError(f'Too few configurations in {ensemble}/{stream}')
                labels = tuple(e[0] for e in entries)
                cadence = (cadences or {}).get((ensemble, stream))
                if cadence is None:
                    cadence = math.gcd(*(b-a for a,b in zip(labels,labels[1:])))
                replicas.append(gf.Replica(stream, labels, cadence))
                for config_id, dt, member in entries:
                    t, e, geom = parse_clover_history(z.read(member).decode('utf-8'))
                    if times is None:
                        times, geometry, step = t, geom, dt
                    if (geom != geometry or dt != step
                            or not np.allclose(np.diff(t), dt, rtol=0, atol=1e-9)):
                        raise ValueError(f'Inconsistent flow step/geometry: {member}; audit before combining')
                    # Runs can stop at different times. Use only the common
                    # measured grid, with all configurations at every point;
                    # never impute a tail or change the sample size with time.
                    times = np.intersect1d(times, t, assume_unique=True)
                    end_times.add(float(t[-1]))
                    arrays.append((t,e))
            if len(times) < 7:
                raise ValueError(f'Insufficient common measured flow grid for {ensemble}')
            match = re.fullmatch(r'l\d+f211b(\d+)m(\d+)m(\d+)m(\d+)', ensemble)
            if match is None:
                raise ValueError(f'Unsupported physical ensemble name: {ensemble}')
            beta = int(match[1]) / 10**(len(match[1])-1)
            masses = tuple(int(s)/10**len(s) for s in match.groups()[1:])
            lx,ly,lz,lt = geometry
            key = gf.EnsembleKey(str(beta).replace('.','p'), f'l{lx}l{ly}l{lz}t{lt}', str(masses[0]).replace('.','p'))
            layout = gf.ReplicaLayout(tuple(replicas))
            history = gf.FlowHistory(key, 'wilson', 'c', step, layout, tuple(times),
                                     np.array([e[np.searchsorted(t,times)] for t,e in arrays]), sea_masses=masses,
                                     provenance=(f'MILC raw ZIP {Path(archive).name}; {ensemble}; {variant}',
                                                 'MILC/QUDA Eclover=Et_C+Es_C; no TLN; duplicate endpoint rows collapsed',
                                                 f'Common measured grid ends at {times[-1]}; input endpoints {sorted(end_times)}; no configurations omitted',
                                                 f'Initial per-stream discarded fraction={discard_fraction}; cadence declared or label-GCD'))
            print(f'[physical scales] {ensemble}: {layout.configuration_count} configurations, {len(times)} times', flush=True)
            results[ensemble] = gf.GradientFlowScales(half_window=half_window).run(
                (history,), averaging=gf.ReplicaBartlett(layout, maximum_lag=maximum_lag))
    return results


def physical_radius_estimate(scales, physical_w0_fm, *, method='finest', ensemble=None):
    """Provisional sqrt(8t0)_physical, explicitly NOT the massless radius.

    'continuum_ratio' fits t0/w0^2 = c0+c1*(a/w0)^2 with uncertain abscissas.
    'finest' uses the ensemble with largest mean w0/a; 'ensemble' is explicit.
    All calibrations use one shared physical_w0_fm gvar.
    """
    if not scales or float(gv.mean(physical_w0_fm)) <= 0:
        raise ValueError('Need measured scales and a positive physical w0')
    entries = {name:r.estimates[0] for name,r in scales.items()}
    if any(len(r.estimates) != 1 for r in scales.values()):
        raise ValueError('Expected one Wilson/clover scale channel per ensemble')
    ratio = {n:e.t0_over_a2/e.w0_over_a**2 for n,e in entries.items()}
    fit = None
    if method == 'continuum_ratio':
        import lsqfit
        if len(entries) < 3:
            raise ValueError('At least three ensembles required for an assessed linear cutoff fit')
        names = sorted(entries)
        x = np.array([1/entries[n].w0_over_a**2 for n in names], dtype=object)
        y = np.array([ratio[n] for n in names], dtype=object)
        fit = lsqfit.nonlinear_fit(data=y, prior={'x':x},
             fcn=lambda p:p['c0']+p['c1']*p['x'],
             p0={'c0':float(np.mean(gv.mean(y))), 'c1':0.}, svdcut=1e-12)
        selected = fit.p['c0']
        selection = tuple(names)
    elif method in ('finest','ensemble'):
        name = max(entries,key=lambda n:float(gv.mean(entries[n].w0_over_a))) if method=='finest' else ensemble
        if name not in entries:
            raise ValueError('Select an available physical ensemble')
        selected, selection = ratio[name], (name,)
    else:
        raise ValueError('physical scale method must be finest, ensemble, or continuum_ratio')
    if float(gv.mean(selected)) <= 0:
        raise ValueError('Nonpositive t0/w0^2 estimate')
    return dict(radius_fm=gv.sqrt(8*selected)*physical_w0_fm,
                method=method, ensembles=selection, fit=fit,
                scale_convention='physical_2p1p1_t0_proxy', chiral_correction_applied=False,
                caveat='Provisional: physical-mass radius substituted for all-four-massless radius; omitted correction unquantified',
                calibration_policy='shared physical w0; treated independent of measured ratios; overlap covariance unquantified')
