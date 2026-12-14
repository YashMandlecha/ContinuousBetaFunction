## (Z3)^4 projection of the retained quadratic exponential of the relative
## HISQ color log. Its omitted exponential terms use the scalar envelope
## in legacy/_hisq_flat.py and never enter as sampled variation.
import std/[complex, math, tables]
import fv_hisq, loop_sea_inputs

type
  WindingMode* = array[4, int64]
  ProjectorSource* = object
    twist*: SeaTwist
    power*: int64
    modes*: seq[WindingMode]
    coefficients*: seq[float64]
  FlatSeaProjector* = object
    active*: bool
    modes*: seq[WindingMode]
    coefficients*: seq[Complex64]
    residues*: seq[array[2, int64]]
    residueCount*: int
    normalizer*, relativeBound*: float64
  Reals = ptr UncheckedArray[float64]
  Indices = ptr UncheckedArray[int64]
  Complexes = ptr UncheckedArray[Complex64]

proc projectedSeaWeights*(plan: FlatSeaProjector; phases: openArray[float64];
                          colors: int; paired: bool): seq[float64] =
  let rows = phases.len div (4*colors)
  result = newSeq[float64](rows)
  if rows == 0: return
  let modes = if plan.modes.len == 0: nil else: cast[Indices](unsafeAddr plan.modes[0])
  let coefficients = if plan.coefficients.len == 0: nil
                     else: cast[Complexes](unsafeAddr plan.coefficients[0])
  let residues = if plan.residues.len == 0: nil else: cast[Indices](unsafeAddr plan.residues[0])
  var centered = newSeq[float64](phases.len)
  for i, phase in phases: centered[i] = centeredSeaTwist(phase)
  fv_hisq_sheet_moments(rows.cint, colors.cint, plan.modes.len.cint, plan.residueCount.cint,
    cint(paired), cint(colors == 2), cast[Reals](addr centered[0]), modes, coefficients,
    residues, cast[Reals](addr result[0]))
  for value in result.mitems: value /= plan.normalizer

proc seaProjector*(sources: openArray[ProjectorSource]; atol: float64): FlatSeaProjector =
  var magnitude = 0.0
  for source in sources:
    var total = 0.0
    for weight in source.coefficients: total += abs(weight)
    magnitude += 24*float64(source.power)*total
  if magnitude > 0.01: return
  let error = exp(2*magnitude)*magnitude^3/6
  if error > atol: return

  var coefficients: OrderedTable[WindingMode, Complex64]
  for source in sources:
    for i, mode in source.modes:
      var axes: array[4, int]
      var count = 0
      for axis, k in mode:
        if k == 0: continue
        axes[count] = axis
        inc count
      if count == 0: continue
      let weight = 8*float64(source.power)*source.coefficients[i]/float64(1 shl count)
      for mask in 0..<(1 shl (count-1)):
        var harmonic = mode
        # Keep one member of each conjugate pair, with positive first
        # nonzero component and stable sign ordering of the other axes.
        for j in 1..<count:
          if (mask and (1 shl (count-1-j))) == 0:
            harmonic[axes[j]] = -harmonic[axes[j]]
        var angle = 0.0
        for a, k in harmonic: angle += float64(k)*(source.twist[a]-0.5)
        angle *= 2*PI
        coefficients.mgetOrPut(harmonic, complex(0.0, 0.0)) += weight*complex(cos(angle), sin(angle))
  var occupied: array[81, bool]
  occupied[0] = true
  for mode, weight in coefficients:
    var labels: array[2, int64]
    for k in mode:
      labels[0] = 3*labels[0]+int64(wrapSeaIndex(k.int, 3))
      labels[1] = 3*labels[1]+int64(wrapSeaIndex((-k).int, 3))
    result.modes.add mode
    result.coefficients.add weight
    result.residues.add labels
    for label in labels: occupied[label] = true
  var indices: array[81, int64]
  for label, used in occupied:
    if used:
      indices[label] = result.residueCount.int64
      inc result.residueCount
  for labels in result.residues.mitems:
    for j, label in labels.mpairs: labels[j] = indices[label]
  result.active = true
  result.relativeBound = error
  result.normalizer = 1.0
  result.normalizer = projectedSeaWeights(result, default(array[12, float64]), 3, false)[0]
