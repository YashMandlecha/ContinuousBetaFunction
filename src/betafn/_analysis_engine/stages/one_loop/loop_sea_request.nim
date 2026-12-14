## Request-local HISQ determinant and center normalization.
import std/[math, tables]
import fv_hisq, loop_request, loop_sea_flat, loop_sea_inputs
import loop_sea_projector, loop_sea_winding
when defined(gfrgHip):
  import fv_hisq_winding_gpu

type
  RealBuf = ptr UncheckedArray[float64]
  IndexBuf = ptr UncheckedArray[int64]
  SheetLabel* = array[4, int64]
  Dispersion = object
    winding: FlatWindingPlan
    sparse: SparseWinding
    maximum: SheetLabel
  HISQSeaPlan* = ref object
    extents: array[4, int]
    foldedVolume: int
    species: seq[NativeSeaSpecies]
    dispersionIds: seq[int]
    dispersions: seq[Dispersion]
    projector: FlatSeaProjector
    weights*: array[81, float64]
    relativeLog*: float64
    inversionEven*: bool
    omission: float64

const
  logAtol = 2e-16
  turns = [0.0, 1.0/3, -1.0/3]
  centerSheets* = block:
    var sheets: array[81, SheetLabel]
    for i in 0..<81:
      var n = i
      for a in countdown(3, 0):
        sheets[i][a] = n mod 3
        n = n div 3
    sheets

proc log1p(x: float64): float64 {.importc, header: "<math.h>".}

template realData(values: untyped): RealBuf =
  (if values.len == 0: nil else: cast[RealBuf](unsafeAddr values[0]))

template indexData(values: untyped): IndexBuf =
  cast[IndexBuf](unsafeAddr values[0])

proc windingColorLogs(extents: array[4, int]; spec: NativeSeaSpecies;
                      dispersion: Dispersion; phases: openArray[float64];
                      sheets: openArray[SheetLabel]; useGpu = false): seq[float64] =
  let rows = phases.len div 4
  result = newSeq[float64](rows*sheets.len)
  if result.len == 0: return
  let axisLabels = if sheets.len == 1: 1 else: 3
  let zeroSheet = [0'i64, 0, 0, 0]
  let labels = if axisLabels == 1: indexData(zeroSheet) else: indexData(sheets)
  var theta = newSeq[float64](4*rows*axisLabels)
  for row in 0..<rows:
    for a in 0..3:
      for j in 0..<axisLabels:
        let label = if axisLabels == 1: sheets[0][a].int else: j
        theta[(4*row+a)*axisLabels+j] =
          abs(centeredSeaTwist(phases[row*4+a]+(spec.twist[a]+turns[label])))
  if dispersion.sparse.active:
    let sparse = dispersion.sparse
    if sparse.modes.len == 0: return
    let maximum = dispersion.maximum
    let width = int(max(maximum))+1
    var changes = newSeq[float64](4*axisLabels*width)
    fv_hisq_sparse_logs(rows.cint, axisLabels.cint, sheets.len.cint, sparse.modes.len.cint,
      width.cint, realData(theta), labels, indexData(sparse.modes), indexData(maximum),
      realData(sparse.coefficients), realData(changes), realData(result))
    return

  template wind: untyped = dispersion.winding
  let timeCount = wind.rule.times.len
  let softWidth = wind.softWidth
  var extent, softCount: array[4, int64]
  var softIndex: array[8, int64]
  for a in 0..3:
    extent[a] = extents[a].int64
    softCount[a] = wind.rule.softIndices[a].len.int64
    for j, k in wind.rule.softIndices[a]: softIndex[a*softWidth+j] = k.int64
  var rule = WindRule(nt: timeCount.int64, nw: wind.width.int64, ns: softWidth.int64,
    low: wind.rule.lowOrder.int64, degree: wind.rule.series.len.int64,
    naik: (1+spec.epsilon)/6, atOne: (7+spec.epsilon)/6, mass: spec.mass,
    start: wind.rule.start, refE1: wind.refE1, refDen: wind.refDen, refReg: wind.refRegular,
    extent: indexData(extent), softCount: indexData(softCount), softIndex: indexData(softIndex),
    count: indexData(wind.counts), time: realData(wind.rule.times), weight: realData(wind.rule.weights),
    winding: realData(wind.windings), refSoft: realData(wind.softReference),
    hardHeat: realData(wind.hardHeat), softHeat: realData(wind.softHeat),
    refExp: realData(wind.softExponential), series: realData(wind.rule.series))
  when defined(gfrgHip):
    if useGpu and windingLogsGpu(rule, rows, axisLabels, sheets.len, realData(theta),
                                 labels, realData(result)): return
  let pairCount = if sheets.len >= 8: axisLabels*axisLabels else: 0
  var
    soft = newSeq[float64](4*axisLabels*softWidth)
    changes = newSeq[float64](8*axisLabels*timeCount)
    harmonic = newSeq[float64](wind.width)
    pairs = newSeq[float64](4*pairCount*timeCount)
    linear = newSeq[float64](2*pairCount)
  fv_hisq_windings(addr rule, rows.cint, axisLabels.cint, sheets.len.cint, realData(theta),
    labels, realData(soft), realData(changes), realData(harmonic), realData(pairs),
    realData(linear), realData(result))

proc prepareHISQSea*(extents: array[4, int]; species: openArray[NativeSeaSpecies]): HISQSeaPlan =
  result = HISQSeaPlan(extents: extents, species: @species, foldedVolume: 1, inversionEven: true)
  for n in extents:
    if n < 2 or n mod 2 != 0 or result.foldedVolume > high(int) div (n div 2):
      raise newException(LoopNumericalError, "invalid folded HISQ geometry")
    result.foldedVolume *= n div 2
  for spec in species:
    for phase in spec.twist:
      if centeredSeaTwist(2*phase) != 0: result.inversionEven = false
  if result.foldedVolume < 512 or species.len == 0:
    result.relativeLog = foldedCenterWeights(extents, species, result.weights)
    return

  var
    indices: Table[tuple[mass, epsilon: float64], int]
    logs: array[81, float64]
    sources: seq[ProjectorSource]
  for spec in species:
    let key = (spec.mass, spec.epsilon)
    if not indices.hasKey(key):
      indices[key] = result.dispersions.len
      var item: Dispersion
      item.winding = prepareFlatWinding(extents, spec.mass, spec.epsilon, logAtol, logAtol/8, false)
      template wind: untyped = item.winding
      item.sparse = sparseWinding(extents, wind.rule.times.len, wind.width,
        realData(wind.rule.weights), realData(wind.windings), wind.rule.times[^1],
        (1+spec.epsilon)/6, (7+spec.epsilon)/6, spec.mass, logAtol/4)
      for mode in item.sparse.modes:
        for a, k in mode: item.maximum[a] = max(item.maximum[a], k)
      result.dispersions.add move(item)
    let id = indices[key]
    result.dispersionIds.add id
    template item: untyped = result.dispersions[id]
    let folded = windingColorLogs(extents, spec, item, default(SeaTwist), centerSheets)
    let weight = 24*float64(spec.power)
    for s, value in folded: logs[s] += weight*value
    result.omission += weight*(logAtol+item.winding.shellBound+item.sparse.omitted)
    if item.sparse.active:
      sources.add ProjectorSource(twist: spec.twist, power: spec.power, modes: item.sparse.modes,
                                  coefficients: item.sparse.coefficients)
  result.relativeLog = normalizeCenterLogs(logs, result.weights)
  if sources.len == species.len:
    result.projector = seaProjector(sources, logAtol)
    result.omission -= log1p(-result.projector.relativeBound)
  result.omission *= 2

func seaLogOmission*(plan: HISQSeaPlan): float64 = plan.omission

func seaInputSpecies*(plan: HISQSeaPlan): lent seq[NativeSeaSpecies] = plan.species

func seaExtents*(plan: HISQSeaPlan): array[4, int] = plan.extents

proc relativeSeaColorLogs*(plan: HISQSeaPlan; phases: openArray[float64]; colors: int;
                           sheets: openArray[SheetLabel]; singleColor = false;
                           useGpu = false): seq[float64] =
  if colors < 1 or colors > 3 or phases.len mod (4*colors) != 0:
    raise newException(LoopNumericalError, "invalid HISQ color shift buffer")
  for sheet in sheets:
    for label in sheet:
      if label < 0 or label > 2:
        raise newException(LoopNumericalError, "invalid compact HISQ sheet label")
  let rows = phases.len div (4*colors)
  result = newSeq[float64](rows*sheets.len*colors)
  if result.len == 0: return
  for i, spec in plan.species:
    if plan.dispersions.len == 0 or (singleColor and plan.foldedVolume < 1024):
      foldedSheetLogs(plan.extents, spec, rows, colors, sheets.len, realData(phases),
                      indexData(sheets), realData(result))
    else:
      let folded = windingColorLogs(plan.extents, spec, plan.dispersions[plan.dispersionIds[i]],
                                    phases, sheets, useGpu)
      let weight = 8*float64(spec.power)
      for row in 0..<rows:
        for s in 0..<sheets.len:
          for c in 0..<colors:
            result[(row*sheets.len+s)*colors+c] += weight*folded[(row*colors+c)*sheets.len+s]
  let baseline = plan.relativeLog/3
  for log in result.mitems: log -= baseline

proc compactSeaWeights*(plan: HISQSeaPlan; phases: openArray[float64]; colors: int;
                        sheets: openArray[SheetLabel]; paired: bool;
                        useGpu = false; normalSweep = false): seq[float64] =
  if colors notin {2, 3} or phases.len mod (4*colors) != 0:
    raise newException(LoopNumericalError, "invalid compact HISQ shift buffer")
  let rows = phases.len div (4*colors)
  result = newSeq[float64](rows)
  if rows == 0 or sheets.len == 0: return
  if plan.species.len == 0:
    for value in result.mitems: value = float64(sheets.len)/81
    return
  if plan.projector.active and sheets.len == centerSheets.len and sheets == centerSheets:
    return projectedSeaWeights(plan.projector, phases, colors, paired)
  var reversed: seq[float64]
  let rowWidth = 4*colors
  let preferDirect = normalSweep and sheets.len < 8
  let tryTangentRuns = normalSweep or (plan.dispersions.len != 0 and sheets.len >= 8)
  for first in countup(0, rows-1, 128):
    let count = min(128, rows-first)
    template blockData: untyped = phases.toOpenArray(first*rowWidth, (first+count)*rowWidth-1)
    var starts, tangent: seq[int]
    if tryTangentRuns and count > 1:
      for row in 0..<count:
        var changes = row == 0
        if not changes:
          for a in 0..3:
            if blockData[row*rowWidth+a] != blockData[(row-1)*rowWidth+a]:
              changes = true
              break
        if changes: starts.add row
        tangent.add starts.high
    if starts.len > count div 2: starts.setLen(0)
    var oriented: array[2, seq[float64]]
    for orient in 0..int(paired):
      let sign = if orient == 0: 1.0 else: -1.0
      if starts.len == 0:
        if orient == 0:
          oriented[orient] = relativeSeaColorLogs(plan, blockData, colors, sheets, preferDirect, useGpu)
        else:
          reversed.setLen(count*rowWidth)
          for i, phase in blockData: reversed[i] = -phase
          oriented[orient] = relativeSeaColorLogs(plan, reversed, colors, sheets, preferDirect, useGpu)
      else:
        var fixed = newSeq[float64](4*starts.len)
        var moving = newSeq[float64](4*count*(colors-1))
        for j, row in starts:
          for a in 0..3: fixed[4*j+a] = sign*blockData[rowWidth*row+a]
        for row in 0..<count:
          for a in 0..<4*(colors-1):
            moving[(rowWidth-4)*row+a] = sign*blockData[rowWidth*row+4+a]
        let fixedLogs = relativeSeaColorLogs(plan, fixed, 1, sheets, preferDirect, useGpu)
        let movingLogs = relativeSeaColorLogs(plan, moving, colors-1, sheets, preferDirect, useGpu)
        oriented[orient] = newSeq[float64](count*sheets.len*colors)
        for row in 0..<count:
          for s in 0..<sheets.len:
            let i = row*sheets.len+s
            oriented[orient][i*colors] = fixedLogs[tangent[row]*sheets.len+s]
            for c in 1..<colors: oriented[orient][i*colors+c] = movingLogs[i*(colors-1)+c-1]
    compactSheetWeights(count, sheets.len, colors, realData(oriented[0]), realData(oriented[1]),
                        cast[RealBuf](addr result[first]))

proc compactSeaDeterminants*(plan: HISQSeaPlan; r, s: openArray[SeaTwist];
                             useGpu = false): seq[float64] =
  if r.len != s.len:
    raise newException(LoopNumericalError, "mismatched HISQ compact root rows")
  let ell = pow(16*float64(plan.foldedVolume), 0.25)
  var periods: SeaTwist
  for a, n in plan.extents: periods[a] = (2*PI*ell)/float64(n)
  var phases = newSeq[float64](12*r.len)
  for row in 0..<r.len:
    for a, period in periods:
      # Subtract whole root periods before converting to turns, preserving
      # the reduction used for near-zero and near-seam rows.
      let u = (r[row][a]-period*(r[row][a]/period-centeredSeaTwist(r[row][a]/period)))/period
      let v = (s[row][a]-period*(s[row][a]/period-centeredSeaTwist(s[row][a]/period)))/period
      phases[12*row+a] = (u+v)/3
      phases[12*row+4+a] = (v-2*u)/3
      phases[12*row+8+a] = (u-2*v)/3
  result = compactSeaWeights(plan, phases, 3, centerSheets,
                            plan.dispersions.len == 0 or not plan.inversionEven, useGpu)
  for row in 0..<r.len:
    var nonzero = false
    for i in 12*row..<12*(row+1):
      if phases[i] != 0:
        nonzero = true
        break
    if not nonzero: result[row] = 1.0
