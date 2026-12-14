## Exact ordinary HISQ heat over the shared finite lattice correlations.
## Read only one band of correlation fields and one tile of heat marks.

type SeaProjectionMatrix = array[4, array[4, float64]]

proc seaAxisGroups(extents: Index; species: openArray[NativeSeaSpecies]): Index =
  let independent = block:
    var even = true
    for spec in species:
      for twist in spec.twist:
        if centeredSeaTwist(2*twist) != 0: even = false
    even
  if not independent: return [-1, -1, -1, -1]
  for a, n in extents:
    result[a] = a
    for b in 0..<a:
      if n != extents[b]: continue
      var same = true
      for spec in species:
        if abs(centeredSeaTwist(spec.twist[a])) != abs(centeredSeaTwist(spec.twist[b])):
          same = false
          break
      if same:
        result[a] = b
        break

iterator projectionModes(extents, groups: Index; grid: tuple[steps: Index, size: int]):
                        tuple[mode: Index, copies: int] =
  if groups[0] < 0:
    for row in 1..<grid.size:
      yield (decode(row, extents, grid.steps), 1)
  else:
    var axisOrder, predecessor: Index
    var count = 0
    for a in 0..3:
      var previous = -1
      for b, group in groups:
        if a == group:
          axisOrder[count] = b
          predecessor[count] = previous
          previous = count
          inc count
    var ordered: Index
    var cursor = 3
    const factorial = [1, 1, 2, 6, 24]
    while cursor >= 0:
      let a = axisOrder[cursor]
      if ordered[cursor] == extents[a] div 2:
        dec cursor
        continue
      inc ordered[cursor]
      while cursor < 3:
        inc cursor
        let previous = predecessor[cursor]
        ordered[cursor] = if previous < 0: 0 else: ordered[previous]
      var
        copies = 1
        mode: Index
        width, repeat = 0
        stabilizer = 1
      for i, v in ordered:
        let a = axisOrder[i]
        mode[a] = v
        if v != 0 and 2*v != extents[a]: copies *= 2
        if predecessor[i] < 0:
          copies = copies*factorial[width] div stabilizer
          width = 0
          repeat = 0
          stabilizer = 1
        elif v != ordered[i-1]:
          repeat = 0
        inc width
        inc repeat
        stabilizer *= repeat
      yield (mode, copies*factorial[width] div stabilizer)

proc energyCoefficient(operator: EnergyOperator): float64 =
  case operator
  of energyPlaquette: 0.0
  of energySymanzik: -1.0/12
  of energyClover: 999.0

proc evaluateDeterministicSea*(request: LoopRequest; species: openArray[NativeSeaSpecies];
                               weights: array[81,float64]): seq[seq[float64]] =
  let channels = request.observables.len
  let ages = request.times.len
  result = newSeq[seq[float64]](channels)
  for values in result.mitems: values = newSeq[float64](ages)
  if species.len == 0 or channels == 0 or ages == 0: return
  let extents = request.extents
  let grid = strides(extents)
  let groups = seaAxisGroups(extents, species)
  let plan = correlations(extents)
  # Each band repeats the sheet transforms, so a large band is cheaper than small ones.
  let band = max(1, (2048 shl 20) div sizeof(Complex64) div plan.volume)
  let scale = -4/float64(grid.size)
  var step: SeaTwist
  for a in 0..3: step[a] = 2*PI/float64(extents[a])
  var energy = newSeq[float64](channels)
  for c, operator in request.observables: energy[c] = energyCoefficient(operator)
  var rates: seq[float64]
  var marks = newSeq[seq[float64]](channels)
  var heat = newSeq[float64](channels*ages)
  var bounds = newSeq[float64](heat.len)
  template data(x: untyped): RealBuf = cast[RealBuf](unsafeAddr x[0])
  template flush() =
    if rates.len != 0:
      var flat = newSeqOfCap[float64](channels*rates.len)
      for row in marks.mitems:
        flat.add row
        row.setLen(0)
      seaRateHeat(data(rates), data(flat), data(request.times), rates.len, channels, ages, -1.0,
                  request.useGpu, data(heat), data(bounds))
      for c in 0..<channels:
        for t in 0..<ages: result[c][t] += heat[c*ages+t]
      rates.setLen(0)

  # A Wilson-flow mode has one heat rate. A rectangular flow has ten.
  let perMode = if request.flowC1 == 0.0: 1 else: 10
  let chunk = (16384+perMode-1) div perMode
  let workers = max(1, request.workers)

  proc projectModes(modes: seq[tuple[mode: Index, copies: int]]; epsilon: float64; first: int;
                    fieldData: ptr seq[seq[Complex64]]; contact: array[8, float64]):
                    tuple[rateRows, markRows: seq[float64]] =
    ## Each mode fills its own rows, in the order of the serial sum.
    let count = modes.len
    var rateRows = newSeq[float64](count*perMode)
    var markRows = newSeq[float64](channels*count*perMode)
    let list = unsafeAddr modes
    orderedJobs(count, workers, proc (j: int) =
      let (mode, copies) = list[][j]
      var p, h, c: SeaTwist
      for a in 0..3: p[a] = float64(mode[a])*step[a]
      let waves = waveValues(p)
      var norm = 0.0
      for a in 0..3:
        h[a] = 2*waves[a][1].im
        c[a] = waves[a][1].re
        norm += h[a]*h[a]
      let hops = hoppingMatrix(plan, mode, waves, first, fieldData[])
      let insertion = linkInsertions(p, waves, epsilon, hops, contact)
      var pi: Matrix
      for i in 0..<16: pi[i] = insertion.bubble[i]+insertion.contact[i]
      let prefactor = scale*float64(copies)
      if request.flowC1 == 0.0:
        let trace = prepareSeaTrace(h, norm, request.gaugeC1)
        let contribution = contractSeaTrace(trace, data(pi))
        rateRows[j] = 2*norm
        for k, marker in energy:
          markRows[k*count+j] = prefactor*evaluateSeaTrace(trace, contribution, marker)
      else:
        var expanded: SeaProjectionMatrix
        for a in 0..3:
          for b in 0..3: expanded[a][b] = pi[4*a+b]
        let d = covariance(h, request.gaugeC1)
        var screened: SeaProjectionMatrix
        for a in 0..3:
          for b in 0..3:
            for i in 0..3:
              for j2 in 0..3: screened[a][b] += d[a][i]*expanded[i][j2]*d[j2][b]
        var flow = actionKernel(h, request.flowC1)
        for a in 0..3:
          for b in 0..3: flow[a][b] += h[a]*h[b]
        let (spectrum, axes) = diagonalize(flow)
        let rotated = rotate(screened, axes)
        var slot = 0
        for a in 0..3:
          for b in a..3:
            rateRows[j*perMode+slot] = spectrum[a]+spectrum[b]
            inc slot
        for k, marker in energy:
          let e = if marker == 999.0: cloverKernel(h, c) else: actionKernel(h, marker)
          let rotatedMarker = rotate(e, axes)
          slot = 0
          for a in 0..3:
            for b in a..3:
              var term = rotated[a][b]*rotatedMarker[b][a]
              if a != b: term += rotated[b][a]*rotatedMarker[a][b]
              markRows[(k*count+j)*perMode+slot] = prefactor*term
              inc slot)
    (rateRows, markRows)

  for epsilon, sheets in weightedSheets(species, weights):
    for first in countup(0, plan.keys.len-1, band):
      let stop = min(first+band, plan.keys.len)
      var fields: tuple[data: seq[seq[Complex64]], contact: array[8, float64]]
      timed "ordinary/sea/fields":
        fields = foldedFields(plan, extents, epsilon, first, stop, sheets, request.useGpu, workers)
      var modes: seq[tuple[mode: Index, copies: int]]
      template project() =
        if modes.len != 0:
          var rows: tuple[rateRows, markRows: seq[float64]]
          timed "ordinary/sea/modes":
            rows = projectModes(modes, epsilon, first, unsafeAddr fields.data, fields.contact)
          let width = modes.len*perMode
          rates.add rows.rateRows
          for k in 0..<channels: marks[k].add rows.markRows.toOpenArray(k*width, (k+1)*width-1)
          modes.setLen(0)
          if rates.len >= 16384: flush()
      for mode, copies in projectionModes(extents, groups, grid):
        modes.add (mode, copies)
        if modes.len == chunk: project()
      project()
      flush()

proc evaluateDeterministicSea*(request: LoopRequest; seaPlan: HISQSeaPlan): seq[seq[float64]] =
  if request.extents != seaExtents(seaPlan):
    raise newException(LoopNumericalError, "HISQ spectrum geometry differs from its request")
  evaluateDeterministicSea(request, seaInputSpecies(seaPlan), seaPlan.weights)
