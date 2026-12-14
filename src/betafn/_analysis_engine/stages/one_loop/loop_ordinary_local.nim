## Seven deterministic Wilson local and FP diagrams. The signed finite
## sums follow A/GENERAL_COEFFICIENTS.md and the reflection reductions in
## docs/research/finite-volume-ordinary-deterministic-2026-11-23.md.
import std/[algorithm, math, tables]
import fv_tree_local, loop_ordinary_grid, loop_ordinary_heat, loop_ordinary_vertices, loop_request

type
  RealBuffer = ptr UncheckedArray[float64]
  LocalEnergy* = tuple[rectangle: float64, clover: bool]
  RatedMode = tuple[index: MomentumIndex, measure, rate: float64]
  FormEntry = tuple[a, b, sign: int, value: float64]
  WickForm = object
    offsets: array[4, cint]
    pairs: seq[cint]
    coefficients, marginals: seq[float64]
    mass: array[3, float64]
  LocalStencil = object
    images: seq[Feature]
    imageAxes, offsets: seq[cint]
    diagonal: array[4, cint]
    forms: seq[WickForm]
  AngularTable = array[4, seq[seq[array[2, float64]]]]
  EnergyColumns = tuple[wick, energy, rate, bubble: int]
  LocalSums = object
    initial, stationary, stationaryRate: seq[float64]
    heat, primitive: seq[float64]
    contact: array[4, float64]

proc expm1(x: float64): float64 {.importc, header: "<math.h>", raises: [].}

proc buildLocalStencil(shape: MomentumIndex; gauge: float64;
                       energies: openArray[LocalEnergy]): LocalStencil =
  let rotations = equalPeriodPermutations(shape)
  let vertices = sharedVertexStencils()
  var orbitIds: Table[seq[Feature], int]
  var orbits: seq[seq[Feature]]
  var folded: Table[Feature, tuple[id: int, sign: int]]
  proc locate(feature: Feature): tuple[id: int, sign: int] =
    if not folded.hasKey(feature):
      let a = feature.a
      let b = feature.b
      var images: seq[Feature]
      for permutation in rotations:
        let i = permutation[a]
        let j = permutation[b]
        var shifts: array[4, int]
        for source, target in permutation:
          shifts[target] = abs(feature.offset[source])
        let image = (min(i,j), max(i,j), shifts)
        if image notin images: images.add image
      images.sort(cmpFeature)
      let id = orbitIds.mgetOrPut(images, orbitIds.len)
      if id == orbits.len: orbits.add images
      let sign = if a == b: 1 else: -sgn(feature.offset[a]*feature.offset[b])
      folded[feature] = (id, sign)
    folded[feature]

  let action = quarticOperator(vertices[], gauge, false)
  let flow = quarticOperator(vertices[], 0, false)
  var entries = newSeq[array[3,seq[FormEntry]]](energies.len)
  for e, energy in energies:
    let energyRows = quarticOperator(vertices[], energy.rectangle, energy.clover)
    for q, rows in [energyRows, action, flow]:
      for pair, weight in rows:
        if weight == 0: continue
        let a = locate(pair[0])
        let b = locate(pair[1])
        entries[e][q].add (a.id, b.id, a.sign*b.sign, weight/2)
  for a in 0..3: result.diagonal[a] = cint(locate((a, a, [0, 0, 0, 0])).id)
  let nf = orbits.len
  result.offsets.add 0
  for orbit in orbits:
    for image in orbit:
      result.images.add image
      result.imageAxes.add [cint(image.a), cint(image.b)]
    result.offsets.add cint(result.images.len)
  result.forms.setLen(energies.len)

  for e, rows in entries:
    var form = WickForm(marginals: newSeq[float64](6*nf))
    for q, row in rows:
      var coefficients = newSeq[float64](nf*nf)
      for entry in row:
        let signed = float64(entry.sign)*entry.value
        coefficients[entry.a*nf+entry.b] += signed
        coefficients[entry.b*nf+entry.a] += signed
        # Propagate both original symmetric entries before orbit cancellation.
        let mass = abs(entry.value)
        for i in [entry.a,entry.b]:
          form.marginals[(2*q)*nf+i] += mass
          form.marginals[(2*q+1)*nf+i] += mass
        form.mass[q] += 2*mass
      for i, coefficient in coefficients:
        if coefficient != 0:
          form.pairs.add [cint(i div nf), cint(i mod nf)]
          form.coefficients.add coefficient
      form.offsets[q+1] = cint(form.coefficients.len)
    result.forms[e] = move(form)

proc angularTable(grid: FoldedOrdinaryGrid; images: openArray[Feature]): AngularTable =
  var width = 1
  for feature in images:
    for offset in feature.offset: width = max(width, offset+1)
  for a in 0..3:
    for p in grid.momentum[a]:
      var row = newSeq[array[2, float64]](width)
      for k in 0..<width:
        let angle = p*float64(k)/2
        row[k] = [cos(angle), sin(angle)]
      result[a].add move(row)

proc projectCpu(times, rates, measure, heat, primitive: openArray[float64];
                nheat, nprimitive: int; output: var LocalSums) =
  for t, time in times:
    for m, rate in rates:
      let x = 2*time*rate
      let damping = exp(-x)
      let weightedHeat = damping*measure[m]
      let integral = if x == 0: 1.0
                     elif x < 0.5: -expm1(-x)/x
                     else: (1-damping)/x
      let weightedIntegral = integral*measure[m]
      for col in 0..<nheat: output.heat[t*nheat+col] += weightedHeat*heat[m*nheat+col]
      for col in 0..<nprimitive:
        output.primitive[t*nprimitive+col] += weightedIntegral*primitive[m*nprimitive+col]

proc projectTimes(times, rates, measure, heat, primitive: openArray[float64];
                  nheat, nprimitive: int; gpu: bool; output: var LocalSums) =
  if rates.len == 0: return
  when defined(gfrgHip):
    if gpu and int64(rates.len)*int64(times.len)*int64(nheat+nprimitive) >= 2^22:
      let maxTile = min(times.len, 128)
      var heated = newSeq[float64](maxTile*nheat)
      var integrated = newSeq[float64](maxTile*nprimitive)
      for first in countup(0, times.high, maxTile):
        let count = min(maxTile, times.len-first)
        let status = fv_heat_products_gpu(rates.len.cint, count.cint, nheat.cint, nprimitive.cint,
          ptrData(rates), ptrData(measure), ptrData(times.toOpenArray(first, first+count-1)),
          ptrData(heat), ptrData(primitive), ptrData(heated), ptrData(integrated))
        if status != 0:
          raise newException(LoopNumericalError, "ordinary local HIP heat projection failed (" & $status & ")")
        for i in 0..<count*nheat: output.heat[first*nheat+i] += heated[i]
        for i in 0..<count*nprimitive: output.primitive[first*nprimitive+i] += integrated[i]
      return
  projectCpu(times, rates, measure, heat, primitive, nheat, nprimitive, output)

proc evaluateBlock(grid: FoldedOrdinaryGrid; ghost: GhostOrdinary; stencil: LocalStencil;
                   table: AngularTable; energies: openArray[LocalEnergy]; gauge: float64;
                   columns: openArray[EnergyColumns]; nheat: int; cutoff: float64;
                   times: openArray[float64]; modes: var seq[RatedMode]; gpu: bool;
                   sums: var LocalSums) =
  var ordered = newSeqOfCap[RatedMode](modes.len)
  for m in modes:
    if m.rate <= cutoff: ordered.add m
  let hot = ordered.len
  for m in modes:
    if m.rate > cutoff: ordered.add m
  let nm = ordered.len
  let nf = stencil.offsets.len-1
  let ne = energies.len
  var half, momentum, direction = newSeq[AxisValues](nm)
  var rates, measure = newSeq[float64](nm)
  var bubble = newSeq[float64](hot*10)
  var angles = newSeq[float64](stencil.images.len*nm)
  for m, row in ordered:
    rates[m] = row.rate
    measure[m] = row.measure
    for a, j in row.index:
      half[m][a] = grid.half[a][j]
      momentum[m][a] = grid.momentum[a][j]
    if m < hot: ghostRow(ghost, grid, row.index, bubble.toOpenArray(10*m, 10*m+9))
  for i, image in stencil.images:
    for m, row in ordered:
      var mark = 1.0
      for a, offset in image.offset:
        let odd = ord(image.a != image.b and (a == image.a or a == image.b))
        mark *= table[a][row.index[a]][offset][odd]
      angles[i*nm+m] = mark
  var d = newSeq[float64](nm*nf)
  var ed, w = newSeq[float64](ne*hot*nf)
  var fp = newSeq[float64](ne*hot)
  var rectangles = newSeq[float64](ne)
  var clover = newSeq[cint](ne)
  for i, energy in energies:
    rectangles[i] = energy.rectangle
    clover[i] = cint(energy.clover)
  fv_local_marks(nm.cint, hot.cint, nf.cint, ne.cint, gauge,
    cast[RealBuffer](ptrData(half)), cast[RealBuffer](ptrData(momentum)), ptrData(rates),
    ptrData(rectangles), ptrData(bubble), ptrData(angles), ptrData(clover),
    ptrData(stencil.imageAxes), ptrData(stencil.offsets), cast[RealBuffer](ptrData(direction)),
    ptrData(d), ptrData(ed), ptrData(w), ptrData(fp))
  var axisGroups: array[4, seq[int]]
  for a in 0..3:
    for b in 0..3:
      if grid.periods[a] == grid.periods[b]: axisGroups[a].add b
  for m in 0..<nm:
    let mass = measure[m]
    for i in 0..<nf: sums.initial[i] += mass*d[m*nf+i]
    for a, group in axisGroups:
      var total = 0.0
      for b in group: total += direction[m][b]^2
      sums.contact[a] += mass*total/float64(group.len)
    if m >= hot:
      let weight = mass/(2*rates[m])
      for i in 0..<nf: sums.stationary[i] += weight*d[m*nf+i]
      for a, i in stencil.diagonal: sums.stationaryRate[a] += (mass/2)*d[m*nf+int(i)]
  if hot == 0: return
  let nprimitive = nf+4
  var heat = newSeq[float64](hot*nheat)
  var primitive = newSeq[float64](hot*nprimitive)
  for m in 0..<hot:
    let heatRow = m*nheat
    let primitiveRow = m*nprimitive
    for i in 0..<nf:
      heat[heatRow+i] = d[m*nf+i]
      primitive[primitiveRow+i] = d[m*nf+i]
    for a, i in stencil.diagonal:
      primitive[primitiveRow+nf+a] = rates[m]*d[m*nf+int(i)]
    for e, place in columns:
      let row = (e*hot+m)*nf
      if place.wick != 0:
        for i in 0..<nf: heat[heatRow+place.wick+i] = w[row+i]
      for i in 0..<nf: heat[heatRow+place.energy+i] = ed[row+i]
      for a, i in stencil.diagonal:
        heat[heatRow+place.rate+a] = rates[m]*ed[row+int(i)]
      heat[heatRow+place.bubble] = fp[e*hot+m]
  projectTimes(times, rates.toOpenArray(0, hot-1), measure.toOpenArray(0, hot-1),
               heat, primitive, nheat, nprimitive, gpu, sums)

proc localOrdinary*(shape: MomentumIndex; times: openArray[float64]; gauge: float64;
                    energies: openArray[LocalEnergy]; momentAtol: float64; gpu: bool;
                    values, bounds: RealBuffer) =
  let grid = foldedOrdinaryGrid(shape)
  let ghost = ghostColumns(grid)
  let stencil = buildLocalStencil(shape, gauge, energies)
  let trig = angularTable(grid, stencil.images)
  let nf = stencil.offsets.len-1
  let nt = times.len
  var columns: seq[EnergyColumns]
  var nheat = nf
  var energyBound = 1.0
  for energy in energies:
    var place: EnergyColumns
    if energy.clover or energy.rectangle != gauge:
      place.wick = nheat
      nheat += nf
    place.energy = nheat
    place.rate = nheat+nf
    place.bubble = nheat+nf+4
    nheat += nf+5
    columns.add place
    if not energy.clover:
      energyBound = max(energyBound, abs(1-8*energy.rectangle))
  let delta = min(1.0, 1-8*gauge)
  let minRate = 4*sin(PI/float64(max(shape)))^2
  let wBound = energyBound/(minRate*delta^2)
  let amplitude = max(max(1/(minRate*delta), 16*energyBound/delta), wBound*max(1.0,ghost.bound))
  let halfAllowance = momentAtol/2
  var cutoff = Inf
  if halfAllowance > 0:
    let highAmplitude = max(max(1/delta, 16*energyBound/delta), energyBound*max(1.0,ghost.bound)/delta^2)
    let minTime = min(times)
    cutoff = max(max(1.0, 0.5/minTime), 0.5*(ln(highAmplitude)-ln(halfAllowance))/minTime)
  var rule = ordinaryHeatRule(times, 2*amplitude, if cutoff < 16: halfAllowance else: momentAtol)
  if cutoff >= 16 or not rule.compressed: cutoff = Inf
  else: rule.error += halfAllowance

  let nprimitive = nf+4
  var sums = LocalSums(initial: newSeq[float64](nf), stationary: newSeq[float64](nf),
    stationaryRate: newSeq[float64](4), heat: newSeq[float64](rule.nodes.len*nheat),
    primitive: newSeq[float64](rule.nodes.len*nprimitive))
  # The angular/rate setup and both sets of heat inputs share this cap.
  let bytesPerMode = 8*(stencil.images.len+nheat+nprimitive+2*energies.len*nf+nf+30)
  let blockModes = max(1, min(32768, (16 shl 20) div bytesPerMode))
  var modes = newSeqOfCap[RatedMode](blockModes)
  template flush() =
    if modes.len != 0:
      evaluateBlock(grid, ghost, stencil, trig, energies, gauge, columns, nheat,
                    cutoff, rule.nodes, modes, gpu, sums)
      modes.setLen(0)
  for (mode, weight) in ordinaryModes(grid):
    var rate = 0.0
    for a, k in mode: rate += grid.half[a][k]^2
    modes.add (mode, float64(weight)/float64(grid.volume), rate)
    if modes.len == blockModes: flush()
  flush()

  let heat = rule.interpolate(sums.heat, nheat)
  let primitive = rule.interpolate(sums.primitive, nprimitive)
  var dHeat, dAvg = newSeq[float64](nt*nf)
  var dRate = newSeq[float64](nt*4)
  for t, time in times:
    for i in 0..<nf:
      dHeat[t*nf+i] = heat[t*nheat+i]
      dAvg[t*nf+i] = primitive[t*nprimitive+i]+sums.stationary[i]/time
    for a in 0..3: dRate[t*4+a] = primitive[t*nprimitive+nf+a]+sums.stationaryRate[a]/time
  for e, place in columns:
    let form = stencil.forms[e]
    var w, ed = newSeq[float64](nt*nf)
    var rate = newSeq[float64](nt*4)
    var bubble = newSeq[float64](nt)
    for t in 0..<nt:
      for i in 0..<nf:
        w[t*nf+i] = heat[t*nheat+place.wick+i]
        ed[t*nf+i] = heat[t*nheat+place.energy+i]
      for a in 0..3: rate[t*4+a] = heat[t*nheat+place.rate+a]
      bubble[t] = heat[t*nheat+place.bubble]
    fv_local_wick(nt.cint, nf.cint, rule.error, ptrData(form.offsets), ptrData(form.pairs),
      ptrData(stencil.diagonal), ptrData(form.coefficients), ptrData(form.marginals), ptrData(form.mass),
      ptrData(times), ptrData(sums.initial), ptrData(dHeat), ptrData(dAvg), ptrData(dRate),
      ptrData(sums.contact), ptrData(w), ptrData(ed), ptrData(rate), ptrData(bubble),
      cast[RealBuffer](addr values[e*nt*7]), cast[RealBuffer](addr bounds[e*nt*7]))
