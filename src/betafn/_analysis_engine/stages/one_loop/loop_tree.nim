## Finite-volume SU(3) tree normalization, Fodor et al., JHEP 09 (2014) 018,
## Eqs. (3.5), (3.6), and (6.2). The positive-zone reflection sum excludes
## the origin; the prescribed zero-mode trace is two.
import std/[algorithm, math, tables]
import fv_tree_local, loop_request
when defined(gfrgHip):
  import std/sequtils
  import fv_heat_products_gpu

type
  FloatBuffer = ptr UncheckedArray[float64]
  IntBuffer = ptr UncheckedArray[cint]
  Vector = array[4, float64]
  Matrix = array[4, Vector]
  TimePanel = object
    first, stop, offset: int
    nodes: seq[float64]
    barycentric: seq[float64]

const
  Batch = 65_536
  TraceTolerance = 2*2.220446049250313e-16

template doubles(values: untyped): FloatBuffer =
  cast[FloatBuffer](unsafeAddr values[0])

proc timePanels(times: openArray[float64]; traceBound: float64): seq[TimePanel] =
  var first, offset = 0
  for stop in 1..times.len:
    if stop < times.len and times[stop]/16 <= times[first]:
      continue
    let
      low = times[first]
      high = times[stop-1]
    var order = stop-first
    if high > low:
      let
        ratio = sqrt(low/high)
        logRadius = if ratio < 1: 2*arctanh(ratio) else: Inf
        logTail = ln(4*traceBound)-ln(1-exp(-logRadius))
      order = max(1, int(ceil((logTail-ln(TraceTolerance))/logRadius)))
    var panel = TimePanel(first: first, stop: stop, offset: offset)
    if order < stop-first:
      let half = (high-low)/2
      for i in 0..<order:
        let angle = PI*(float64(i)+0.5)/float64(order)
        panel.nodes.add(low+half*(1+cos(angle)))
        panel.barycentric.add((if i mod 2 == 0: 1.0 else: -1.0)*sin(angle))
      for i in 1..<order:
        if panel.nodes[i] >= panel.nodes[i-1]:
          panel.barycentric.setLen(0)
          break
    if panel.barycentric.len == 0:
      panel.nodes = @times[first..<stop]
    offset += panel.nodes.len
    result.add(move(panel))
    first = stop

func actionKernel*(h: Vector; coefficient: float64): Matrix =
  for i in 0..2:
    for j in i+1..3:
      let weight = 1-coefficient*(h[i]*h[i]+h[j]*h[j])
      result[i][i] += weight*h[j]*h[j]
      result[j][j] += weight*h[i]*h[i]
      result[i][j] -= weight*h[i]*h[j]
      result[j][i] = result[i][j]

func cloverKernel*(h, cosine: Vector): Matrix =
  for i in 0..2:
    for j in i+1..3:
      let weight = cosine[i]*cosine[i]*cosine[j]*cosine[j]
      result[i][i] += weight*h[j]*h[j]
      result[j][j] += weight*h[i]*h[i]
      result[i][j] -= weight*h[i]*h[j]
      result[j][i] = result[i][j]

func covariance*(h: Vector; coefficient: float64): Matrix =
  var h2, h4, normalizer: float64
  var d, dh: Vector
  for x in h:
    h2 += x*x
    h4 += x*x*x*x
  for i in 0..3:
    d[i] = 1/(1-coefficient*(h[i]*h[i]+h4/h2))
    dh[i] = d[i]*h[i]
    normalizer += dh[i]*h[i]
  for i in 0..3:
    for j in 0..3:
      if i == j:
        # Keep the longitudinal diagonal exactly zero at an axial momentum.
        var others = 0.0
        for k in 0..3:
          if k != i: others += dh[k]*h[k]
        result[i][i] = d[i]*others/(normalizer*h2)
      else:
        result[i][j] = -dh[i]*dh[j]/(normalizer*h2)

proc diagonalize*(matrix: Matrix): tuple[rates: Vector, vectors: Matrix] =
  ## Orthogonal plane rotations for the real-symmetric flowed quadratic form.
  var a = matrix
  var scale = 0.0
  for i in 0..3:
    result.vectors[i][i] = 1.0
    scale = max(scale, abs(a[i][i]))
  for _ in 0..<80:
    var p, q: int
    var off = 0.0
    for i in 0..2:
      for j in i+1..3:
        if abs(a[i][j]) > off:
          (p, q) = (i, j)
          off = abs(a[i][j])
    if off <= 4e-16*scale: break
    let
      slope = (a[q][q]-a[p][p])/(2*a[p][q])
      tangent = (if slope < 0: -1.0 else: 1.0)/(abs(slope)+sqrt(1+slope*slope))
      c = 1/sqrt(1+tangent*tangent)
      s = c*tangent
    a[p][p] -= tangent*a[p][q]
    a[q][q] += tangent*a[p][q]
    a[p][q] = 0
    a[q][p] = 0
    for k in 0..3:
      if k != p and k != q:
        let (x, y) = (a[k][p], a[k][q])
        a[k][p] = c*x-s*y
        a[k][q] = s*x+c*y
        a[p][k] = a[k][p]
        a[q][k] = a[k][q]
      let (x, y) = (result.vectors[k][p], result.vectors[k][q])
      result.vectors[k][p] = c*x-s*y
      result.vectors[k][q] = s*x+c*y
  for i in 0..3:
    result.rates[i] = max(0.0, a[i][i])

func rotate*(matrix, vectors: Matrix): Matrix =
  var product: Matrix
  for i in 0..3:
    for j in 0..3:
      for k in 0..3:
        product[i][j] += matrix[i][k]*vectors[k][j]
  for i in 0..3:
    for j in 0..3:
      for k in 0..3:
        result[i][j] += vectors[k][i]*product[k][j]

iterator modes(extents: array[4, int]): tuple[h, cosine: Vector, measure: float64] =
  var half, cosine, measure: array[4, seq[float64]]
  for d, period in extents:
    for i in 0..period div 2:
      let angle = PI*float64(i)/float64(period)
      half[d].add(2*sin(angle))
      cosine[d].add(cos(angle))
      measure[d].add(if i == 0 or 2*i == period: 1.0 else: 2.0)
  for a in 0..<half[0].len:
    for b in 0..<half[1].len:
      for c in 0..<half[2].len:
        for d in 0..<half[3].len:
          if a == 0 and b == 0 and c == 0 and d == 0: continue
          yield ([half[0][a], half[1][b], half[2][c], half[3][d]],
                 [cosine[0][a], cosine[1][b], cosine[2][c], cosine[3][d]],
                 measure[0][a]*measure[1][b]*measure[2][c]*measure[3][d])

proc accumulate(rates, amplitudes, times: seq[float64]; ne: int;
                useGpu: bool; total: var seq[float64]) =
  if rates.len == 0: return
  var output = newSeq[float64](times.len*ne)
  var onGpu = false
  when defined(gfrgHip):
    if useGpu and rates.len*times.len >= (1 shl 17):
      let measure = newSeqWith(rates.len, 1.0)
      var halfRate = newSeq[float64](rates.len)
      for i, rate in rates:
        halfRate[i] = rate/2
      for start in countup(0, times.len-1, 128):
        let len = min(128, times.len-start)
        let status = fv_heat_products_hip(cint(rates.len), cint(len), cint(ne), 0,
          doubles(halfRate), doubles(measure), cast[FloatBuffer](unsafeAddr times[start]),
          doubles(amplitudes), nil, cast[FloatBuffer](addr output[start*ne]), nil)
        if status != 0:
          raise newException(LoopNumericalError, "HIP tree heat projection failed with status " & $status)
      onGpu = true
  if not onGpu:
    fv_tree_readout(cint(rates.len), cint(times.len), cint(ne),
      doubles(rates), doubles(amplitudes), doubles(times), doubles(output))
  for i, value in output:
    total[i] += value

proc treeTraces(request: LoopRequest; operators: seq[EnergyOperator];
                times: seq[float64]): seq[float64] =
  result = newSeq[float64](operators.len*times.len)
  if operators.len == 0: return
  let ne = operators.len
  var rates, amplitudes: seq[float64]
  if request.flowC1 == 0 and request.gaugeC1 == -1.0/12:
    var half, measure, energy: seq[float64]
    for op in operators:
      energy.add(case op
        of energyPlaquette: 0.0
        of energySymanzik: -1.0/12
        of energyClover: 999.0)
    template flush() =
      if measure.len != 0:
        rates.setLen(measure.len)
        amplitudes.setLen(measure.len*ne)
        fv_tree_spectrum(cint(measure.len), cint(ne), doubles(half), doubles(measure),
          doubles(energy), doubles(rates), doubles(amplitudes))
        accumulate(rates, amplitudes, times, ne, request.useGpu, result)
        half.setLen(0)
        measure.setLen(0)
    for (h, _, weight) in modes(request.extents):
      half.add(h)
      measure.add(weight)
      if measure.len == Batch: flush()
    flush()
  else:
    for (h, cosine, weight) in modes(request.extents):
      var flow = actionKernel(h, request.flowC1)
      for i in 0..3:
        for j in 0..3:
          flow[i][j] += h[i]*h[j]
      let
        (spectrum, vectors) = diagonalize(flow)
        d = rotate(covariance(h, request.gaugeC1), vectors)
      var energy: seq[Matrix]
      for op in operators:
        let matrix = case op
          of energyPlaquette: actionKernel(h, 0)
          of energySymanzik: actionKernel(h, -1.0/12)
          of energyClover: cloverKernel(h, cosine)
        energy.add(rotate(matrix, vectors))
      for i in 0..3:
        for j in i..3:
          rates.add(spectrum[i]+spectrum[j])
          let multiplicity = if i == j: weight else: 2*weight
          for e in energy:
            amplitudes.add(multiplicity*d[i][j]*e[j][i])
      if rates.len >= Batch:
        accumulate(rates, amplitudes, times, ne, request.useGpu, result)
        rates.setLen(0)
        amplitudes.setLen(0)
    accumulate(rates, amplitudes, times, ne, request.useGpu, result)

proc treeCoefficients*(request: LoopRequest): seq[seq[float64]] =
  var times = @(request.times)
  times.sort()
  var unique: seq[float64]
  var timeIndex: Table[float64, int]
  for t in times:
    if unique.len == 0 or unique[^1] != t:
      timeIndex[t] = unique.len
      unique.add(t)
  var volume = 1.0
  for n in request.extents:
    volume *= float64(n)
  var
    operators: seq[EnergyOperator]
    matched = newSeq[float64](unique.len)
    usedMatched = false
  for op in request.observables:
    if op == energySymanzik and request.flowC1 == 0 and request.gaugeC1 == -1.0/12:
      if not usedMatched:
        let shape = [cint(request.extents[0]), cint(request.extents[1]),
                     cint(request.extents[2]), cint(request.extents[3])]
        fv_tree_matched(cint(unique.len), cast[IntBuffer](unsafeAddr shape[0]),
                        doubles(unique), doubles(matched))
        usedMatched = true
    else:
      operators.add(op)
  let ne = operators.len
  var readout = newSeq[float64](unique.len*ne)
  if ne > 0:
    # The 3V bound is proved for the LW Wilson-flow traces. Other
    # rectangular actions and flows use a direct spectral readout.
    let panels =
      if request.flowC1 == 0 and request.gaugeC1 == -1.0/12:
        timePanels(unique, 3*volume)
      else:
        @[TimePanel(first: 0, stop: unique.len, nodes: unique)]
    var nodes: seq[float64]
    for panel in panels:
      nodes.add(panel.nodes)
    let values = treeTraces(request, operators, nodes)
    for panel in panels:
      let n = panel.nodes.len
      if panel.barycentric.len == 0:
        for t in panel.first..<panel.stop:
          for e in 0..<ne:
            readout[t*ne+e] = 2+values[(panel.offset+t-panel.first)*ne+e]
        continue
      for t in panel.first..<panel.stop:
        var denominator = 0.0
        var terms = newSeq[float64](n)
        var exact = -1
        var nearest = Inf
        for i, node in panel.nodes:
          let delta = unique[t]-node
          nearest = min(nearest, abs(delta))
          if delta == 0: exact = i
        if exact >= 0:
          terms[exact] = 1.0
          denominator = 1.0
        else:
          for i, node in panel.nodes:
            terms[i] = panel.barycentric[i]*(nearest/(unique[t]-node))
            denominator += terms[i]
        for e in 0..<ne:
          var value = 0.0
          for i, weight in terms:
            value += weight*values[(panel.offset+i)*ne+e]
          readout[t*ne+e] = 2+value/denominator
  var channel = 0
  for op in request.observables:
    var row = newSeq[float64](request.times.len)
    let isMatched = usedMatched and op == energySymanzik
    for i, t in request.times:
      let index = timeIndex[t]
      row[i] = (if isMatched: matched[index] else: readout[index*ne+channel]) * (4*t*t/volume)
      if row[i] <= 0 or classify(row[i]) in {fcNan, fcInf, fcNegInf}:
        raise newException(LoopNumericalError, "one-loop normalization requires finite positive A0")
    result.add(move(row))
    if not isMatched: inc channel
