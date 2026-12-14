## Short-root gauge determinant and insertion. Uses the finite winding
## telescopes and tail envelopes of legacy/_root_winding.py and
## docs/research/finite-volume-shifted-gauge-2026-11-24.md.
import std/[algorithm, math]
import compact, loop_request, loop_compact_spectral
when defined(gfrgHip):
  import compact_gpu

type
  CompactVector* = array[4, float64]
  D = ptr UncheckedArray[float64]
  I = ptr UncheckedArray[int32]
  Line = object
    index: array[4,int32]
    gap, multiplicity: float64
  LinePanel = object
    indices: seq[int32]
    logCount, heatCount: int
    logUniform, logPhase: float64
    heatUniform, heatPhase: seq[float64]
  CompactGauge* = object
    request: LoopRequest
    ell*: float64
    period*: CompactVector
    dimensions: array[4,int32]
    offset: array[4,int]
    momentum, old: seq[float64]
    factors, quartic, weights: seq[float64]
    nonMatched: seq[int]
    panels: array[4,LinePanel]
  GaugeRows* = object
    normalized*, logError*, trace*, traceError*: seq[float64]

proc log1p(x: float64): float64 {.importc, header: "<math.h>".}
proc expm1(x: float64): float64 {.importc, header: "<math.h>".}

template data(a: untyped): D = cast[D](unsafeAddr a[0])
template indices(a: untyped): I = cast[I](unsafeAddr a[0])

proc compactRequest*(g: CompactGauge): LoopRequest = g.request
proc setCompactRequest*(g: var CompactGauge; request: LoopRequest) = g.request = request
proc unmatchedOperators*(g: CompactGauge): seq[int] = g.nonMatched
proc unmatchedWeights*(g: CompactGauge): tuple[factors, quartic: seq[float64]] =
  (g.factors, g.quartic)

proc radius2*(v: CompactVector): float64 =
  for x in v: result += x*x

proc shortRoot*(v, period: CompactVector): CompactVector =
  for a in 0..<4:
    result[a] = v[a]-period[a]*floor(v[a]/period[a]+0.5)

proc energyRectangle*(op: EnergyOperator): float64 =
  case op
  of energyPlaquette: 0.0
  of energySymanzik: -1.0/12
  of energyClover: 0.25

proc logBound(exponent, degree: float64; phase: bool): float64 =
  let winding = exp(exponent)
  if phase: 4*degree*winding/expm1(exponent)^2
  else: -4*degree*log1p(-winding)

proc lineBounds(s: float64; n: int; gauge, flow, energy: float64; clover: bool;
                age: float64; phase: bool): tuple[log,heat:float64] =
  let mg = min(1.0, 1-8*gauge)
  let mf = min(1.0, 1-8*flow)
  let strip = mg*s/(1+(6*abs(gauge)+2*max(0.0,gauge))*s)
  let exponent = -2*float64(n)*arcsinh(sqrt(strip)/2)
  let degree = if gauge == 0: 2.0 else: 5.0
  result.log = logBound(exponent, degree, phase)
  let e0 = if clover: 1.0 else: 1+8*abs(energy)
  result.heat = if phase: Inf else: 6*float64(n)*e0/mg*exp(-2*age*mf*s)
  let joint = min(strip, mf*s/(1+(6*abs(flow)+2*max(0.0,flow))*s))
  for gamma in [0.5,0.8,0.95,0.99]:
    let delta2 = gamma*joint
    let power = -2*float64(n)*arcsinh(sqrt(delta2)/2)
    let largest = 16+2*delta2
    let amplitude = if clover: (1+largest/8)^2 else: 1+abs(energy)*largest
    let growth = (1+delta2/s)/((1-gamma)*mg)
    var bound = (16*float64(n)*amplitude*growth*exp(power-2*age*(1-gamma)*mf*s)/
                 -expm1(power))
    if phase: bound *= (1+exp(power))/expm1(power)^2
    result.heat = min(result.heat,bound)

proc lineOrder(extents: array[4,int]; axis: int): seq[Line] =
  var shape: array[4,int]
  var size = 1
  var gaps: array[4,seq[float64]]
  for a,n in extents:
    shape[a] = if a < axis: n elif a == axis: 1 else: n div 2+1
    if size > high(cint).int div shape[a]:
      raise newException(LoopNumericalError, "compact transverse grid exceeds native index range")
    size *= shape[a]
    gaps[a] = newSeq[float64](shape[a])
    for k in 1..<shape[a]:
      let delta = if a < axis: float64(min(k,n-k))-0.5 else: float64(k)
      gaps[a][k] = 4*sin(PI*delta/float64(n))^2
  result = newSeq[Line](size)
  for i in 0..<size:
    var linear = i
    var line = Line(multiplicity: 1)
    for a in countdown(3,0):
      let k = linear mod shape[a]
      linear = linear div shape[a]
      line.index[a] = int32(k)
      line.gap += gaps[a][k]
      if a > axis and k != 0 and 2*k != extents[a]: line.multiplicity *= 2
    result[i] = line
  result.sort(proc(a,b:Line): int = cmp(a.gap,b.gap))

proc retainedPrefix(bounds: openArray[float64]; tolerance: float64): int =
  # Index zero is the marked primed line, always retained.
  var suffix: clongdouble
  result = bounds.len
  while result > 1:
    let next = suffix+clongdouble(bounds[result-1])
    if next > clongdouble(tolerance): break
    suffix = next
    dec result

proc preparePanel(g: CompactGauge; axis: int; logAtol, traceAtol: float64): LinePanel =
  let request = g.request
  let n = request.extents[axis]
  let lines = lineOrder(request.extents,axis)
  let nops = g.nonMatched.len
  let age = min(request.times)
  var log, logPhase = newSeq[float64](lines.len)
  var heat, heatPhase = newSeq[seq[float64]](nops)
  for j in 0..<nops:
    heat[j] = newSeq[float64](lines.len)
    heatPhase[j] = newSeq[float64](lines.len)
  for i in 1..<lines.len:
    let x = lines[i]
    let l = lineBounds(x.gap,n,request.gaugeC1,request.flowC1,0,false,age,false)
    let p = lineBounds(x.gap,n,request.gaugeC1,request.flowC1,0,false,age,true)
    log[i] = x.multiplicity*l.log
    logPhase[i] = x.multiplicity*p.log
    for j,op in g.nonMatched:
      let obs = request.observables[op]
      let e = energyRectangle(obs)
      let clover = obs == energyClover
      heat[j][i] = x.multiplicity*lineBounds(x.gap,n,request.gaugeC1,request.flowC1,e,clover,age,false).heat
      heatPhase[j][i] = x.multiplicity*lineBounds(x.gap,n,request.gaugeC1,request.flowC1,e,clover,age,true).heat
  result.logCount = retainedPrefix(log,logAtol/4)
  for j in 0..<nops:
    result.heatCount = max(result.heatCount,retainedPrefix(heat[j],traceAtol/4))
  result.indices = newSeq[int32](4*max(result.logCount,result.heatCount))
  for i in 0..<(result.indices.len div 4):
    for a in 0..<4: result.indices[4*i+a] = lines[i].index[a]
  for i in result.logCount..<lines.len:
    result.logUniform += log[i]
    result.logPhase += logPhase[i]
  result.heatUniform = newSeq[float64](nops)
  result.heatPhase = newSeq[float64](nops)
  for j in 0..<nops:
    for i in result.heatCount..<lines.len:
      result.heatUniform[j] += heat[j][i]
      result.heatPhase[j] += heatPhase[j][i]

proc initCompactGauge*(request: LoopRequest; logAtol = 1e-10; traceAtol = 1e-8): CompactGauge =
  var volume = 1.0
  var stride = 0
  for a,n in request.extents:
    result.dimensions[a] = int32(n)
    result.offset[a] = stride
    stride += n
    volume *= float64(n)
  result.request = request
  result.ell = sqrt(sqrt(volume))
  result.momentum = newSeq[float64](stride)
  result.old = newSeq[float64](stride)
  for a,n in request.extents:
    result.period[a] = 2*PI*result.ell/float64(n)
    for k in 0..<n:
      let signedIndex = if k <= (n-1) div 2: k else: k-n
      result.momentum[result.offset[a]+k] = 2*PI*float64(signedIndex)/float64(n)
      result.old[result.offset[a]+k] = 4*sin(result.momentum[result.offset[a]+k]/2)^2
  for j,op in request.observables:
    let e = energyRectangle(op)
    if request.flowC1 == 0 and op != energyClover and e == request.gaugeC1:
      continue
    result.nonMatched.add(j)
    result.factors.add(request.gaugeC1-e)
    let quartic = if op == energyClover: 1.0/16 else: 0.0
    result.quartic.add(quartic)
    result.weights.add(request.gaugeC1-e)
    result.weights.add(quartic)
  for axis in 0..<4:
    result.panels[axis] = preparePanel(result,axis,logAtol,traceAtol)

proc heatDifference(base, shifted, delta, age: float64): float64 =
  if delta >= 0:
    exp(-2*age*base)*expm1(-2*age*delta)
  else:
    -exp(-2*age*shifted)*expm1(2*age*delta)

proc matchedTrace(g: CompactGauge; shifted, delta: openArray[float64]; age: float64): float64 =
  # Product difference using paired axis heat sums. The identical
  # omitted nonzero-mode constants cancel; the signed result is centered.
  var oldTensor = 1.0
  var change = 0.0
  for a,n in g.request.extents:
    var oldSum, shiftSum, deltaSum: float64
    for k in 0..<n:
      let at = g.offset[a]+k
      oldSum += exp(-2*age*g.old[at])
      shiftSum += exp(-2*age*shifted[at])
      deltaSum += heatDifference(g.old[at],shifted[at],delta[at],age)
    change = change*shiftSum+oldTensor*deltaSum
    oldTensor *= oldSum
  result = 3*change

proc cpuTrace(g: CompactGauge; axis, count: int; indices: openArray[int32];
              shifted, delta: openArray[float64]; trace: var openArray[float64]) =
  let nops = g.nonMatched.len
  let nt = g.request.times.len
  let n = g.request.extents[axis]
  let capacity = min(count, min(256, max(1, 32768 div (n*nops))))
  let nc = capacity*n*nops
  var before = newSeq[float64](nc)
  var change = newSeq[float64](nc)
  let clover = cint(1.0/16 in g.quartic)
  for start in countup(0, count-1, capacity):
    let lines = min(capacity, count-start)
    let grid = cast[I](unsafeAddr indices[4*start])
    if fv_compact_line_marks(cint(axis),cint(n),cint(lines),cint(start),cint(nops),clover,
        indices(g.dimensions),grid,data(g.old),data(shifted),data(g.factors),
        data(g.quartic),data(before),data(change),g.request.gaugeC1) != 0:
      raise newException(LoopNumericalError,"compact line symbols failed")
    for line in 0..<lines:
      var spectator = 0.0
      var multiplicity = 1.0
      for a in 0..<4:
        if a == axis: continue
        let k = int(grid[4*line+a])
        let at = g.offset[a]+k
        spectator += (if a < axis: shifted[at] else: g.old[at])
        if a > axis and k != 0 and 2*k != g.request.extents[a]: multiplicity *= 2
      let first = if start == 0 and line == 0: 1 else: 0
      for it,age in g.request.times:
        let weight = multiplicity*exp(-2*age*spectator)
        for k in first..<n:
          let at = g.offset[axis]+k
          let newHeat = exp(-2*age*shifted[at])
          let changeHeat = heatDifference(g.old[at],shifted[at],delta[at],age)
          for j,op in g.nonMatched:
            let fromIndex = (line*nops+j)*n+k
            trace[op*nt+it] += weight*(change[fromIndex]*newHeat+before[fromIndex]*changeHeat)

when defined(gfrgHip):
  proc gpuTrace(g: CompactGauge; axis, rows, count: int; indices: openArray[int32];
                shifted, delta: openArray[float64]; trace: var openArray[float64]) =
    let nops = g.nonMatched.len
    let nt = g.request.times.len
    let ops = g.request.observables.len
    let n = g.request.extents[axis]
    let stride = g.old.len
    let clover = cint(1.0/16 in g.quartic)
    var start = 0
    while start < nt:
      let span = min(128,nt-start)
      var heat = newSeq[float64](2*rows*span*n)
      for row in 0..<rows:
        for t in 0..<span:
          let age = g.request.times[start+t]
          for k in 0..<n:
            let at = g.offset[axis]+k
            let moved = row*stride+at
            let dest = 2*((row*span+t)*n+k)
            heat[dest] = exp(-2*age*shifted[moved])
            heat[dest+1] = heatDifference(g.old[at],shifted[moved],delta[moved],age)
      let blockSize = min(4096,max(1,(32 shl 20) div (8*rows*nops*span)))
      var chunk = newSeq[float64](rows*nops*span)
      var first = 0
      while first < count:
        let lines = min(blockSize,count-first)
        let rc = fv_compact_trace_gpu(cint(axis),cint(rows),cint(lines),cint(first),
            cint(span),cint(nops),clover,indices(g.dimensions),
            cast[I](unsafeAddr indices[4*first]),data(g.old),data(shifted),data(heat),
            cast[D](unsafeAddr g.request.times[start]),data(g.weights),data(chunk),g.request.gaugeC1)
        if rc != 0:
          raise newException(LoopNumericalError,"compact shifted-root HIP trace failed (" & $rc & ")")
        for row in 0..<rows:
          for j,op in g.nonMatched:
            for t in 0..<span:
              trace[(row*ops+op)*nt+start+t] += chunk[(row*nops+j)*span+t]
        first += lines
      start += span

proc rectangularTrace(g: CompactGauge; axis: int; panel: LinePanel;
                      shift: CompactVector; output: var openArray[float64]) =
  if shift[axis] == 0: return
  let n = g.request.extents[axis]
  let nt = g.request.times.len
  let capacity = max(1,min(128,32768 div max(1,n*nt)))
  var momenta = newSeq[CompactVector](capacity*n*2)
  var weights = newSeq[float64](capacity*n)
  var values = newSeq[float64](2*capacity*n*nt)
  var logs = newSeq[float64](2*capacity*n)
  for start in countup(0,panel.heatCount-1,capacity):
    var points = 0
    for line in start..<min(start+capacity,panel.heatCount):
      var mult = 1.0
      var p: CompactVector
      for a,extent in g.request.extents:
        if a == axis: continue
        let index = int(panel.indices[4*line+a])
        p[a] = g.momentum[g.offset[a]+index]
        if a < axis: p[a] += shift[a]
        if a > axis and index != 0 and 2*index != extent: mult *= 2
      let origin = if line == 0: 1 else: 0
      for index in origin..<n:
        p[axis] = g.momentum[g.offset[axis]+index]
        momenta[2*points] = p
        momenta[2*points+1] = p
        momenta[2*points+1][axis] += shift[axis]
        weights[points] = mult
        inc points
    if points == 0: continue
    for op,observable in g.request.observables:
      let code = fv_compact_rectangular_blocks(cint(2*points),nt.cint,
        cint(observable == energyClover),0,cint(g.request.useGpu),g.request.gaugeC1,
        g.request.flowC1,energyRectangle(observable),data(momenta),data(g.request.times),
        data(logs),data(values))
      if code != 0: raise newException(LoopNumericalError,"compact rectangular winding trace failed")
      for t in 0..<nt:
        var change = 0.0
        for row in 0..<points:
          change += weights[row]*(values[(2*row+1)*nt+t]-values[2*row*nt+t])
        output[op*nt+t] += change

proc evaluateGauge*(g: CompactGauge; points: openArray[CompactVector]; insertion: bool): GaugeRows =
  let rows = points.len
  if rows == 0: return
  let stride = g.old.len
  let nt = g.request.times.len
  let ops = g.request.observables.len
  var shifts = newSeq[CompactVector](rows)
  var shifted = newSeq[float64](rows*stride)
  var delta = newSeq[float64](rows*stride)
  var angles = newSeq[float64](rows)
  var soft = newSeq[float64](3*rows)
  let eigen = fv_compact_diagonal_symbols
  result.normalized = newSeq[float64](rows)
  result.logError = newSeq[float64](rows)
  if insertion:
    result.trace = newSeq[float64](rows*ops*nt)
    result.traceError = newSeq[float64](rows*ops)
  for row,v in points:
    let short = shortRoot(v,g.period)
    for a,n in g.request.extents:
      shifts[row][a] = short[a]/g.ell
      for k in 0..<n:
        let at = g.offset[a]+k
        let x = g.momentum[at]
        let y = shifts[row][a]
        shifted[row*stride+at] = 4*sin((x+y)/2)^2
        delta[row*stride+at] = 4*sin(y/2)*sin(x+y/2)
  if eigen(cint(rows),0,1,data(shifts),data(soft),g.request.gaugeC1,g.request.gaugeC1) != 0:
    raise newException(LoopNumericalError,"unexpected exact zero short-root sample")
  for row in 0..<rows:
    result.normalized[row] = soft[3*row]
  for axis,panel in g.panels:
    for row in 0..<rows:
      let phase = float64(g.request.extents[axis])*shifts[row][axis]
      angles[row] = phase
      let multiplier = sin(phase/2)^2
      result.logError[row] += min(panel.logUniform,multiplier*panel.logPhase)
      if insertion:
        for j,op in g.nonMatched:
          result.traceError[row*ops+op] += min(panel.heatUniform[j],multiplier*panel.heatPhase[j])
    var rc = -1.cint
    var usedDevice = false
    when defined(gfrgHip):
      if g.request.useGpu and rows*panel.logCount >= 8192:
        rc = fv_compact_axis_log_gpu(cint(axis),cint(rows),cint(panel.logCount),
          indices(g.dimensions),indices(panel.indices),data(g.old),data(shifted),data(angles),
          data(result.normalized),-g.request.gaugeC1)
        usedDevice = true
    if not usedDevice:
      rc = fv_compact_axis_log(cint(axis),cint(rows),cint(panel.logCount),indices(g.dimensions),
          indices(panel.indices),data(g.old),data(shifted),data(angles),data(result.normalized),
          -g.request.gaugeC1)
    if rc != 0:
      raise newException(LoopNumericalError,"compact shifted-root determinant failed (" & $rc & ")")
    if insertion and panel.heatCount > 0:
      if g.request.flowC1 != 0:
        for row in 0..<rows:
          rectangularTrace(g,axis,panel,shifts[row],
            result.trace.toOpenArray(row*ops*nt,(row+1)*ops*nt-1))
      elif g.request.useGpu and rows*panel.heatCount*nt*ops*g.request.extents[axis] >= 262144:
        when defined(gfrgHip):
          gpuTrace(g,axis,rows,panel.heatCount,panel.indices,shifted,delta,result.trace)
      else:
        for row in 0..<rows:
          if angles[row] == 0: continue
          cpuTrace(g,axis,panel.heatCount,panel.indices,
            shifted.toOpenArray(row*stride,(row+1)*stride-1),
            delta.toOpenArray(row*stride,(row+1)*stride-1),
            result.trace.toOpenArray(row*ops*nt,(row+1)*ops*nt-1))
  var softMarks = newSeq[float64](rows*g.nonMatched.len)
  var softRates = newSeq[float64](rows)
  if insertion and g.request.flowC1 != 0:
    var marked = newSeq[float64](rows*nt)
    for op,observable in g.request.observables:
      let code = fv_compact_rectangular_blocks(cint(rows),nt.cint,
        cint(observable == energyClover),1,cint(g.request.useGpu),g.request.gaugeC1,
        g.request.flowC1,energyRectangle(observable),data(shifts),data(g.request.times),
        data(softRates),data(marked))
      if code != 0: raise newException(LoopNumericalError,"compact rectangular soft trace failed")
      for row in 0..<rows:
        for t in 0..<nt: result.trace[(row*ops+op)*nt+t] += marked[row*nt+t]
  elif insertion and g.nonMatched.len > 0:
    let rc = fv_compact_soft_amplitudes(cint(rows),cint(g.nonMatched.len),
      cint(1.0/16 in g.quartic),data(shifts),data(g.factors),data(g.quartic),
      data(softMarks),data(softRates),g.request.gaugeC1)
    if rc != 0:
      raise newException(LoopNumericalError,"compact soft trace failed")
  for row,v in points:
    let r2 = radius2(v)
    result.normalized[row] = exp(result.normalized[row]+2*ln(r2)-4*ln(g.ell))
    if not insertion or g.request.flowC1 != 0: continue
    var j = 0
    for op,observable in g.request.observables:
      let at = (row*ops+op)*nt
      if observable != energyClover and energyRectangle(observable) == g.request.gaugeC1:
        for it,age in g.request.times:
          result.trace[at+it] = matchedTrace(g,
            shifted.toOpenArray(row*stride,(row+1)*stride-1),
            delta.toOpenArray(row*stride,(row+1)*stride-1),age)
      else:
        for it,age in g.request.times:
          let x = -2*age*softRates[row]
          result.trace[at+it] += softMarks[row*g.nonMatched.len+j]*exp(x)+3*expm1(x)
        inc j
