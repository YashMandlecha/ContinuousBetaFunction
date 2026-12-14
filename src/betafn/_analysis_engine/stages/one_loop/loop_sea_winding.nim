## Relative HISQ determinant winding coefficients and their absolute tail
## selections. The contour rule, parity, and sparse product bounds follow
## legacy/_hisq_flat.py. Retain extended-precision FFT arithmetic through
## the reference-plus-windings accumulator.
import std/[algorithm, math, tables]
import loop_request, loop_rules

type
  RealBuf = ptr UncheckedArray[float64]
  IndexBuf = ptr UncheckedArray[int64]
  LongComplex = object
    re, im: clongdouble
  LongBuffer = ptr UncheckedArray[clongdouble]
  LongComplexBuffer = ptr UncheckedArray[LongComplex]
  AxisFourier = object
    roots: LongComplexBuffer
    squared: LongBuffer
  Harmonic = array[4, int64]
  SparseWinding* = object
    active*: bool
    modes*: seq[Harmonic]
    coefficients*: seq[float64]
    omitted*: float64
  ContourNode = tuple[decay, growth, magnitude, geometric: float64]
  Strip = array[96, ContourNode]
  WindingHeatRule* = object
    start*: float64
    lowOrder*: int
    times*, weights*, series*: seq[float64]
    softIndices*: array[4, seq[int]]
  FlatWindingPlan* = object
    rule*: WindingHeatRule
    width*, softWidth*: int
    fftSamples*: int64
    counts*: seq[int64]
    windings*, softReference*, hardHeat*, softHeat*, pairs*, softExponential*: seq[float64]
    shellBound*, refE1*, refDen*, refRegular*: float64

proc sinl(x: clongdouble): clongdouble {.importc, header: "<math.h>".}
proc cosl(x: clongdouble): clongdouble {.importc, header: "<math.h>".}
proc acosl(x: clongdouble): clongdouble {.importc, header: "<math.h>".}
proc expl(x: clongdouble): clongdouble {.importc, header: "<math.h>".}
proc expm1(x: float64): float64 {.importc, header: "<math.h>".}

# Nim 2.2 models clongdouble as BiggestFloat, so its ordinary operators
# and sequence element sizes can silently use binary64. Ask C++ for both
# storage sizes and primitive arithmetic while keeping the FFT in Nim.
func addWide(x, y: clongdouble): clongdouble {.importcpp: "(# + #)", nodecl.}
func subWide(x, y: clongdouble): clongdouble {.importcpp: "(# - #)", nodecl.}
func mulWide(x, y: clongdouble): clongdouble {.importcpp: "(# * #)", nodecl.}
func divWide(x, y: clongdouble): clongdouble {.importcpp: "(# / #)", nodecl.}

proc allocWide(rows: int; complex: bool): pointer =
  var itemBytes: int
  {.emit: "`itemBytes` = sizeof(long double);".}
  itemBytes *= (if complex: 2 else: 1)
  if rows <= 0 or rows > high(int) div itemBytes:
    raise newException(LoopNumericalError, "invalid extended-precision winding array size")
  allocShared0(rows*itemBytes)

func fourierPolynomial(naik: float64): array[4, float64] =
  let square = naik*naik
  [0.5+3*naik/4+5*square/16, -0.5-naik-15*square/32,
   naik/4+3*square/16, -square/32]

proc contourStrip(extent: int; coefficients: array[4, float64]): Strip =
  var symbol: float64
  for value in coefficients: symbol += abs(value)
  let span = ln(max(50.0, 2*float64(extent))/1e-3)
  for j in 0..<result.len:
    let decay = 1e-3*exp(float64(j)*span/float64(result.high))
    let shift = decay/float64(extent)
    var growth: float64
    for k in 1..3: growth += 2*sinh(shift*float64(k))^2*abs(coefficients[k])
    result[j] = (decay, growth, symbol+growth, -ln(-expm1(-decay)))

func omittedStartingInterval(strips: array[4, Strip]; time: float64; trapezoid: bool): float64 =
  for strip in strips:
    var best = Inf
    for node in strip:
      let rest =
        if trapezoid: ln(node.magnitude)
        else:
          let x = time*node.magnitude
          ln(if x <= 1: x else: 1+ln(x))
      best = min(best, time*node.growth-node.decay+node.geometric+rest)
    result += exp(best)

proc gaussWindings(volume, mass2, gap, maxSymbol, tolerance: float64;
                   strips: array[4, Strip]): WindingHeatRule =
  let target = tolerance/4
  result.start = 1/maxSymbol
  let ending = ln(2*volume/target)/(mass2+gap)
  if 4*volume*omittedStartingInterval(strips, result.start, false) <= target:
    while 2*result.start < ending and
          4*volume*omittedStartingInterval(strips, 2*result.start, false) <= target:
      result.start *= 2
  else:
    var order = 8
    var factorial = 355687428096000.0 # 17!
    while 4*volume/factorial > target:
      factorial *= float64((2*order+2)*(2*order+3))
      inc order
    let rule = unitGauss(order)
    for k, x in rule.nodes:
      result.times.add result.start*x
      result.weights.add rule.weights[k]/x
    result.lowOrder = order
  let rho = 2.2
  let start = ln(result.start)
  let span = ln(ending/result.start)
  let panels = int(ceil(span/3))
  let order = int(ceil(ln(8*rho*volume*span/((rho-1)*target))/(2*ln(rho))))
  let rule = unitGauss(order)
  let width = span/float64(panels)
  for j in 0..<panels:
    let left = start+float64(j)*width
    for k, x in rule.nodes:
      result.times.add exp(left+width*x)
      result.weights.add width*rule.weights[k]

proc trapezoidWindings(volume, softVolume, mass2, gap, maxSymbol, maxSoft, tolerance: float64;
                       strips: array[4, Strip]): WindingHeatRule =
  let step = min(0.35, PI*PI/ln(64*(volume+softVolume)/tolerance))
  let factor = 4*volume*step/expm1(step)
  let target = tolerance/4
  var lower = 1/maxSymbol
  while factor*lower*omittedStartingInterval(strips, lower, true) > target: lower /= 4
  let upper = ln(2*volume/target)/(mass2+gap)
  while 2*lower < upper and factor*(2*lower)*omittedStartingInterval(strips, 2*lower, true) <= target:
    lower *= 2
  let boundary = int(floor(-ln(maxSoft)/step))
  let first = min(boundary, int(floor(ln(lower)/step)))
  let last = max(boundary, int(ceil(ln(upper)/step)))
  result.start = exp(step*float64(boundary))
  result.lowOrder = boundary-first
  for j in first..last:
    result.times.add exp(step*float64(j))
    result.weights.add step
  var order = 12
  var factorial = 6227020800.0 # 13!
  while 4*softVolume/(float64(order+1)*factorial) > tolerance/32:
    inc order
    factorial *= float64(order+1)
  result.series.add 0.0
  factorial = 1.0
  for k in 1..order:
    factorial *= float64(k)
    let term = step/(factorial*expm1(float64(k)*step))
    result.series.add(if k mod 2 == 0: -term else: term)

proc prepareWindingRule*(extents: array[4, int]; mass, epsilon, tolerance: float64;
                         forceGauss: bool): WindingHeatRule =
  let naik = (1+epsilon)/6
  let atOne = (7+epsilon)/6
  let polynomial = fourierPolynomial(naik)
  var symbol = 0.0
  for value in polynomial: symbol += abs(value)
  let mass2 = mass*mass
  let maxSymbol = mass2+4*symbol
  var strips: array[4, Strip]
  var indices: array[4, seq[int]]
  var volume, softVolume = 1.0
  var gap = Inf
  var maxSoft = mass2
  for a, n in extents:
    strips[a] = contourStrip(n, polynomial)
    volume *= float64(n div 2)
    indices[a].add 0
    if naik < -1.0/3 and n div 4 > 0: indices[a].add n div 4
    softVolume *= float64(indices[a].len)
    if indices[a].len < n div 2:
      let low = sin(PI/float64(n))^2
      let high = if naik < -1.0/3: 1-low else: 1.0
      for y in [low, high]:
        gap = min(gap, y*(atOne-naik*(1-y))^2)
    let peak = float64(n)/4
    let step = 2*PI/float64(n)
    var yMax = 0.0
    for i in indices[a]:
      let point = float64(i)
      if point <= peak and peak <= point+0.5:
        yMax = 1.0
        break
      yMax = max(yMax, max(sin(step*point)^2, sin(step*(point+0.5))^2))
    maxSoft += yMax*max(1.0, atOne)^2
  result = gaussWindings(volume, mass2, gap, maxSymbol, tolerance, strips)
  if not forceGauss:
    let alternative = trapezoidWindings(volume, softVolume, mass2, gap, maxSymbol,
                                       maxSoft, tolerance, strips)
    if alternative.times.len < result.times.len: result = alternative
  result.softIndices = move(indices)

func fastCount(start: int): int =
  result = start
  while true:
    var n = result
    for p in [2, 3, 5]:
      while n mod p == 0: n = n div p
    if n == 1: return
    inc result

proc axisWindingSizes*(extent, rows: int; times: RealBuf; epsilon, tolerance: float64;
                       counts, sizes: IndexBuf) =
  let modes = extent div 2
  let strip = contourStrip(extent, fourierPolynomial((1+epsilon)/6))
  let magnitude = ln(8*float64(modes)/tolerance)
  for row in 0..<rows:
    var needed = Inf
    for node in strip:
      needed = min(needed, (magnitude+times[row]*node.growth+node.geometric)/node.decay)
    if not (needed < float64(high(int) div 4 div modes)):
      raise newException(LoopNumericalError, "HISQ winding resolution exceeds native index range")
    let count = max(1, int(ceil(needed)))
    counts[row] = count.int64
    sizes[row] = fastCount(2*modes*(count+1)).int64

func timesLong(a, b: LongComplex): LongComplex {.inline.} =
  LongComplex(re: subWide(mulWide(a.re, b.re), mulWide(a.im, b.im)),
              im: addWide(mulWide(a.re, b.im), mulWide(a.im, b.re)))

proc addLong(a: var LongComplex; b: LongComplex) {.inline.} =
  a.re = addWide(a.re, b.re)
  a.im = addWide(a.im, b.im)

proc axisFourier(size: int; naik, atOne: float64): AxisFourier =
  result.roots = cast[LongComplexBuffer](allocWide(size, true))
  result.squared = cast[LongBuffer](allocWide(size, false))
  let pi = acosl(-1.0.clongdouble)
  let step = divWide(pi, size.clongdouble)
  for j in 0..<size:
    let angle = mulWide(step, j.clongdouble)
    let sine = sinl(angle)
    let cosine = cosl(angle)
    let root = mulWide(-2.0.clongdouble, angle)
    result.roots[j] = LongComplex(re: cosl(root), im: sinl(root))
    var factor: clongdouble
    if naik >= 0:
      factor = addWide(1.0.clongdouble, mulWide(naik.clongdouble, mulWide(sine, sine)))
    else:
      factor = subWide(atOne.clongdouble, mulWide(naik.clongdouble, mulWide(cosine, cosine)))
    let f = mulWide(sine, factor)
    result.squared[j] = mulWide(f, f)

proc fourierLong(input: LongBuffer; roots: LongComplexBuffer;
                 start, stride, size, offset: int; output: LongComplexBuffer) =
  if size == 1:
    output[offset] = LongComplex(re: input[start])
    return
  var radix = size
  for factor in [2, 3, 5]:
    if size mod factor == 0:
      radix = factor
      break
  if radix > 5:
    for k in 0..<size:
      var sum: LongComplex
      for j in 0..<size:
        let phase = roots[((j*k) mod size)*stride]
        sum.addLong(LongComplex(re: mulWide(input[start+j*stride], phase.re),
                                im: mulWide(input[start+j*stride], phase.im)))
      output[offset+k] = sum
    return
  let width = size div radix
  for j in 0..<radix:
    fourierLong(input, roots, start+j*stride, stride*radix, width, offset+j*width, output)
  for k in 0..<width:
    var columns: array[5, LongComplex]
    for j in 0..<radix: columns[j] = output[offset+j*width+k]
    for harmonic in 0..<radix:
      let index = k+harmonic*width
      var sum = columns[0]
      for j in 1..<radix:
        sum.addLong(timesLong(columns[j], roots[((j*index) mod size)*stride]))
      output[offset+index] = sum

proc axisWindingCoefficients*(extent, rows, width: int; times: RealBuf;
                              counts, sizes: IndexBuf; naik, atOne: float64;
                              output: RealBuf) =
  let modes = extent div 2
  var plans: Table[int, AxisFourier]
  defer:
    for plan in plans.values:
      deallocShared(plan.roots)
      deallocShared(plan.squared)
  for row in 0..<rows:
    let samples = int(sizes[row])
    let count = int(counts[row])
    if samples < 2*modes*(count+1) or count < 1 or count >= width:
      raise newException(LoopNumericalError, "invalid folded sea Fourier resolution")
    if not plans.hasKey(samples): plans[samples] = axisFourier(samples, naik, atOne)
    let plan = addr plans[samples]
    let heat = cast[LongBuffer](allocWide(samples, false))
    defer: deallocShared(heat)
    let fourier = cast[LongComplexBuffer](allocWide(samples, true))
    defer: deallocShared(fourier)
    let tau = (-times[row]).clongdouble
    for j in 0..<samples: heat[j] = expl(mulWide(tau, plan.squared[j]))
    fourierLong(heat, plan.roots, 0, 1, samples, 0, fourier)
    let scale = divWide(modes.clongdouble, samples.clongdouble)
    let base = row*width
    var reference = mulWide(fourier[0].re, scale)
    let pairScale = mulWide(2.0.clongdouble, scale)
    for k in 1..count:
      let sign = if k mod 2 == 0: 1.0 else: -1.0
      let coef = mulWide(mulWide(pairScale, fourier[k*modes].re), sign.clongdouble)
      output[base+k] = float64(coef)
      reference = addWide(reference, coef)
    output[base] = float64(reference)
    for k in count+1..<width: output[base+k] = 0

proc windingShells*(rows, width: int; weights, coefficients: RealBuf;
                    tolerance: float64; counts: IndexBuf): float64 =
  let cutoff = tolerance/(4*float64(rows))
  for t in 0..<rows:
    var maximum: array[4, float64]
    for a in 0..3:
      let start = (a*rows+t)*width
      maximum[a] = abs(coefficients[start])
      for k in 1..<width: maximum[a] += 2*abs(coefficients[start+k])
    for a in 0..3:
      var factor = 2*weights[t]
      for j in 0..3:
        if j != a: factor *= maximum[j]
      let start = (a*rows+t)*width
      var shell, tail: float64
      var keep = width-1
      for k in countdown(width-1, 1):
        shell = factor*abs(coefficients[start+k])
        if tail+shell > cutoff: break
        tail += shell
        dec keep
      counts[a*rows+t] = keep.int64
      result += tail

func e1Regular(x: float64): float64 =
  var term = x
  result = x
  for k in 2..<20:
    term *= -x/float64(k)
    let add = term/float64(k)
    result += add
    if abs(add) <= 1e-18*abs(result): break

func e1(x: float64): float64 =
  if x <= 1: return e1Regular(x)-ln(x)-0.5772156649015329
  var b = x+1
  var c = 1e300
  var d = 1/b
  result = d
  for k in 1..<256:
    let a = -float64(k*k)
    b += 2
    d = 1/(a*d+b)
    c = b+a/c
    let ratio = c*d
    result *= ratio
    if abs(ratio-1) <= 4e-16: break
  result *= exp(-x)

func polynomialAt(x: float64; coefficients: openArray[float64]): float64 =
  for k in countdown(coefficients.high, 0): result = coefficients[k]+x*result

proc prepareFlatWinding*(extents: array[4, int]; mass, epsilon, logAtol, shellAtol: float64;
                         gauss: bool): FlatWindingPlan =
  ## Assemble the same immutable Fourier and extracted-mode arrays consumed
  ## by the readout in fv_hisq.nim. Layout is axis-major except heat pairs.
  template realData(x: untyped): RealBuf = cast[RealBuf](unsafeAddr x[0])
  template indexData(x: untyped): IndexBuf = cast[IndexBuf](unsafeAddr x[0])
  result.rule = prepareWindingRule(extents, mass, epsilon, logAtol, gauss)
  let rows = result.rule.times.len
  let naik = (1+epsilon)/6
  let atOne = (7+epsilon)/6
  let mass2 = mass*mass
  var volume = 1.0
  var totalWeight = 0.0
  var count, length: array[4, seq[int64]]
  var firstAxis: array[4, int]
  for a, n in extents:
    volume *= float64(n div 2)
    result.softWidth = max(result.softWidth, result.rule.softIndices[a].len)
    firstAxis[a] = a
    for b in 0..<a:
      if extents[b] == n:
        firstAxis[a] = b
        break
  for w in result.rule.weights: totalWeight += w
  let tol = logAtol/(128*volume*totalWeight)
  for a, n in extents:
    if firstAxis[a] != a: continue
    count[a] = newSeq[int64](rows)
    length[a] = newSeq[int64](rows)
    axisWindingSizes(n, rows, realData(result.rule.times), epsilon, tol,
                     indexData(count[a]), indexData(length[a]))
    for j, size in length[a]:
      result.width = max(result.width, int(count[a][j])+1)
      result.fftSamples += size
  let width = result.width
  result.windings = newSeq[float64](4*rows*width)
  result.softReference = newSeq[float64](4*result.softWidth)
  result.counts = newSeq[int64](4*rows)
  result.hardHeat = newSeq[float64](4*rows)
  result.softHeat = newSeq[float64](4*rows)
  result.softExponential = newSeq[float64](4*rows*result.softWidth)
  result.pairs = newSeq[float64](4*rows)
  for a, n in extents:
    let start = a*rows*width
    if firstAxis[a] == a:
      axisWindingCoefficients(n, rows, width, realData(result.rule.times), indexData(count[a]),
                              indexData(length[a]), naik, atOne,
                              cast[RealBuf](addr result.windings[start]))
    else:
      let source = firstAxis[a]*rows*width
      for j in 0..<rows*width: result.windings[start+j] = result.windings[source+j]
    for j, k in result.rule.softIndices[a]:
      let p = (2*PI/float64(n))*(float64(k)+0.5)
      let sine = sin(p)
      let cosine = sin((2*PI/float64(n))*(float64(n)/4-float64(k)-0.5))
      let amplitude = sine*(if naik < 0: atOne-naik*cosine*cosine else: 1+naik*sine*sine)
      result.softReference[a*result.softWidth+j] = amplitude*amplitude
  for j, time in result.rule.times:
    result.rule.weights[j] *= exp(-mass2*time)
    for a in 0..3:
      result.hardHeat[4*j+a] = result.windings[(a*rows+j)*width]
      for k in 0..<result.softWidth:
        let h = exp(-time*result.softReference[a*result.softWidth+k])
        result.softExponential[(a*rows+j)*result.softWidth+k] = h
        if k < result.rule.softIndices[a].len: result.softHeat[4*j+a] += h
    for k in 0..1:
      result.pairs[k*rows+j] = result.hardHeat[4*j+2*k]*result.hardHeat[4*j+2*k+1]
      result.pairs[(k+2)*rows+j] = result.softHeat[4*j+2*k]*result.softHeat[4*j+2*k+1]
  result.shellBound = windingShells(rows, width, realData(result.rule.weights),
                                   realData(result.windings), shellAtol, indexData(result.counts))
  result.refDen = -1.0
  let indices = result.rule.softIndices
  for i in 0..<indices[0].len:
    for j in 0..<indices[1].len:
      for k in 0..<indices[2].len:
        for l in 0..<indices[3].len:
          var denominator = mass2
          for a, r in [i, j, k, l]:
            denominator += result.softReference[a*result.softWidth+r]
          let x = result.rule.start*denominator
          let series = result.rule.series
          result.refE1 += (if series.len > 0: polynomialAt(x, series)-ln(x) else: e1(x))
          if result.softWidth == 1 and x <= 1:
            result.refDen = denominator
            result.refRegular = if series.len > 0: polynomialAt(x, series) else: e1Regular(x)

func heatEnvelope(extents: array[4, int]; time, naik, atOne: float64): float64 =
  result = 1.0
  for n in extents:
    var axis = 0.0
    let step = 2*PI/float64(n)
    let corner = float64(n)/4
    for k in 0..<n div 2:
      let x = float64(k)
      let y0 = sin(step*x)^2
      let y1 = sin(step*(x+0.5))^2
      let low = min(y0, y1)
      let high = if x <= corner and corner <= x+0.5: 1.0 else: max(y0, y1)
      let minimum = min(low*(atOne-naik*(1-low))^2, high*(atOne-naik*(1-high))^2)
      axis += exp(-time*minimum)
    result *= axis

proc convolve(a, b: openArray[float64]): seq[float64] =
  result = newSeq[float64](a.len+b.len-1)
  for i, x in a:
    for j, y in b: result[i+j] += x*y

proc sparseWinding*(extents: array[4, int]; rows, width: int; weights, coefficients: RealBuf;
                    lastTime, naik, atOne, mass, atol: float64): SparseWinding =
  if mass == 0: return
  let tail = 2*heatEnvelope(extents, lastTime, naik, atOne)*e1(lastTime*mass*mass)
  if tail > atol/4: return
  var axes: array[4, seq[float64]]
  for values in axes.mitems: values = newSeq[float64](width)
  var degrees = newSeq[float64](4*(width-1)+1)
  var zero = newSeq[float64](4*rows)
  for t in 0..<rows:
    for a in 0..3:
      let start = (a*rows+t)*width
      var sum = 0.0
      for k in 1..<width:
        let coefficient = coefficients[start+k]
        sum += coefficient
        axes[a][k] = abs(coefficient)
      zero[a*rows+t] = coefficients[start]-sum
      axes[a][0] = abs(zero[a*rows+t])
    let coefficients = convolve(convolve(axes[0], axes[1]), convolve(axes[2], axes[3]))
    for k, coefficient in coefficients: degrees[k] += weights[t]*coefficient
  var degree = degrees.high
  var dropped = 0.0
  while degree > 0 and dropped+2*degrees[degree] <= atol/4:
    dropped += 2*degrees[degree]
    dec degree
  if degree > 9: return

  template coefficient(axis, time, harmonic: int): float64 =
    (if harmonic == 0: zero[axis*rows+time] else: coefficients[(axis*rows+time)*width+harmonic])
  var amplitudes: seq[tuple[modes: Harmonic, amplitude: float64]]
  for a in 0..min(degree, width-1):
    for b in 0..min(degree-a, width-1):
      for c in 0..min(degree-a-b, width-1):
        for d in 0..min(degree-a-b-c, width-1):
          if a+b+c+d == 0: continue
          var value = 0.0
          for t in 0..<rows:
            value -= weights[t]*coefficient(0, t, a)*coefficient(1, t, b)*
                     coefficient(2, t, c)*coefficient(3, t, d)
          amplitudes.add ([a.int64, b.int64, c.int64, d.int64], value)
  amplitudes.sort(proc(a, b: tuple[modes: Harmonic, amplitude: float64]): int =
    cmp(abs(a.amplitude), abs(b.amplitude)))
  var first = 0
  var small = 0.0
  while first < amplitudes.len and small+2*abs(amplitudes[first].amplitude) <= atol/4:
    small += 2*abs(amplitudes[first].amplitude)
    inc first
  if amplitudes.len-first > 128: return
  result.active = true
  for j in first..<amplitudes.len:
    result.modes.add amplitudes[j].modes
    result.coefficients.add amplitudes[j].amplitude
  result.omitted = tail+dropped+small
