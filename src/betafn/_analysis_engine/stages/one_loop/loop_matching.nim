## Infinite-volume matching in the conventions of A/GENERAL_UV_MATCHING.md
## and analytical_reductions/08_massive_continuum.md.
## The absolute Wilson piece uses Lüscher and Weisz, hep-lat/9505011,
## (7.1), (B.3), and (B.4). The continuum massless term follows
## Lüscher, arXiv:1006.4518 (2.33), and Harlander and Neumann,
## arXiv:1606.03756 (33)–(35).
import std/[algorithm, math, tables]
import fv_matching, fv_matching_matrix, loop_request, loop_rules
when defined(gfrgHip):
  import fv_matching_gpu

type
  Offset = array[4, int]
  Link = tuple[direction: int, position: Offset, sign: float64]
  Coefficients = Table[tuple[position: Offset, column: int], JetValue]
  GaugeStencil = object
    shifts, starts, indices: seq[cint]
    coefficients: seq[JetValue]
  FloatBuffer = ptr UncheckedArray[float64]
  IntBuffer = ptr UncheckedArray[cint]

const
  EulerGamma = 0.5772156649015328606
  SeaBeta = 1/(6*PI*PI)
  GaugeLog = 11/(8*PI*PI)
  WilsonP1 = 0.15493339023106021
  WilsonP2 = 0.02401318111946489
  WilsonConstant = 1/24-3*(1/16+5.0/36*WilsonP1+11.0/3*WilsonP2-1/(48*PI*PI))
  MomentumBatch = 8192

template floats(values: untyped): FloatBuffer =
  cast[FloatBuffer](unsafeAddr values[0])
template integers(values: untyped): IntBuffer =
  cast[IntBuffer](unsafeAddr values[0])
template jets(values: untyped): Jets =
  cast[Jets](unsafeAddr values[0])

func difference(a, b: Offset): Offset =
  for i in 0..3:
    result[i] = a[i]-b[i]

proc rectangle(i, j, ni, nj: int): seq[Link] =
  var x: Offset
  for (axis, n) in [(i, ni), (j, nj), (i, -ni), (j, -nj)]:
    let sign = if n > 0: 1 else: -1
    for _ in 0..<abs(n):
      if sign < 0: dec x[axis]
      result.add((axis, x, float64(sign)))
      if sign > 0: inc x[axis]

proc addTerm(terms: var Coefficients; shift: Offset; action, jet, row, col: int;
             re, im: float64) =
  let key = (shift, ((action*7+jet)*4+row)*4+col)
  var value = terms.getOrDefault(key)
  value.re += re
  value.im += im
  terms[key] = value

proc addVertex(terms: var Coefficients; shift: Offset; action, row, col, pShift: int;
               amplitude: float64) =
  let p = float64(pShift)
  terms.addTerm(shift, action, 3, row, col, 0, amplitude)
  terms.addTerm(shift, action, 4, row, col, -p*amplitude, 0)
  terms.addTerm(shift, action, 5, row, col, 0, -0.5*p*p*amplitude)

proc addLoop(terms: var Coefficients; path: seq[Link]; action: int; weight: float64) =
  # U = exp(iB/2) exp(iQ) exp(iB/2), with a quantum slot between
  # the two halves of each background link.
  var background: seq[tuple[slot, position: int, sign: float64]]
  for i, link in path:
    if link.direction == 1:
      for side in [0, 2]:
        background.add((3*i+side, link.position[0], link.sign/2))
  for i, a in path:
    for j, b in path:
      let
        shift = difference(b.position, a.position)
        row = a.direction
        col = b.direction
        sign = weight*a.sign*b.sign
        rowSlot = 3*i+1
        colSlot = 3*j+1
        low = min(rowSlot, colSlot)
        high = max(rowSlot, colSlot)
      if action == 1:
        let p = float64(shift[0])
        terms.addTerm(shift, action, 0, row, col, sign, 0)
        terms.addTerm(shift, action, 1, row, col, 0, sign*p)
        terms.addTerm(shift, action, 2, row, col, -0.5*sign*p*p, 0)
      var contact = 0.0
      for plus in background:
        let plusBetween = low < plus.slot and plus.slot < high
        if i != j:
          let color = if (i < j) != plusBetween: -0.5 else: 0.5
          terms.addVertex(shift, action, row, col, plus.position-a.position[0],
                          sign*plus.sign*color)
        for minus in background:
          let alternating = plusBetween != (low < minus.slot and minus.slot < high)
          let trace = if alternating: -1.0/12 else: 2.0/3
          let p = float64(plus.position-minus.position)
          contact += sign*plus.sign*minus.sign*trace*p*p
      terms.addTerm(shift, action, 6, row, col, contact, 0)

proc gaugeStencil(): GaugeStencil =
  var terms: Coefficients
  for i in 0..2:
    for j in i+1..3:
      let plaquette = rectangle(i, j, 1, 1)
      terms.addLoop(plaquette, 0, 1)
      terms.addLoop(plaquette, 1, -8)
      terms.addLoop(rectangle(i, j, 2, 1), 1, 1)
      terms.addLoop(rectangle(i, j, 1, 2), 1, 1)
  var zero, longitudinal: Offset
  longitudinal[1] = 1
  for shift in [zero, longitudinal]:
    for direction in 0..3:
      var axis: Offset
      axis[direction] = 1
      terms.addVertex(difference(shift, axis), 0, 1, direction, 0, 0.5)
      terms.addVertex(shift, 0, 1, direction, 0, -0.5)
      terms.addVertex(difference(axis, shift), 0, direction, 1, int(direction == 0), -0.5)
      terms.addVertex(difference(zero, shift), 0, direction, 1, 0, 0.5)
  var distinctShifts: Table[Offset, int]
  for key, value in terms:
    if value.re != 0 or value.im != 0:
      distinctShifts[key.position] = 0
  var orderedShifts: seq[Offset]
  for shift in distinctShifts.keys:
    orderedShifts.add(shift)
  orderedShifts.sort(proc(a, b: Offset): int =
    for axis in 0..3:
      result = cmp(a[axis], b[axis])
      if result != 0: return)
  for shift in orderedShifts:
    for dx in shift:
      result.shifts.add(cint(dx))
  for column in 0..<224:
    result.starts.add(cint(result.indices.len))
    for i, shift in orderedShifts:
      let value = terms.getOrDefault((shift, column))
      if value.re != 0 or value.im != 0:
        result.indices.add(cint(i))
        result.coefficients.add(value)
  result.starts.add(cint(result.indices.len))

proc gaugeShift(c1: float64; order: int; stencil: GaugeStencil; gpu: pointer): float64 =
  var radial = unitGauss(order)
  var ratios = unitGauss(order)
  if c1 > 1.0/16:
    let gap = sqrt(1-8*c1)
    let span = arcsinh(1/gap)
    for i, x in radial.nodes.mpairs:
      radial.weights[i] *= gap*span*cosh(span*x)
      x = 1-gap*sinh(span*x)
    let half = unitGauss(order div 2)
    let angleSpan = arcsinh(0.5/gap)
    for i, x in half.nodes:
      ratios.nodes[i] = gap*sinh(angleSpan*x)
      ratios.nodes[i+half.nodes.len] = 1-ratios.nodes[i]
      ratios.weights[i] = half.weights[i]*gap*angleSpan*cosh(angleSpan*x)
      ratios.weights[i+half.nodes.len] = ratios.weights[i]
  elif c1 < -16:
    for i, x in radial.nodes.mpairs:
      radial.weights[i] *= 2*x
      x *= x
  let nShifts = cint(stencil.shifts.len div 4)
  var
    momenta = newSeq[float64](4*MomentumBatch)
    weights = newSeq[float64](MomentumBatch)
    values = newSeq[float64](MomentumBatch)
    phases = newSeq[JetValue](int(nShifts))
    count = 0
    sum, lost: float64
  proc reduceBatch() =
    if count == 0: return
    if gpu != nil:
      when defined(gfrgHip):
        let status = fv_matching_gpu_run(gpu, cint(count), c1, floats(momenta), floats(values))
        if status != 0:
          raise newException(LoopNumericalError, "HIP gauge matching failed with status " & $status)
    else:
      fv_matching_gauge(cint(count), nShifts, floats(momenta), c1,
        integers(stencil.shifts), integers(stencil.starts), integers(stencil.indices),
        jets(stencil.coefficients), jets(phases), floats(values))
    for i in 0..<count:
      let term = values[i]*weights[i]-lost
      let updated = sum+term
      lost = (updated-sum)-term
      sum = updated
    count = 0
  for axis in 0..2:
    let sectorWeight = if axis == 2: 2.0 else: 1.0
    for ri, r in radial.nodes:
      let radialWeight = sectorWeight*radial.weights[ri]*r*r*r
      for i, a in ratios.nodes:
        for j, b in ratios.nodes:
          let fold = axis < 2 and c1 >= -16 and c1 <= 1.0/16
          for k in (if fold: j else: 0)..<ratios.nodes.len:
            let angle = [a, b, ratios.nodes[k]]
            var d = 0
            for component in 0..3:
              if component == axis:
                momenta[4*count+component] = PI*r
              else:
                momenta[4*count+component] = PI*r*angle[d]
                inc d
            let multiplicity = if fold and j != k: 2.0 else: 1.0
            weights[count] = multiplicity*radialWeight*ratios.weights[i]*ratios.weights[j]*ratios.weights[k]
            inc count
            if count == MomentumBatch: reduceBatch()
  reduceBatch()
  result = sum

proc gaugeMatchingConstant*(c1: float64; useGpu: bool): float64 =
  if c1 == 0: return WilsonConstant
  let stencil = gaugeStencil()
  var gpu: pointer
  when defined(gfrgHip):
    if useGpu:
      let status = fv_matching_gpu_open(cint(stencil.shifts.len div 4), cint(stencil.indices.len),
        MomentumBatch, integers(stencil.shifts), integers(stencil.starts), integers(stencil.indices),
        jets(stencil.coefficients), addr gpu)
      if status != 0:
        raise newException(LoopNumericalError, "HIP gauge matching setup failed with status " & $status)
  defer:
    when defined(gfrgHip):
      if gpu != nil: fv_matching_gpu_close(gpu)
  var previous = gaugeShift(c1, 8, stencil, gpu)
  for order in [12, 16, 22, 28]:
    let current = gaugeShift(c1, order, stencil, gpu)
    if abs(current-previous) <= 1e-8*(1+abs(current)):
      return WilsonConstant+current
    previous = current
  raise newException(LoopNumericalError, "gauge matching quadrature failed to converge for c1=" & $c1)

proc seaMatchingConstant*(): float64 =
  let rule = unitGauss(96)
  fv_matching_sea(96, floats(rule.nodes), floats(rule.weights), cast[FloatBuffer](addr result))

proc continuumMatching*(request: LoopRequest): seq[float64] =
  let logMu = ln(request.aMu)
  var counts: CountTable[float64]
  for species in request.sea:
    counts.inc(species.mass, species.multiplicity)
  var logTimes = newSeq[float64](request.times.len)
  result = newSeq[float64](logTimes.len)
  for i, t in request.times:
    logTimes[i] = ln(t)
    result[i] = 3/(16*PI*PI) *
      (11.0/3*(logTimes[i]+ln(8.0)+2*logMu+EulerGamma)+52.0/9-3*ln(3.0))
  if counts.len == 0: return
  let legendre = unitGauss(32)
  let laguerre = laguerreGauss(16)
  var masses: seq[float64]
  for mass in counts.keys:
    masses.add(mass)
  masses.sort()
  var sea = newSeq[float64](logTimes.len)
  for mass in masses:
    fv_matching_continuum(csize_t(logTimes.len), floats(logTimes), mass, logMu,
      cint(legendre.nodes.len), cint(laguerre.nodes.len),
      floats(legendre.nodes), floats(legendre.weights), floats(laguerre.nodes),
      floats(laguerre.weights), floats(sea))
    for i, value in sea:
      result[i] += float64(counts[mass])*SeaBeta*value

proc latticeMatching*(gauge, sea, aMu: float64; copies: int): float64 =
  gauge + (GaugeLog-2*SeaBeta*float64(copies))*ln(aMu) + float64(copies)*sea
