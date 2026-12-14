## Primed, reflection-folded Wilson heat sums for the center and compact jets.
## See A/GENERAL_COEFFICIENTS.md and center_kernels.nim for normalization.
import std/[fenv, math, tables]
import center_kernels, loop_request

type
  RealBuf = ptr UncheckedArray[float64]
  Momentum = array[4, float64]
  CenterOrbitCursor = object
    extents, previous, group, upper, index: array[4, int]
    axis: int

const
  centerDirections* = [1, 2, 4, 8, 3, 5, 9, 6, 10, 12]
  centerPlanes* = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]

template realBuffer(a: untyped): RealBuf = cast[RealBuf](unsafeAddr a[0])
proc frexp(x: float64; exponent: ptr cint): float64 {.importc, header: "<math.h>", noSideEffect.}
proc ldexp(x: float64; exponent: cint): float64 {.importc, header: "<math.h>", noSideEffect.}

func energyRectangle*(observable: EnergyOperator): float64 =
  case observable
  of energyPlaquette, energyClover: 0.0
  of energySymanzik: -1.0/12

func centerOrbit(extents: array[4, int]; mask: int): CenterOrbitCursor =
  result.extents = extents
  result.axis = 3
  for a in 0..3:
    result.upper[a] = extents[a] div 2
    result.previous[a] = -1
    result.group[a] = a
    for b in 0..<a:
      if extents[a] == extents[b] and ((mask shr a) and 1) == ((mask shr b) and 1):
        result.previous[a] = b
        result.group[a] = result.group[b]

proc next(cursor: var CenterOrbitCursor; point: var Momentum; multiplicity: var float64): bool =
  template axis: untyped = cursor.axis
  template idx: untyped = cursor.index
  while axis >= 0:
    inc idx[axis]
    if idx[axis] > cursor.upper[axis]:
      dec axis
      continue
    while axis < 3:
      inc axis
      let previous = cursor.previous[axis]
      idx[axis] = if previous < 0: 0 else: idx[previous]
    var counts, repeated: array[4, int]
    var weight = 1
    for a in 0..3:
      point[a] = float64(idx[a])*(2*PI/float64(cursor.extents[a]))
      if idx[a] != 0 and 2*idx[a] != cursor.extents[a]: weight *= 2
      let group = cursor.group[a]
      inc counts[group]
      weight *= counts[group]
      repeated[a] = 1
      let previous = cursor.previous[a]
      if previous >= 0 and idx[previous] == idx[a]:
        repeated[a] = 1+repeated[previous]
    for a in 0..3: weight = weight div repeated[a]
    multiplicity = float64(weight)
    return true

iterator orbitBlocks*(extents: array[4, int]; mask, capacity: int):
                     tuple[points: seq[Momentum], weights: seq[float64]] =
  var cursor = centerOrbit(extents, mask)
  var points = newSeqOfCap[Momentum](capacity)
  var weights = newSeqOfCap[float64](capacity)
  var point: Momentum
  var weight: float64
  while cursor.next(point, weight):
    points.add point
    weights.add weight
    if points.len == capacity:
      yield (points, weights)
      points.setLen(0)
      weights.setLen(0)
  if points.len > 0: yield (points, weights)

proc hardDirection(request: LoopRequest; observable: EnergyOperator; mask: int;
                   rateMoments, logOnly: bool): seq[float64] =
  let nt = if logOnly: 0 else: request.times.len
  let timePtr = if nt == 0: nil else: realBuffer(request.times)
  let clover = cint(observable == energyClover)
  let gauge = request.gaugeC1
  let energy = observable.energyRectangle()
  var exponent: cint
  let soft = sin(PI/float64(max(request.extents)))
  discard frexp(8*soft*soft, addr exponent)
  let minimum = int(exponent)-2
  let bins = if rateMoments: (6-minimum)*32 else: 0
  var moments = newSeq[float64](bins*17*8)
  var envelope = newSeq[float64](bins*8)
  let momentPtr = if bins == 0: nil else: realBuffer(moments)
  let envelopePtr = if bins == 0: nil else: realBuffer(envelope)
  var direction: Momentum
  var lastAxis = -1
  var branches = 0
  for i in 0..3:
    if ((mask shr i) and 1) != 0:
      direction[i] = 1
      lastAxis = i
      inc branches
  var totalLog, compensation: array[2, float64]
  var totalEnergy = newSeq[float64](2*nt)
  var energyComp = newSeq[float64](2*nt)
  var blockEnergy = newSeq[float64](2*nt)
  let energyPtr = if nt == 0: nil else: realBuffer(blockEnergy)
  when defined(gfrgHip):
    var rows = newSeq[float64](if rateMoments and request.useGpu: 32768*11 else: 0)
  for (points, weights) in orbitBlocks(request.extents, mask, 32768):
    for orientation in 0..<branches:
      direction[lastAxis] = if orientation == 0: 1.0 else: -1.0
      for x in blockEnergy.mitems: x = 0
      var logs: array[2, float64]
      var status: cint
      when defined(gfrgHip):
        if request.useGpu and points.len >= 4096:
          let scratch = if bins == 0: nil else: realBuffer(rows)
          status = fv_center_hard_gpu(realBuffer(points), realBuffer(direction),
            realBuffer(weights), points.len, gauge, energy, clover, timePtr, nt,
            minimum, bins, realBuffer(logs), energyPtr, momentPtr, envelopePtr, scratch)
        else:
          status = fv_center_hard(realBuffer(points), realBuffer(direction),
            realBuffer(weights), points.len, gauge, energy, clover, timePtr, nt,
            minimum, bins, realBuffer(logs), energyPtr, momentPtr, envelopePtr)
      else:
        status = fv_center_hard(realBuffer(points), realBuffer(direction),
          realBuffer(weights), points.len, gauge, energy, clover, timePtr, nt,
          minimum, bins, realBuffer(logs), energyPtr, momentPtr, envelopePtr)
      if status != 0:
        raise newException(LoopNumericalError, "primed Wilson center kernel failed: " & $status)
      for degree, log in logs:
        let delta = log-compensation[degree]
        let updated = totalLog[degree]+delta
        compensation[degree] = (updated-totalLog[degree])-delta
        totalLog[degree] = updated
      if not rateMoments:
        for i, value in blockEnergy:
          let delta = value-energyComp[i]
          let updated = totalEnergy[i]+delta
          energyComp[i] = (updated-totalEnergy[i])-delta
          totalEnergy[i] = updated

  if rateMoments:
    # At each anchor rate b, the bin width is less than b/32. The first
    # omitted Taylor term bounds the entire exponential error for t >= 0.
    for i, time in request.times:
      var part, bound: array[8, float64]
      for j in 0..<bins:
        let rate = ldexp(1+float64(j mod 32)/32, cint(minimum+j div 32))
        let x = time*rate
        var step = exp(-x)
        for degree in 0..16:
          for k in 0..7: part[k] += step*moments[(j*17+degree)*8+k]
          step *= -x/float64(degree+1)
        let tail = abs(step)*pow(1.0/32, 17)
        for k in 0..7: bound[k] += tail*envelope[j*8+k]
      for degree in 0..1:
        let start = if degree == 0: 0 else: 3
        let last = if degree == 0: 2 else: 7
        var value, error: float64
        for j in countdown(last, start):
          value = time*value+part[j]
          error = time*error+bound[j]
        if error > epsilon(float64)*max(1.0, abs(value)):
          return hardDirection(request, observable, mask, false, logOnly)
        totalEnergy[2*i+degree] = value
  result = newSeq[float64](2*(1+nt))
  for degree in 0..1:
    result[degree*(1+nt)] = totalLog[degree]/float64(branches)
    for i in 0..<nt:
      result[degree*(1+nt)+1+i] = totalEnergy[2*i+degree]/float64(branches)

proc wilsonHardBasis*(request: LoopRequest; observable: EnergyOperator): seq[float64] =
  ## Row-major [e_i and e_i+e_j, quadratic/quartic, log + requested times].
  if request.flowC1 != 0:
    raise newException(LoopNumericalError, "the Wilson hard basis requires Wilson flow")
  let nt = request.times.len
  var volume = 1
  for n in request.extents: volume *= n
  let heatTimes = nt > 0 and min(request.times) >= 0 and max(request.times) < 1e35
  let matched = heatTimes and observable != energyClover and
    observable.energyRectangle == request.gaugeC1
  let rateMoments = heatTimes and not matched and nt >= 64 and volume >= 32768
  result = newSeq[float64](20*(1+nt))
  type Key = array[2, int]
  var stored: Table[Key, seq[float64]]
  var heat = newSeq[float64](20*nt)
  if matched and nt > 0:
    let extents = [int64(request.extents[0]), int64(request.extents[1]),
                   int64(request.extents[2]), int64(request.extents[3])]
    fv_center_matched_heat(cast[ptr UncheckedArray[int64]](unsafeAddr extents[0]),
      realBuffer(request.times), nt, realBuffer(heat))
  for i, mask in centerDirections:
    var key: Key
    var active = 0
    for a in 0..3:
      if ((mask shr a) and 1) != 0:
        key[active] = request.extents[a]
        inc active
    if active == 2 and key[0] > key[1]: swap(key[0], key[1])
    if not stored.hasKey(key):
      stored[key] = hardDirection(request, observable, mask, rateMoments, matched)
    let row = stored[key]
    for degree in 0..1:
      let dst = (2*i+degree)*(1+nt)
      if matched:
        result[dst] = row[degree]
        for t in 0..<nt: result[dst+1+t] = heat[(2*i+degree)*nt+t]
      else:
        for j in 0..nt: result[dst+j] = row[degree*(1+nt)+j]
