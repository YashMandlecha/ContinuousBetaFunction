## Direct finite folded determinant for compact HISQ factors. The common
## all-half reference and stable `log1p` subtraction follow legacy/_hisq.py.
import std/[math, tables]
import loop_sea_inputs, loop_request

type
  FoldedAxis = object
    step: float64
    reference: seq[float64]
    values: seq[float64]
  FoldedProfile = object
    values, change: seq[float64]
  FlatSeaReference = object
    z, mass2: float64
    axes: array[4, FoldedAxis]
  RealBuf = ptr UncheckedArray[float64]
  IndexBuf = ptr UncheckedArray[int64]

proc log1p(x: float64): float64 {.importc, header: "<math.h>", noSideEffect.}

proc flatSeaReference(extents: array[4, int]; spec: NativeSeaSpecies): FlatSeaReference =
  result.mass2 = spec.mass*spec.mass
  result.z = (1+spec.epsilon)/6
  for j, n in extents:
    let step = 2*PI/float64(n)
    result.axes[j] = FoldedAxis(step: step, reference: newSeq[float64](n div 2),
                               values: newSeq[float64](n div 2))
    for i in 0..<n div 2:
      let x = step*(float64(i)+0.5)
      let f = seaDispersion(x, result.z)
      result.axes[j].reference[i] = x
      result.axes[j].values[i] = f*f

proc shifted(axis: FoldedAxis; theta, z: float64): FoldedProfile =
  let angle = abs(centeredSeaTwist(theta))
  let shift = axis.step*(angle-0.5)
  let sinShift = sin(shift)
  let count = axis.reference.len
  result = FoldedProfile(values: newSeq[float64](count), change: newSeq[float64](count))
  for i, k in axis.reference:
    let s0 = sin(k)
    let s1 = sin(axis.step*(float64(i)+angle))
    let y0 = s0*s0
    let y1 = s1*s1
    let f = s1*(1+z*y1)
    result.values[i] = f*f
    result.change[i] = sinShift*sin(2*k+shift)*(1+2*z*(y1+y0)+z*z*(y1*y1+y1*y0+y0*y0))

proc foldedLog(reference: FlatSeaReference; a, b, c, d: FoldedProfile): float64 =
  ## Relative log determinant per folded eigenvalue. Kahan accumulation
  ## keeps cancellation in extensive reference-subtracted sums small.
  let v = reference.axes
  var compensation: float64
  for i, x in a.values:
    for j, y in b.values:
      let base = reference.mass2+v[0].values[i]+v[1].values[j]
      let val = reference.mass2+x+y
      let diff = a.change[i]+b.change[j]
      for k, z in c.values:
        let base3 = base+v[2].values[k]
        let val3 = val+z
        let diff3 = diff+c.change[k]
        for l, w in d.values:
          let denominator = val3+w
          if denominator == 0: return NegInf
          let base4 = base3+v[3].values[l]
          let relative = (diff3+d.change[l])/base4
          let term = if abs(relative) <= 0.5: log1p(relative) else: ln(denominator/base4)
          let corrected = term-compensation
          let next = result+corrected
          compensation = (next-result)-corrected
          result = next

proc foldedColorLog*(extents: array[4, int]; spec: NativeSeaSpecies; twist: SeaTwist): float64 =
  let reference = flatSeaReference(extents, spec)
  var profiles: array[4, FoldedProfile]
  for axis in 0..3: profiles[axis] = shifted(reference.axes[axis], twist[axis], reference.z)
  8*foldedLog(reference, profiles[0], profiles[1], profiles[2], profiles[3])

proc foldedSheetLogs*(extents: array[4, int]; spec: NativeSeaSpecies;
                      rows, colors, sheets: int; phases: RealBuf; labels: IndexBuf;
                      output: RealBuf) =
  ## The same three axis profiles serve every requested sheet of one color.
  let reference = flatSeaReference(extents, spec)
  const turns = [0.0, 1.0/3, -1.0/3]
  var active: array[4, array[3, bool]]
  for s in 0..<sheets:
    for axis in 0..3:
      let label = labels[4*s+axis]
      if label < 0 or label >= 3:
        raise newException(LoopNumericalError, "invalid compact HISQ sheet label")
      active[axis][label] = true
  let power = 8*float64(spec.power)
  for row in 0..<rows:
    for color in 0..<colors:
      var profiles: array[4, array[3, FoldedProfile]]
      for axis in 0..3:
        for label, phase in turns:
          if active[axis][label]:
            let theta = phases[(row*colors+color)*4+axis]+(spec.twist[axis]+phase)
            profiles[axis][label] = shifted(reference.axes[axis], theta, reference.z)
      for s in 0..<sheets:
        let start = 4*s
        output[(row*sheets+s)*colors+color] += power*foldedLog(reference,
          profiles[0][labels[start]], profiles[1][labels[start+1]],
          profiles[2][labels[start+2]], profiles[3][labels[start+3]])

proc normalizeCenterLogs*(logs: array[81, float64]; weights: var array[81, float64]): float64 =
  let largest = max(logs)
  if not (largest > NegInf and largest < Inf):
    raise newException(LoopNumericalError, "HISQ requires finite positive summed center weight")
  var total, compensation: float64
  for s, log in logs:
    let weight = exp(log-largest)
    weights[s] = weight
    let delta = weight-compensation
    let next = total+delta
    compensation = (next-total)-delta
    total = next
  for w in weights.mitems: w /= total
  largest+ln(total)

proc foldedCenterWeights*(extents: array[4, int]; species: openArray[NativeSeaSpecies];
                          weights: var array[81, float64]): float64 =
  ## Shared weights for the ordinary insertion, center tensors and compact
  ## determinant. Cache identical reflections and equal-extent permutations.
  var logs: array[81, float64]
  for spec in species:
    var cache: Table[SeaTwist, float64]
    for s in 0..<81:
      var canonical = seaSheetTwist(spec, s)
      for axis in 0..3: canonical[axis] = abs(canonical[axis])
      for a in 0..3:
        for b in a+1..3:
          if extents[a] == extents[b] and canonical[a] > canonical[b]:
            swap(canonical[a], canonical[b])
      if not cache.hasKey(canonical):
        cache[canonical] = foldedColorLog(extents, spec, canonical)
      logs[s] += (3*float64(spec.power))*cache[canonical]
  normalizeCenterLogs(logs, weights)

proc compactSheetWeights*(rows, sheets, colors: int; positive, negative, output: RealBuf) =
  ## Collapse ordered sheet logs and optional opposite lift using a common
  ## shift. Zero sheets and individual singular colors contribute exactly zero.
  let orientations = if negative == nil: 1 else: 2
  for row in 0..<rows:
    var largest = NegInf
    var total = 0.0
    for sign in 0..<orientations:
      let source = if sign == 0: positive else: negative
      for sheet in 0..<sheets:
        let start = (row*sheets+sheet)*colors
        var log = (if colors == 2: 2*source[start] else: source[start])
        for color in 1..<colors: log += source[start+color]
        if log == NegInf: continue
        if log > largest:
          total = 1+total*exp(largest-log)
          largest = log
        else:
          total += exp(log-largest)
    output[row] = if largest == NegInf: 0.0 else: exp(largest+ln(total)-ln(float64(orientations)))
