## Wilson triangle sampler. The Sobol streams retain the original scramble words.
## CDFs and normalizers follow _ordinary_sample. The three-channel balancing
## denominator is common to all cyclic orientations. Conditional heat labels
## follow W05 HEAT_STRATA.md and Ho, Owen & Pan, arXiv:2506.16582 §§3–4.
## The shared spatial contraction is used by both CPU and HIP. Heat divided
## differences and absolute-channel readout follow _ordinary_times.py.
import std/math
include residual_spatial

proc fv_residual_heat_proposal*(shape: Integers; count: cint; rates, normalizers, cdfs: Reals)
 =
  ## There is one contiguous CDF per rate on each axis.
  let labels = int(count)
  for label in 0..<labels: normalizers[label] = 1.0
  var axisStart = 0
  for axis in 0..3:
    let extent = int(shape[axis])
    let radianStep = PI/float64(extent)
    var axisSquared = newSeq[float64](extent)
    for index in 0..<extent:
      let halfLink = 2*sin(radianStep*float64(index))
      axisSquared[index] = halfLink*halfLink
    for label in 0..<labels:
      let begin = axisStart+label*extent
      var total = 0.0
      for index in 0..<extent:
        total += exp(-rates[label]*axisSquared[index])
        cdfs[begin+index] = total
      normalizers[label] *= total/float64(extent)
      for index in 0..<extent:
        cdfs[begin+index] /= total
    axisStart += labels*extent

proc fv_residual_draw*(n, labels, pLabel, qLabel: cint; shape, starts: Integers;
                      cdfs, rates, normalizers, squared, points: Reals;
                      modes: Integers; weights: Reals) =
  ## Negative pLabel selects the original ten-dimensional mixture. A fixed
  ## pair of labels instead consumes the eight conditional coordinates.
  let mixture = pLabel < 0
  let width = if mixture: 5 else: 4
  for row in 0 ..< int(n):
    var norms: array[3, float64]
    for leg in 0..1:
      let begin = (2*row+leg)*width
      let label = if mixture: int(points[begin]*float64(labels))
                  elif leg == 0: int(pLabel) else: int(qLabel)
      for axis in 0..3:
        let extent = int(shape[axis])
        let offset = int(labels)*int(starts[axis]) + label*extent
        let point = points[begin+int(mixture)+axis]
        var low = 0
        var high = extent
        while low < high:
          let mid = (low+high) div 2
          if cdfs[offset+mid] <= point: low = mid+1
          else: high = mid
        modes[12*row+4*leg+axis] = low.int64
        norms[leg] += squared[int(starts[axis])+low]
    for axis in 0..3:
      let total = modes[12*row+axis]+modes[12*row+4+axis]
      let k = (2*shape[axis]-total) mod shape[axis]
      modes[12*row+8+axis] = k
      norms[2] += squared[int(starts[axis])+int(k)]
    var density: array[3, float64]
    for leg in 0..2:
      for label in 0 ..< int(labels):
        density[leg] += exp(-norms[leg]*rates[label])/normalizers[label]
      density[leg] /= float64(labels)
    weights[row] = 1.0/(density[0]*density[1]+density[1]*density[2]+density[2]*density[0])

proc fv_residual_allocate*(groups, base: cint; variance: Reals; counts: Integers)
 =
  ## Same positive dyadic budget and smallest-count tie break as _heat_strata.
  let budget = 8*int(groups)
  let width = budget+1
  var best = newSeq[float64](width)
  var next = newSeq[float64](width)
  var choices = newSeq[int](int(groups)*width)
  for j in 1..budget: best[j] = Inf
  for group in 0 ..< int(groups):
    for j in 0..budget: next[j] = Inf
    var count = 1
    while count <= budget:
      let cost = variance[group]/float64(count)
      for j in count..budget:
        let candidate = best[j-count]+cost
        if candidate < next[j]:
          next[j] = candidate
          choices[group*width+j] = count
      count *= 2
    swap(best, next)
  var remaining = budget
  for group in countdown(int(groups)-1,0):
    let count = choices[group*width+remaining]
    counts[group] = int64(count*(int(base) div 8))
    remaining -= count

proc fv_residual_pilot_variance*(replicates, columns: int64; rows, scale: Reals): float64
 =
  ## Each row is one independently scrambled 256-point pilot estimate.
  let width = int(columns)
  let samples = int(replicates)
  for column in 0..<width:
    let normalization = 256.0*scale[column]
    var mean = 0.0
    for replicate in 0..<samples:
      mean += rows[replicate*width+column]/normalization
    mean /= float64(samples)
    var variance = 0.0
    for replicate in 0..<samples:
      let difference = rows[replicate*width+column]/normalization-mean
      variance += difference*difference
    variance /= float64(samples-1)
    if variance.classify notin {fcNormal,fcSubnormal,fcZero,fcNegZero}: return variance
    result = max(result,variance)

proc fv_residual_cpu*(shape, modes, starts: Integers; axes: Reals; gauge: float64;
                     energies: Reals; nobs, includeGG: cint; profiles: Reals;
                     nprofile: cint; locations, terms: Integers; nterm,n: cint;
                     times: Reals; nt: cint; weights, nodes, absolute: Reals)
 =
  ## Caller zeroes the outputs. Partial sums span 128 consecutive points,
  ## allowing pilot scrambles to share a launch without mixing their samples.
  let blocks = (int(n)+127) div 128
  for row in 0 ..< int(n):
    var rates: array[3, float64]
    var amps: array[3*3*11, float64]
    spatial(shape, cast[Integers](addr modes[12*row]), starts, axes, gauge, energies,
            nobs, includeGG != 0, profiles, nprofile, cast[Integers](addr locations[4*row]),
            terms, nterm, 1, 0, cast[Reals](addr rates), cast[Reals](addr amps))
    let blockId = row div 128
    let weight = weights[row]
    for orient in 0..2:
      let x = rates[orient]
      let y = rates[(orient+1) mod 3]
      let z = rates[(orient+2) mod 3]
      let s = x+y
      for op in 0 ..< int(nobs):
        let base = (orient*int(nobs)+op)*11
        for channel in 3..10:
          absolute[(op*11+channel)*blocks+blockId] += abs(weight*amps[base+channel])
      for col in 0 ..< int(nt):
        let t = times[col]
        let f = first(z,s,t)
        let factors = [exp(-2*z*t), exp(-(s+z)*t), first(2*z,z+s,t),
                       first(z+s,2*s,t), first(s,2*s,t), f*f,
                       second(2*x,s+z,2*s,t), second(2*x,s,2*s,t)]
        for op in 0 ..< int(nobs):
          let base = (orient*int(nobs)+op)*11+3
          var value = 0.0
          for c in 0..7: value += amps[base+c]*factors[c]
          nodes[(op*int(nt)+col)*blocks+blockId] += weight*t*t*value
