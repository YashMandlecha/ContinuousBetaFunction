## Binary64 Wilson tree spectra and the signed local momentum marks.
import std/math

type
  DArray = ptr UncheckedArray[float64]
  IArray = ptr UncheckedArray[int32]
  Vec = array[4, float64]
  Mat = array[16, float64]

proc covariance*(h: Vec, rate, gauge: float64, v: var Vec): Mat {.inline.} =
  var u, d, a: Vec
  let root = sqrt(rate)
  var offset = 0.0
  for i in 0..3:
    u[i] = h[i] * h[i]
    v[i] = h[i] / root
    offset += v[i] * v[i] * u[i]
  var normalizer = 0.0
  for i in 0..3:
    d[i] = 1.0 / (1.0 - gauge * (u[i] + offset))
    a[i] = d[i] * v[i]
    normalizer += v[i] * a[i]
  for i in 0..3:
    for j in 0..3:
      let diagonal = if i == j: d[i] else: 0.0
      result[4*i+j] = (diagonal - a[i]*a[j]/normalizer) / rate

proc fv_tree_spectrum*(nmode, nenergy: cint, half, weights, energies, rates,
                      amplitudes: DArray) {.raises: [].} =
  for m in 0..<int(nmode):
    var h, squared, v, d, a: Vec
    var rate = 0.0
    for i in 0..3:
      h[i] = half[4*m+i]
      squared[i] = h[i] * h[i]
      rate += squared[i]
    rates[m] = 2*rate
    let root = sqrt(rate)
    var offset = 0.0
    for i in 0..3:
      v[i] = h[i]/root
      offset += (squared[i]/rate)*squared[i]
    var normalizer = 0.0
    for i in 0..3:
      d[i] = 1.0/(1+(squared[i]+offset)/12)
      a[i] = d[i]*v[i]
      normalizer += v[i]*a[i]
    for e in 0..<int(nenergy):
      let energy = energies[e]
      var trace = 0.0
      if energy == 999.0:
        var b, c: Vec
        var sumH, sumA = 0.0
        for i in 0..3:
          b[i] = 1.0-squared[i]/4
          c[i] = b[i]*v[i]
          sumH += (squared[i]/rate)*b[i]
          sumA += a[i]*c[i]
        for i in 0..3:
          let lc = d[i]*c[i]-a[i]*(sumA/normalizer)
          trace += b[i]*sumH*(d[i]-a[i]*a[i]/normalizer)-c[i]*lc
      else:
        for i in 0..3:
          trace += (1-energy*(squared[i]+offset))*(d[i]-a[i]*a[i]/normalizer)
      amplitudes[m*int(nenergy)+e] = weights[m]*trace

proc fv_tree_readout*(nmode, nt, nenergy: cint, rates, amplitudes, times,
                     output: DArray) {.raises: [].} =
  let ne = int(nenergy)
  for i in 0..<int(nt)*ne:
    output[i] = 0.0
  # Bound the length of each serial FP64 sum before adding the block totals.
  var partial = newSeq[float64](ne)
  for t in 0..<int(nt):
    for first in countup(0, int(nmode)-1, 128):
      for e in 0..<ne:
        partial[e] = 0.0
      for m in first..<min(first+128, int(nmode)):
        let heat = exp(-times[t]*rates[m])
        for e in 0..<ne:
          partial[e] += heat*amplitudes[m*ne+e]
      for e in 0..<ne:
        output[t*ne+e] += partial[e]

proc fv_tree_matched*(nt: cint, extents: IArray, times, output: DArray)
 {.raises: [].} =
  for t in 0..<int(nt):
    var total = 1.0
    for axis in 0..3:
      let period = int(extents[axis])
      var heat = 0.0
      for i in 0..period div 2:
        let sine = sin(PI*float64(i)/float64(period))
        let weight = if i == 0 or 2*i == period: 1.0 else: 2.0
        heat += weight*exp(-8*times[t]*sine*sine)
      total *= heat
    output[t] = 3*total-1

proc multiply*(left, right: Mat): Mat {.inline.} =
  for i in 0..3:
    for j in 0..3:
      var sum = 0.0
      for k in 0..3:
        sum += left[4*i+k]*right[4*k+j]
      result[4*i+j] = sum

proc energyKernel*(h, momentum: Vec, energy: float64, clover: bool): Mat {.inline.} =
  var x, c: Vec
  var norm = 0.0
  for i in 0..3:
    if clover:
      x[i] = sin(momentum[i])
      c[i] = cos(momentum[i]/2)
      norm += x[i]*x[i]
    else:
      x[i] = h[i]*h[i]
  for i in 0..3:
    for j in 0..3:
      if clover:
        let diagonal = if i == j: norm else: 0.0
        result[4*i+j] = (diagonal-x[i]*x[j])*c[i]*c[j]
      elif i != j:
        let plane = 1-energy*(x[i]+x[j])
        result[4*i+i] += plane*x[j]
        result[4*i+j] = -h[i]*h[j]*plane

proc marked(matrix: Mat, angular: DArray, nm, m, first, last: int,
            images: IArray): float64 {.inline.} =
  for image in first..<last:
    let a = int(images[2*image])
    let b = int(images[2*image+1])
    result += angular[image*nm+m]*(matrix[4*a+b]+matrix[4*b+a])
  result *= 0.5/float64(last-first)

proc fv_local_marks*(nmode, nkeep, nfeature, nenergy: cint, gauge: float64,
                     half, momenta, rates, energies, ghost, angular: DArray,
                     kinds, images, offsets: IArray,
                     direction, dMarks, edMarks, wMarks, kernelBubble: DArray)
 {.raises: [].} =
  let nm = int(nmode)
  let nk = int(nkeep)
  let nf = int(nfeature)
  for m in 0..<nm:
    var h, p, v: Vec
    for i in 0..3:
      h[i] = half[4*m+i]
      p[i] = momenta[4*m+i]
    let rate = rates[m]
    let d = covariance(h, rate, gauge, v)
    for i in 0..3:
      direction[4*m+i] = v[i]
    for j in 0..<nf:
      dMarks[m*nf+j] = marked(d, angular, nm, m, int(offsets[j]), int(offsets[j+1]), images)
    if m >= nk:
      continue
    for e in 0..<int(nenergy):
      let energy = energies[e]
      let clover = kinds[e] != 0
      let matched = not clover and energy == gauge
      let plain = not clover and energy == 0.0 and not matched
      var ed, w: Mat
      if matched:
        for i in 0..3:
          for j in 0..3:
            let identity = if i == j: 1.0 else: 0.0
            ed[4*i+j] = identity-v[i]*v[j]
        w = d
      else:
        if plain:
          for k in 0..15:
            ed[k] = rate*d[k]
        else:
          ed = multiply(energyKernel(h, p, energy, clover), d)
        w = multiply(d, ed)
      let base = (e*nk+m)*nf
      for j in 0..<nf:
        let first = int(offsets[j])
        let last = int(offsets[j+1])
        edMarks[base+j] = if plain: rate*dMarks[m*nf+j]
                          else: marked(ed, angular, nm, m, first, last, images)
        wMarks[base+j] = if matched: dMarks[m*nf+j]
                         else: marked(w, angular, nm, m, first, last, images)
      var term = 0.0
      var k = 0
      for a in 0..3:
        for b in a..3:
          term += ghost[10*m+k]*w[4*a+b]
          inc k
      kernelBubble[e*nk+m] = term

proc fv_local_wick*(nt, nf: cint, error: float64, offsets, pairs, diagonal: IArray,
                   coefficients, marginals, mass, times, initial, dHeat, dAvg,
                   dRate, contact, wHeat, edHeat, edRate, bubble, values,
                   bounds: DArray) {.raises: [].} =
  ## Three sparse quartic forms on orbit features and four local contact terms.
  ## The absolute marginals refer to the original (uncombined) Wick form.
  let width = int(nf)
  var contactSum = 0.0
  for a in 0..3:
    contactSum += contact[a]
  for t in 0..<int(nt):
    let start = t*width
    let time = times[t]
    let scale = time*time
    for q in 0..2:
      let left = if q == 0: dHeat elif q == 1: wHeat else: edHeat
      let right = if q == 0: dHeat elif q == 1: initial else: dAvg
      let rstart = if q == 1: 0 else: start
      var total = 0.0
      for k in int(offsets[q])..<int(offsets[q+1]):
        total += coefficients[k]*left[start+int(pairs[2*k])]*right[rstart+int(pairs[2*k+1])]
      var bound = 0.0
      if error > 0.0:
        for j in 0..<width:
          bound += marginals[(2*q+1)*width+j]*abs(right[rstart+j])
          if q != 1:
            bound += marginals[2*q*width+j]*abs(left[start+j])
        if q != 1:
          bound += error*mass[q]
      let factor = if q == 0: 1.0 elif q == 1: -2.0 else: -4*time
      values[q*int(nt)+t] = scale*factor*total
      bounds[q*int(nt)+t] = scale*abs(factor)*error*bound
    var metric, ghost, haar, metricError = 0.0
    for axis in 0..3:
      let j = start+int(diagonal[axis])
      let a = edHeat[j]
      let b = dAvg[j]
      let c = wHeat[j]
      let h = dRate[4*t+axis]
      let e = edRate[4*t+axis]
      metric += a*h-e*b
      ghost += c*contact[axis]
      haar += c
      metricError += abs(a)+abs(b)+abs(h)+abs(e)
    values[3*int(nt)+t] = 2*scale*time*metric
    values[4*int(nt)+t] = -2*scale*ghost
    values[5*int(nt)+t] = -scale*haar
    values[6*int(nt)+t] = scale*bubble[t]
    bounds[3*int(nt)+t] = 2*scale*time*error*(metricError+8*error)
    bounds[4*int(nt)+t] = 2*scale*error*contactSum
    bounds[5*int(nt)+t] = 4*scale*error
    bounds[6*int(nt)+t] = scale*error

proc fv_ghost_position*(nx, ny, nz, nt: cint, maps: IArray, green, position: DArray)
 {.raises: [].} =
  ## For each folded axis the map contains the four shifted coordinates
  ## (00, 01, 10, 11) and the reflected position multiplicity.
  let shape = [int(nx), int(ny), int(nz), int(nt)]
  var linear = 0
  proc descend(axis: static[int], prefix: array[4, int], weight, base: int) =
    for k in 0..<shape[axis]:
      let row = (base+k)*5
      var next: array[4, int]
      for j in 0..3:
        next[j] = prefix[j]*shape[axis]+int(maps[row+j])
      let count = weight*int(maps[row+4])
      when axis == 3:
        let transverse = green[next[1]]-green[next[2]]
        let diagonal = green[next[3]]-green[next[0]]
        position[linear] = float64(3*count)*(transverse*transverse-diagonal*diagonal)
        inc linear
      else:
        descend(axis+1, next, count, base+shape[axis])
  descend(0, [0, 0, 0, 0], 1, 0)

when defined(gfrgHip):
  proc fv_heat_products_hip(nmode, nt, nheat, nprimitive: cint,
       rates, measure, times, heatFeatures, primitiveFeatures, heatOutput,
       primitiveOutput: DArray): cint {.importc, cdecl, raises: [].}

proc fv_heat_products_gpu*(nmode, nt, nheat, nprimitive: cint,
      rates, measure, times, heatFeatures, primitiveFeatures, heatOutput,
      primitiveOutput: DArray): cint {.raises: [].} =
  when defined(gfrgHip):
    return fv_heat_products_hip(nmode, nt, nheat, nprimitive, rates, measure,
                               times, heatFeatures, primitiveFeatures, heatOutput,
                               primitiveOutput)
  else:
    return -1
