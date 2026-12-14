## Shared source for the Nim CPU and Hippo device Wilson triangle.
## Translated from W05's spatial.cc in A/implementation_round_05/05_joint_observables/
## compiled and residual_pairs.hip in A/round_05_composition/gpu_action_square.
## Seven signed residual channels occupy columns 4..10; column 3 optionally
## carries the action square. All mid-link phases use the positive Brillouin zone.
## Included in each translation unit so device helpers inline into the HIP kernel.
when not declared(hippoDeviceInline):
  {.pragma: hippoDeviceInline, inline.}

{.push checks: off, stackTrace: off, lineTrace: off.}
type
  Integers = ptr UncheckedArray[int64]
  Reals = ptr UncheckedArray[float64]
  RVec = array[4, float64]
  RMat = array[4, RVec]
  RCubic = array[4, RMat]
  ResidualLine = object
    rate: float64
    half, cosine, squared, direction: RVec
    inverse: RMat
  Energy = object
    kernel, ep, weight: RMat
  CubicGroup = object
    gg, fg, ff, chain, chainL: RMat
    markedGauge, flow, flowL: RCubic

proc root(x: float64): float64 {.importc: "sqrt", header: "<math.h>".}
proc residualExp(x: float64): float64 {.importc: "exp", header: "<math.h>".}
proc residualExpm1(x: float64): float64 {.importc: "expm1", header: "<math.h>".}
proc residualAbs(x: float64): float64 {.importc: "fabs", header: "<math.h>".}

proc dot(a, b: RVec): float64 {.hippoDeviceInline.} =
  for i in 0..3:
    result = result + a[i]*b[i]

proc frobenius(a, b: RMat): float64 {.hippoDeviceInline.} =
  for i in 0..3:
    result = result + dot(a[i],b[i])

proc traceProduct(a, b: RMat): float64 {.hippoDeviceInline.} =
  for i in 0..3:
    for j in 0..3:
      result = result + a[i][j]*b[j][i]

template product(a, b: RMat; dest: var RMat) =
  for i in 0..3:
    for j in 0..3:
      var total = 0.0
      for k in 0..3: total = total + a[i][k]*b[k][j]
      dest[i][j] = total

proc dress(vertex: RCubic; p, q: RMat; dest: var RCubic) {.hippoDeviceInline.} =
  var left {.noinit.}: RMat
  for i in 0..3:
    product(p, vertex[i], left)
    product(left, q, dest[i])

template gram(a, b: RCubic; dest: var RMat) =
  for i in 0..3:
    for j in 0..3: dest[i][j] = frobenius(a[i], b[j])

proc prepareLine(modes, starts: Integers; axes: Reals; offset: int; gauge: float64;
                 line: var ResidualLine) {.hippoDeviceInline.} =
  line.rate = 0.0
  for i in 0..3:
    let a = 2*(starts[i]+modes[offset+i])
    line.half[i] = axes[a]
    line.cosine[i] = axes[a+1]
    line.squared[i] = axes[a]*axes[a]
    line.rate = line.rate+line.squared[i]
  if line.rate == 0.0:
    for i in 0..3:
      line.direction[i] = 0.0
      for j in 0..3: line.inverse[i][j] = 0.0
    return
  let shift = dot(line.squared,line.squared)/line.rate
  let norm = root(line.rate)
  var d {.noinit.}: RVec
  var a {.noinit.}: RVec
  for i in 0..3:
    line.direction[i] = line.half[i]/norm
    d[i] = 1.0/(1.0-gauge*(line.squared[i]+shift))
    a[i] = d[i]*line.direction[i]
  let longitudinal = dot(a,line.direction)
  for i in 0..3:
    for j in 0..3:
      let diagonal = if i == j: d[i] else: 0.0
      line.inverse[i][j] = (diagonal-a[i]*a[j]/longitudinal)/line.rate

proc project(line: ResidualLine; action: float64; energy: var Energy) {.hippoDeviceInline.} =
  if action != action:  # An IEEE NaN selects the clover mark in the C ABI.
    var sine {.noinit.}: RVec
    var marked {.noinit.}: RVec
    for i in 0..3:
      sine[i] = line.half[i]*line.cosine[i]
      marked[i] = sine[i]*line.cosine[i]
    let norm = dot(sine,sine)
    for i in 0..3:
      for j in 0..3:
        let diagonal = if i == j: norm*line.cosine[i]*line.cosine[i] else: 0.0
        energy.kernel[i][j] = diagonal-marked[i]*marked[j]
  else:
    for i in 0..3:
      energy.kernel[i][i] = 0.0
      for j in 0..3:
        if j != i:
          let plane = 1.0-action*(line.squared[i]+line.squared[j])
          energy.kernel[i][i] = energy.kernel[i][i]+plane*line.squared[j]
          energy.kernel[i][j] = 0.0-plane*line.half[i]*line.half[j]
  product(energy.kernel,line.inverse,energy.ep)
  product(line.inverse,energy.ep,energy.weight)

template applyOutput(mark: RMat; vertex: RCubic; dest: var RCubic) =
  for i in 0..3:
    for j in 0..3:
      for m in 0..3:
        var total = 0.0
        for k in 0..3: total = total + mark[i][k]*vertex[k][j][m]
        dest[i][j][m] = total

proc cubicDot(a, b: RCubic): float64 {.hippoDeviceInline.} =
  for i in 0..3:
    result = result+frobenius(a[i],b[i])

proc cubicGroup(p, q, r: ResidualLine; gauge, flow: RCubic; includeGG: bool;
                group: var CubicGroup) {.hippoDeviceInline.} =
  var dg {.noinit.}: RCubic
  dress(gauge,p.inverse,q.inverse,dg)
  dress(flow,p.inverse,q.inverse,group.flow)
  if includeGG: gram(gauge,dg,group.gg)
  gram(flow,dg,group.fg)
  gram(flow,group.flow,group.ff)
  applyOutput(r.inverse,dg,group.markedGauge)
  var longitudinal {.noinit.}: RMat
  var radial {.noinit.}: RMat
  var radialQ {.noinit.}: RMat
  var nested {.noinit.}: RCubic
  var nestedQ {.noinit.}: RCubic
  for i in 0..3:
    for j in 0..3:
      longitudinal[i][j] = r.direction[i]*r.direction[j]
      radial[i][j] = 0.0
  applyOutput(longitudinal,group.flow,group.flowL)
  for i in 0..3:
    for j in 0..3:
      for m in 0..3:
        nested[i][j][m] = flow[j][i][m]
        radial[i][m] = radial[i][m]+r.direction[j]*flow[j][i][m]
    product(nested[i],q.inverse,nestedQ[i])
  product(radial,q.inverse,radialQ)
  for i in 0..3:
    for j in 0..3:
      group.chainL[i][j] = dot(radial[i],radialQ[j])
      group.chain[i][j] = frobenius(nested[i],nestedQ[j])-group.chainL[i][j]

proc spatial(shape, modes, starts: Integers; axes: Reals; gauge: float64;
             energies: Reals; nobs: int; includeGG: bool; profiles: Reals;
             nprofile: int; locations, terms: Integers; nterm, n, row: int;
             rates, amplitudes: Reals) {.hippoDeviceInline.} =
  var lines {.noinit.}: array[3, ResidualLine]
  for leg in 0..2:
    prepareLine(modes,starts,axes,12*row+4*leg,gauge,lines[leg])
    rates[leg*n+row] = lines[leg].rate

  var basis {.noinit.}: array[192, float64]
  var address {.noinit.}: array[4, int64]
  for i in 0..<192: basis[i] = 0.0
  for i in 0..3: address[i] = nprofile.int64*locations[4*row+i]
  for t in 0..<nterm:
    let k = 6*t
    let column = terms[k]
    let left = profiles[address[terms[k+1]]+terms[k+3]]
    let right = profiles[address[terms[k+2]]+terms[k+4]]
    basis[column] = basis[column]+float64(terms[k+5])*left*right

  var vertices {.noinit.}: array[5, RCubic]
  for i in 0..3:
    let a = row*12+i
    let wrap = if modes[a]+modes[a+4] >= shape[i]: -1.0 else: 1.0
    let inward = if modes[a+8] == 0: 1.0 else: -1.0
    let flip = wrap*inward/384.0
    for j in 0..3:
      for k in 0..3:
        let index = 16*i+4*j+k
        let p = basis[index]*flip
        let s = basis[64+index]*flip
        for op in 0..<nobs+2:
          let e = if op == nobs: gauge elif op == nobs+1: 0.0 else: energies[op]
          vertices[op][i][j][k] =
            if e != e: basis[128+index]*flip
            elif e == 0.0: p
            elif e == -1.0/12.0: s
            else: p-(12.0*e)*(s-p)

  var energy {.noinit.}: array[3, array[3, Energy]]
  for leg in 0..2:
    for op in 0..<nobs: project(lines[leg],energies[op],energy[leg][op])
  for cyc in 0..2:
    let second = (cyc+1) mod 3
    let last = (cyc+2) mod 3
    let included = lines[cyc].rate != 0.0 and lines[second].rate != 0.0
    var group {.noinit.}: CubicGroup
    if included:
      cubicGroup(lines[cyc],lines[second],lines[last],vertices[nobs],vertices[nobs+1],
                 includeGG,group)
    for op in 0..<nobs:
      let pos = 11*(n*(cyc*nobs+op)+row)
      for j in 0..10: amplitudes[pos+j] = 0.0
      if included:
        let efL = cubicDot(vertices[op],group.flowL)
        if includeGG: amplitudes[pos+3] = 6.0*traceProduct(energy[last][op].weight,group.gg)
        amplitudes[pos+4] = -4.0*cubicDot(vertices[op],group.markedGauge)
        amplitudes[pos+5] = 12.0*frobenius(energy[last][op].ep,group.fg)
        amplitudes[pos+6] = -12.0*(cubicDot(vertices[op],group.flow)-efL)
        amplitudes[pos+7] = -12.0*efL
        amplitudes[pos+8] = 6.0*traceProduct(energy[last][op].kernel,group.ff)
        amplitudes[pos+9] = 24.0*frobenius(energy[cyc][op].ep,group.chain)
        amplitudes[pos+10] = 24.0*frobenius(energy[cyc][op].ep,group.chainL)
    if cyc < 2:
      var rotated {.noinit.}: RCubic
      for op in 0..<nobs+2:
        for i in 0..3:
          for j in 0..3:
            for k in 0..3: rotated[i][j][k] = vertices[op][k][i][j]
        for i in 0..3:
          for j in 0..3:
            for k in 0..3: vertices[op][i][j][k] = rotated[i][j][k]

proc rateMin(a, b: float64): float64 {.importc: "fmin", header: "<math.h>".}
proc rateMax(a, b: float64): float64 {.importc: "fmax", header: "<math.h>".}

proc meanExp(x: float64): float64 {.hippoDeviceInline.} =
  if x == 0.0: 1.0 else: -residualExpm1(-x)/x

proc first(a, b, t: float64): float64 {.hippoDeviceInline.} =
  t*residualExp(-rateMin(a,b)*t)*meanExp(residualAbs(a-b)*t)

proc second(a, b, c, t: float64): float64 {.hippoDeviceInline.} =
  let lo = rateMin(a,rateMin(b,c))
  let hi = rateMax(a,rateMax(b,c))
  let mid = rateMax(rateMin(a,b),rateMin(rateMax(a,b),c))
  let x = (mid-lo)*t
  let y = (hi-lo)*t
  var value = 0.5
  if y >= 0.5:
    value = (meanExp(x)-residualExp(-x)*meanExp(y-x))/y
  else:
    var power = 1.0
    var homogeneous = 1.0
    var coefficient = 0.5
    for degree in 1..14:
      power = power*y
      homogeneous = x*homogeneous+power
      coefficient = coefficient/(-float64(degree+2))
      value = value+coefficient*homogeneous
  t*t*residualExp(-lo*t)*value

{.pop.}
