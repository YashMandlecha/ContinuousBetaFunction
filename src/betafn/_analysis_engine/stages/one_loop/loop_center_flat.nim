## Commuting center Hessian for independent rectangular actions and flow.
## A commuting background shifts every charged momentum by d * epsilon.
## Expand the shifted plane square and fix its longitudinal mode by h h^T.
## The SU(3) weights follow A/GENERAL_COEFFICIENTS.md.
import std/[complex, math, tables]
import loop_center_evolution, loop_center_wilson
when defined(gfrgHip):
  import loop_center_rectangular_gpu

type
  Reals = ptr UncheckedArray[float64]
  Jet* = array[5, float64]
  Matrix* = array[4, array[4, float64]]
  Kernel* = array[5, Matrix]
  ComplexBuffer = ptr UncheckedArray[Complex64]

func product*(a, b: Jet): Jet =
  for i in 0..4:
    for j in 0..i: result[i] += a[j]*b[i-j]

func shifted(point, direction: array[4, float64]): array[4, Jet] =
  for i, p in point:
    let h = 2*sin(p/2)
    let first = cos(p/2)*direction[i]
    let d2 = direction[i]*direction[i]
    result[i] = [h, first, -h*d2/8, -first*d2/24, h*d2*d2/384]

func symbol*(h: array[4, Jet]; coefficient: float64; clover: bool;
    square: array[4, Jet]; weightShift = 0): Kernel =
  for i in 0..2:
    for j in i+1..3:
      var weight: Jet
      if clover:
        var left, right: Jet
        for k in weightShift..4:
          left[k] = -square[i][k-weightShift]/4
          right[k] = -square[j][k-weightShift]/4
        left[0] += 1
        right[0] += 1
        weight = product(left,right)
      else:
        for k in weightShift..4:
          weight[k] = -coefficient*(square[i][k-weightShift]+square[j][k-weightShift])
        weight[0] += 1
      let a = product(weight,square[j])
      let b = product(weight,square[i])
      let cross = product(weight,product(h[i],h[j]))
      for k in 0..4:
        result[k][i][i] += a[k]
        result[k][j][j] += b[k]
        result[k][i][j] -= cross[k]
        result[k][j][i] -= cross[k]

proc coerciveInverse(a: Matrix; inverse: var Matrix): bool =
  # Factor the real positive definite, longitudinally lifted gauge kernel.
  var lower: Matrix
  for i in 0..3:
    for j in 0..i:
      var entry = a[i][j]
      for k in 0..<j: entry -= lower[i][k]*lower[j][k]
      if j == i:
        if not (entry > 0 and entry < Inf): return false
        lower[i][j] = sqrt(entry)
      else:
        lower[i][j] = entry/lower[j][j]
  for column in 0..3:
    var forward, backward: array[4, float64]
    for i in 0..3:
      var entry = float64(ord(i == column))
      for k in 0..<i: entry -= lower[i][k]*forward[k]
      forward[i] = entry/lower[i][i]
    for i in countdown(3,0):
      var entry = forward[i]
      for k in i+1..3: entry -= lower[k][i]*backward[k]
      backward[i] = entry/lower[i][i]
      inverse[i][column] = backward[i]
  true

func inverseJets*(k: Kernel; inverse: var Kernel): bool =
  if not coerciveInverse(k[0], inverse[0]): return false
  for n in 1..4:
    var sum: Matrix
    for degree in 1..n:
      for i in 0..3:
        for j in 0..3:
          for b in 0..3: sum[i][j] += k[degree][i][b]*inverse[n-degree][b][j]
    for i in 0..3:
      for j in 0..3:
        for b in 0..3: inverse[n][i][j] -= inverse[0][i][b]*sum[b][j]
  true

func logGrade*(k, inverse: Kernel; degree: int): float64 =
  for a in 1..degree:
    var trace = 0.0
    for i in 0..3:
      for j in 0..3: trace += inverse[degree-a][i][j]*k[a][j][i]
    result += float64(a)*trace
  result /= float64(degree)

template realData(v: untyped): Reals = cast[Reals](unsafeAddr v[0])
template complexData(v: untyped): ComplexBuffer = cast[ComplexBuffer](unsafeAddr v[0])

proc computeFlat(points: openArray[array[4,float64]]; weights, times: Reals;
    nt: cint; gauge, flow, observable: float64; clover: bool;
    direction: array[4,float64]; degree: cint; logWeight, energies: Reals; useGpu = false): cint =
  if points.len < 1 or nt < 1 or degree < 1: return 1
  let rows = points.len
  var covariance, generator, slope, energy = newSeq[Complex64](5*rows*16)
  var logSum: array[2,float64]
  for row, p in points:
    let h = shifted(p, direction)
    var square: array[4, Jet]
    var norm: Jet
    for i in 0..3:
      square[i] = product(h[i],h[i])
      for k in 0..4: norm[k] += square[i][k]
    if not (norm[0] > 0 and norm[0] < Inf): return 1
    var gaugeKernel = symbol(h,gauge,false,square)
    var flowKernel = symbol(h,flow,false,square)
    let mark = symbol(h,observable,clover,square)
    for i in 0..3:
      for j in 0..3:
        let lift = product(h[i],h[j])
        for k in 0..4:
          gaugeKernel[k][i][j] += lift[k]
          flowKernel[k][i][j] += lift[k]
    var inverse: Kernel
    if not inverseJets(gaugeKernel, inverse): return 2
    let a = norm[1]/norm[0]
    let b = norm[2]/norm[0]
    let c = norm[3]/norm[0]
    let d = norm[4]/norm[0]
    logSum[0] += weights[row]*(logGrade(gaugeKernel,inverse,2)-2*(b-a*a/2))
    logSum[1] += weights[row]*(logGrade(gaugeKernel,inverse,4)-2*(d-a*c-b*b/2+a*a*b-a^4/4))
    for k in 0..4:
      let base = (k*rows+row)*16
      for i in 0..3:
        for j in 0..3:
          covariance[base+4*i+j].re = inverse[k][i][j]
          generator[base+4*i+j].re = -flowKernel[k][i][j]
          energy[base+4*i+j].re = mark[k][i][j]
  let selected = [2.cint,4.cint]
  proc evolve(): cint =
    when defined(gfrgHip):
      if useGpu and degree == 24 and rows <= 64:
        return rectangularDevice(cint(rows),4,nt,2,complexData(covariance),
          complexData(generator),nil,complexData(energy),nil,times,weights,energies)
    fv_center_evolve(cint(rows),4,5,degree,nt,2,complexData(covariance),
      complexData(generator),complexData(slope),complexData(energy),nil,times,weights,
      cast[ptr UncheckedArray[cint]](unsafeAddr selected[0]),energies)
  let status = evolve()
  if status != 0: return status
  logWeight[0] = 1.5*logSum[0]
  logWeight[1] = (9.0/8)*logSum[1]
  for t in 0..<int(nt):
    energies[2*t] *= 1.5
    energies[2*t+1] *= 9.0/8
  0

proc rectangularFlat*(shape: ptr array[4,int64]; times: Reals; nt: cint;
    gauge,flow,observable: float64; clover,degree: cint; weight,energy: Reals;
    useGpu: bool): cint =
  if nt < 1 or degree < 1: return 1
  var extents: array[4,int]
  for a in 0..3:
    if shape[a] < 1: return 1
    extents[a] = int(shape[a])
  let width = 2*int(nt)
  var classes: Table[array[2,int],int]
  var blockLog: array[2,float64]
  var blockEnergy = newSeq[float64](width)
  for row, mask in centerDirections:
    var direction: array[4,float64]
    var key: array[2,int]
    var active, last: int
    for axis in 0..3:
      if ((mask shr axis) and 1) != 0:
        direction[axis] = 1
        key[active] = extents[axis]
        last = axis
        inc active
    if active == 2 and key[0] > key[1]: swap(key[0],key[1])
    if classes.hasKey(key):
      let previous = classes[key]
      for k in 0..1: weight[2*row+k] = weight[2*previous+k]
      for t in 0..<int(nt):
        for k in 0..1: energy[20*t+2*row+k] = energy[20*t+2*previous+k]
      continue
    classes[key] = row
    weight[2*row] = float64(active)/8
    weight[2*row+1] = float64(active)/1280
    for t in 0..<int(nt):
      for k in 0..1: energy[20*t+2*row+k] = 0
    for (points, counts) in orbitBlocks(extents,mask,64):
      for branch in 0..<active:
        direction[last] = if branch == 0: 1.0 else: -1.0
        let status = computeFlat(points,realData(counts),times,nt,gauge,flow,observable,
          clover != 0,direction,degree,realData(blockLog),realData(blockEnergy),useGpu)
        if status != 0: return status
        for k in 0..1: weight[2*row+k] += blockLog[k]/float64(active)
        for t in 0..<int(nt):
          for k in 0..1: energy[20*t+2*row+k] += blockEnergy[2*t+k]/float64(active)
  0

proc fv_loop_center_flat_rectangular*(shape: ptr array[4,int64]; times: Reals; nt: cint;
    gauge,flow,observable: float64; clover,degree: cint; weight,energy: Reals): cint
 =
  rectangularFlat(shape,times,nt,gauge,flow,observable,clover,degree,weight,energy,false)
