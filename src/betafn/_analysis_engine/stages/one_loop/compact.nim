## Fixed binary64 compact kernels. The caller retains certified line selection,
## normalized positive sea weights, and Sobol stream labels.
import std/math

type
  Doubles = ptr UncheckedArray[float64]
  Ints = ptr UncheckedArray[int32]
  AxisValues = array[4, float64]
  Polynomial = array[6, float64]

proc log1p(x: float64): float64 {.importc, header: "<math.h>".}
# Array bounds in mark are fixed at compile time. The outer ABI validates
# the dynamic axis and line dimensions before entering the mode loop.
{.push boundChecks: off, overflowChecks: off.}
type ProjectedFrame = object
  x, inverse, weights: AxisValues
  mean, norm: float64

proc frame(u: AxisValues; rate, gauge: float64): ProjectedFrame {.inline.} =
  for j in 0..<4:
    result.x[j] = u[j]/rate
    result.mean += result.x[j]*u[j]
  for j in 0..<4:
    result.inverse[j] = 1/(1-gauge*(u[j]+result.mean))
    result.weights[j] = result.x[j]*result.inverse[j]
    result.norm += result.weights[j]

proc mark(u: AxisValues; f: ProjectedFrame; clover: bool): tuple[linear, quartic: float64] {.inline.} =
  var marked, first, second = 0.0
  for j in 0..<4:
    let diagonal = f.inverse[j]*(1-f.weights[j]/f.norm)
    result.linear += (u[j]+f.mean)*diagonal
    if clover:
      marked += u[j]*diagonal
      first += f.weights[j]*u[j]
      second += f.weights[j]*(u[j]*u[j])
  result.quartic = f.mean*marked-second+first*first/f.norm

proc mark(u: AxisValues; gauge: float64; clover: bool): tuple[linear, quartic: float64] {.inline.} =
  mark(u, frame(u, u[0]+u[1]+u[2]+u[3], gauge), clover)

proc fv_compact_soft_amplitudes*(rows, count, clover: cint; shifts, factors, quartic,
                               values, rates: Doubles; gauge: float64): cint
 =
  for i in 0..<int(rows):
    var u: AxisValues
    var rate = 0.0
    for j in 0..<4:
      let sine = sin(shifts[4*i+j]/2)
      u[j] = 4*(sine*sine)
      rate += u[j]
    if rate == 0: return 1
    let marks = mark(u, frame(u, rate, gauge), clover != 0)
    rates[i] = rate
    for j in 0..<int(count):
      values[i*int(count)+j] = factors[j]*marks.linear+quartic[j]*marks.quartic
  0

proc fv_compact_soft_origin_jets*(rows, nt, clover: cint; directions, times, output: Doubles;
                                gauge, energy: float64): cint =
  # Along p = v*direction write delta=v^2, u/delta=a+b*delta+c*delta^2.
  # Expand the same projected inverse and centered mark as at nonzero momentum.
  for row in 0..<int(rows):
    var a, b, x, dx, v, dv: AxisValues
    var rate, rate1, rate2 = 0.0
    for j in 0..<4:
      let h = directions[4*row+j]
      a[j] = h*h
      b[j] = -a[j]*a[j]/12
      rate += a[j]
      rate1 += b[j]
      rate2 += a[j]*a[j]*a[j]/360
    if rate == 0: return 1
    var mean, mean1 = 0.0
    for j in 0..<4:
      x[j] = a[j]/rate
      dx[j] = (b[j]-x[j]*rate1)/rate
      mean += a[j]*x[j]
      mean1 += dx[j]*a[j]+x[j]*b[j]
    var norm1, norm2, log2, log4 = 0.0
    for j in 0..<4:
      v[j] = a[j]+mean
      dv[j] = b[j]+mean1
      let d = gauge*v[j]
      norm1 += x[j]*d
      norm2 += x[j]*(gauge*dv[j]+d*d)+dx[j]*d
      log2 += d
      log4 += gauge*dv[j]+d*d/2
    let stride = int(nt)+1
    let start = 2*row*stride
    output[start] = -2*rate1/rate+log2-norm1
    output[start+stride] = -2*rate2/rate+(rate1/rate)^2+log4-norm2+norm1*norm1/2
    var linear2, linear4, marked, second = 0.0
    for j in 0..<4:
      let d = gauge*v[j]
      let transverse = 1-x[j]
      linear2 += v[j]*transverse
      linear4 += dv[j]*transverse+v[j]*(d*transverse-dx[j]-x[j]*(d-norm1))
      marked += transverse*a[j]
      second += x[j]*a[j]*a[j]
    let factor = gauge-(if clover != 0: 0.25 else: energy)
    let mark2 = factor*linear2
    var mark4 = factor*linear4
    if clover != 0: mark4 += (mean*marked-second+mean*mean)/16
    for t in 0..<int(nt):
      let age = rate*times[t]
      output[start+1+t] = mark2-6*age
      output[start+stride+1+t] = mark4-2*age*mark2+6*(age*age-rate1*times[t])
  0

proc fv_compact_diagonal_symbols*(rows, clover, centered: cint; momentum, output: Doubles;
                                gauge, energy: float64): cint =
  for i in 0..<int(rows):
    var u: AxisValues
    var rate = 0.0
    for j in 0..<4:
      let h = 2*sin(momentum[4*i+j]/2)
      u[j] = h*h
      rate += u[j]
    if rate == 0: return 1
    let f = frame(u, rate, gauge)
    let inv = f.inverse
    output[3*i] = ln(inv[0]*inv[1]*inv[2]*inv[3]/f.norm)-2*ln(rate)
    var trace = 0.0
    if centered != 0:
      let marks = mark(u, f, clover != 0)
      if clover != 0:
        trace = (gauge-0.25)*marks.linear+marks.quartic/16
      else:
        trace = (gauge-energy)*marks.linear
    elif clover != 0:
      # The full clover trace can approach zero near a lattice corner.
      var m: AxisValues
      var average, overlap = 0.0
      for j in 0..<4:
        m[j] = 1-u[j]/4
        average += f.x[j]*m[j]
        overlap += m[j]*f.weights[j]
      for j in 0..<4:
        trace += m[j]*inv[j]*(average-f.weights[j]*average/f.norm-m[j]*f.x[j])
      trace += overlap*overlap/f.norm
    elif gauge == energy:
      trace = 3
    else:
      for j in 0..<4:
        trace += (1-energy*(u[j]+f.mean))*inv[j]*(1-f.weights[j]/f.norm)
    output[3*i+1] = trace
    output[3*i+2] = rate
  0

proc fv_compact_line_marks*(axis, n, lines, first, count, clover: cint,
                          lengths, indices: Ints; old, shifted, factors, quartic,
                          before, change: Doubles; gauge: float64): cint
 =
  if axis < 0 or axis >= 4 or n <= 0 or n != lengths[axis] or lines < 0 or count < 0:
    return -1
  var off: array[4, int]
  for j in 1..<4: off[j] = off[j-1]+int(lengths[j-1])
  var refmark = newSeq[tuple[linear, quartic: float64]](int(n div 2+1))
  var u: AxisValues
  for line in 0..<int(lines):
    for j in 0..<4:
      if j != int(axis):
        let i = off[j]+int(indices[4*line+j])
        u[j] = if j < int(axis): shifted[i] else: old[i]
    for k in 0..<int(n):
      if first == 0 and line == 0 and k == 0:
        for op in 0..<int(count):
          let at = (line*int(count)+op)*int(n)
          before[at] = 0.0
          change[at] = 0.0
        continue
      u[axis] = shifted[off[axis]+k]
      let newMark = mark(u, gauge, clover != 0)
      if k <= int(n div 2):
        u[axis] = old[off[axis]+k]
        refmark[k] = mark(u, gauge, clover != 0)
      let reference = refmark[min(k, int(n)-k)]
      for op in 0..<int(count):
        let at = (line*int(count)+op)*int(n)+k
        before[at] = 3+factors[op]*reference.linear+quartic[op]*reference.quartic
        change[at] = factors[op]*(newMark.linear-reference.linear)+
                     quartic[op]*(newMark.quartic-reference.quartic)
  0

{.pop.}

proc coefficients(a,b,c,r: float64): Polynomial {.inline.} =
  let s = a+b+c
  let q = s+r*(a*a+b*b+c*c)
  let h = 1+r*s
  let e2 = a*b+b*c+c*a
  let e3 = a*b*c
  let r2 = r*r
  let r3 = r2*r
  [h*q*q+3*r2*e3*q,
   r*q*q+2*h*q+3*r2*(e3+e2*q)+4*r3*s*e3,
   h*(1+2*r*q)+2*r*q+3*r2*(e3*r+e2)+4*r3*e3,
   2*r*h+r*(1+2*r*q)+3*r3*e2,
   r2*(h+2), r3]

proc ratio(p: Polynomial; x, delta: float64): float64 {.inline.} =
  var value = p[5]
  var divided = 0.0
  for j in countdown(4,0):
    divided = divided*(x+delta)+value
    value = value*x+p[j]
  log1p(delta*divided/value)

proc doubleAxis(p: Polynomial): Polynomial {.inline.} =
  let a=p[0]; let b=p[1]; let c=p[2]; let d=p[3]; let e=p[4]; let f=p[5]
  let tail3=d+4*(e+4*f)
  let tail2=c+4*tail3
  let tail1=b+4*tail2
  result = [a*(a+4*tail1), b*tail1-2*a*(c+6*d+32*e+160*f),
    c*tail2-2*b*(d+6*e+32*f)+2*a*(e+10*f), d*tail3-2*c*(e+6*f)+2*b*f,
    e*(e+4*f)-2*d*f, f*f]
  var scale = 0.0
  for x in result: scale = max(scale, abs(x))
  let inverse = 1/scale
  for x in result.mitems: x *= inverse

proc axialLine(a,b,c,r: float64; extent: int; angle: float64; primed: bool): float64 =
  var p = coefficients(a,b,c,r)
  var n = extent
  while n mod 2 == 0:
    if primed:
      let sine = sin(angle/(2*float64(n)))
      result -= ratio(p, 4, -4*sine*sine)
    p = doubleAxis(p)
    n = n div 2
  let halfShift = angle/(2*float64(n))
  let s = sin(halfShift)
  let centerShift = 4*s*s
  if not primed: result -= ratio(p, 0, centerShift)
  for j in 1..n div 2:
    let phase = 2*PI*float64(j)/float64(n)
    let sine = sin(phase/2)
    let base = 4*sine*sine
    let center = centerShift*cos(phase)
    let split = 2*sin(2*halfShift)*sin(phase)
    var value = p[5]
    var even, odd = 0.0
    for power in countdown(4,0):
      let nextEven = (base+center)*even+split*odd+center*value
      odd = (base+center)*odd+split*even+split*value
      even = nextEven
      value = value*base+p[power]
    even /= value
    odd /= value
    result -= log1p(2*even+even*even-odd*odd)

proc fv_compact_axis_log*(axis, rays, lines: cint; lengths, indices: Ints;
                        old, shifted, angles, output: Doubles; rectangle: float64): cint
 =
  var off: array[4, int]
  for j in 1..<4: off[j] = off[j-1]+int(lengths[j-1])
  let stride = off[3]+int(lengths[3])
  for row in 0..<int(rays):
    if angles[row] == 0: continue
    var total, compensation = 0.0
    for k in 0..<int(lines):
      var u: array[3, float64]
      var t = 0
      var multiplicity = 1
      for j in 0..<4:
        if j == int(axis): continue
        let i = int(indices[4*k+j])
        u[t] = if j < int(axis): shifted[row*stride+off[j]+i] else: old[off[j]+i]
        inc t
        if j > int(axis) and i != 0 and 2*i != lengths[j]: multiplicity *= 2
      let value = axialLine(u[0],u[1],u[2],rectangle,int(lengths[axis]),angles[row],k==0)
      let term = float64(multiplicity)*value-compensation
      let updated = total+term
      compensation = (updated-total)-term
      total = updated
    output[row] += total
  0

proc tangent(m, n, period: AxisValues; aspect: float64): float64 =
  result = Inf
  for j in 0..<4:
    if m[j] != 0: result = min(result, period[j]/(2*abs(m[j])))
    let x = n[j]*aspect
    if x != 0: result = min(result, period[j]/(2*abs(x)))
  for sign in [1.0,-1.0]:
    var u: AxisValues
    var norm = 0.0
    for j in 0..<4:
      let q = m[j]+sign*n[j]*aspect/2
      u[j] = abs(q)*period[j]
      norm += q*q
    let a = max(norm-aspect*aspect,0.0)
    for image in 1..15:
      var d, image2 = 0.0
      for j in 0..<4:
        if (image and (1 shl j)) != 0:
          d += u[j]
          image2 += period[j]*period[j]
      let discr = d*d-a*image2
      if discr > 0:
        let denom = d+sqrt(discr)
        if denom > 0: result = min(result,image2/denom)

proc fv_compact_ray_geometry*(rows, order: cint; m, n, eta, period, nodes, weights, logWeights,
                             x, t, rx, rt, radius, output: Doubles): cint
 =
  var p: AxisValues
  for j in 0..<4: p[j] = period[j]
  for i in 0..<int(rows):
    var a, b: AxisValues
    var plus, minus = 0.0
    let u = eta[i]
    let g = 1/sqrt(2/3+u*u/2)
    for j in 0..<4:
      a[j] = m[4*i+j]
      b[j] = n[4*i+j]
      let r = u*b[j]/2
      plus += (a[j]+r)*(a[j]+r)
      minus += (a[j]-r)*(a[j]-r)
      x[4*i+j] = 2*r*g
      t[4*i+j] = a[j]*g
    let cap = tangent(a,b,p,u)/g
    let cap2 = cap*cap
    let cap4 = cap2*cap2
    let s = 1/g
    let sc = (s*s)*(s*s)/((plus*minus)*(plus*minus))
    let lg = ln(cap)
    let part = i*(6+2*int(order))
    output[part] = -sc/(4*cap4)
    output[part+1] = -sc/(2*cap2)
    output[part+2] = sc*lg
    output[part+3] = output[part]*(lg+0.25)
    output[part+4] = output[part+1]*(lg+0.5)
    output[part+5] = sc*lg*lg/2
    for j in 0..<int(order):
      let pos = i*int(order)+j
      let w = nodes[j]
      let r = cap*sqrt(w)
      radius[pos] = r
      for k in 0..<4:
        rx[4*pos+k] = x[4*i+k]*r
        rt[4*pos+k] = t[4*i+k]*r
      let base = sc/(2*cap4)/(w*w*w)
      output[part+6+j] = base*weights[j]
      output[part+6+int(order)+j] = base*(logWeights[j]/2+weights[j]*lg)
  0

proc fv_compact_radial_reduce*(rows, order, cols: cint; geometry, radius, values, jets, a, loga: Doubles): cint
 =
  for i in 0..<int(rows):
    let g = i*(6+2*int(order))
    for k in 0..<int(cols):
      let j = i*3*int(cols)+k
      let b0=jets[j]; let b1=jets[j+int(cols)]; let b2=jets[j+2*int(cols)]
      var f, l = 0.0
      for q in 0..<int(order):
        let pos = i*int(order)+q
        let r2 = radius[pos]*radius[pos]
        let res = values[pos*int(cols)+k]-b0-r2*(b1+r2*b2)
        f += geometry[g+6+q]*res
        l += geometry[g+6+int(order)+q]*res
      a[i*int(cols)+k] = f+(geometry[g]*b0+geometry[g+1]*b1+geometry[g+2]*b2)
      loga[i*int(cols)+k] = l+(geometry[g+3]*b0+geometry[g+4]*b1+geometry[g+5]*b2)
  0

# For each radius, combine the partition and energy projections before
# taking the sharp-limit difference. The coincident ray is a shared source
# in the two pieces of the normal contribution.
proc fv_compact_sample*(rows, order, cols: cint; scale, k: float64;
                       z, a, a0, j0, h, h0, jh0, errors, errors0,
                       values, bounds: Doubles): cint =
  let width = int(cols)
  for i in 0..<int(rows):
    let normal = 0.5/z[i]
    for c in 0..<width:
      let at = i*width+c
      let dst = 2*i*width+c
      values[dst] = scale*((a[at]-a0[at])*normal+k*a0[at]+j0[at])
      values[dst+width] = -scale*a0[at]/2
      var angular, shared, linear = 0.0
      for q in 0..<int(order):
        let p = i*int(order)+q
        angular += abs(h[p]*normal)*errors[p*width+c]
        shared += abs(h0[p]*(k-normal)+jh0[p])*errors0[p*width+c]
        linear += abs(h0[p])/2*errors0[p*width+c]
      bounds[dst] = scale*(angular+shared)
      bounds[dst+width] = scale*linear
  0
