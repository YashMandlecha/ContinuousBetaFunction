## Finite gauge center coefficients for the periodic rectangular lattice.
import std/[math, complex]

type
  D = ptr UncheckedArray[float64]
  Z = ptr UncheckedArray[Complex64]
  Taylor = array[5, float64]

proc frexp(x: float64; exponent: ptr cint): float64 {.importc, header: "<math.h>", noSideEffect.}
proc ldexp(x: float64; exponent: cint): float64 {.importc, header: "<math.h>", noSideEffect.}

proc plus(a, b: Taylor): Taylor {.inline.} =
  for j in 0 .. 4: result[j] = a[j] + b[j]

proc scale(a: Taylor; b: float64): Taylor {.inline.} =
  for j in 0 .. 4: result[j] = a[j] * b

proc mul(a, b: Taylor): Taylor {.inline.} =
  result[0] = a[0]*b[0]
  result[1] = a[0]*b[1] + a[1]*b[0]
  result[2] = a[0]*b[2] + a[1]*b[1] + a[2]*b[0]
  result[3] = a[0]*b[3] + a[1]*b[2] + a[2]*b[1] + a[3]*b[0]
  result[4] = a[0]*b[4] + a[1]*b[3] + a[2]*b[2] + a[3]*b[1] + a[4]*b[0]

proc inverse(a: Taylor): Taylor {.inline.} =
  let v = 1 / a[0]
  let b = -v*a[1]*v
  let c = -v*(a[1]*b+a[2]*v)
  let d = -v*(a[1]*c+a[2]*b+a[3]*v)
  result = [v,b,c,d,-v*(a[1]*d+a[2]*c+a[3]*b+a[4]*v)]

proc logEven(a: Taylor): array[2, float64] {.inline.} =
  let b = a[1]/a[0]
  let c = a[2]/a[0]
  let d = a[3]/a[0]
  let e = a[4]/a[0]
  result = [c-b*b/2, e-b*d-c*c/2+b*b*c-b*b*b*b/4]

proc hardMode(q, direction: D; row: int; gauge, observable: float64; clover: bool;
              norm, energy: var Taylor): array[2, float64] {.inline.} =
  const one: Taylor = [1.0,0.0,0.0,0.0,0.0]
  var u, fraction, diagonalInv: array[4, Taylor]
  var square, k, average, overlap: Taylor
  norm = default(Taylor)
  for j in 0 .. 3:
    let p = q[4*row+j]
    let v = direction[j]
    let sn = sin(p)
    let cs = cos(p)
    let half = 2*sin(p/2)
    u[j] = [half*half, 2*sn*v, cs*v*v, -sn*v*v*v/3, -cs*v*v*v*v/12]
    norm = plus(norm, u[j])
    square = plus(square, mul(u[j],u[j]))
  let reciprocal = inverse(norm)
  let offset = mul(square,reciprocal)
  let logNorm = logEven(norm)
  var l2 = 2*logNorm[0]
  var l4 = 2*logNorm[1]
  for j in 0 .. 3:
    fraction[j] = mul(u[j],reciprocal)
    let b = plus(one,scale(plus(u[j],offset),-gauge))
    diagonalInv[j] = inverse(b)
    let logs = logEven(b)
    l2 += logs[0]
    l4 += logs[1]
    let xd = mul(fraction[j],diagonalInv[j])
    k = plus(k,xd)
    if clover:
      let m = scale(u[j],-0.25)
      average = plus(average,mul(fraction[j],m))
      overlap = plus(overlap,mul(xd,m))
  let logs = logEven(k)
  result = [l2+logs[0],l4+logs[1]]
  let kinv = inverse(k)
  # Separate the three exactly transverse polarizations before taking
  # background coefficients. Every remaining mark carries at least one
  # factor of u: expanding the unit trace numerically loses digits at soft q.
  energy = [3.0,0.0,0.0,0.0,0.0]
  for j in 0 .. 3:
    let reduced = plus(one,scale(mul(mul(fraction[j],diagonalInv[j]),kinv),-1.0))
    let prop = mul(diagonalInv[j],reduced)
    let h = plus(u[j],offset)
    if clover:
      let delta = scale(u[j],-0.25)
      let mark = plus(scale(h,gauge),plus(average,plus(delta,mul(average,delta))))
      energy = plus(energy,mul(mark,prop))
      energy = plus(energy,scale(mul(mul(fraction[j],diagonalInv[j]),mul(delta,delta)),-1.0))
    else:
      energy = plus(energy,scale(mul(h,prop),gauge-observable))
  if clover: energy = plus(energy,mul(mul(overlap,overlap),kinv))

proc accumulateRate(norm, energy: Taylor; weight: float64; minimum, count: int;
                    moments, envelope: D): bool {.inline.} =
  let heat = 2*norm[0]
  var exponent: cint
  let mantissa = frexp(heat,addr exponent)
  let sub = min(31,int((2*mantissa-1)*32))
  let bin = (int(exponent)-1-minimum)*32+sub
  if bin < 0 or bin >= count: return false
  let anchor = ldexp(1+float64(sub)/32,exponent-1)
  let relative = (heat-anchor)/anchor
  let a = norm[1]
  let b = norm[2]
  let c = norm[3]
  let d = norm[4]
  let e0 = energy[0]
  let e1 = energy[1]
  let e2 = energy[2]
  let e3 = energy[3]
  let e4 = energy[4]
  let amplitudes = [e2,-2*(a*e1+b*e0),2*a*a*e0,
                    e4,-2*(a*e3+b*e2+c*e1+d*e0),
                    4*(a*a*e2/2+a*b*e1+(a*c+b*b/2)*e0),
                    -8*(a*a*a*e1/6+a*a*b*e0/2),2*a*a*a*a*e0/3]
  for j in 0 .. 7: envelope[bin*8+j] += weight*abs(amplitudes[j])
  var scaled = weight
  for k in 0 .. 16:
    for j in 0 .. 7: moments[(bin*17+k)*8+j] += scaled*amplitudes[j]
    scaled *= relative
  result = true

proc fv_center_hard*(points, direction, weights: D; n: int; gauge, observable: float64;
                     clover: cint; times: D; nt, minimum, bins: int;
                     logs, energies, moments, envelope: D): cint =
  var w2, w4: float64
  for row in 0 ..< n:
    var norm, energy: Taylor
    let log = hardMode(points,direction,row,gauge,observable,clover!=0,norm,energy)
    if not (norm[0] > 0): return 1
    let weight = weights[row]
    w2 += weight*log[0]
    w4 += weight*log[1]
    if bins>0:
      if not accumulateRate(norm,energy,weight,minimum,bins,moments,envelope): return 1
    else:
      for i in 0 ..< nt:
        let a = -2*times[i]
        let b = a*norm[1]
        let c = a*norm[2]
        let d = a*norm[3]
        let e = a*norm[4]
        let heat2 = c+b*b/2
        let heat3 = d+b*c+b*b*b/6
        let heat4 = e+b*d+c*c/2+b*b*c/2+b*b*b*b/24
        let factor = weight*exp(a*norm[0])
        energies[2*i] += factor*(energy[2]+b*energy[1]+heat2*energy[0])
        energies[2*i+1] += factor*(energy[4]+b*energy[3]+heat2*energy[2]+heat3*energy[1]+heat4*energy[0])
  logs[0] = -w2
  logs[1] = -w4

proc fv_center_axis_mean*(points: D; n: int; gauge: float64; dest: D) =
  for row in 0 ..< n:
    var h,x,d,w: array[4,float64]
    var norm,square: float64
    for j in 0 .. 3:
      h[j] = 2*sin(points[4*row+j]/2)
      x[j] = h[j]*h[j]
      norm += x[j]
      square += x[j]*x[j]
    var total: float64
    for j in 0 .. 3:
      d[j] = 1/(1-gauge*(x[j]+square/norm))
      w[j] = d[j]*x[j]
      total += w[j]
    var cov,cov2: array[4,array[4,float64]]
    var tr: float64
    for i in 0 .. 3:
      for j in 0 .. 3:
        if i==j:
          cov[i][i] = d[i]*(w[(i+3) mod 4]+w[(i+2) mod 4]+w[(i+1) mod 4])/(total*norm)
          tr += cov[i][i]
        else:
          cov[i][j] = -d[i]*h[i]*d[j]*h[j]/(total*norm)
    for i in 0 .. 3:
      for k in 0 .. 3:
        for j in 0 .. 3: cov2[i][j] += cov[i][k]*cov[k][j]
    let cosine = cos(points[4*row]/2)
    let c2 = cosine*cosine
    let rate1 = 2*h[0]*cosine
    var derivative, mixed: float64
    for j in 0 .. 3:
      var diag = rate1*(1-gauge*(2*x[0]+x[j]))
      if j==0: diag -= gauge*norm*rate1
      derivative += cov2[j][j]*diag
      mixed += cov2[0][j]*x[j]*h[j]
    derivative += 2*gauge*cosine*mixed
    let source = (2*c2-x[0]/2)*tr-(2*c2+norm/3)*cov[0][0]-rate1*derivative
    dest[4*row] = norm
    dest[4*row+1] = 3*rate1*rate1*tr
    dest[4*row+2] = 3*c2*norm*cov[0][0]
    dest[4*row+3] = 3*source

proc fv_center_poly_product*(left,right,dest: Z; leftDegree,rightDegree,degree,count,size: int)
 =
  let width = count*size*size
  for q in 0 ..< degree:
    for t in max(0,q-rightDegree+1) .. min(q,leftDegree-1):
      for p in 0 ..< count:
        let l0 = t*width+p*size*size
        let r0 = (q-t)*width+p*size*size
        let o0 = q*width+p*size*size
        for i in 0 ..< size:
          for k in 0 ..< size:
            let a = left[l0+i*size+k]
            for j in 0 ..< size:
              dest[o0+i*size+j] += a*right[r0+k*size+j]

when defined(gfrgHip):
  proc centerHardJets(n: cint; p, direction, weights: D; gauge, observable: float64;
                      clover: cint; output: D): cint {.importc,cdecl.}

  proc centerDirect(n: cint; p, direction, weights: D; gauge, observable: float64;
                    clover, nt: cint; times, logs, energies: D): cint {.importc,cdecl.}

  proc fv_center_hard_gpu*(p, direction, weights: D; n: int; gauge, observable: float64;
                           clover: cint; times: D; nt, minimum, bins: int;
                           logs, energies, moments, envelope, rows: D): cint =
    # Reduce in the same orbit order as the host formula. This avoids
    # unordered atomics on the signed moments and preserves the absolute envelope.
    if n<=0 or n>high(cint) or nt>=high(cint) or bins<0: return -1
    if bins==0:
      return centerDirect(cint(n),p,direction,weights,gauge,observable,clover,cint(nt),times,logs,energies)
    result = centerHardJets(cint(n),p,direction,weights,gauge,observable,clover,rows)
    if result!=0: return
    logs[0] = 0
    logs[1] = 0
    for row in 0..<n:
      let i = row*11
      var exponent: cint
      let mantissa = frexp(rows[i],addr exponent)
      let sub = min(31,int((2*mantissa-1)*32))
      let bin = (int(exponent)-1-minimum)*32+sub
      if bin<0 or bin>=bins: return -1
      let anchor = ldexp(1+float64(sub)/32,exponent-1)
      let relative = (rows[i]-anchor)/anchor
      logs[0] += rows[i+1]
      logs[1] += rows[i+2]
      for j in 0..7: envelope[bin*8+j] += abs(rows[i+3+j])
      var power = 1.0
      for k in 0..16:
        for j in 0..7: moments[(bin*17+k)*8+j] += power*rows[i+3+j]
        power *= relative

type
  EvenHeat = array[3,float64]  # coefficients of shifts of degrees 0, 2, 4
  HeatNode = object
    rate, sine, cosine, multiplicity: float64

proc heatProduct(a,b: EvenHeat): EvenHeat {.inline.} =
  [a[0]*b[0], a[0]*b[1]+a[1]*b[0], a[0]*b[2]+a[1]*b[1]+a[2]*b[0]]

proc fv_center_matched_heat*(extents: ptr UncheckedArray[int64]; times: D; nt: int;
                             output: D) =
  ## When the observable equals the gauge action, the transverse trace is
  ## three at every shifted momentum. The primed finite heat sum separates
  ## into one-axis factors, using the same fixed omitted mode for every shift.
  var nodes: array[4,seq[HeatNode]]
  var owner: array[4,int]
  for axis in 0..3:
    let n = int(extents[axis])
    owner[axis] = axis
    for other in 0..<axis:
      if extents[other]==extents[axis]:
        owner[axis] = other
        break
    if owner[axis] != axis: continue
    nodes[axis] = newSeq[HeatNode](n div 2)
    for j in 1..n div 2:
      let p = 2*PI*float64(j)/float64(n)
      let half = sin(p/2)
      nodes[axis][j-1] = HeatNode(rate: 8*half*half, sine: sin(p), cosine: cos(p),
                                   multiplicity: (if 2*j == n: 1.0 else: 2.0))
  const masks = [1,2,4,8,3,5,9,6,10,12]  # e_i then e_i+e_j in lexicographic order
  for it in 0..<nt:
    let t = times[it]
    let x = 4*t
    let origin: EvenHeat = [1.0, -x/2, x/24+x*x/8]
    var away: array[4,EvenHeat]
    for axis in 0..3:
      if owner[axis] != axis: continue
      var compensation: EvenHeat
      for node in nodes[axis]:
        let heat = node.multiplicity*exp(-t*node.rate)
        let b = -x*node.sine
        let c = -x*node.cosine/2
        let b2 = b*b
        let q2 = c+b2/2
        let q4 = -c/12-b2/6+c*c/2+b2*c/2+b2*b2/24
        let terms: EvenHeat = [heat,heat*q2,heat*q4]
        for k in 0..2:
          let y = terms[k]-compensation[k]
          let value = away[axis][k]+y
          compensation[k] = (value-away[axis][k])-y
          away[axis][k] = value
    for direction,mask in masks:
      var zero: EvenHeat = [1.0,0.0,0.0]
      var primed: EvenHeat
      for axis in 0..3:
        var z = origin
        var r = away[owner[axis]]
        if (mask and (1 shl axis)) == 0:
          z[1] = 0
          z[2] = 0
          r[1] = 0
          r[2] = 0
        let all: EvenHeat = [z[0]+r[0],z[1]+r[1],z[2]+r[2]]
        let keep = heatProduct(primed,all)
        let enter = heatProduct(zero,r)
        for k in 0..2: primed[k] = keep[k]+enter[k]
        zero = heatProduct(zero,z)
      output[(2*direction)*nt+it] = 3*primed[1]
      output[(2*direction+1)*nt+it] = 3*primed[2]
