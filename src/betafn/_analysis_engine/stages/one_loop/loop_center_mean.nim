## Rectangular-flow induced-mean contraction in its free-flow eigenbasis.
## The divided heat primitive follows legacy/_center_coefficients.py.
import std/[complex, math]

type
  Doubles = ptr UncheckedArray[float64]
  ComplexBuffer = ptr UncheckedArray[Complex64]

proc expm1(x: float64): float64 {.importc, header: "<math.h>", noSideEffect.}

func primitive(rate, time: float64): float64 =
  let x = max(rate,0.0)*time
  if x == 0: time else: -time*expm1(-x)/x

func moment(power: int; x: float64): float64 =
  ## Integral of s^power exp(-xs) over [0,1]. Use the convergent series
  ## before forward incomplete-gamma recurrence is well conditioned.
  if x < 4:
    var term = 1/float64(power+1)
    result = term
    for k in 1..48:
      term *= (-x/float64(k))*(float64(power+k)/float64(power+k+1))
      result += term
  else:
    let endpoint = exp(-x)
    result = -expm1(-x)/x
    for j in 1..power: result = (float64(j)*result-endpoint)/x

func divided(first, second, time: float64): float64 =
  let gap = abs(second-first)
  let x = time*gap
  if x >= 0.01:
    return (primitive(min(first,second),time)-primitive(max(first,second),time))/gap
  let mid = time*max(0.0,(first+second)/2)
  if mid < 0.01:
    result = time*time*(0.5+mid*(-1.0/3+mid*(1.0/8+mid*(-1.0/30+mid*(1.0/144-mid/840)))))
  else:
    result = time*time*(-expm1(-mid)-mid*exp(-mid))/(mid*mid)
  if x >= 1.0e-6:
    let x2 = x*x
    result += time*time*(x2/24*moment(3,mid)+x2*x2/1920*moment(5,mid))

proc fv_center_induced_mean*(points, size, count: cint; rate, times, weights: Doubles;
    k1, c0, c1, contact: ComplexBuffer; output: Doubles): cint =
  if min(points,min(size,count)) < 1: return 1
  let n = int(size)
  var source = newSeq[float64](n*n)
  var amplitude = newSeq[float64](n*n*n)
  for t in 0..<int(count): output[t] = 0
  for row in 0..<int(points):
    let frame = row*n*n
    for i in 0..<n:
      for j in 0..<n:
        let mark = k1[frame+i*n+j]
        let transpose = frame+j*n+i
        source[i*n+j] = (c1[transpose]*mark+c0[transpose]*contact[frame+i*n+j]).re
        for k in 0..<n:
          amplitude[(i*n+j)*n+k] = (mark*k1[frame+j*n+k]*c0[frame+k*n+i]).re
    for t in 0..<int(count):
      let time = times[t]
      var one, two: float64
      for i in 0..<n:
        let r = rate[row*n+i]
        for j in 0..<n:
          let a = r+rate[row*n+j]
          one += source[i*n+j]*primitive(a,time)
          for k in 0..<n:
            let b = r+rate[row*n+k]
            two += amplitude[(i*n+j)*n+k]*divided(a,b,time)
      output[t] -= weights[row]*(one-2*two)/2
  0
