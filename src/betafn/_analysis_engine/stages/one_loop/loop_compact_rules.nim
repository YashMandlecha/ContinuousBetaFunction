## Quadrature for the compact radial charts and exact S³ angular maps.
## The shifted central nodes, log moments and spatial symmetry agree with
## legacy/_collision.py and A/COMPACT_COLLISION_RADII.md.
import std/math
import loop_rules

type
  Direction* = array[4, float64]
  RootRule* = object
    nodes*, weights*, logWeights*, projection*: seq[float64]
    pad*: float64

proc legendre(x: float64; terms: var openArray[float64]) =
  terms[0] = 1
  if terms.len > 1: terms[1] = x
  for n in 2..<terms.len:
    let degree = float64(n)
    terms[n] = ((2*degree-1)*x*terms[n-1]-(degree-1)*terms[n-2])/degree

proc rootRule*(order: int; central: bool): RootRule =
  let rule = unitGauss(order)
  result.nodes = rule.nodes
  result.weights = rule.weights
  result.logWeights = newSeq[float64](order)
  var basis = newSeq[float64](order)
  if central: result.projection = newSeq[float64](order*order)
  for i, w in rule.nodes:
    legendre(2*w-1, basis)
    var logarithmic = -1.0
    for degree in 1..<order:
      let n = float64(degree)
      let sign = if degree mod 2 == 1: 1.0 else: -1.0
      logarithmic += basis[degree]*(2*n+1)*sign/(n*(n+1))
    result.logWeights[i] = rule.weights[i]*logarithmic
    if central:
      for degree, value in basis:
        result.projection[degree*order+i] = (2*float64(degree)+1)*value*rule.weights[i]
  if not central: return
  result.pad = 2/float64((order+1)*(order+1))
  var moments, logMoments = newSeq[float64](order)
  for i, w in rule.nodes:
    result.nodes[i] = result.pad+(1-result.pad)*w
    legendre((2*w-1-result.pad)/(1-result.pad), basis)
    for degree, value in basis:
      moments[degree] += rule.weights[i]*value
      logMoments[degree] += result.logWeights[i]*value
  for i in 0..<order:
    var value, logValue: float64
    for degree in 0..<order:
      value += moments[degree]*result.projection[degree*order+i]
      logValue += logMoments[degree]*result.projection[degree*order+i]
    result.weights[i] = value
    result.logWeights[i] = logValue

func hopf*(u, v, w: float64): Direction =
  let first = sqrt(u)
  let second = sqrt(1-u)
  let a = 2*PI*v
  let b = 2*PI*w
  [first*cos(a), first*sin(a), second*cos(b), second*sin(b)]

func tailHalfBeta(delta: float64): float64 =
  # CDF complement for sin²(theta) as theta approaches pi/2.
  let x = 2*delta
  if x > 0.08: return (x-sin(x))/PI
  let x2 = x*x
  x*x2*(1.0/6+x2*(-1.0/120+x2*(1.0/5040+x2*(-1.0/362880+
    x2/39916800))))/PI

func polar(u: float64): tuple[space, time: float64] =
  # Invert Beta(1/2,3/2) in its angle. Use the complement near the endpoint
  # so the spatial radius remains resolved when the temporal radius is near 1.
  if u == 0: return (1.0, 0.0)
  if u == 1: return (0.0, 1.0)
  var low = 0.0
  var high = PI/2
  if u <= 0.5:
    for _ in 0..<54:
      let mid = (low+high)/2
      if (2*mid+sin(2*mid))/PI < u: low = mid
      else: high = mid
    let theta = (low+high)/2
    return (cos(theta), sin(theta))
  for _ in 0..<54:
    let mid = (low+high)/2
    if tailHalfBeta(mid) < 1-u: low = mid
    else: high = mid
  let delta = (low+high)/2
  (sin(delta), cos(delta))

func cubicDirections*(point: openArray[float64]): tuple[mid, normal: Direction] =
  let m = polar(point[0])
  let n = polar(point[1])
  let cosine = 2*point[2]-1
  let sine = sqrt(max(0.0, 1-cosine*cosine))
  let h = tan(PI/4+PI*point[3]/12)
  let a = sqrt(max(0.0, (h-1)*(h+1)/2))
  let v = point[4]*a/h
  let b = v*sqrt((1+a*a)/(1-v*v))
  let uNorm = sqrt(1+a*a+b*b)
  let u = [1/uNorm, a/uNorm, b/uNorm]
  let tNorm = sqrt(1+a*a)
  let tangent = [-a/tNorm, 1/tNorm, 0.0]
  let cross = [-u[2]*tangent[1], u[2]*tangent[0],
               u[0]*tangent[1]-u[1]*tangent[0]]
  let phi = 2*PI*point[5]
  for axis in 0..2:
    let w = tangent[axis]*cos(phi)+cross[axis]*sin(phi)
    result.mid[axis] = m.space*u[axis]
    result.normal[axis] = n.space*(cosine*u[axis]+sine*w)
  result.mid[3] = m.time
  result.normal[3] = n.time
