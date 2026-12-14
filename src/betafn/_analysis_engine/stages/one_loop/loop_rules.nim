## Gaussian rules for the finite-volume coefficient integrals.
## Nodes solve the classical three-term recurrences; weights use the
## corresponding Christoffel formula at each root.
import std/math
import loop_request

type GaussianRule* = tuple[nodes, weights: seq[float64]]

func legendreAt(order: int; x: float64): tuple[value, slope: float64] =
  var previous = 1.0
  var value = x
  for k in 2..order:
    let degree = float64(k)
    let next = ((2*degree-1)*x*value - (degree-1)*previous)/degree
    previous = value
    value = next
  (value, float64(order)*(previous-x*value)/((1-x)*(1+x)))

proc unitGauss*(order: int): GaussianRule =
  ## Gauss–Legendre on [0,1].
  if order < 1:
    raise newException(LoopNumericalError, "invalid Legendre quadrature order")
  result = (newSeq[float64](order), newSeq[float64](order))
  for i in 0..<(order+1) div 2:
    var root = cos(PI*(float64(i) + 0.75)/(float64(order) + 0.5))
    var converged = false
    for _ in 0..<24:
      let (value, slope) = legendreAt(order, root)
      let step = value/slope
      root -= step
      if abs(step) <= 2e-16:
        converged = true
        break
    if not converged:
      raise newException(LoopNumericalError, "Legendre quadrature root failed to converge")
    let slope = legendreAt(order, root).slope
    let weight = 1/((1-root)*(1+root)*slope*slope)
    let mirror = order-1-i
    result.nodes[i] = (1-root)/2
    result.nodes[mirror] = (1+root)/2
    result.weights[i] = weight
    result.weights[mirror] = weight

func laguerreAt(order: int; x: float64): tuple[value, slope: float64] =
  var previous = 1.0
  var value = 1-x
  for k in 2..order:
    let degree = float64(k)
    let next = ((2*degree-1-x)*value - (degree-1)*previous)/degree
    previous = value
    value = next
  (value, float64(order)*(value-previous)/x)

proc laguerreGauss*(order: int): GaussianRule =
  ## Gauss–Laguerre for exp(-x) dx. The matching integral uses order 16.
  if order < 1:
    raise newException(LoopNumericalError, "invalid Laguerre quadrature order")
  result = (newSeq[float64](order), newSeq[float64](order))
  let n = float64(order)
  var root = 0.0
  for i in 0..<order:
    case i
    of 0: root = 3/(1+2.4*n)
    of 1: root += 15/(1+2.5*n)
    else:
      let k = float64(i-1)
      root += ((1+2.55*k)/(1.9*k))*(root-result.nodes[i-2])
    var converged = false
    for _ in 0..<32:
      let (value, slope) = laguerreAt(order, root)
      let step = value/slope
      root -= step
      if abs(step) <= 4e-15*root:
        converged = true
        break
    if not converged or root <= 0 or (i > 0 and root <= result.nodes[i-1]):
      raise newException(LoopNumericalError, "Laguerre quadrature root failed to converge")
    let slope = laguerreAt(order, root).slope
    result.nodes[i] = root
    result.weights[i] = 1/(root*slope*slope)
