## Dimensionless matching from _matching.py and 08_massive_continuum.md.
## Gaussian nodes and weights are supplied by the caller, shared over all times.
import std/math
type F = ptr UncheckedArray[float64]

proc expm1(x: cdouble): cdouble {.importc, header: "<math.h>".}

proc fv_matching_sea*(n: cint; x, w, output: F) =
  var total = 0.0
  for i in 0..<int(n):
    let u = x[i]/(1-x[i])
    let upper = min(PI/2, 12/sqrt(u))
    var h1, hw, hhw, hv: float64
    for j in 0..<int(n):
      let y = sin(upper*x[j])^2
      let h = y*(1+y/6)^2
      let slope = (1-y)*(1+y/2)^2
      let heat = exp(-u*h)*(upper/PI)*w[j]
      h1 += heat
      hw += heat*slope
      hhw += heat*h*slope
      hv += heat*y*(1+y/6)
    let kernel = 4*(u*(hw*h1)^2 - (4/3)*u^3*(hhw*h1)^2 - 2*hv*h1^3)
    total += w[i]*(kernel+expm1(-u)/(6*PI^2*u))/(1-x[i])^2
  output[0] = total

func scaledE1(x: float64): float64 =
  # Positive-real continued fraction for exp(x)*E1(x), here 1 <= x <= 16.
  var b = x+1
  var c = 1e300
  var d = 1/b
  result = d
  for k in 1..255:
    let a = -float64(k*k)
    b += 2
    d = 1/(a*d+b)
    c = b+a/c
    let ratio = c*d
    result *= ratio
    if abs(ratio-1) < 4e-16: break

proc fv_matching_continuum*(n: csize_t; times: F; mass, logMu: cdouble;
    nLeg, nLag: cint; leg, legW, lag, lagW, output: F) =
  const gamma = 0.5772156649015328606
  for i in 0..<int(n):
    let massless = -times[i]-ln(2.0)-2*logMu-gamma-2/3
    if mass == 0:
      output[i] = massless
      continue
    let logMass = ln(mass)
    let logQ = ln(8.0)+times[i]+2*logMass
    if logQ <= 0:
      let q = exp(logQ)
      var coeff = 3/8
      var power = q*q
      var digamma = 2*ln(2.0)-gamma
      var trigamma = PI^2/6
      var correction = 0.0
      for j in 2..20:
        let r = float64(j)
        correction += coeff*power*((digamma+1/r-logQ)^2+trigamma+1/r^2)
        coeff *= r*(r-1.5)/((r+1)*(r-1)^2)
        power *= q
        digamma += 2/(r-1)-1/(r-1.5)
        trigamma += 2/(r-1)^2-1/(r-1.5)^2
      output[i] = massless+(1.5*q-0.5*correction)
    else:
      var shift = 0.0
      for j in 0..<int(nLeg):
        let b = leg[j]*(1-leg[j])
        let inv = exp(-logQ)*(4*b)
        var radial = 0.0
        if inv >= 1/16:
          let rho = 1/inv
          radial = 1+(1-rho)*scaledE1(rho)
        else:
          for k in 0..<int(nLag):
            radial += inv*(1+lag[k])*lagW[k]/(1+inv*lag[k])
        shift += radial*(legW[j]*6*b)
      output[i] = 2*(logMass-logMu)+shift

import fv_matching_matrix
type I = ptr UncheckedArray[int32]

proc fv_matching_gauge*(rows, shifts: cint; momentum: F; c1: cdouble;
    directions, starts, indices: I; coeff, phase: Jets; output: F) =
  for row in 0..<int(rows):
    for j in 0..<int(shifts):
      var angle = 0.0
      for a in 0..<4:
        angle += momentum[4*row+a]*float64(directions[4*j+a])
      phase[j] = JetValue(re: cos(angle), im: sin(angle))
    var jets: array[224,JetValue]
    for j in 0..<224:
      var value: JetValue
      for k in starts[j]..<starts[j+1]:
        value = addJet(value, mulJet(coeff[k], phase[indices[k]]))
      jets[j] = value
    output[row] = traceDifference(cast[F](addr momentum[4*row]), c1, cast[Jets](addr jets[0]), 1)
