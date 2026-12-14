## Landau LW propagator and D E D observable marks on the folded momentum grid.
## One host/device inline definition preserves the operation order of oracle 2367cc84.
when defined(gfrgHip):
  {.pragma: ggInline, inline, codegenDecl: "__host__ __device__ static inline $# $#$#".}
else:
  {.pragma: ggInline, inline.}
{.push checks: off, stackTrace: off.}

type GGMode* {.bycopy.} = object
  h*, u*, b*, g*: array[4, float64]
  rate*, norm*, eb*, meanB*, squareNorm*, cloverNorm*: float64

proc fillGGMode*(m: var GGMode, components: array[4, float64]) {.ggInline.} =
  var sum4 = 0.0
  m.rate = 0.0
  m.norm = 0.0
  m.eb = 0.0
  m.meanB = 0.0
  m.squareNorm = 0.0
  m.cloverNorm = 0.0
  for i in 0..<4:
    m.h[i] = components[i]
    m.u[i] = components[i]*components[i]
    m.rate = m.rate + m.u[i]
    sum4 = sum4 + m.u[i]*m.u[i]
    m.b[i] = 1.0 - 0.25*m.u[i]
    m.eb = m.eb + m.u[i]*m.b[i]
  for i in 0..<4:
    let g = 1.0/(m.rate*(1.0 + (m.u[i] + sum4/m.rate)/12.0))
    m.g[i] = g
    m.norm = m.norm + g*m.u[i]
    m.meanB = m.meanB + m.b[i]*g*m.u[i]
    m.squareNorm = m.squareNorm + g*g*m.u[i]
    m.cloverNorm = m.cloverNorm + g*g*m.u[i]*m.b[i]
  m.meanB = m.meanB / m.norm

proc ggMark*(m: var GGMode, a, right, kind: cint): float64 {.ggInline.} =
  let g = m.g[a]
  let z = m.g[right]
  let ba = m.b[a]
  let bz = m.b[right]
  let outer = g*z*m.h[a]*m.h[right]
  if kind == 0:
    (if a == right: g else: 0.0) - outer/m.norm
  elif kind == 1:
    m.rate*((if a == right: g*g else: 0.0) + (outer/m.norm)*(m.squareNorm/m.norm - g - z))
  else:
    m.eb*((if a == right: g*g*ba else: 0.0) + (outer/m.norm)*(m.cloverNorm/m.norm - g*ba - z*bz)) -
      outer*(ba - m.meanB)*(bz - m.meanB)

{.pop.}
