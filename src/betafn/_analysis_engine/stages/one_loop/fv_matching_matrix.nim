## Order-two Wilson-subtracted gauge log determinant on one momentum.
## Both the host and the device use the same pivoting and contraction order.
import std/math

when defined(gfrgHip):
  {.pragma: matProc, inline, codegenDecl: "__host__ __device__ static inline $# $#$#".}
else:
  {.pragma: matProc, inline.}

{.push checks: off, stackTrace: off.}

type
  JetValue* {.bycopy.} = object
    re*, im*: float64
  Jets* = ptr UncheckedArray[JetValue]
  Matrix = array[16, JetValue]

proc addJet*(a, b: JetValue): JetValue {.matProc.} =
  JetValue(re: a.re+b.re, im: a.im+b.im)

proc subJet(a, b: JetValue): JetValue {.matProc.} =
  JetValue(re: a.re-b.re, im: a.im-b.im)

proc scaleJet(a: JetValue; scale: float64): JetValue {.matProc.} =
  JetValue(re: a.re*scale, im: a.im*scale)

proc mulJet*(a, b: JetValue): JetValue {.matProc.} =
  JetValue(re: a.re*b.re-a.im*b.im, im: a.re*b.im+a.im*b.re)

proc inner(a,b: JetValue): float64 {.matProc.} = a.re*b.re + a.im*b.im

proc dot(a,b: Matrix): float64 {.matProc.} =
  for i in 0..<16: result = result + inner(a[i],b[i])

proc product(a,b: Matrix; dest: var Matrix) {.matProc.} =
  for i in 0..<4:
    for j in 0..<4:
      var total = JetValue(re: 0, im: 0)
      for k in 0..<4:
        total = addJet(total, mulJet(a[4*i+k], b[4*k+j]))
      dest[4*i+j] = total

proc inverse(a, inv: var Matrix) {.matProc.} =
  for i in 0..<16:
    inv[i] = JetValue(re: float64(ord(i mod 5 == 0)), im: 0)
  for k in 0..<4:
    var pivotRow = k
    for i in k+1..<4:
      if inner(a[4*i+k], a[4*i+k]) > inner(a[4*pivotRow+k], a[4*pivotRow+k]):
        pivotRow = i
    for j in 0..<4:
      swap(a[4*pivotRow+j], a[4*k+j])
      swap(inv[4*pivotRow+j], inv[4*k+j])
    let p = a[5*k]
    let norm = inner(p,p)
    let recip = JetValue(re: p.re/norm, im: -p.im/norm)
    for j in 0..<4:
      a[4*k+j] = mulJet(recip, a[4*k+j])
      inv[4*k+j] = mulJet(recip, inv[4*k+j])
    for i in 0..<4:
      if i != k:
        let factor = a[4*i+k]
        for j in 0..<4:
          a[4*i+j] = subJet(a[4*i+j], mulJet(factor,a[4*k+j]))
          inv[4*i+j] = subJet(inv[4*i+j], mulJet(factor,inv[4*k+j]))

proc traceDifference*(momentum: ptr UncheckedArray[float64]; c1: float64;
                      jets: Jets; stride: int): float64 {.matProc.} =
  var h = 0.0
  for i in 0..<4:
    let s = sin(0.5*momentum[i])
    h = h + 4*s*s
  var freeK {.noinit.}: array[3,float64]
  freeK[0] = h
  freeK[1] = 2*sin(momentum[0])
  freeK[2] = cos(momentum[0])
  let w = 1/h
  let w1 = -freeK[1]*w*w
  let w2 = (freeK[1]*freeK[1]*w-freeK[2])*w*w
  var k {.noinit.}: array[3, Matrix]
  var v {.noinit.}: array[4, Matrix]
  var wilson {.noinit.}: array[4, Matrix]
  for j in 0..<7:
    for i in 0..<16:
      let delta = scaleJet(jets[(112+16*j+i)*stride], c1)
      if j<3:
        k[j][i] = delta
        if i mod 5 == 0: k[j][i].re = k[j][i].re + freeK[j]
      else:
        wilson[j-3][i] = jets[(16*j+i)*stride]
        v[j-3][i] = addJet(wilson[j-3][i], delta)

  let wb = w*w2*dot(wilson[0], wilson[0]) + 2*w*w1*dot(wilson[1], wilson[0]) +
           w*w*(2*dot(wilson[2], wilson[0]) + dot(wilson[1], wilson[1]))
  var wc = 0.0
  for i in 0..<4: wc = wc + w*wilson[3][5*i].re

  var g {.noinit.}: Matrix
  var k1g {.noinit.}: Matrix
  var g1 {.noinit.}: Matrix
  var k1g1 {.noinit.}: Matrix
  var k2g {.noinit.}: Matrix
  var g2 {.noinit.}: Matrix
  inverse(k[0],g)
  product(k[1],g,k1g)
  product(g,k1g,g1)
  for i in 0..<16: g1[i] = scaleJet(g1[i],-1)
  product(k[1],g1,k1g1)
  product(k[2],g,k2g)
  for i in 0..<16: k1g1[i] = scaleJet(addJet(k1g1[i],k2g[i]),-1)
  product(g,k1g1,g2)

  # tr(G_i V_j G V_k*) as a Frobenius inner product.
  var v0g {.noinit.}: Matrix
  var v1g {.noinit.}: Matrix
  var v2g {.noinit.}: Matrix
  var b0 {.noinit.}: Matrix
  var b1 {.noinit.}: Matrix
  var b2 {.noinit.}: Matrix
  var b3 {.noinit.}: Matrix
  product(v[0],g,v0g)
  product(v[1],g,v1g)
  product(v[2],g,v2g)
  product(g2,v0g,b0)
  product(g1,v1g,b1)
  product(g,v2g,b2)
  product(g,v1g,b3)
  let bubble = dot(b0,v[0])+2*dot(b1,v[0])+2*dot(b2,v[0])+dot(b3,v[1])
  var contact = 0.0
  for i in 0..<4:
    for j in 0..<4:
      contact = contact + mulJet(g[4*i+j],v[3][4*j+i]).re
  result = 0.5*((contact-3*bubble)-(wc-3*wb))

{.pop.}
