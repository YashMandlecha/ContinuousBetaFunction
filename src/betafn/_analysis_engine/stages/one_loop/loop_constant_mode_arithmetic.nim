## Per-sample arithmetic of the exact constant-mode integral, shared by the CPU loop and the
## HIP kernel (research_notes/fv-one-loop-2026-11-12/exact_constant_mode: ASSEMBLY.md §6,
## DOMAIN_TEST.md §5, ENERGY.md §1, eval/offdiag.py, eval/domain_certified.py and
## eval/constant_links.py). One sample is four traceless Hermitian 3×3 matrices C_μ = h_μ + b_μ
## in root units (C = ℓc); the links are U_μ = exp(i c_μ).
##
## Outputs of constantModeSample, per sample (cmStride + 3·nodes values):
##   [0] 1 if the sample is in the domain (tier 1 and canonical ascent), else 0
##   [1] 1 if the ascent converged within its sweep cap, [2] its sweeps, [3] 1 if tier 1 holds
##   [4] log J (MEASURE (4.2), root units), [5] V s_LW(U), [6] log of the Haar density j(c)
##   [7] flow steps, [8] the stiffness Σ_μ (spread of c_μ)² that sets the adaptive step
##   [9..24] G_μν = tr c_μ c_ν, [25..30] S_p = |[c_a, c_b]|² for the planes 01,02,03,12,13,23
##   [31] λ_K and [32] λ_FP of the cut (CUT.md), [33] 1 if they were evaluated
##   [cmStride + o·nodes + k] V s_o of the flowed links at node k, o = plaquette, Symanzik, clover.
## Device code avoids the Nim runtime: no default initialization, no seq, no exceptions.

when defined(gfrgHip):
  import std/macros
  import gfrg_hip
  template cmInline(fn: untyped): untyped = hippoHostDeviceInline(fn)
  macro cmAlwaysInline(fn: untyped): untyped =
    ## Device code that must be inlined into its kernel: as a separate device function its
    ## large private arrays give wrong results on gfx1201 (ROCm clang).
    fn.addPragma(ident"inline")
    fn.addPragma(newColonExpr(ident"codegenDecl",
      newLit("__host__ __device__ static inline __attribute__((always_inline)) $# $#$#")))
    result = quote do:
      {.push stackTrace: off, checks: off.}
      `fn`
      {.pop.}
else:
  template cmInline(fn: untyped): untyped = fn
  template cmAlwaysInline(fn: untyped): untyped = fn

const cmStride = 34

type
  C3 = object
    re, im: array[9, float64]
  CmOut = ptr UncheckedArray[float64]

proc cmSqrt(x: float64): float64 {.importcpp: "sqrt(@)", header: "<math.h>".}
proc cmSin(x: float64): float64 {.importcpp: "sin(@)", header: "<math.h>".}
proc cmCos(x: float64): float64 {.importcpp: "cos(@)", header: "<math.h>".}
proc cmLog(x: float64): float64 {.importcpp: "log(@)", header: "<math.h>".}
proc cmFabs(x: float64): float64 {.importcpp: "fabs(@)", header: "<math.h>".}
proc cmRound(x: float64): float64 {.importcpp: "nearbyint(@)", header: "<math.h>".}

proc cmMax(a, b: float64): float64 {.cmInline.} =
  if a > b: a else: b

proc cmMin(a, b: float64): float64 {.cmInline.} =
  if a < b: a else: b

proc pairFirst(a: int): int {.cmInline.} =
  ## Root a = 0, 1, 2 is the matrix entry (0,1), (1,2), (0,2).
  if a == 1: 1 else: 0

proc pairSecond(a: int): int {.cmInline.} =
  if a == 0: 1 else: 2

proc planeFirst(p: int): int {.cmInline.} =
  ## Planes 01, 02, 03, 12, 13, 23.
  if p < 3: 0 elif p < 5: 1 else: 2

proc planeSecond(p: int): int {.cmInline.} =
  if p < 3: p+1 elif p < 5: p-1 else: 3

proc c3Zero(a: var C3) {.cmInline.} =
  for i in 0..<9:
    a.re[i] = 0.0
    a.im[i] = 0.0

proc c3Ident(a: var C3) {.cmInline.} =
  c3Zero(a)
  a.re[0] = 1.0
  a.re[4] = 1.0
  a.re[8] = 1.0

proc c3Copy(a: C3; r: var C3) {.cmInline.} =
  for i in 0..<9:
    r.re[i] = a.re[i]
    r.im[i] = a.im[i]

proc c3Mul(a, b: C3; r: var C3) {.cmInline.} =
  ## r = a b (r must not alias a or b)
  for i in 0..<3:
    for j in 0..<3:
      var x = 0.0
      var y = 0.0
      for k in 0..<3:
        x = x + a.re[3*i+k]*b.re[3*k+j] - a.im[3*i+k]*b.im[3*k+j]
        y = y + a.re[3*i+k]*b.im[3*k+j] + a.im[3*i+k]*b.re[3*k+j]
      r.re[3*i+j] = x
      r.im[3*i+j] = y

proc c3MulAdj(a, b: C3; r: var C3) {.cmInline.} =
  ## r = a b†
  for i in 0..<3:
    for j in 0..<3:
      var x = 0.0
      var y = 0.0
      for k in 0..<3:
        x = x + a.re[3*i+k]*b.re[3*j+k] + a.im[3*i+k]*b.im[3*j+k]
        y = y - a.re[3*i+k]*b.im[3*j+k] + a.im[3*i+k]*b.re[3*j+k]
      r.re[3*i+j] = x
      r.im[3*i+j] = y

proc c3AdjMul(a, b: C3; r: var C3) {.cmInline.} =
  ## r = a† b
  for i in 0..<3:
    for j in 0..<3:
      var x = 0.0
      var y = 0.0
      for k in 0..<3:
        x = x + a.re[3*k+i]*b.re[3*k+j] + a.im[3*k+i]*b.im[3*k+j]
        y = y + a.re[3*k+i]*b.im[3*k+j] - a.im[3*k+i]*b.re[3*k+j]
      r.re[3*i+j] = x
      r.im[3*i+j] = y

proc c3Frob2(a: C3): float64 {.cmInline.} =
  result = 0.0
  for i in 0..<9: result = result + a.re[i]*a.re[i] + a.im[i]*a.im[i]

proc c3Comm2(a, b: C3): float64 {.cmInline.} =
  ## |ab - ba|²; for links 2 Re tr(1 - a b a† b†) without cancellation.
  var p {.noinit.}: C3
  var q {.noinit.}: C3
  c3Mul(a, b, p)
  c3Mul(b, a, q)
  result = 0.0
  for i in 0..<9:
    let x = p.re[i]-q.re[i]
    let y = p.im[i]-q.im[i]
    result = result + x*x + y*y

proc c3TraceRe(a, b: C3): float64 {.cmInline.} =
  ## Re tr(a b)
  result = 0.0
  for i in 0..<3:
    for k in 0..<3:
      result = result + a.re[3*i+k]*b.re[3*k+i] - a.im[3*i+k]*b.im[3*k+i]

proc c3Exp(x: C3; r: var C3) {.cmInline.} =
  ## exp(x) by scaling, a degree-16 Taylor polynomial and squaring.
  var n = cmSqrt(c3Frob2(x))
  var squarings = 0
  var scale = 1.0
  while n*scale > 0.5 and squarings < 60:
    scale = scale*0.5
    squarings = squarings+1
  var y {.noinit.}: C3
  for i in 0..<9:
    y.re[i] = x.re[i]*scale
    y.im[i] = x.im[i]*scale
  var term {.noinit.}: C3
  var next {.noinit.}: C3
  c3Ident(term)
  c3Ident(r)
  for k in 1..16:
    c3Mul(term, y, next)
    let inv = 1.0/float64(k)
    for i in 0..<9:
      term.re[i] = next.re[i]*inv
      term.im[i] = next.im[i]*inv
      r.re[i] = r.re[i]+term.re[i]
      r.im[i] = r.im[i]+term.im[i]
  for s in 0..<squarings:
    c3Mul(r, r, next)
    c3Copy(next, r)

proc c3Expi(h: C3; r: var C3) {.cmInline.} =
  ## exp(i h)
  var x {.noinit.}: C3
  for i in 0..<9:
    x.re[i] = -h.im[i]
    x.im[i] = h.re[i]
  c3Exp(x, r)

proc hermEigen(a: C3; w: var array[3, float64]; v: var C3) {.cmInline.} =
  ## Cyclic complex Jacobi for a Hermitian 3×3 matrix. Eigenvalues ascending in w,
  ## eigenvectors in the columns of v.
  var m {.noinit.}: C3
  var t1 {.noinit.}: C3
  var j {.noinit.}: C3
  c3Copy(a, m)
  c3Ident(v)
  let scale = c3Frob2(a)
  for sweep in 0..<50:
    let off = 2*(m.re[1]*m.re[1]+m.im[1]*m.im[1]+m.re[2]*m.re[2]+m.im[2]*m.im[2]+
                 m.re[5]*m.re[5]+m.im[5]*m.im[5])
    if off <= 1e-34*scale: break
    for pair in 0..<3:
      let p = (if pair == 2: 1 else: 0)
      let q = (if pair == 0: 1 else: 2)
      let pr = m.re[3*p+q]
      let pim = m.im[3*p+q]
      let g = cmSqrt(pr*pr+pim*pim)
      if g == 0.0: continue
      let cr = pr/g
      let ci = pim/g
      let theta = (m.re[4*q]-m.re[4*p])/(2*g)
      var t = 1.0/(cmFabs(theta)+cmSqrt(theta*theta+1))
      if theta < 0: t = -t
      let c = 1.0/cmSqrt(t*t+1)
      let s = t*c
      c3Ident(j)
      j.re[4*p] = c
      j.re[3*p+q] = s
      j.re[3*q+p] = -s*cr
      j.im[3*q+p] = s*ci
      j.re[4*q] = c*cr
      j.im[4*q] = -c*ci
      c3AdjMul(j, m, t1)
      c3Mul(t1, j, m)
      c3Mul(v, j, t1)
      c3Copy(t1, v)
  for i in 0..<3: w[i] = m.re[4*i]
  for i in 0..<2:
    var k = i
    for l in i+1..<3:
      if w[l] < w[k]: k = l
    if k != i:
      let x = w[i]
      w[i] = w[k]
      w[k] = x
      for row in 0..<3:
        let a1 = v.re[3*row+i]
        let b1 = v.im[3*row+i]
        v.re[3*row+i] = v.re[3*row+k]
        v.im[3*row+i] = v.im[3*row+k]
        v.re[3*row+k] = a1
        v.im[3*row+k] = b1

proc cholesky6(m: var array[36, float64]; logdet: var float64): bool {.cmInline.} =
  ## In-place Cholesky of a real symmetric 6×6 matrix. False if it is not positive definite.
  logdet = 0.0
  for k in 0..<6:
    var d = m[7*k]
    for l in 0..<k: d = d-m[6*k+l]*m[6*k+l]
    if not (d > 0.0): return false
    let r = cmSqrt(d)
    m[7*k] = r
    logdet = logdet+2*cmLog(r)
    for i in k+1..<6:
      var x = m[6*i+k]
      for l in 0..<k: x = x-m[6*i+l]*m[6*k+l]
      m[6*i+k] = x/r
  true

proc generator(k: int; e: var C3) {.cmInline.} =
  ## Off-diagonal Hermitian generators [12r, 12i, 23r, 23i, 13r, 13i] of eval/offdiag.py.
  c3Zero(e)
  let a = k div 2
  let j = pairFirst(a)
  let l = pairSecond(a)
  if k mod 2 == 0:
    e.re[3*j+l] = 1.0
    e.re[3*l+j] = 1.0
  else:
    e.im[3*j+l] = -1.0
    e.im[3*l+j] = 1.0

proc fpMatrix(cc: array[4, C3]; m: var array[36, float64]) {.cmInline.} =
  ## Faddeev–Popov form M(h, b) of MEASURE (4.1), as offdiag.fp_matrix.
  var e {.noinit.}: array[6, C3]
  for k in 0..<6: generator(k, e[k])
  var d {.noinit.}: array[72, float64]   # d[(mu*6+k)*3+i]
  for i in 0..<36: m[i] = 0.0
  var a {.noinit.}: array[6, C3]
  var g {.noinit.}: array[6, C3]
  var b {.noinit.}: C3
  var t1 {.noinit.}: C3
  var t2 {.noinit.}: C3
  for mu in 0..<4:
    c3Copy(cc[mu], b)
    for i in 0..<3:
      b.re[4*i] = 0.0
      b.im[4*i] = 0.0
    for k in 0..<6:
      # A_k = [h, E_k], (A_k)_ij = (h_i - h_j) (E_k)_ij
      for i in 0..<3:
        for l in 0..<3:
          let dh = cc[mu].re[4*i]-cc[mu].re[4*l]
          a[k].re[3*i+l] = dh*e[k].re[3*i+l]
          a[k].im[3*i+l] = dh*e[k].im[3*i+l]
      # G_k = [E_k, b]
      c3Mul(e[k], b, t1)
      c3Mul(b, e[k], t2)
      for i in 0..<9:
        g[k].re[i] = t1.re[i]-t2.re[i]
        g[k].im[i] = t1.im[i]-t2.im[i]
      for i in 0..<3: d[(mu*6+k)*3+i] = -g[k].im[4*i]
    for k in 0..<6:
      for l in 0..<6:
        var m0 = 0.0
        for i in 0..<9: m0 = m0+a[k].re[i]*a[l].re[i]+a[k].im[i]*a[l].im[i]
        let t = c3TraceRe(a[k], g[l])
        let tt = c3TraceRe(a[l], g[k])
        var dd = 0.0
        for i in 0..<3: dd = dd+d[(mu*6+k)*3+i]*d[(mu*6+l)*3+i]
        m[6*k+l] = m[6*k+l]+m0+0.5*(t+tt)-dd

proc diagonalNorm(om: C3; cc: array[4, C3]): float64 {.cmInline.} =
  ## F(Ω) = Σ_μ Σ_j (Ω C_μ Ω†)_jj², with (Ω C Ω†)_jj = Σ_kl Ω_jk C_kl conj(Ω_jl).
  result = 0.0
  for mu in 0..<4:
    for j in 0..<3:
      var x = 0.0
      for k in 0..<3:
        for l in 0..<3:
          let cr = cc[mu].re[3*k+l]
          let ci = cc[mu].im[3*k+l]
          let ar = om.re[3*j+k]
          let ai = om.im[3*j+k]
          let br = om.re[3*j+l]
          let bi = -om.im[3*j+l]
          # Re(a c b)
          let pr = ar*cr-ai*ci
          let pi = ar*ci+ai*cr
          x = x+pr*br-pi*bi
      result = result+x*x

proc jacobiSweep(cc: array[4, C3]; om: var C3) {.cmInline.} =
  ## One sweep of closed-form pair rotations (12, 23, 13) of domain_certified._jacobi_sweep.
  var cp {.noinit.}: C3
  var t1 {.noinit.}: C3
  var gm {.noinit.}: C3
  var gv {.noinit.}: C3
  var r {.noinit.}: C3
  var gw {.noinit.}: array[3, float64]
  for pair in 0..<3:
    let p = pairFirst(pair)
    let q = pairSecond(pair)
    c3Zero(gm)
    for mu in 0..<4:
      c3Mul(om, cc[mu], t1)
      c3MulAdj(t1, om, cp)
      let n0 = cp.re[3*p+q]
      let n1 = -cp.im[3*p+q]
      let n2 = 0.5*(cp.re[4*p]-cp.re[4*q])
      gm.re[0] = gm.re[0]+n0*n0
      gm.re[1] = gm.re[1]+n0*n1
      gm.re[2] = gm.re[2]+n0*n2
      gm.re[4] = gm.re[4]+n1*n1
      gm.re[5] = gm.re[5]+n1*n2
      gm.re[8] = gm.re[8]+n2*n2
    gm.re[3] = gm.re[1]
    gm.re[6] = gm.re[2]
    gm.re[7] = gm.re[5]
    hermEigen(gm, gw, gv)
    var vx = gv.re[2]
    var vy = gv.re[5]
    var vz = gv.re[8]
    if vz < 0:
      vx = -vx
      vy = -vy
      vz = -vz
    let ch = cmSqrt((1+vz)/2)
    let den = cmSqrt(2*(1+vz))
    let sr = vx/den
    let si = vy/den
    c3Ident(r)
    r.re[4*p] = ch
    r.re[3*p+q] = sr
    r.im[3*p+q] = -si
    r.re[3*q+p] = -sr
    r.im[3*q+p] = -si
    r.re[4*q] = ch
    c3Mul(r, om, t1)
    c3Copy(t1, om)

proc domainTest(cc: array[4, C3]; local: var bool; converged: var bool; sweeps: var int;
                logJ: var float64): bool {.cmInline.} =
  ## Tier 1 and the canonical-ascent convention (domain_certified.inside_canonical), and log J.
  var h {.noinit.}: array[12, float64]   # h[j*4+mu]
  for j in 0..<3:
    for mu in 0..<4: h[4*j+mu] = cc[mu].re[4*j]
  var y {.noinit.}: array[3, float64]
  var f1 = 0.0
  for j in 0..<3:
    for mu in 0..<4: f1 = f1+h[4*j+mu]*h[4*j+mu]
  for a in 0..<3:
    let j = pairFirst(a)
    let k = pairSecond(a)
    var s = 0.0
    for mu in 0..<4:
      let x = h[4*j+mu]-h[4*k+mu]
      s = s+x*x
    y[a] = s
  var m {.noinit.}: array[36, float64]
  fpMatrix(cc, m)
  var logdet = 0.0
  let pd = cholesky6(m, logdet)
  local = pd
  for a in 0..<3:
    let j = pairFirst(a)
    let k = pairSecond(a)
    var aa = 0.0
    var bb = 0.0
    var ab = 0.0
    for mu in 0..<4:
      let x = 2*cc[mu].re[3*j+k]
      let z = 2*cc[mu].im[3*j+k]
      aa = aa+x*x
      bb = bb+z*z
      ab = ab+x*z
    let tr = aa+bb
    let det = aa*bb-ab*ab
    let lmax = tr/2+cmSqrt(cmMax(tr*tr/4-det, 0.0))
    if not (lmax <= y[a]): local = false
  logJ = 0.0
  if pd:
    logJ = logdet
    for a in 0..<3: logJ = logJ-2*cmLog(2*y[a])+cmLog(y[a])
  converged = true
  sweeps = 0
  if not local: return false
  var k2 {.noinit.}: C3
  var t1 {.noinit.}: C3
  c3Zero(k2)
  for mu in 0..<4:
    c3Mul(cc[mu], cc[mu], t1)
    for i in 0..<9:
      k2.re[i] = k2.re[i]+t1.re[i]
      k2.im[i] = k2.im[i]+t1.im[i]
  var w {.noinit.}: array[3, float64]
  var v {.noinit.}: C3
  hermEigen(k2, w, v)
  var om {.noinit.}: C3
  for i in 0..<3:
    for l in 0..<3:
      om.re[3*i+l] = v.re[3*l+i]
      om.im[3*i+l] = -v.im[3*l+i]
  var fprev = -1.0
  var started = false
  var f = 0.0
  converged = false
  for sweep in 0..<200:
    jacobiSweep(cc, om)
    f = diagonalNorm(om, cc)
    sweeps = sweeps+1
    if started and cmFabs(f-fprev) <= 1e-13*f1:
      converged = true
      break
    started = true
    fprev = f
  var monomial = true
  for i in 0..<9:
    let p = om.re[i]*om.re[i]+om.im[i]*om.im[i]
    let r = cmRound(p)
    if not (cmFabs(p-r) <= 1e-6+1e-5*cmFabs(r)): monomial = false
  monomial and cmFabs(f-f1) <= 1e-10*f1

proc logHaarAndSpread(c: array[4, C3]; haar, stiffness: var float64) {.cmInline.} =
  ## log j(c) = Σ_μ Σ_{i<j} 2 log[sin(x/2)/(x/2)], x the eigenvalue differences of c_μ,
  ## and Σ_μ (λ_max - λ_min)² of c_μ.
  haar = 0.0
  stiffness = 0.0
  var w {.noinit.}: array[3, float64]
  var v {.noinit.}: C3
  for mu in 0..<4:
    hermEigen(c[mu], w, v)
    for i in 0..<3:
      for j in i+1..<3:
        let x = 0.5*(w[i]-w[j])
        if cmFabs(x) > 1e-12: haar = haar+2*cmLog(cmSin(x)/x)
    let spread = w[2]-w[0]
    stiffness = stiffness+spread*spread

proc plaquetteRectangle(u: array[4, C3]; plaq, rect: var float64) {.cmInline.} =
  plaq = 0.0
  rect = 0.0
  var sq {.noinit.}: C3
  for mu in 0..<4:
    for nu in mu+1..<4: plaq = plaq+c3Comm2(u[mu], u[nu])
    c3Mul(u[mu], u[mu], sq)
    for nu in 0..<4:
      if nu != mu: rect = rect+c3Comm2(sq, u[nu])

proc cloverEnergy(u: array[4, C3]): float64 {.cmInline.} =
  ## Σ_{μ<ν} |traceless (Q - Q†)/8|² with Q the four leaves of the clover at constant links.
  result = 0.0
  var a {.noinit.}: C3
  var b {.noinit.}: C3
  var q {.noinit.}: C3
  var l {.noinit.}: C3
  for mu in 0..<4:
    for nu in mu+1..<4:
      c3Zero(q)
      # U_μ U_ν U_μ† U_ν†
      c3Mul(u[mu], u[nu], a)
      c3MulAdj(a, u[mu], b)
      c3MulAdj(b, u[nu], l)
      for i in 0..<9:
        q.re[i] = q.re[i]+l.re[i]
        q.im[i] = q.im[i]+l.im[i]
      # U_ν U_μ† U_ν† U_μ
      c3MulAdj(u[nu], u[mu], a)
      c3MulAdj(a, u[nu], b)
      c3Mul(b, u[mu], l)
      for i in 0..<9:
        q.re[i] = q.re[i]+l.re[i]
        q.im[i] = q.im[i]+l.im[i]
      # U_μ† U_ν† U_μ U_ν
      c3Mul(u[nu], u[mu], a)
      c3Mul(u[mu], u[nu], b)
      c3AdjMul(a, b, l)
      for i in 0..<9:
        q.re[i] = q.re[i]+l.re[i]
        q.im[i] = q.im[i]+l.im[i]
      # U_ν† U_μ U_ν U_μ†
      c3AdjMul(u[nu], u[mu], a)
      c3Mul(a, u[nu], b)
      c3MulAdj(b, u[mu], l)
      for i in 0..<9:
        q.re[i] = q.re[i]+l.re[i]
        q.im[i] = q.im[i]+l.im[i]
      # F = (Q - Q†)/8, traceless
      var f {.noinit.}: C3
      for i in 0..<3:
        for j in 0..<3:
          f.re[3*i+j] = (q.re[3*i+j]-q.re[3*j+i])/8
          f.im[3*i+j] = (q.im[3*i+j]+q.im[3*j+i])/8
      let tri = (f.im[0]+f.im[4]+f.im[8])/3
      for i in 0..<3: f.im[4*i] = f.im[4*i]-tri
      result = result+c3Frob2(f)

proc flowForce(u: array[4, C3]; eps: float64; z: var array[4, C3]) {.cmInline.} =
  ## eps Z_μ, Z_μ = -P_TA(U_μ Σ_{ν≠μ}(U_ν U_μ† U_ν† + U_ν† U_μ† U_ν)) (constant_links.force).
  var st {.noinit.}: C3
  var a {.noinit.}: C3
  var b {.noinit.}: C3
  var m {.noinit.}: C3
  for mu in 0..<4:
    c3Zero(st)
    for nu in 0..<4:
      if nu == mu: continue
      c3MulAdj(u[nu], u[mu], a)
      c3MulAdj(a, u[nu], b)
      for i in 0..<9:
        st.re[i] = st.re[i]+b.re[i]
        st.im[i] = st.im[i]+b.im[i]
      c3Mul(u[mu], u[nu], a)
      c3AdjMul(a, u[nu], b)            # (U_μ U_ν)† U_ν = U_ν† U_μ† U_ν
      for i in 0..<9:
        st.re[i] = st.re[i]+b.re[i]
        st.im[i] = st.im[i]+b.im[i]
    c3Mul(u[mu], st, m)
    # -P_TA(m) = -[(m - m†)/2 - tr/3]
    for i in 0..<3:
      for j in 0..<3:
        z[mu].re[3*i+j] = -0.5*(m.re[3*i+j]-m.re[3*j+i])*eps
        z[mu].im[3*i+j] = -0.5*(m.im[3*i+j]+m.im[3*j+i])*eps
    let tri = (z[mu].im[0]+z[mu].im[4]+z[mu].im[8])/3
    for i in 0..<3: z[mu].im[4*i] = z[mu].im[4*i]-tri

proc applyExp(x: array[4, C3]; factor: float64; u: var array[4, C3]) {.cmInline.} =
  var s {.noinit.}: C3
  var e {.noinit.}: C3
  var t {.noinit.}: C3
  for mu in 0..<4:
    for i in 0..<9:
      s.re[i] = x[mu].re[i]*factor
      s.im[i] = x[mu].im[i]*factor
    c3Exp(s, e)
    c3Mul(e, u[mu], t)
    c3Copy(t, u[mu])

proc rk3Step(u: var array[4, C3]; eps: float64) {.cmInline.} =
  ## Lüscher's third-order Runge-Kutta step in low-storage form.
  var x {.noinit.}: array[4, C3]
  var z {.noinit.}: array[4, C3]
  flowForce(u, eps, x)
  applyExp(x, 0.25, u)
  flowForce(u, eps, z)
  for mu in 0..<4:
    for i in 0..<9:
      x[mu].re[i] = 8.0/9*z[mu].re[i]-17.0/36*x[mu].re[i]
      x[mu].im[i] = 8.0/9*z[mu].im[i]-17.0/36*x[mu].im[i]
  applyExp(x, 1.0, u)
  flowForce(u, eps, z)
  for mu in 0..<4:
    for i in 0..<9:
      x[mu].re[i] = 0.75*z[mu].re[i]-x[mu].re[i]
      x[mu].im[i] = 0.75*z[mu].im[i]-x[mu].im[i]
  applyExp(x, 1.0, u)

# ------------------------------------------------------------------------------- the cut χ (CUT.md)
# λ_K is the smallest eigenvalue of the gauge-action Hessian K_c(p) on the log-Landau slice
# (24×24) and λ_FP that of −(M + M†)/2 for the log-chart Faddeev–Popov block M(c, p) (8×8), both
# minimized over P_low = {p ≠ 0 : p_μ ∈ {0, ±2π/N_μ}} (eval/cut_l3t.py). K(−p) and M(−p) are the
# complex conjugates of K(p) and M(p), so the 40 momenta whose first nonzero component is
# positive suffice. K_c(p) = Σ_r e^{ip·r} H_μν(r) from the Hessian blocks of the action at the
# constant background (loops through one link, offsets |r_μ| ≤ 2). The links are
# exp(i(c_μ + Q·T)); their derivatives in Q come from the eigen-decomposition of c_μ (first and
# second divided differences of e^{iθ}). Large arrays live in a workspace of cmCutWork doubles
# per sample, element k at ws[k*stride].

const
  cmCutSlots = 156                 # canonical blocks (μ, ν, r); (ν, μ, −r) is the transpose
                                   # (14 used of 15 per μ = ν, then 16 per pair μ < ν)
  cmCutH = 0
  cmCutD = cmCutSlots*64           # D^a_μ = ∂U_μ/∂Q^a: 32 matrices of 18 doubles
  cmCutKT = cmCutD+576             # slice Hessian, 24×24 complex
  cmCutRow = cmCutKT+1152          # K_μν(p) for one μ: 4 blocks 8×8 complex
  cmCutKB = cmCutRow+512           # Σ_ν K_μν u_νj: 3 blocks 8×8 complex
  cmCutFP = cmCutKB+384            # L_m and L_m E_m: 8 real 8×8 matrices
  cmCutM = cmCutFP+512             # −(M + M†)/2: 8×8 complex
  cmCutWork = cmCutM+128

proc gellMann(a: int; t: var C3) {.cmInline.} =
  ## T^a = λ^a/2 in the order of eval/exact_w.gell_mann.
  c3Zero(t)
  case a
  of 0:
    t.re[1] = 0.5
    t.re[3] = 0.5
  of 1:
    t.im[1] = -0.5
    t.im[3] = 0.5
  of 2:
    t.re[0] = 0.5
    t.re[4] = -0.5
  of 3:
    t.re[2] = 0.5
    t.re[6] = 0.5
  of 4:
    t.im[2] = -0.5
    t.im[6] = 0.5
  of 5:
    t.re[5] = 0.5
    t.re[7] = 0.5
  of 6:
    t.im[5] = -0.5
    t.im[7] = 0.5
  else:
    let s = 0.5/cmSqrt(3.0)
    t.re[0] = s
    t.re[4] = s
    t.re[8] = -2*s

proc c3Adj(a: C3; r: var C3) {.cmInline.} =
  for i in 0..<3:
    for j in 0..<3:
      r.re[3*i+j] = a.re[3*j+i]
      r.im[3*i+j] = -a.im[3*j+i]

proc c3ToBasis(v, a: C3; r: var C3) {.cmInline.} =
  ## r = v† a v
  var t {.noinit.}: C3
  c3Mul(a, v, t)
  c3AdjMul(v, t, r)

proc c3FromBasis(v, a: C3; r: var C3) {.cmInline.} =
  ## r = v a v†
  var t {.noinit.}: C3
  c3MulAdj(a, v, t)
  c3Mul(v, t, r)

proc cutSinc(x: float64): float64 {.cmInline.} =
  if cmFabs(x) < 1e-4: 1-x*x/6*(1-x*x/20) else: cmSin(x)/x

proc cutDivided2(x, y, z: float64; re, im: var float64) {.cmInline.} =
  ## Second divided difference of e^{iθ} at x, y, z: entry (0, 2) of exp(iJ), J upper
  ## bidiagonal with diagonal (x, y, z) and ones above it.
  var j {.noinit.}: C3
  var e {.noinit.}: C3
  c3Zero(j)
  j.im[0] = x
  j.im[4] = y
  j.im[8] = z
  j.im[1] = 1.0
  j.im[5] = 1.0
  c3Exp(j, e)
  re = e.re[2]
  im = e.im[2]

proc cutSlot(mu, nu: int; r: array[4, int]; transposed: var bool): int {.cmInline.} =
  ## Canonical block of H_μν(r): μ < ν, offsets r_μ ∈ [−1, 2], r_ν ∈ [−2, 1] (slots 60 + 16·pair);
  ## μ = ν: r = 0, +e_μ, and r_μ e_μ + r_β e_β with r_β > 0 (slots 15μ + ...). Otherwise the
  ## transpose of the block (ν, μ, −r).
  var a = mu
  var b = nu
  var s = 1
  transposed = false
  if mu > nu:
    a = nu
    b = mu
    s = -1
    transposed = true
  if a < b:
    let pair = a*(7-a) div 2+b-a-1
    return 60+pair*16+(s*r[a]+1)*4+(s*r[b]+2)
  var beta = -1
  for q in 0..<4:
    if q != a and r[q] != 0: beta = q
  if beta < 0:
    if r[a] == 0: return 15*a
    if r[a] < 0: transposed = true
    return 15*a+1
  if r[beta] < 0:
    s = -1
    transposed = true
  let ra = s*r[a]
  let rb = s*r[beta]
  let j = (if beta > a: beta-1 else: beta)
  let idx = (if ra == 0: rb-1 elif ra < 0: 2 else: 3)
  15*a+2+4*j+idx

proc hermitianLowest(ws: CmOut; stride, base, n: int): float64 {.cmAlwaysInline.} =
  ## Smallest eigenvalue of the Hermitian n×n matrix (n ≤ 24) at ws[base]: entry (i, j) has
  ## its real part at base + 2(i n + j) and its imaginary part next to it. Householder
  ## reduction to real tridiagonal form, then bisection with Sturm counts. Overwrites the matrix.
  template re(i, j: int): untyped = ws[(base+2*((i)*n+(j)))*stride]
  template im(i, j: int): untyped = ws[(base+2*((i)*n+(j))+1)*stride]
  var vr {.noinit.}: array[24, float64]
  var vi {.noinit.}: array[24, float64]
  var wr {.noinit.}: array[24, float64]
  var wi {.noinit.}: array[24, float64]
  var d {.noinit.}: array[24, float64]
  var e {.noinit.}: array[24, float64]
  for k in 0..<n-2:
    var sigma = 0.0
    for i in k+2..<n: sigma = sigma+re(i, k)*re(i, k)+im(i, k)*im(i, k)
    let x0r = re(k+1, k)
    let x0i = im(k+1, k)
    let a0 = cmSqrt(x0r*x0r+x0i*x0i)
    if sigma == 0.0:
      e[k] = a0
      continue
    let alpha = cmSqrt(a0*a0+sigma)
    var pr = 1.0
    var pim = 0.0
    if a0 > 0:
      pr = x0r/a0
      pim = x0i/a0
    vr[k+1] = x0r+pr*alpha
    vi[k+1] = x0i+pim*alpha
    for i in k+2..<n:
      vr[i] = re(i, k)
      vi[i] = im(i, k)
    let tau = 1.0/(alpha*(alpha+a0))
    for i in k+1..<n:
      var sr = 0.0
      var si = 0.0
      for j in k+1..<n:
        let ar = re(i, j)
        let ai = im(i, j)
        sr = sr+ar*vr[j]-ai*vi[j]
        si = si+ar*vi[j]+ai*vr[j]
      wr[i] = tau*sr
      wi[i] = tau*si
    var kk = 0.0
    for i in k+1..<n: kk = kk+vr[i]*wr[i]+vi[i]*wi[i]
    kk = 0.5*tau*kk
    for i in k+1..<n:
      wr[i] = wr[i]-kk*vr[i]
      wi[i] = wi[i]-kk*vi[i]
    for i in k+1..<n:
      for j in k+1..<n:
        re(i, j) = re(i, j)-(vr[i]*wr[j]+vi[i]*wi[j]+wr[i]*vr[j]+wi[i]*vi[j])
        im(i, j) = im(i, j)-(vi[i]*wr[j]-vr[i]*wi[j]+wi[i]*vr[j]-wr[i]*vi[j])
    e[k] = alpha
  for i in 0..<n: d[i] = re(i, i)
  if n >= 2: e[n-2] = cmSqrt(re(n-1, n-2)*re(n-1, n-2)+im(n-1, n-2)*im(n-1, n-2))
  var lo = d[0]
  var hi = d[0]
  var emax = 1.0
  for i in 0..<n:
    var radius = 0.0
    if i > 0: radius = radius+e[i-1]
    if i < n-1:
      radius = radius+e[i]
      emax = cmMax(emax, e[i]*e[i])
    lo = cmMin(lo, d[i]-radius)
    hi = cmMax(hi, d[i]+radius)
  let pivmin = 1e-290*emax
  let pad = 1e-14*cmMax(cmFabs(lo), cmFabs(hi))+1e-300
  lo = lo-pad
  hi = hi+pad
  for it in 0..<200:
    let mid = 0.5*(lo+hi)
    if not (mid > lo and mid < hi): break
    var below = false
    var q = d[0]-mid
    if cmFabs(q) < pivmin: q = -pivmin
    if q < 0: below = true
    for i in 1..<n:
      if below: break
      q = d[i]-mid-e[i-1]*e[i-1]/q
      if cmFabs(q) < pivmin: q = -pivmin
      if q < 0: below = true
    if below: hi = mid else: lo = mid
  0.5*(lo+hi)

proc loadDerivative(ws: CmOut; stride, mu, a: int; adjoint: bool; r: var C3) {.cmInline.} =
  ## D^a_μ, or its adjoint for a link traversed backwards.
  let base = cmCutD+(mu*8+a)*18
  if adjoint:
    for i in 0..<3:
      for j in 0..<3:
        r.re[3*i+j] = ws[(base+3*j+i)*stride]
        r.im[3*i+j] = -ws[(base+9+3*j+i)*stride]
  else:
    for i in 0..<9:
      r.re[i] = ws[(base+i)*stride]
      r.im[i] = ws[(base+9+i)*stride]

proc constantModeCut(c: array[4, C3]; quanta: array[4, float64]; c1: float64; ws: CmOut; stride: int;
                     lamK, lamFP: var float64) {.cmAlwaysInline.} =
  ## λ_K and λ_FP of CUT.md for the constant links U_μ = exp(i c_μ); quanta[μ] = 2π/N_μ.
  template W(k: int): untyped = ws[(k)*stride]
  var theta {.noinit.}: array[4, array[3, float64]]
  var vec {.noinit.}: array[4, C3]
  var link {.noinit.}: array[4, C3]
  var t1 {.noinit.}: C3
  var t2 {.noinit.}: C3
  var gen {.noinit.}: C3
  for mu in 0..<4:
    hermEigen(c[mu], theta[mu], vec[mu])
    c3Zero(t1)
    for i in 0..<3:
      t1.re[4*i] = cmCos(theta[mu][i])
      t1.im[4*i] = cmSin(theta[mu][i])
    c3FromBasis(vec[mu], t1, link[mu])
    # D^a = V (F ∘ V†T^aV) V†, F_ij = i e^{i(θ_i+θ_j)/2} sinc((θ_i−θ_j)/2)
    for a in 0..<8:
      gellMann(a, gen)
      c3ToBasis(vec[mu], gen, t1)
      for i in 0..<3:
        for j in 0..<3:
          let s = 0.5*(theta[mu][i]+theta[mu][j])
          let f = cutSinc(0.5*(theta[mu][i]-theta[mu][j]))
          let fr = -cmSin(s)*f
          let fi = cmCos(s)*f
          let xr = t1.re[3*i+j]
          let xi = t1.im[3*i+j]
          t2.re[3*i+j] = fr*xr-fi*xi
          t2.im[3*i+j] = fr*xi+fi*xr
      c3FromBasis(vec[mu], t2, t1)
      for i in 0..<9:
        W(cmCutD+(mu*8+a)*18+i) = t1.re[i]
        W(cmCutD+(mu*8+a)*18+9+i) = t1.im[i]
  for k in 0..<cmCutSlots*64: W(cmCutH+k) = 0.0
  # Loops through one link: plaquettes (m < n) and 2×1 rectangles (long side m). Pairs of
  # distinct positions give −2w Re tr(D̃_k M_kl D̃_l M_lk); one position gives the second
  # derivative of its link against the environment, summed per direction in env.
  var env {.noinit.}: array[4, C3]
  for mu in 0..<4: c3Zero(env[mu])
  var off {.noinit.}: array[6, array[4, int]]
  var dir {.noinit.}: array[6, int]
  var dag {.noinit.}: array[6, bool]
  var x {.noinit.}: array[6, C3]
  var pre {.noinit.}: array[7, C3]
  var suf {.noinit.}: array[7, C3]
  var z {.noinit.}: array[8, C3]
  var m1 {.noinit.}: C3
  var m2 {.noinit.}: C3
  var y {.noinit.}: C3
  var r {.noinit.}: array[4, int]
  for m in 0..<4:
    for n in 0..<4:
      if n == m: continue
      for kind in 0..<2:
        if kind == 0 and n < m: continue
        let w = (if kind == 0: 1-8*c1 else: c1)
        if w == 0.0: continue
        let nl = (if kind == 0: 4 else: 6)
        for k in 0..<nl:
          var om = 0
          var on = 0
          var d = m
          var adj = false
          if kind == 0:
            case k
            of 0: discard
            of 1:
              om = 1
              d = n
            of 2:
              on = 1
              adj = true
            else:
              d = n
              adj = true
          else:
            case k
            of 0: discard
            of 1: om = 1
            of 2:
              om = 2
              d = n
            of 3:
              om = 1
              on = 1
              adj = true
            of 4:
              on = 1
              adj = true
            else:
              d = n
              adj = true
          for q in 0..<4: off[k][q] = 0
          off[k][m] = om
          off[k][n] = on
          dir[k] = d
          dag[k] = adj
          if adj: c3Adj(link[d], x[k]) else: c3Copy(link[d], x[k])
        c3Ident(pre[0])
        for k in 0..<nl: c3Mul(pre[k], x[k], pre[k+1])
        c3Ident(suf[nl])
        for j in 0..<nl:
          let k = nl-1-j
          c3Mul(x[k], suf[k+1], suf[k])
        for k in 0..<nl:
          c3Mul(suf[k+1], pre[k], m2)
          let d = dir[k]
          for i in 0..<3:
            for j in 0..<3:
              if dag[k]:
                env[d].re[3*i+j] = env[d].re[3*i+j]-2*w*m2.re[3*j+i]
                env[d].im[3*i+j] = env[d].im[3*i+j]+2*w*m2.im[3*j+i]
              else:
                env[d].re[3*i+j] = env[d].re[3*i+j]-2*w*m2.re[3*i+j]
                env[d].im[3*i+j] = env[d].im[3*i+j]-2*w*m2.im[3*i+j]
          c3Ident(m1)
          for l in k+1..<nl:
            if l > k+1:
              c3Mul(m1, x[l-1], y)
              c3Copy(y, m1)
            c3Mul(suf[l+1], pre[k], m2)
            for b in 0..<8:
              loadDerivative(ws, stride, dir[l], b, dag[l], y)
              c3Mul(y, m2, z[b])
            for q in 0..<4: r[q] = off[l][q]-off[k][q]
            var transposed = false
            let slot = cutSlot(dir[k], dir[l], r, transposed)
            for a in 0..<8:
              loadDerivative(ws, stride, dir[k], a, dag[k], t1)
              c3Mul(t1, m1, t2)
              for b in 0..<8:
                let v = -2*w*c3TraceRe(t2, z[b])
                let at = cmCutH+slot*64+(if transposed: b*8+a else: a*8+b)
                W(at) = W(at)+v
  # Second derivative of one link: Re Σ_k f[θ_i, θ_k, θ_j](A^a_ik A^b_kj + A^b_ik A^a_kj) Ẽ_ji,
  # A^a = V†T^aV, Ẽ = V† env V; block (μ, μ, 0).
  var ah {.noinit.}: array[8, C3]
  var f2r {.noinit.}: array[27, float64]
  var f2i {.noinit.}: array[27, float64]
  for mu in 0..<4:
    for a in 0..<8:
      gellMann(a, gen)
      c3ToBasis(vec[mu], gen, ah[a])
    for p in 0..<3:
      for q in p..<3:
        for s in q..<3:
          var fr, fi: float64
          cutDivided2(theta[mu][p], theta[mu][q], theta[mu][s], fr, fi)
          for perm in 0..<6:
            var i = p
            var k = q
            var j = s
            case perm
            of 1:
              k = s
              j = q
            of 2:
              i = q
              k = p
            of 3:
              i = q
              k = s
              j = p
            of 4:
              i = s
              k = p
              j = q
            of 5:
              i = s
              j = p
            else: discard
            f2r[(i*3+k)*3+j] = fr
            f2i[(i*3+k)*3+j] = fi
    c3ToBasis(vec[mu], env[mu], t1)
    for a in 0..<8:
      for b in a..<8:
        var h = 0.0
        for i in 0..<3:
          for j in 0..<3:
            var sr = 0.0
            var si = 0.0
            for k in 0..<3:
              let pr = ah[a].re[3*i+k]*ah[b].re[3*k+j]-ah[a].im[3*i+k]*ah[b].im[3*k+j]+
                       ah[b].re[3*i+k]*ah[a].re[3*k+j]-ah[b].im[3*i+k]*ah[a].im[3*k+j]
              let pim = ah[a].re[3*i+k]*ah[b].im[3*k+j]+ah[a].im[3*i+k]*ah[b].re[3*k+j]+
                        ah[b].re[3*i+k]*ah[a].im[3*k+j]+ah[b].im[3*i+k]*ah[a].re[3*k+j]
              let f = (i*3+k)*3+j
              sr = sr+f2r[f]*pr-f2i[f]*pim
              si = si+f2r[f]*pim+f2i[f]*pr
            h = h+sr*t1.re[3*j+i]-si*t1.im[3*j+i]
        let at = cmCutH+15*mu*64+a*8+b
        W(at) = W(at)+h
        if b != a:
          let bt = cmCutH+15*mu*64+b*8+a
          W(bt) = W(bt)+h
  # FP: L_m = φ(R_m), E_m = exp(R_m), R_m = i ad c_m in the T basis; φ(x) = x/(e^x − 1).
  var em {.noinit.}: array[64, float64]
  for mu in 0..<4:
    for b in 0..<8:
      gellMann(b, gen)
      c3ToBasis(vec[mu], gen, t1)
      for i in 0..<3:
        for j in 0..<3:
          let h = 0.5*(theta[mu][i]-theta[mu][j])
          let f = 1.0/cutSinc(h)
          let fr = cmCos(h)*f
          let fi = -cmSin(h)*f
          let xr = t1.re[3*i+j]
          let xi = t1.im[3*i+j]
          t2.re[3*i+j] = fr*xr-fi*xi
          t2.im[3*i+j] = fr*xi+fi*xr
      c3FromBasis(vec[mu], t2, y)
      c3Mul(link[mu], gen, t1)
      c3MulAdj(t1, link[mu], t2)
      for a in 0..<8:
        gellMann(a, gen)
        W(cmCutFP+2*mu*64+a*8+b) = 2*c3TraceRe(gen, y)
        em[a*8+b] = 2*c3TraceRe(gen, t2)
    for a in 0..<8:
      for b in 0..<8:
        var s = 0.0
        for q in 0..<8: s = s+W(cmCutFP+2*mu*64+a*8+q)*em[q*8+b]
        W(cmCutFP+(2*mu+1)*64+a*8+b) = s
  # momenta
  lamK = 1e300
  lamFP = 1e300
  var nn {.noinit.}: array[4, int]
  var kq {.noinit.}: array[4, float64]
  var ktr {.noinit.}: array[4, float64]
  var kti {.noinit.}: array[4, float64]
  var ur {.noinit.}: array[12, float64]
  var ui {.noinit.}: array[12, float64]
  var vr {.noinit.}: array[4, float64]
  var vi {.noinit.}: array[4, float64]
  var gr {.noinit.}: array[4, float64]
  var gi {.noinit.}: array[4, float64]
  for code in 0..<81:
    var rest = code
    var first = 0
    for q in 0..<4:
      nn[q] = rest mod 3-1
      rest = rest div 3
      if first == 0: first = nn[q]
    if first <= 0: continue
    var norm = 0.0
    for q in 0..<4:
      kq[q] = float64(nn[q])*quanta[q]
      ktr[q] = cmCos(kq[q])-1
      kti[q] = cmSin(kq[q])
      norm = norm+ktr[q]*ktr[q]+kti[q]*kti[q]
    norm = cmSqrt(norm)
    var jstar = 0
    for q in 0..<4:
      vr[q] = ktr[q]/norm
      vi[q] = kti[q]/norm
      if vr[q]*vr[q]+vi[q]*vi[q] > vr[jstar]*vr[jstar]+vi[jstar]*vi[jstar]: jstar = q
    # orthonormal basis u of the complement of kt (Gram–Schmidt, twice)
    var col = 0
    for j in 0..<4:
      if j == jstar: continue
      for q in 0..<4:
        gr[q] = 0.0
        gi[q] = 0.0
      gr[j] = 1.0
      for pass in 0..<2:
        var sr = 0.0
        var si = 0.0
        for q in 0..<4:
          sr = sr+vr[q]*gr[q]+vi[q]*gi[q]
          si = si+vr[q]*gi[q]-vi[q]*gr[q]
        for q in 0..<4:
          gr[q] = gr[q]-(vr[q]*sr-vi[q]*si)
          gi[q] = gi[q]-(vr[q]*si+vi[q]*sr)
        for b in 0..<col:
          sr = 0.0
          si = 0.0
          for q in 0..<4:
            sr = sr+ur[3*q+b]*gr[q]+ui[3*q+b]*gi[q]
            si = si+ur[3*q+b]*gi[q]-ui[3*q+b]*gr[q]
          for q in 0..<4:
            gr[q] = gr[q]-(ur[3*q+b]*sr-ui[3*q+b]*si)
            gi[q] = gi[q]-(ur[3*q+b]*si+ui[3*q+b]*sr)
      var gn = 0.0
      for q in 0..<4: gn = gn+gr[q]*gr[q]+gi[q]*gi[q]
      gn = 1.0/cmSqrt(gn)
      for q in 0..<4:
        ur[3*q+col] = gr[q]*gn
        ui[3*q+col] = gi[q]*gn
      col = col+1
    # K_T = B† K B, B = u ⊗ 1_8
    for k in 0..<1152: W(cmCutKT+k) = 0.0
    for mu in 0..<4:
      for nu in 0..<4:
        let row = cmCutRow+nu*128
        for k in 0..<128: W(row+k) = 0.0
        if mu == nu:
          for s in 0..<14:
            var phase = 0.0
            if s == 1: phase = kq[mu]
            elif s >= 2:
              let j = (s-2) div 4
              let idx = (s-2) mod 4
              let beta = (if j < mu: j else: j+1)
              let ra = (if idx < 2: 0 elif idx == 2: -1 else: 1)
              let rb = (if idx == 1: 2 else: 1)
              phase = kq[mu]*float64(ra)+kq[beta]*float64(rb)
            let cr = cmCos(phase)
            let ci = cmSin(phase)
            let slot = cmCutH+(15*mu+s)*64
            for a in 0..<8:
              for b in 0..<8:
                let h1 = W(slot+a*8+b)
                if s == 0:
                  W(row+2*(a*8+b)) = W(row+2*(a*8+b))+h1
                else:
                  let h2 = W(slot+b*8+a)
                  W(row+2*(a*8+b)) = W(row+2*(a*8+b))+cr*(h1+h2)
                  W(row+2*(a*8+b)+1) = W(row+2*(a*8+b)+1)+ci*(h1-h2)
        else:
          let lo = (if mu < nu: mu else: nu)
          let hi = (if mu < nu: nu else: mu)
          let pair = lo*(7-lo) div 2+hi-lo-1
          for ra in -1..2:
            for rb in -2..1:
              let phase = kq[lo]*float64(ra)+kq[hi]*float64(rb)
              let cr = cmCos(phase)
              let ci = cmSin(phase)
              let slot = cmCutH+(60+pair*16+(ra+1)*4+(rb+2))*64
              for a in 0..<8:
                for b in 0..<8:
                  if mu < nu:
                    let h = W(slot+a*8+b)
                    W(row+2*(a*8+b)) = W(row+2*(a*8+b))+cr*h
                    W(row+2*(a*8+b)+1) = W(row+2*(a*8+b)+1)+ci*h
                  else:
                    let h = W(slot+b*8+a)
                    W(row+2*(a*8+b)) = W(row+2*(a*8+b))+cr*h
                    W(row+2*(a*8+b)+1) = W(row+2*(a*8+b)+1)-ci*h
      for j in 0..<3:
        let kb = cmCutKB+j*128
        for e in 0..<64:
          var sr = 0.0
          var si = 0.0
          for nu in 0..<4:
            let kr = W(cmCutRow+nu*128+2*e)
            let ki = W(cmCutRow+nu*128+2*e+1)
            sr = sr+kr*ur[3*nu+j]-ki*ui[3*nu+j]
            si = si+kr*ui[3*nu+j]+ki*ur[3*nu+j]
          W(kb+2*e) = sr
          W(kb+2*e+1) = si
      for i in 0..<3:
        let cr = ur[3*mu+i]
        let ci = -ui[3*mu+i]
        for j in 0..<3:
          let kb = cmCutKB+j*128
          for a in 0..<8:
            for b in 0..<8:
              let kr = W(kb+2*(a*8+b))
              let ki = W(kb+2*(a*8+b)+1)
              let at = cmCutKT+2*((i*8+a)*24+j*8+b)
              W(at) = W(at)+cr*kr-ci*ki
              W(at+1) = W(at+1)+cr*ki+ci*kr
    for i in 0..<24:
      for j in i..<24:
        let p = cmCutKT+2*(i*24+j)
        let q = cmCutKT+2*(j*24+i)
        let sr = 0.5*(W(p)+W(q))
        let si = 0.5*(W(p+1)-W(q+1))
        W(p) = sr
        W(p+1) = si
        W(q) = sr
        W(q+1) = -si
    lamK = cmMin(lamK, hermitianLowest(ws, stride, cmCutKT, 24))
    # M = Σ_m conj(kt_m) [L_m − e^{ik_m} L_m E_m] (in the KB area), then −(M + M†)/2
    for k in 0..<128: W(cmCutKB+k) = 0.0
    for q in 0..<4:
      if nn[q] == 0: continue
      let ar = ktr[q]
      let ai = -kti[q]
      let er = cmCos(kq[q])
      let ei = cmSin(kq[q])
      let br = ar*er-ai*ei
      let bi = ar*ei+ai*er
      for e in 0..<64:
        let l = W(cmCutFP+2*q*64+e)
        let le = W(cmCutFP+(2*q+1)*64+e)
        W(cmCutKB+2*e) = W(cmCutKB+2*e)+ar*l-br*le
        W(cmCutKB+2*e+1) = W(cmCutKB+2*e+1)+ai*l-bi*le
    for a in 0..<8:
      for b in 0..<8:
        W(cmCutM+2*(a*8+b)) = -0.5*(W(cmCutKB+2*(a*8+b))+W(cmCutKB+2*(b*8+a)))
        W(cmCutM+2*(a*8+b)+1) = -0.5*(W(cmCutKB+2*(a*8+b)+1)-W(cmCutKB+2*(b*8+a)+1))
    lamFP = cmMin(lamFP, hermitianLowest(ws, stride, cmCutM, 8))

proc constantModeCutSample(cc: array[4, C3]; ell, c1: float64; quanta: array[4, float64]; ws: CmOut;
                           stride: int; output: CmOut) {.cmInline.} =
  ## λ_K and λ_FP for one sample in root units (C = ℓc), into output[0] and output[1].
  var c {.noinit.}: array[4, C3]
  let inv = 1.0/ell
  for mu in 0..<4:
    for i in 0..<9:
      c[mu].re[i] = cc[mu].re[i]*inv
      c[mu].im[i] = cc[mu].im[i]*inv
  var lamK, lamFP: float64
  constantModeCut(c, quanta, c1, ws, stride, lamK, lamFP)
  output[0] = lamK
  output[1] = lamFP

proc constantModeSample(cc: array[4, C3]; ell, volume, c1: float64; nodes: CmOut; nodeCount: int;
                         fixedStep, kappa: float64; always, cut: bool; quanta: array[4, float64];
                         ws: CmOut; wsStride: int; output: CmOut) {.cmInline.} =
  ## One sample of the constant-mode integrand (see the header for the output layout).
  ## nodes are ascending flow times τ = t/a². The flow uses the fixed step when it is
  ## positive, otherwise min(node spacing, kappa/stiffness). With cut, λ_K and λ_FP are
  ## evaluated (quanta[μ] = 2π/N_μ, workspace ws of cmCutWork doubles with stride wsStride).
  for i in 0..<cmStride+3*nodeCount: output[i] = 0.0
  var local, converged: bool
  var sweeps = 0
  var logJ = 0.0
  let inside = domainTest(cc, local, converged, sweeps, logJ)
  output[0] = (if inside: 1.0 else: 0.0)
  output[1] = (if converged: 1.0 else: 0.0)
  output[2] = float64(sweeps)
  output[3] = (if local: 1.0 else: 0.0)
  output[4] = logJ
  if not inside and not always: return
  var c {.noinit.}: array[4, C3]
  let inv = 1.0/ell
  for mu in 0..<4:
    for i in 0..<9:
      c[mu].re[i] = cc[mu].re[i]*inv
      c[mu].im[i] = cc[mu].im[i]*inv
  var haar, stiffness: float64
  logHaarAndSpread(c, haar, stiffness)
  output[6] = haar
  output[8] = stiffness
  for mu in 0..<4:
    for nu in 0..<4: output[9+4*mu+nu] = c3TraceRe(c[mu], c[nu])
  for p in 0..<6: output[25+p] = c3Comm2(c[planeFirst(p)], c[planeSecond(p)])
  if cut:
    var lamK, lamFP: float64
    constantModeCut(c, quanta, c1, ws, wsStride, lamK, lamFP)
    output[31] = lamK
    output[32] = lamFP
    output[33] = 1.0
  var u {.noinit.}: array[4, C3]
  for mu in 0..<4: c3Expi(c[mu], u[mu])
  var plaq, rect: float64
  plaquetteRectangle(u, plaq, rect)
  output[5] = volume*((1-8*c1)*plaq+c1*rect)
  var step = fixedStep
  if not (step > 0):
    step = (if stiffness > 0: kappa/stiffness else: 1e300)
  var t = 0.0
  var steps = 0
  for k in 0..<nodeCount:
    let target = nodes[k]
    while t < target-1e-12:
      let eps = cmMin(step, target-t)
      rk3Step(u, eps)
      t = t+eps
      steps = steps+1
    plaquetteRectangle(u, plaq, rect)
    output[cmStride+k] = volume*plaq
    output[cmStride+nodeCount+k] = volume*(5.0/3*plaq-rect/12)
    output[cmStride+2*nodeCount+k] = volume*cloverEnergy(u)
  output[7] = float64(steps)
