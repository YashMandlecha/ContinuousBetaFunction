## One-loop normalization with the constant modes integrated exactly
## (research_notes/fv-one-loop-2026-11-12/exact_constant_mode: ASSEMBLY.md §1–2 and §6,
## EVALUATION_PLAN.md Stage 2, PORT_MAP.md).
##
##   X_L/g² = ⟨e_cl/g² + e_1⟩_ν + g² K_ord,L,   N_L = X_L/G,   G = g²[1 + g²(k_I − s_MS)].
##
## The constant links are sampled on the Cartan hexagon product times the 18 off-diagonal
## directions (maximal-diagonal slice, canonical-ascent domain), with scrambled Sobol points
## shared by all couplings, flow times and observables. The integrand is the jet form of
## eval/jet_form.py and eval/l3t_sample.py: exact constant-link action, Haar density and
## Wilson flow; exact commuting one-loop weight and energy from the per-root tables (log Q and
## the shifted traces, closed-form p = 0 term added per root) and the exact sea determinant;
## the off-diagonal dependence through the center jets (mass shift, Gram quartic, plane
## constants n_p and m_p, per direction and plane) and the full sea background jet.
## Per sample:
##   log w = Σ_α log Q'(ρ_α) + log j(c) − Σ_μ ω_μ tr b_μ² − [P4_w(G_c) − P4_w(G_h)]
##           − Σ_p n_p S_p(c) + log D(h) − [W_sea(c) − W_sea(h)]
##   (e_1 − q0)/α = Σ_α Σ_{p≠0}[f(p+φ_α) − f(p)] + Σ_μ d̄_μ tr b_μ² + P4_e(G_c) − P4_e(G_h)
##           + Σ_p (m_p/α) S_p(c)
##   e_cl/α = V s_O(U(τ)),  dν = d⁸h d¹⁸b J exp(−V s_LW/g²) w χ.
## The cut χ of CUT.md multiplies each sample's weight: χ = s(λ_K/γ_K) s(λ_FP/γ_FP), s the C^∞ step
## from 0 at lo to 1 at hi, with λ from the per-sample integrand and γ the same minima over a scan
## of commuting tuples of the geometry (eval/gamma_l3t.py). The reference cut (lo, hi) = (1/4, 1/2)
## gives N_L; the comparison cut (1/8, 1/4) is evaluated on the same samples, and the difference
## of the two N_L is a signed systematic loading.
import std/[algorithm, math]
import compact, loop_request, loop_center_jets, loop_center_sea, loop_sea_request
from loop_center_wilson import centerPlanes
import loop_sea_inputs
import loop_compact_fields, loop_compact_tables, loop_workers
when defined(gfrgHip):
  import loop_constant_mode_gpu

include loop_constant_mode_arithmetic

const
  cmDimensions = 28
  cmBits = 52
  cmPolynomials = [1'u64, 3, 7, 11, 13, 19, 25, 37, 41, 47, 55, 59, 61, 67, 91, 97, 103, 109, 115,
                   131, 137, 143, 145, 157, 167, 171, 185, 191]
  cmNumerators = [
    [0'u64, 0, 0, 0, 0, 0, 0], [1'u64, 0, 0, 0, 0, 0, 0], [1'u64, 3, 0, 0, 0, 0, 0],
    [1'u64, 3, 1, 0, 0, 0, 0], [1'u64, 1, 1, 0, 0, 0, 0], [1'u64, 1, 3, 3, 0, 0, 0],
    [1'u64, 3, 5, 13, 0, 0, 0], [1'u64, 1, 5, 5, 17, 0, 0], [1'u64, 1, 5, 5, 5, 0, 0],
    [1'u64, 1, 7, 11, 19, 0, 0], [1'u64, 1, 5, 1, 1, 0, 0], [1'u64, 1, 1, 3, 11, 0, 0],
    [1'u64, 3, 5, 5, 31, 0, 0], [1'u64, 3, 3, 9, 7, 49, 0], [1'u64, 1, 1, 15, 21, 21, 0],
    [1'u64, 3, 1, 13, 27, 49, 0], [1'u64, 1, 1, 15, 7, 5, 0], [1'u64, 3, 1, 15, 13, 25, 0],
    [1'u64, 1, 5, 5, 19, 61, 0], [1'u64, 3, 7, 11, 23, 15, 103], [1'u64, 3, 7, 13, 13, 15, 69],
    [1'u64, 1, 3, 13, 7, 35, 63], [1'u64, 3, 5, 9, 1, 25, 53], [1'u64, 3, 1, 13, 9, 35, 107],
    [1'u64, 3, 1, 5, 27, 61, 31], [1'u64, 1, 5, 11, 19, 41, 61], [1'u64, 3, 5, 3, 3, 13, 69],
    [1'u64, 1, 7, 13, 1, 19, 1]]
  cmMask = (1'u64 shl cmBits)-1
  cmSeedBase = 0x5EED_C0DE_2026_1126'u64
  ## Scrambles are independent replicates: replicate r uses SplitMix64 seeded with
  ## cmSeedBase + r. The same seeds serve every request, so replicate r of different
  ## requests shares its scramble.

type
  ConstantModeSettings* = object
    couplings*: seq[float64]   ## couplings g (the bare g0 = sqrt(10/β) for tree-level LW)
    points*, replicates*: int  ## Sobol points per replicate (a power of two) and replicates
    firstReplicate*: int       ## scramble index of the first replicate (0 by default)
    ordinary*: bool            ## include g² K_ord,L (false only to time the constant-mode stages)
    fixedStep*, kappa*: float64
      ## Flow step: fixedStep when positive, otherwise min(node spacing, kappa/stiffness),
      ## stiffness = Σ_μ (spread of the eigenvalues of c_μ)².
    cut*: bool                 ## the cut χ of CUT.md (χ = 1 when false)
  CmJets* = object
    ## Jet coefficients in physical link angles (PORT_MAP.md §5). Weight: −log w without the
    ## Haar share (the Haar density is exact). Energy: e_1/α per observable and node.
    omega*, weightA*: array[4, float64]
    weightB*: array[16, float64]
    weightPlanes*: array[6, float64]
    energyMass*, energyA*: seq[array[4, float64]]   ## [op*nodes+k]
    energyB*: seq[array[16, float64]]
    energyPlanes*: seq[array[6, float64]]
  CmSea = object
    active: bool
    plan: HISQSeaPlan
    tensors: UniformTensors
    moment: array[256, float64]
  CmSetup* = object
    request*: LoopRequest       ## the request at the node times
    nodes*: seq[float64]        ## ascending flow times τ of the integral
    ell*, volume*: float64
    gauge: CompactGauge
    tables: CompactTables
    useTables*: bool
    jets*: CmJets
    cut*: bool                  ## evaluate λ_K, λ_FP and χ
    quanta*: array[4, float64]  ## 2π/N_μ
    gammaK*, gammaFP*: float64  ## γ_K and γ_FP of the geometry (CUT.md)
    sea: CmSea
    columns: seq[int]           ## GPU energy column of each requested observable
  ConstantModeNodes* = object
    ## The integral at the nodes. y = (⟨e_cl/g² + e_1⟩ − q0)/α, index [(op*couplings+g)*nodes+k].
    nodes*, couplings*: seq[float64]
    y*: seq[float64]
    leaveOut*: seq[seq[float64]]     ## y without replicate r (jackknife), same index
    yComparison*: seq[float64]       ## y with the comparison cut, same index
    leaveOutComparison*: seq[seq[float64]]
    cut*: bool
    gammaK*, gammaFP*: float64
    cutReference*, cutComparison*: int    ## domain samples with χ < 1 for each cut
    smallestK*, smallestFP*: float64      ## smallest λ_K/γ_K and λ_FP/γ_FP over the domain samples
    points*, hexagon*, inside*, unconverged*, maxSteps*: int
    rootLogError*, rootTraceError*: float64   ## largest per-root table or line error
    flowSeconds*: float64

  Sobol28 = object
    used: uint64
    point: array[cmDimensions, uint64]
    directions: array[cmDimensions, array[cmBits, uint64]]

proc splitMix(state: var uint64): uint64 =
  state += 0x9e3779b97f4a7c15'u64
  var z = state
  z = (z xor (z shr 30))*0xbf58476d1ce4e5b9'u64
  z = (z xor (z shr 27))*0x94d049bb133111eb'u64
  z xor (z shr 31)

proc initSobol28(seed: uint64; scrambled = true): Sobol28 =
  ## Joe–Kuo directions (new-joe-kuo-6.21201, SIAM J. Sci. Comput. 30 (2008) 2635,
  ## doi:10.1137/070709359) for 28 dimensions, with the linear matrix scramble and digital
  ## shift of loop_sobol.initSobol.
  var state = seed
  for d in 0..<cmDimensions:
    var direction: array[cmBits, uint64]
    if d == 0:
      for j in 0..<cmBits: direction[j] = 1'u64 shl (cmBits-1-j)
    else:
      let polynomial = cmPolynomials[d]
      var degree = 0
      while (polynomial shr (degree+1)) != 0: inc degree
      for j in 0..<degree: direction[j] = cmNumerators[d][j] shl (cmBits-1-j)
      for j in degree..<cmBits:
        var v = direction[j-degree] xor (direction[j-degree] shr degree)
        for k in 1..<degree:
          if ((polynomial shr (degree-k)) and 1'u64) != 0: v = v xor direction[j-k]
        direction[j] = v
    if scrambled:
      result.point[d] = splitMix(state) and cmMask
      var rows: array[cmBits, uint64]
      for bit in 0..<cmBits:
        let leading = cmMask xor ((2'u64 shl bit)-1)
        rows[bit] = (splitMix(state) and leading) or (1'u64 shl bit)
      for j, v in direction:
        var scrambledValue = 0'u64
        for i, row in rows:
          var x = v and row
          var parity = 0'u64
          while x != 0:
            parity = parity xor 1
            x = x and (x-1)
          scrambledValue = scrambledValue or (parity shl i)
        result.directions[d][j] = scrambledValue
    else:
      result.directions[d] = direction

proc draw(s: var Sobol28; u: var array[cmDimensions, float64]) =
  ## The next point, at the centers of the 2^-52 cells (never 0 or 1).
  for d in 0..<cmDimensions: u[d] = (float64(s.point[d])+0.5)*pow(2.0, -float64(cmBits))
  inc s.used
  var change = 0
  var x = s.used
  while (x and 1) == 0:
    x = x shr 1
    inc change
  if change < cmBits:
    for d in 0..<cmDimensions: s.point[d] = s.point[d] xor s.directions[d][change]

proc inverseNormal(p: float64): float64 =
  ## Wichura, Algorithm AS 241 (PPND16), Appl. Statist. 37 (1988) 477.
  let q = p-0.5
  if abs(q) <= 0.425:
    let r = 0.180625-q*q
    return q*(((((((2.5090809287301226727e3*r+3.3430575583588128105e4)*r+6.7265770927008700853e4)*r+
      4.5921953931549871457e4)*r+1.3731693765509461125e4)*r+1.9715909503065514427e3)*r+
      1.3314166789178437745e2)*r+3.3871328727963666080e0)/
      (((((((5.2264952788528545610e3*r+2.8729085735721942674e4)*r+3.9307895800092710610e4)*r+
      2.1213794301586595867e4)*r+5.3941960214247511077e3)*r+6.8718700749205790830e2)*r+
      4.2313330701600911252e1)*r+1.0)
  var r = if q < 0: p else: 1-p
  r = sqrt(-ln(r))
  if r <= 5:
    r -= 1.6
    result = (((((((7.74545014278341407640e-4*r+2.27238449892691845833e-2)*r+2.41780725177450611770e-1)*r+
      1.27045825245236838258e0)*r+3.64784832476320460504e0)*r+5.76949722146069140550e0)*r+
      4.63033784615654529590e0)*r+1.42343711074968357734e0)/
      (((((((1.05075007164441684324e-9*r+5.47593808499534494600e-4)*r+1.51986665636164571966e-2)*r+
      1.48103976427480074590e-1)*r+6.89767334985100004550e-1)*r+1.67638483018380384940e0)*r+
      2.05319162663775882187e0)*r+1.0)
  else:
    r -= 5
    result = (((((((2.01033439929228813265e-7*r+2.71155556874348757815e-5)*r+1.24266094738807843860e-3)*r+
      2.65321895265761230930e-2)*r+2.96560571828504891230e-1)*r+1.78482653991729133580e0)*r+
      5.46378491116411436990e0)*r+6.65790464350110377720e0)/
      (((((((2.04426310338993978564e-15*r+1.42151175831644588870e-7)*r+1.84631831751005468180e-5)*r+
      7.86869131145613259100e-4)*r+1.48753612908506148525e-2)*r+1.36929880922735805310e-1)*r+
      5.99832206555887937690e-1)*r+1.0)
  if q < 0: result = -result

# ------------------------------------------------------------------------------------------ proposal
# The prototype's proposal (eval/phys_main.py, eval/l3t_sample.py) in root units r = ℓφ:
# roots from an equal mixture of the uniform density on the hexagon product and, at each
# coupling's scale s = √g, a three-term mixture of products of 4-dimensional Student-t
# densities (ν = 1, one term per pair of roots); the off-diagonal amplitudes from an equal
# mixture of Gaussians with precisions proposal_precision(y/s²)·f/s², f = 1, 1/4.
# Sobol coordinates: [0] root component, [1..8] roots, [9] off-diagonal component, [10..27] normals.

proc studentLog(r: CompactVector): float64 =
  ## log density of the 4-dimensional Student t with ν = 1, unit scale (finite_g.t_logpdf).
  lgamma(2.5)-lgamma(0.5)-2*ln(PI)-2.5*ln(1+radius2(r))

proc studentPoint(u: openArray[float64]; first: int): CompactVector =
  ## Inverse CDF: radius from F(R) = 1 − 3w/2 + w³/2, w = (1+R²)^(−1/2); direction uniform on S³.
  let w = 2*cos(arccos(u[first]-1)/3+4*PI/3)
  let w2 = max(w*w, 1e-300)
  let radius = sqrt(max(0.0, 1/w2-1))
  let a = sqrt(1-u[first+1])
  let b = sqrt(u[first+1])
  result = [radius*a*cos(2*PI*u[first+2]), radius*a*sin(2*PI*u[first+2]),
            radius*b*cos(2*PI*u[first+3]), radius*b*sin(2*PI*u[first+3])]

proc logSumExp(values: openArray[float64]): float64 =
  var top = -Inf
  for v in values: top = max(top, v)
  if top == -Inf: return -Inf
  var total = 0.0
  for v in values: total += exp(v-top)
  top+ln(total)

proc proposalPrecision(y: float64): float64 =
  if y < 2: 4/y else: y+4/y

type CmSample = object
  r1, r2: CompactVector
  logq: float64
  hexagon: bool
  c: array[72, float64]

proc mapSample(u: array[cmDimensions, float64]; scales: seq[float64];
               half: CompactVector): CmSample =
  let k = scales.len
  let x = u[0]*float64(k+1)
  let comp = min(int(x), k)
  if comp == 0:
    for mu in 0..3:
      let y = u[1+2*mu]*3
      let face = min(int(y), 2)
      let s = (y-float64(face))*half[mu]
      let t = u[2+2*mu]*half[mu]
      # rhombi spanned by (1,0), (−1,1), (0,−1) in (h1, h2)
      var h1, h2: float64
      case face
      of 0: (h1, h2) = (s-t, t)
      of 1: (h1, h2) = (-s, s-t)
      else: (h1, h2) = (t, -s)
      result.r1[mu] = h1-h2
      result.r2[mu] = h1+2*h2
  else:
    let scale = scales[comp-1]
    let pair = min(int((x-float64(comp))*3), 2)
    let a = studentPoint(u, 1)
    let b = studentPoint(u, 5)
    for mu in 0..3:
      case pair
      of 0: (result.r1[mu], result.r2[mu]) = (a[mu], b[mu])
      of 1: (result.r1[mu], result.r2[mu]) = (b[mu]-a[mu], a[mu])
      else: (result.r1[mu], result.r2[mu]) = (b[mu], a[mu]-b[mu])
      result.r1[mu] *= scale
      result.r2[mu] *= scale
  var h: array[3, CompactVector]
  result.hexagon = true
  for mu in 0..3:
    h[0][mu] = (2*result.r1[mu]+result.r2[mu])/3
    h[1][mu] = (result.r2[mu]-result.r1[mu])/3
    h[2][mu] = -(result.r1[mu]+2*result.r2[mu])/3
    for j in 0..2:
      if abs(h[j][mu]) > half[mu]: result.hexagon = false
  # root density
  var terms = newSeq[float64](k+1)
  terms[0] = -Inf
  if result.hexagon:
    terms[0] = 0
    for mu in 0..3: terms[0] -= ln(9*half[mu]*half[mu])
  for i, scale in scales:
    var r1, r2, r3: CompactVector
    for mu in 0..3:
      r1[mu] = result.r1[mu]/scale
      r2[mu] = result.r2[mu]/scale
      r3[mu] = r1[mu]+r2[mu]
    let t1 = studentLog(r1)
    let t2 = studentLog(r2)
    let t3 = studentLog(r3)
    terms[i+1] = logSumExp([t1+t2, t2+t3, t3+t1])-ln(3.0)-8*ln(scale)
  result.logq = logSumExp(terms)-ln(float64(k+1))
  # off-diagonal amplitudes z_a ⊥ ρ_a
  var rho: array[3, CompactVector]
  var y: array[3, float64]
  for mu in 0..3:
    rho[0][mu] = result.r1[mu]
    rho[1][mu] = result.r2[mu]
    rho[2][mu] = result.r1[mu]+result.r2[mu]
  for a in 0..2: y[a] = radius2(rho[a])
  let pick = min(int(u[9]*float64(2*k)), 2*k-1)
  let s = scales[pick div 2]
  let f = if pick mod 2 == 0: 1.0 else: 0.25
  var zr, zi: array[3, CompactVector]
  for a in 0..2:
    let c = proposalPrecision(y[a]/(s*s))/(s*s)*f
    # orthonormal basis of ρ_a^⊥: columns j ≠ m of the Householder reflection taking e_m to ±ρ̂
    var basis: array[3, CompactVector]
    let norm = sqrt(y[a])
    if norm == 0:
      for j in 0..2: basis[j][j+1] = 1
    else:
      var m = 0
      for mu in 1..3:
        if abs(rho[a][mu]) > abs(rho[a][m]): m = mu
      var w: CompactVector
      for mu in 0..3: w[mu] = rho[a][mu]/norm
      w[m] += (if w[m] >= 0: 1.0 else: -1.0)
      let ww = radius2(w)
      var col = 0
      for j in 0..3:
        if j == m: continue
        for mu in 0..3: basis[col][mu] = (if mu == j: 1.0 else: 0.0)-2*w[mu]*w[j]/ww
        inc col
    let sigma = 1/(2*sqrt(c))
    for j in 0..2:
      let nr = inverseNormal(u[10+6*a+j])*sigma
      let ni = inverseNormal(u[13+6*a+j])*sigma
      for mu in 0..3:
        zr[a][mu] += basis[j][mu]*nr
        zi[a][mu] += basis[j][mu]*ni
  var bterms = newSeq[float64](2*k)
  for i in 0..<2*k:
    let si = scales[i div 2]
    let fi = if i mod 2 == 0: 1.0 else: 0.25
    var total = 0.0
    for a in 0..2:
      let c = proposalPrecision(y[a]/(si*si))/(si*si)*fi
      total += 3*ln(c/(2*PI))-2*c*(radius2(zr[a])+radius2(zi[a]))
    bterms[i] = total
  result.logq += logSumExp(bterms)-ln(float64(2*k))
  for mu in 0..3:
    let base = mu*18
    for j in 0..2: result.c[base+4*j] = h[j][mu]
    for a in 0..2:
      let j = pairFirst(a)
      let l = pairSecond(a)
      result.c[base+3*j+l] = zr[a][mu]
      result.c[base+9+3*j+l] = zi[a][mu]
      result.c[base+3*l+j] = zr[a][mu]
      result.c[base+9+3*l+j] = -zi[a][mu]

# ----------------------------------------------------------------------------------------- jets
proc gramPolynomial(a: array[4, float64]; b: array[16, float64]; g: array[16, float64]): float64 =
  ## Σ_μ a_μ G_μμ² + Σ_{μ<ν} b_μν (G_μμ G_νν + 2 G_μν²)
  for mu in 0..3:
    result += a[mu]*g[5*mu]*g[5*mu]
    for nu in mu+1..3:
      result += b[4*mu+nu]*(g[5*mu]*g[5*nu]+2*g[4*mu+nu]*g[4*mu+nu])

proc jetsFromCenter*(jets: openArray[CenterJets]; nodes: int): CmJets =
  ## Direction- and plane-resolved jets (PORT_MAP.md §5, ENERGY.md §5.4).
  let weight = jets[0]
  result.omega = weight.omega
  let wg = weight.weightGram(haar = false)
  result.weightA = wg.a
  result.weightB = wg.b
  result.weightPlanes = weight.weightPlaneConstants
  for op, j in jets:
    for k in 0..<nodes:
      let alpha = j.alpha(k)
      var mass: array[4, float64]
      let m = j.energyMass(k)
      for mu in 0..3: mass[mu] = m[mu]/alpha
      result.energyMass.add mass
      let eg = j.energyGram(k)
      result.energyA.add eg.a
      result.energyB.add eg.b
      var planes = j.energyPlaneConstants(k)
      for p, (a, b) in centerPlanes:
        planes[p] += 2*(j.axisMean[k*4+a]+j.axisMean[k*4+b])
      result.energyPlanes.add planes

proc seaLogJet(t: UniformTensors; moment: array[256, float64]; c: array[4, C3]): float64 =
  ## W2 + W4 of −log D at the background c (physical link angles), from the sheet-averaged
  ## uniform tensors: the transcription of eval/l3t_terms.SeaJets.W.
  var gram: array[16, float64]
  var cn: array[16, float64]
  var comm: array[16, C3]
  var p, q: C3
  for a in 0..3:
    for b in 0..3:
      gram[4*a+b] = c3TraceRe(c[a], c[b])
      c3Mul(c[a], c[b], p)
      c3Mul(c[b], c[a], q)
      for i in 0..<9:
        comm[4*a+b].re[i] = p.re[i]-q.re[i]
        comm[4*a+b].im[i] = p.im[i]-q.im[i]
      cn[4*a+b] = c3Frob2(comm[4*a+b])
  var m2, variance, m4: float64
  for ab in 0..<16:
    m2 += t.quadratic[ab]*gram[ab]
    for cd in 0..<16:
      variance += (moment[16*ab+cd]-t.quadratic[ab]*t.quadratic[cd])*gram[ab]*gram[cd]
  for a in 0..3:
    for b in 0..3:
      for x in 0..3:
        for d in 0..3:
          let sym = (gram[4*a+b]*gram[4*x+d]+gram[4*a+x]*gram[4*b+d]+gram[4*a+d]*gram[4*b+x])/6
          m4 += t.quartic[((a*4+b)*4+x)*4+d]*sym
  var cg: array[64, float64]   # cg[a][b][x] = Re <[c_a,c_b],[c_a,c_x]>
  for a in 0..3:
    for b in 0..3:
      for x in 0..3:
        var s = 0.0
        for i in 0..<9:
          s += comm[4*a+b].re[i]*comm[4*a+x].re[i]+comm[4*a+b].im[i]*comm[4*a+x].im[i]
        cg[(a*4+b)*4+x] = s
  for x in 0..3:
    var ac = 0.0
    for y in 0..3:
      m4 += t.pair[4*x+y]*cn[4*x+y]
      ac += cn[4*x+y]
      var pc = 0.0
      for a in 0..3: pc += cg[(a*4+x)*4+y]
      m4 += t.phase[4*x+y]*pc
      for z in 0..3: m4 += t.mixed[(x*4+y)*4+z]*cg[(z*4+x)*4+y]
    m4 += t.amplitude[x]*ac
  m2+m4-variance/2

# ------------------------------------------------------------------------------------- the setup
proc evaluateCut*(samples: var seq[float64]; count: int; ell, c1: float64; quanta: array[4, float64];
                 useGpu: bool; workers: int): seq[float64] =
  ## λ_K and λ_FP (two values per sample) of samples in root units.
  result = newSeq[float64](2*count)
  if count == 0: return
  when defined(gfrgHip):
    if useGpu:
      let rc = fv_constant_mode_cut_gpu(cint(count), cast[ptr UncheckedArray[float64]](addr samples[0]), ell, c1,
                                        quanta, cast[ptr UncheckedArray[float64]](addr result[0]))
      if rc != 0: raise newException(LoopNumericalError, "constant-mode cut GPU evaluation failed (" & $rc & ")")
      return
  let source = addr samples
  let target = addr result
  const batch = 64
  orderedJobs((count+batch-1) div batch, max(1, workers), proc (job: int) =
    var ws = newSeq[float64](cmCutWork)
    for i in job*batch..<min(count, (job+1)*batch):
      var cc: array[4, C3]
      for mu in 0..3:
        for k in 0..<9:
          cc[mu].re[k] = source[][i*72+mu*18+k]
          cc[mu].im[k] = source[][i*72+mu*18+9+k]
      constantModeCutSample(cc, ell, c1, quanta, cast[CmOut](addr ws[0]), 1, cast[CmOut](addr target[][2*i])))

proc cutScales*(extents: array[4, int]; c1: float64; useGpu: bool; workers: int): tuple[k, fp: float64] =
  ## γ_K and γ_FP: the smallest λ_K and λ_FP over commuting tuples of the hexagon product
  ## (eval/gamma_l3t.py). Directions 0–2 range over the centre, the 6 vertices and the 6 edge
  ## midpoints of their hexagon; direction 3 is at one representative of each class (centre,
  ## vertex, edge midpoint), which covers every class under the simultaneous Weyl
  ## permutations and charge conjugation. 2000 uniform random tuples are added.
  var quanta: array[4, float64]
  for mu in 0..3: quanta[mu] = 2*PI/float64(extents[mu])
  proc point(index: int; a: float64): array[3, float64] =
    let h = a/2
    case index
    of 0: [0.0, 0.0, 0.0]
    of 1: [a, -a, 0.0]
    of 2: [a, 0.0, -a]
    of 3: [-a, a, 0.0]
    of 4: [0.0, a, -a]
    of 5: [-a, 0.0, a]
    of 6: [0.0, -a, a]
    of 7: [a, -h, -h]
    of 8: [-h, a, -h]
    of 9: [-h, -h, a]
    of 10: [-a, h, h]
    of 11: [h, -a, h]
    else: [h, h, -a]
  var tuples: seq[array[4, array[3, float64]]]
  var side: array[4, float64]
  for mu in 0..3: side[mu] = 2*PI/(3*float64(extents[mu]))
  for t in [0, 1, 7]:
    for a in 0..12:
      for b in 0..12:
        for c in 0..12:
          tuples.add [point(a, side[0]), point(b, side[1]), point(c, side[2]), point(t, side[3])]
  var state = 0x6A09E667F3BCC909'u64
  proc uniform(state: var uint64): float64 = float64(splitMix(state) shr 11)*pow(2.0, -53)
  for r in 0..<2000:
    var tup: array[4, array[3, float64]]
    for mu in 0..3:
      let a = side[mu]
      while true:
        let h1 = (2*uniform(state)-1)*a
        let h2 = (2*uniform(state)-1)*a
        if abs(h1+h2) <= a:
          tup[mu] = [h1, h2, -h1-h2]
          break
    tuples.add tup
  var samples = newSeq[float64](72*tuples.len)
  for n, tup in tuples:
    for mu in 0..3:
      for j in 0..2: samples[n*72+mu*18+4*j] = tup[mu][j]
  let lam = evaluateCut(samples, tuples.len, 1.0, c1, quanta, useGpu, workers)
  result = (Inf, Inf)
  for n in 0..<tuples.len:
    result.k = min(result.k, lam[2*n])
    result.fp = min(result.fp, lam[2*n+1])
  if not (result.k > 0 and result.fp > 0 and result.k < Inf and result.fp < Inf):
    raise newException(LoopNumericalError, "the constant-mode cut scales are not positive")

proc constantModeSetup*(request: LoopRequest; nodes: seq[float64]; jets: CmJets;
                        sea: HISQSeaPlan; projection: ptr CenterProjection; cut = true;
                        scales = (0.0, 0.0)): CmSetup =
  ## Geometry, per-root tables or direct sums at the node times, the jets and the cut scales
  ## (scanned here unless given as (γ_K, γ_FP)).
  if request.flowC1 != 0:
    raise newException(LoopNumericalError, "the constant-mode normalization requires Wilson flow")
  result.request = request
  result.request.times = nodes
  result.nodes = nodes
  result.volume = 1.0
  for n in request.extents: result.volume *= float64(n)
  result.ell = sqrt(sqrt(result.volume))
  result.jets = jets
  result.cut = cut
  for mu in 0..3: result.quanta[mu] = 2*PI/float64(request.extents[mu])
  if cut:
    for n in request.extents:
      if n < 3: raise newException(LoopNumericalError, "the constant-mode cut requires extents of at least 3")
    if scales[0] > 0 and scales[1] > 0: (result.gammaK, result.gammaFP) = scales
    else: (result.gammaK, result.gammaFP) = cutScales(request.extents, request.gaugeC1, request.useGpu, request.workers)
  for op in request.observables:
    result.columns.add (case op
      of energyPlaquette: 0
      of energySymanzik: 1
      of energyClover: 2)
  result.gauge = initCompactGauge(result.request)
  if sea != nil:
    if projection == nil:
      raise newException(LoopNumericalError, "the constant-mode sea jets require the center projection")
    result.sea = CmSea(active: true, plan: sea)
    let tensors = seaTensors(projection[])
    result.sea.tensors = tensors.mean
    result.sea.moment = tensors.moment
  # Tables replace the direct one-root sums from the volume at which the compact stage
  # switches (loop_compact_rays.ensureTables). Stated targets: 1e-9 in log Q and 1e-8 in
  # each trace column, the floors of the compact stage.
  result.useTables = result.volume >= 4096
  if result.useTables:
    let workers = max(1, request.workers)
    buildLogTable(result.tables, result.gauge, workers, 1e-9)
    buildTraceTable(result.tables, result.gauge, workers, 1e-8)

proc evaluateSamples(setup: CmSetup; samples: var seq[float64]; count: int; fixedStep, kappa: float64;
                     always: bool; output: var seq[float64]) =
  let nn = setup.nodes.len
  let stride = cmStride+3*nn
  output.setLen(count*stride)
  if count == 0: return
  var nodes = setup.nodes
  when defined(gfrgHip):
    if setup.request.useGpu:
      let rc = fv_constant_mode_gpu(cint(count), cast[ptr UncheckedArray[float64]](addr samples[0]),
        setup.ell, setup.volume, setup.request.gaugeC1, cast[ptr UncheckedArray[float64]](addr nodes[0]),
        cint(nn), fixedStep, kappa, cint(always), cint(setup.cut), setup.quanta,
        cast[ptr UncheckedArray[float64]](addr output[0]))
      if rc != 0: raise newException(LoopNumericalError, "constant-mode GPU evaluation failed (" & $rc & ")")
      return
  let source = addr samples
  let target = addr output
  let times = addr nodes
  let ell = setup.ell
  let volume = setup.volume
  let c1 = setup.request.gaugeC1
  let cut = setup.cut
  let quanta = setup.quanta
  const batch = 64
  orderedJobs((count+batch-1) div batch, max(1, setup.request.workers), proc (job: int) =
    var ws = newSeq[float64](if cut: cmCutWork else: 1)
    for i in job*batch..<min(count, (job+1)*batch):
      var cc: array[4, C3]
      for mu in 0..3:
        for k in 0..<9:
          cc[mu].re[k] = source[][i*72+mu*18+k]
          cc[mu].im[k] = source[][i*72+mu*18+9+k]
      constantModeSample(cc, ell, volume, c1, cast[CmOut](addr times[][0]), nn, fixedStep, kappa, always, cut,
                         quanta, cast[CmOut](addr ws[0]), 1, cast[CmOut](addr target[][i*stride])))

proc smoothStep(x, lo, hi: float64): float64 =
  ## The C^∞ step from 0 at lo to 1 at hi (eval/combine_phys.smooth_step).
  let t = min(1.0, max(0.0, (x-lo)/(hi-lo)))
  proc f(s: float64): float64 = (if s > 0: exp(-1/s) else: 0.0)
  f(t)/(f(t)+f(1-t))

proc cutFactor*(k, fp, lo, hi: float64): float64 =
  ## χ = s(λ_K/γ_K) s(λ_FP/γ_FP).
  smoothStep(k, lo, hi)*smoothStep(fp, lo, hi)

type CmTerms* = object
  ## Per-sample terms of the integrand (the check path reads them).
  inside*: seq[bool]
  logJ*, action*, logHaar*, roots*, weightMass*, weightGram*, weightPlane*, sea*: seq[float64]
  energy*: seq[float64]       ## [(i*ops+op)*nodes+k]: (e_1 − q0)/α without the plane term
  energyPlane*: seq[float64]  ## [(i*ops+op)*nodes+k]
  classical*: seq[float64]    ## [(i*ops+op)*nodes+k]: V s_O(U(τ_k))
  cut*: seq[float64]          ## χ per sample with the reference cut, multiplying the weight
  cutComparison*: seq[float64]  ## χ with the comparison cut
  lambdaK*, lambdaFP*: seq[float64]   ## λ_K, λ_FP (zero when the cut is not evaluated)
  rootLogError*, rootTraceError*: float64
  unconverged*, maxSteps*: int

proc sampleTerms*(setup: CmSetup; samples: var seq[float64]; count: int; fixedStep, kappa: float64;
                  always = false): CmTerms =
  ## All g-independent terms for `count` samples (72 doubles each, root units).
  let nn = setup.nodes.len
  let ops = setup.request.observables.len
  let stride = cmStride+3*nn
  var output: seq[float64]
  evaluateSamples(setup, samples, count, fixedStep, kappa, always, output)
  result.inside = newSeq[bool](count)
  result.cut = newSeq[float64](count)
  result.cutComparison = newSeq[float64](count)
  result.lambdaK = newSeq[float64](count)
  result.lambdaFP = newSeq[float64](count)
  for i in 0..<count:
    result.cut[i] = 1.0
    result.cutComparison[i] = 1.0
  for name in [addr result.logJ, addr result.action, addr result.logHaar, addr result.roots,
               addr result.weightMass, addr result.weightGram, addr result.weightPlane, addr result.sea]:
    name[] = newSeq[float64](count)
  result.energy = newSeq[float64](count*ops*nn)
  result.energyPlane = newSeq[float64](count*ops*nn)
  result.classical = newSeq[float64](count*ops*nn)
  var active: seq[int]
  for i in 0..<count:
    let row = i*stride
    result.inside[i] = output[row] > 0
    if output[row+3] > 0 and output[row+1] == 0: inc result.unconverged
    if setup.cut and output[row+33] > 0:
      result.lambdaK[i] = output[row+31]
      result.lambdaFP[i] = output[row+32]
      result.cut[i] = cutFactor(output[row+31]/setup.gammaK, output[row+32]/setup.gammaFP, 0.25, 0.5)
      result.cutComparison[i] = cutFactor(output[row+31]/setup.gammaK, output[row+32]/setup.gammaFP, 0.125, 0.25)
    if result.inside[i] or always: active.add i
  if active.len == 0: return
  # roots ρ_1, ρ_2, ρ_3 = ρ_1 + ρ_2 in root units, from the diagonal of C
  var roots = newSeq[CompactVector](3*active.len)
  for n, i in active:
    for mu in 0..3:
      let h0 = samples[i*72+mu*18]
      let h1 = samples[i*72+mu*18+4]
      let h2 = samples[i*72+mu*18+8]
      roots[3*n][mu] = h0-h1
      roots[3*n+1][mu] = h1-h2
      roots[3*n+2][mu] = h0-h2
  # gauge root factors: log Q'(ρ) = Σ_{p≠0}[log G(p+φ) − log G(p)] and Σ_{p≠0}[f(p+φ) − f(p)]
  var normalized = newSeq[float64](roots.len)
  var traces = newSeq[float64](roots.len*ops*nn)
  let rootsAddr = addr roots
  let normAddr = addr normalized
  let traceAddr = addr traces
  let setupAddr = unsafeAddr setup
  var logErrors = newSeq[float64](roots.len)
  var traceErrors = newSeq[float64](roots.len)
  let logErrAddr = addr logErrors
  let traceErrAddr = addr traceErrors
  const batch = 32
  let workers = if setup.useTables: max(1, setup.request.workers) else: 1
  orderedJobs((roots.len+batch-1) div batch, workers, proc (job: int) =
    let first = job*batch
    let last = min(rootsAddr[].len, first+batch)
    let rows = if setupAddr.useTables: tableRows(setupAddr.tables, rootsAddr[].toOpenArray(first, last-1), true)
               else: evaluateGauge(setupAddr.gauge, rootsAddr[].toOpenArray(first, last-1), true)
    for j in 0..<last-first:
      normAddr[][first+j] = rows.normalized[j]
      logErrAddr[][first+j] = rows.logError[j]
      for k in 0..<ops*nn: traceAddr[][(first+j)*ops*nn+k] = rows.trace[j*ops*nn+k]
      for op in 0..<ops: traceErrAddr[][first+j] = max(traceErrAddr[][first+j], rows.traceError[j*ops+op]))
  for e in logErrors: result.rootLogError = max(result.rootLogError, e)
  for e in traceErrors: result.rootTraceError = max(result.rootTraceError, e)
  # p = 0 terms at the unreduced roots, in closed form
  var momenta = newSeq[CompactVector](roots.len)
  for n, r in roots:
    for mu in 0..3: momenta[n][mu] = r[mu]/setup.ell
  var symbols = newSeq[seq[float64]](ops)
  for op, observable in setup.request.observables:
    symbols[op] = newSeq[float64](3*roots.len)
    let clover = cint(observable == energyClover)
    if fv_compact_diagonal_symbols(cint(roots.len), clover, 0, cast[ptr UncheckedArray[float64]](addr momenta[0]),
        cast[ptr UncheckedArray[float64]](addr symbols[op][0]), setup.request.gaugeC1,
        energyRectangle(observable)) != 0:
      raise newException(LoopNumericalError, "constant-mode sample has an exactly vanishing root")
  # exact sea determinant on the Cartan part
  var seaLog = newSeq[float64](active.len)
  if setup.sea.active:
    var rs, ss = newSeq[SeaTwist](active.len)
    for n in 0..<active.len:
      for mu in 0..3:
        rs[n][mu] = roots[3*n][mu]
        ss[n][mu] = roots[3*n+2][mu]
    let d = compactSeaDeterminants(setup.sea.plan, rs, ss, setup.request.useGpu)
    for n in 0..<active.len: seaLog[n] = ln(d[n])
  let jets = setup.jets
  let ell2 = setup.ell*setup.ell
  for n, i in active:
    let row = i*stride
    result.logJ[i] = output[row+4]
    result.action[i] = output[row+5]
    result.logHaar[i] = output[row+6]
    result.maxSteps = max(result.maxSteps, int(output[row+7]))
    var gc, gh: array[16, float64]
    for k in 0..<16: gc[k] = output[row+9+k]
    for mu in 0..3:
      for nu in 0..3:
        var s = 0.0
        for j in 0..2: s += samples[i*72+mu*18+4*j]*samples[i*72+nu*18+4*j]
        gh[4*mu+nu] = s/ell2
    var trb2: array[4, float64]
    for mu in 0..3: trb2[mu] = gc[5*mu]-gh[5*mu]
    var planes: array[6, float64]
    for p in 0..5: planes[p] = output[row+25+p]
    var logq = 0.0
    for a in 0..2:
      let at = 3*n+a
      logq += ln(normalized[at])-2*ln(radius2(roots[at]))+4*ln(setup.ell)-symbols[0][3*at]
    result.roots[i] = logq
    var mass = 0.0
    for mu in 0..3: mass += jets.omega[mu]*trb2[mu]
    result.weightMass[i] = -mass
    result.weightGram[i] = -(gramPolynomial(jets.weightA, jets.weightB, gc)-
                             gramPolynomial(jets.weightA, jets.weightB, gh))
    var plane = 0.0
    for p in 0..5: plane += jets.weightPlanes[p]*planes[p]
    result.weightPlane[i] = -plane
    if setup.sea.active:
      var cphys, hphys: array[4, C3]
      for mu in 0..3:
        for k in 0..<9:
          cphys[mu].re[k] = samples[i*72+mu*18+k]/setup.ell
          cphys[mu].im[k] = samples[i*72+mu*18+9+k]/setup.ell
          hphys[mu].re[k] = 0
          hphys[mu].im[k] = 0
        for j in 0..2: hphys[mu].re[4*j] = cphys[mu].re[4*j]
      result.sea[i] = seaLog[n]-(seaLogJet(setup.sea.tensors, setup.sea.moment, cphys)-
                                 seaLogJet(setup.sea.tensors, setup.sea.moment, hphys))
    for op in 0..<ops:
      let column = setup.columns[op]
      for k in 0..<nn:
        let tau = setup.nodes[k]
        var e = 0.0
        for a in 0..2:
          let at = 3*n+a
          let f0 = symbols[op][3*at+1]*exp(-2*tau*symbols[op][3*at+2])
          e += traces[(at*ops+op)*nn+k]-(f0-3)
        let jet = op*nn+k
        for mu in 0..3: e += jets.energyMass[jet][mu]*trb2[mu]
        e += gramPolynomial(jets.energyA[jet], jets.energyB[jet], gc)-
             gramPolynomial(jets.energyA[jet], jets.energyB[jet], gh)
        var ep = 0.0
        for p in 0..5: ep += jets.energyPlanes[jet][p]*planes[p]
        let at = (i*ops+op)*nn+k
        result.energy[at] = e
        result.energyPlane[at] = ep
        result.classical[at] = output[row+cmStride+column*nn+k]

proc drawSamples*(extents: array[4, int]; couplings: seq[float64]; replicate, count: int):
    tuple[samples, logq: seq[float64], hexagon: seq[bool]] =
  ## The first `count` proposal samples of a replicate, with log q, inside the hexagon or not.
  var volume = 1.0
  for n in extents: volume *= float64(n)
  let ell = sqrt(sqrt(volume))
  var half: CompactVector
  for mu in 0..3: half[mu] = 2*PI*ell/(3*float64(extents[mu]))
  var scales = newSeq[float64](couplings.len)
  for i, g in couplings: scales[i] = sqrt(g)
  var sobol = initSobol28(cmSeedBase+uint64(replicate))
  var u: array[cmDimensions, float64]
  for i in 0..<count:
    sobol.draw(u)
    let s = mapSample(u, scales, half)
    for k in 0..<72: result.samples.add s.c[k]
    result.logq.add s.logq
    result.hexagon.add s.hexagon

# ------------------------------------------------------------------------------- the integral
proc constantModeIntegral*(setup: CmSetup; settings: ConstantModeSettings): ConstantModeNodes =
  ## y_g(τ) = (⟨e_cl/g² + e_1⟩_ν − q0)/α at the nodes for every coupling, on samples shared
  ## by all couplings, times and observables. Replicates are independent scrambles.
  let nn = setup.nodes.len
  let ops = setup.request.observables.len
  let ng = settings.couplings.len
  if ng == 0: raise newException(LoopNumericalError, "the constant-mode normalization requires couplings")
  for g in settings.couplings:
    if not (g > 0 and g < Inf):
      raise newException(LoopNumericalError, "constant-mode couplings must be positive and finite")
  if settings.replicates < 2 or settings.points < 1 or (settings.points and (settings.points-1)) != 0:
    raise newException(LoopNumericalError,
      "constant-mode sampling requires at least two replicates and a power of two of points")
  var scales = newSeq[float64](ng)
  for i, g in settings.couplings: scales[i] = sqrt(g)
  var half: CompactVector
  for mu in 0..3: half[mu] = 2*PI*setup.ell/(3*float64(setup.request.extents[mu]))
  result.nodes = setup.nodes
  result.couplings = settings.couplings
  result.cut = setup.cut
  result.gammaK = setup.gammaK
  result.gammaFP = setup.gammaFP
  result.smallestK = (if setup.cut: Inf else: 0.0)
  result.smallestFP = (if setup.cut: Inf else: 0.0)
  let width = ops*ng*nn
  # per replicate: shift and sums per coupling, numerators per (op, coupling, node);
  # index 0 the reference cut, 1 the comparison cut
  var shifts = newSeq[seq[float64]](settings.replicates)
  var weights, sums: array[2, seq[seq[float64]]]
  for c in 0..1:
    weights[c] = newSeq[seq[float64]](settings.replicates)
    sums[c] = newSeq[seq[float64]](settings.replicates)
  # Replicates are evaluated in batches of at least cmBatch hexagon samples, so that one GPU call
  # holds enough samples to fill the device.
  const cmBatch = 32768
  var r0 = 0
  while r0 < settings.replicates:
    var samples: seq[float64]
    var logq: seq[float64]
    var bounds = @[0]
    var r1 = r0
    while r1 < settings.replicates and (r1 == r0 or logq.len < cmBatch):
      var sobol = initSobol28(cmSeedBase+uint64(settings.firstReplicate+r1))
      var u: array[cmDimensions, float64]
      for i in 0..<settings.points:
        sobol.draw(u)
        let s = mapSample(u, scales, half)
        if not s.hexagon: continue
        for k in 0..<72: samples.add s.c[k]
        logq.add s.logq
      result.points += settings.points
      bounds.add logq.len
      inc r1
    let total = logq.len
    result.hexagon += total
    let terms = sampleTerms(setup, samples, total, settings.fixedStep, settings.kappa)
    result.unconverged += terms.unconverged
    result.maxSteps = max(result.maxSteps, terms.maxSteps)
    result.rootLogError = max(result.rootLogError, terms.rootLogError)
    result.rootTraceError = max(result.rootTraceError, terms.rootTraceError)
    var base = newSeq[float64](total)
    for i in 0..<total:
      if not terms.inside[i]: continue
      inc result.inside
      if setup.cut:
        if terms.cut[i] < 1: inc result.cutReference
        if terms.cutComparison[i] < 1: inc result.cutComparison
        result.smallestK = min(result.smallestK, terms.lambdaK[i]/setup.gammaK)
        result.smallestFP = min(result.smallestFP, terms.lambdaFP[i]/setup.gammaFP)
      base[i] = terms.logJ[i]+terms.roots[i]+terms.logHaar[i]+terms.weightMass[i]+terms.weightGram[i]+
                terms.weightPlane[i]+terms.sea[i]-logq[i]
    for r in r0..<r1:
      let first = bounds[r-r0]
      let last = bounds[r-r0+1]
      shifts[r] = newSeq[float64](ng)
      for c in 0..1:
        weights[c][r] = newSeq[float64](ng)
        sums[c][r] = newSeq[float64](width)
      for gi, g in settings.couplings:
        let g2 = g*g
        var top = -Inf
        for i in first..<last:
          if terms.inside[i]: top = max(top, base[i]-terms.action[i]/g2)
        shifts[r][gi] = top
        if top == -Inf: continue
        for i in first..<last:
          if not terms.inside[i]: continue
          let w0 = exp(base[i]-terms.action[i]/g2-top)
          for c in 0..1:
            let chi = if c == 0: terms.cut[i] else: terms.cutComparison[i]
            if chi == 0: continue
            let w = chi*w0
            weights[c][r][gi] += w
            for op in 0..<ops:
              for k in 0..<nn:
                let at = (i*ops+op)*nn+k
                sums[c][r][(op*ng+gi)*nn+k] += w*(terms.classical[at]/g2+terms.energy[at]+terms.energyPlane[at])
    r0 = r1
  # combine the replicates on a common shift per coupling
  for c in 0..1:
    var y = newSeq[float64](width)
    var totalW = newSeq[float64](ng)
    var totalN = newSeq[float64](width)
    var scaledW = newSeq[seq[float64]](settings.replicates)
    var scaledN = newSeq[seq[float64]](settings.replicates)
    for gi in 0..<ng:
      var top = -Inf
      for r in 0..<settings.replicates: top = max(top, shifts[r][gi])
      if top == -Inf: raise newException(LoopNumericalError, "no constant-mode sample in the domain")
      for r in 0..<settings.replicates:
        if scaledW[r].len == 0:
          scaledW[r] = newSeq[float64](ng)
          scaledN[r] = newSeq[float64](width)
        let factor = if shifts[r][gi] == -Inf: 0.0 else: exp(shifts[r][gi]-top)
        scaledW[r][gi] = weights[c][r][gi]*factor
        totalW[gi] += scaledW[r][gi]
        for op in 0..<ops:
          for k in 0..<nn:
            let at = (op*ng+gi)*nn+k
            scaledN[r][at] = sums[c][r][at]*factor
            totalN[at] += scaledN[r][at]
      if not (totalW[gi] > 0): raise newException(LoopNumericalError, "no constant-mode sample passes the cut")
    for op in 0..<ops:
      for gi in 0..<ng:
        for k in 0..<nn:
          let at = (op*ng+gi)*nn+k
          y[at] = totalN[at]/totalW[gi]
    var leave: seq[seq[float64]]
    for r in 0..<settings.replicates:
      var row = newSeq[float64](width)
      for op in 0..<ops:
        for gi in 0..<ng:
          for k in 0..<nn:
            let at = (op*ng+gi)*nn+k
            row[at] = (totalN[at]-scaledN[r][at])/(totalW[gi]-scaledW[r][gi])
      leave.add row
    if c == 0:
      result.y = y
      result.leaveOut = leave
    else:
      result.yComparison = y
      result.leaveOutComparison = leave

# ------------------------------------------------------------------------------- the normalization
const cmTimeNodes = 32

proc constantModeNodes*(times: openArray[float64]): seq[float64] =
  ## The flow times of the integral: the sorted distinct requested times, or 32
  ## Chebyshev–Lobatto nodes in log t for a longer grid (loop_compact_rays.compactCoefficients).
  var low = Inf
  var high = 0.0
  for t in times:
    low = min(low, t)
    high = max(high, t)
  if times.len <= cmTimeNodes or high <= low*1.0001:
    result = @times
    result.sort()
    var unique: seq[float64]
    for t in result:
      if unique.len == 0 or unique[^1] != t: unique.add t
    return unique
  result = newSeq[float64](cmTimeNodes)
  for j in 0..<cmTimeNodes:
    let x = -cos(PI*float64(j)/float64(cmTimeNodes-1))
    result[j] = exp((ln(low)+ln(high))/2+x*(ln(high)-ln(low))/2)
  result[0] = low
  result[^1] = high

type ConstantModeRows* = object
  ## Per observable: N_L and its numerical-error loadings, [coupling][time] in request order.
  couplings*: seq[float64]
  normalization*, y*: seq[seq[float64]]
  replicates*: seq[seq[seq[float64]]]   ## [replicate][coupling][time]: loading of N_L
  interpolation*: seq[seq[float64]]     ## [coupling][time]: loading of N_L (time interpolation)
  cut*: seq[seq[float64]]               ## [coupling][time]: N_L(comparison cut) − N_L(reference cut)
  interpolated*: bool

proc constantModeRows*(times: openArray[float64]; integral: ConstantModeNodes; a0: seq[seq[float64]];
                       ordinary: seq[seq[float64]]; latticeMatching: float64; continuum: openArray[float64];
                       volume: float64): seq[ConstantModeRows] =
  ## N_L(g, τ) = [A0 + α(y − 8) + g² K_ord,L]/[1 + g²(k_I − s_MS)], since q0 = A0 − 8α.
  ## y is interpolated from the nodes to the requested times by barycentric Lagrange
  ## interpolation in log t. The scramble loadings are the jackknife deviations; the time
  ## interpolation loading is the sum of the last two Chebyshev coefficients of y on the nodes;
  ## the cut loading is the signed change of N_L from the reference to the comparison cut.
  let nt = times.len
  let nn = integral.nodes.len
  let ng = integral.couplings.len
  let ops = a0.len
  let reps = integral.leaveOut.len
  var lookup = newSeq[seq[float64]](nt)
  let interpolated = nn == cmTimeNodes and nt > cmTimeNodes
  var logNodes = newSeq[float64](nn)
  for k in 0..<nn: logNodes[k] = ln(integral.nodes[k])
  for t, age in times:
    var row = newSeq[float64](nn)
    var hit = -1
    for k in 0..<nn:
      if age == integral.nodes[k]: hit = k
    if hit >= 0: row[hit] = 1
    elif not interpolated:
      raise newException(LoopNumericalError, "constant-mode node grid misses a requested time")
    else:
      var total = 0.0
      for k in 0..<nn:
        let w = (if k == 0 or k == nn-1: 0.5 else: 1.0)*(if k mod 2 == 0: 1.0 else: -1.0)
        row[k] = w/(ln(age)-logNodes[k])
        total += row[k]
      for k in 0..<nn: row[k] /= total
    lookup[t] = row
  proc at(values: seq[float64]; op, g, t: int): float64 =
    for k in 0..<nn: result += lookup[t][k]*values[(op*ng+g)*nn+k]
  var jackMean = newSeq[float64](ops*ng*nn)
  for row in integral.leaveOut:
    for i, v in row: jackMean[i] += v/float64(reps)
  let jackScale = sqrt(float64(reps-1)/float64(reps))
  for op in 0..<ops:
    var rowOut = ConstantModeRows(couplings: integral.couplings, interpolated: interpolated)
    rowOut.replicates = newSeq[seq[seq[float64]]](reps)
    for g, coupling in integral.couplings:
      let g2 = coupling*coupling
      var tail = 0.0
      if interpolated:
        # Chebyshev coefficients of y on the Lobatto nodes (DCT-I); the last two estimate
        # the interpolation error.
        for m in [nn-2, nn-1]:
          var s = 0.0
          for k in 0..<nn:
            let w = if k == 0 or k == nn-1: 0.5 else: 1.0
            s += w*integral.y[(op*ng+g)*nn+k]*cos(PI*float64(k*m)/float64(nn-1))
          s *= 2/float64(nn-1)
          if m == nn-1: s /= 2
          tail += abs(s)
      var norm, ys, interp, cutLoad = newSeq[float64](nt)
      var reprows = newSeq[seq[float64]](reps)
      for r in 0..<reps: reprows[r] = newSeq[float64](nt)
      for t, age in times:
        let alpha = age*age/volume
        let y = at(integral.y, op, g, t)
        let den = 1+g2*(continuum[t]-latticeMatching)
        ys[t] = y
        norm[t] = (a0[op][t]+alpha*(y-8)+g2*ordinary[op][t])/den
        interp[t] = alpha*tail/den
        if integral.yComparison.len > 0:
          cutLoad[t] = alpha*(at(integral.yComparison, op, g, t)-y)/den
        for r in 0..<reps:
          reprows[r][t] = jackScale*(at(jackMean, op, g, t)-at(integral.leaveOut[r], op, g, t))*alpha/den
      rowOut.normalization.add norm
      rowOut.y.add ys
      rowOut.interpolation.add interp
      rowOut.cut.add cutLoad
      for r in 0..<reps: rowOut.replicates[r].add reprows[r]
    result.add rowOut
