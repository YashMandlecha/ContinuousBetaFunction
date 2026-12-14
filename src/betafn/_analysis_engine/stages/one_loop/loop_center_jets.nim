## Center jets of the one-loop weight and conditional energy, resolved by direction,
## plane and axis, for the exact constant-mode normalization
## (research_notes/fv-one-loop-2026-11-12/exact_constant_mode/PORT_MAP.md, section 5).
## loop_center_request.evaluateCenter fills them from the sums its projections use.
##
## Units are physical link angles c_μ and the Gram matrix G_μν = tr c_μ c_ν. Root units
## b = ℓc divide a quadratic coefficient by ℓ² and a quartic one by ℓ⁴. The weight jets are
## those of -log w; the energy jets are those of e_1/α with α = t²/V. Directions are
## e_0..e_3 and planes follow centerPlanes (01, 02, 03, 12, 13, 23).
import loop_center_wilson

const
  haarQuadratic* = 0.25        ## -log of the Haar density of one link: tr c²/4 + (tr c²)²/320 + ...
  haarQuartic* = 1.0/320

type
  CenterJets* = object
    volume*, ell*: float64
    times*: seq[float64]              ## the requested flow times, in request order
    flatWeight*: array[20, float64]
      ## Commuting jets of -log w with the Haar share, in the normalization tr T² = 1/2:
      ## [2μ], [2μ+1] are the x², x⁴ coefficients of the background x e_μ T; [8+2p], [9+2p]
      ## are the averages over x(e_a ± e_b) T for plane p = (a, b).
    flatEnergy*: seq[float64]         ## [t*20+i]: the same jets of e_1/α
    planeWeight*: array[6, float64]   ## x⁴ coefficient of -log w for c_a = xT¹, c_b = xT² (with Haar)
    planeEnergy*: seq[float64]        ## [t*6+p]: the same for e_1/α
    axisMean*: seq[float64]           ## [t*4+a]: induced-mean part of the S_0 row of e_1/α, per axis
    gauge2*: array[16, float64]       ## existing projections, root units (fv_center_project)
    gauge4*: array[3, float64]
    q2*, q4*: seq[float64]            ## [t*16+k], [t*3+k] at the requested times
    hard2*: array[16, float64]        ## existing hard weight (fv_center_hard_weight)
    hard4*: array[3, float64]
    sea*: bool
    seaQuadratic*: array[16, float64] ## coefficient of tr c_a c_b in -log D, sheet average
    seaQuarticR*: float64             ## R² projection of the sea quartic, as in fv_center_hard_weight
    seaCommutator*: float64           ## seaJ of fv_center_hard_weight
    seaCommutatorPlanes*: array[6, float64]
    seaCommutatorAxes*: array[4, float64]
      ## seaJ = Σ_p seaCommutatorPlanes[p]/6 + Σ_a seaCommutatorAxes[a]/2

func alpha*(j: CenterJets; t: int): float64 = j.times[t]*j.times[t]/j.volume

func omegaBar*(j: CenterJets): array[4, float64] =
  ## Gauge mass shift with the constant link's Haar share: coefficient of tr c_μ² in -log w.
  ## gauge2[5μ] = omegaBar[μ]/ℓ².
  for mu in 0..3: result[mu] = 2*j.flatWeight[2*mu]

func omega*(j: CenterJets): array[4, float64] =
  ## Gauge mass shift without the Haar share.
  result = j.omegaBar
  for mu in 0..3: result[mu] -= haarQuadratic

func seaOmega*(j: CenterJets): array[16, float64] =
  ## Sea mass shift, coefficient of tr c_a c_b in -log D. hard2 = gauge2 + seaOmega/ℓ².
  j.seaQuadratic

func gram(flat: openArray[float64]; base: int): tuple[a: array[4, float64], b: array[16, float64]] =
  for mu in 0..3: result.a[mu] = 4*flat[base+2*mu+1]
  for p, (a, b) in centerPlanes:
    let value = (4*flat[base+9+2*p]-result.a[a]-result.a[b])/3
    result.b[4*a+b] = value
    result.b[4*b+a] = value

func weightGram*(j: CenterJets; haar = true): tuple[a: array[4, float64], b: array[16, float64]] =
  ## Quartic of -log w as Σ_μ a_μ G_μμ² + Σ_{μ<ν} b_μν (G_μμ G_νν + 2 G_μν²) at commuting c.
  ## The Haar share enters a_μ only.
  result = gram(j.flatWeight, 0)
  if not haar:
    for mu in 0..3: result.a[mu] -= haarQuartic

func energyMass*(j: CenterJets; t: int): array[4, float64] =
  ## Coefficient of tr c_μ² in e_1 (with α): (3α/2) Σ_{p≠0} ∂²_μ f(p). q2[t*16+5μ] = energyMass[μ]/ℓ².
  for mu in 0..3: result[mu] = 2*j.alpha(t)*j.flatEnergy[t*20+2*mu]

func energyGram*(j: CenterJets; t: int): tuple[a: array[4, float64], b: array[16, float64]] =
  ## Quartic of e_1/α in the same Gram form.
  gram(j.flatEnergy, t*20)

func defects(flat: openArray[float64]; base: int; planes: openArray[float64]; at: int): array[6, float64] =
  for p, (a, b) in centerPlanes:
    result[p] = planes[at+p]-(2*(flat[base+2*a+1]+flat[base+2*b+1])+flat[base+9+2*p])/3

func weightPlaneConstants*(j: CenterJets): array[6, float64] =
  ## n_p: coefficient of S_ab = |[c_a, c_b]|² in -log w beyond the Gram quartic, per plane.
  ## V gauge4[2] = Σ_p n_p/6.
  result = defects(j.flatWeight, 0, j.planeWeight, 0)
  for value in result.mitems: value *= 2

func energyPlaneConstants*(j: CenterJets; t: int): array[6, float64] =
  ## m_p/α without the induced mean, per plane. V q4[t*3+2]/α = Σ_p m_p/(6α) + Σ_a axisMean[t*4+a].
  result = defects(j.flatEnergy, t*20, j.planeEnergy, t*6)
  for value in result.mitems: value *= 2
