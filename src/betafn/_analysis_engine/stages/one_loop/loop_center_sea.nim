## Finite unrooted HISQ sheet factors and uniform-background moment tensors.
## Uses the normalization and tensor projections in the former _hisq.py and
## _hisq_center.py, and analytical_reductions/05_ordinary_sea.md.
import std/[algorithm, complex, math, tables]
import fv_hisq, loop_sea_inputs

type
  RealBuf = ptr UncheckedArray[float64]
  IndexBuf = ptr UncheckedArray[int64]
  Factor = array[5, int64]  # count, then up to four profile indices
  ProductKey = array[5, int64]  # denominator order, then one factor per axis
  TensorRule = object
    factors: seq[Factor]
    products: seq[ProductKey]
    groups: array[11, seq[int]]
  AxisProfile = object
    squared, numerators: seq[float64]
  UniformTensors* = object
    quadratic*, pair*, phase*: array[16, float64]
    quartic*: array[256, float64]
    mixed*: array[64, float64]
    amplitude*: array[4, float64]
  CenterProjection* = object
    volumeScale: float64
    weights: array[81, float64]
    sheetQuadratics: array[81, array[16, float64]]
    quadraticMoment: array[256, float64]
    mean: UniformTensors
    commutator*: float64
    ## Parts of commutator: Σ_p commutatorPlanes[p]/6 + Σ_a commutatorAxes[a]/2,
    ## planes in the order (01,02,03,12,13,23).
    commutatorPlanes*: array[6, float64]
    commutatorAxes*: array[4, float64]

template realBuffer(x: untyped): RealBuf = cast[RealBuf](unsafeAddr x[0])

proc tensorRule(): TensorRule =
  let groups = [@[0, 0], @[1], @[0, 0, 0, 0], @[0, 0, 1], @[0, 2],
                @[1, 1], @[3], @[4, 4], @[0, 5], @[6], @[7]]
  var factors: Table[Factor, int64]
  var products: Table[ProductKey, int]
  for index, ranks in groups:
    for packed in 0..<(1 shl (2*ranks.len)):
      var row: ProductKey
      row[0] = ranks.len.int64
      var axes: array[4, seq[int64]]
      for i, rank in ranks:
        let axis = (packed shr (2*(ranks.len-1-i))) and 3
        axes[axis].add rank.int64
      for a in 0..3:
        axes[a].sort()
        var factor: Factor
        factor[0] = axes[a].len.int64
        for i, rank in axes[a]: factor[i+1] = rank
        if not factors.hasKey(factor):
          factors[factor] = result.factors.len.int64
          result.factors.add factor
        row[a+1] = factors[factor]
      if not products.hasKey(row):
        products[row] = result.products.len
        result.products.add row
      result.groups[index].add products[row]

proc profiles(extent: int; twist, z: float64): AxisProfile =
  let count = extent div 2
  result.squared = newSeq[float64](count)
  result.numerators = newSeq[float64](8*count)
  for i in 0..<count:
    let p = (2*PI/float64(extent))*(float64(i)+twist)
    let s = sin(p)
    let c = cos(p)
    let y = s*s
    let f = s*(1+z*y)
    let diff = 3*z*c*y
    let first = c+diff
    let second = s*(-1+6*z-9*z*y)
    let third = c*(-1+6*z-27*z*y)/6
    let fourth = s*(1-60*z+81*z*y)/24
    result.squared[i] = f*f
    let coefficients = [2*f*first, first*first+f*second, 2*f*third+first*second,
      2*f*fourth+2*first*third+second*second/4, first*first, f*diff,
      first*diff+f*(second+s), f*s]
    for j, value in coefficients: result.numerators[j*count+i] = value

proc sumTensors(extents: array[4, int]; mass, epsilon: float64; twist: array[4, float64];
                rule: TensorRule): seq[float64] =
  var data: array[4, AxisProfile]
  var dims: array[4, int64]
  var count = 1
  var minima: array[4, float64]
  var gap = mass*mass
  var largest = gap
  for a in 0..3:
    data[a] = profiles(extents[a], twist[a], (1+epsilon)/6)
    dims[a] = int64(data[a].squared.len)
    if count <= 512: count *= int(dims[a])
    minima[a] = min(data[a].squared)
    gap += minima[a]
    largest += max(data[a].squared)
  if gap <= 0: raise newException(ValueError, "HISQ center tensor requires a gapped sheet")
  result = newSeq[float64](rule.products.len)
  let keys = cast[IndexBuf](unsafeAddr rule.products[0])
  if count <= 512:
    var fs, ns: array[4, RealBuf]
    for a in 0..3:
      fs[a] = realBuffer(data[a].squared)
      ns[a] = realBuffer(data[a].numerators)
    var scratch = newSeq[float64](4*rule.factors.len)
    fv_hisq_direct_tensors(cint(rule.products.len), cint(rule.factors.len),
      cast[IndexBuf](addr dims[0]), keys, cast[IndexBuf](unsafeAddr rule.factors[0]),
      cast[ptr UncheckedArray[RealBuf]](addr fs[0]),
      cast[ptr UncheckedArray[RealBuf]](addr ns[0]), mass*mass, realBuffer(scratch),
      realBuffer(result))
    return

  # Logarithmic Schwinger trapezoid on the actual finite axis sums.
  const step = 0.19
  let first = int(floor((ln(1e-19)-ln(largest))/step))
  let last = int(ceil((ln(72.0)-ln(gap))/step))
  let nt = last-first+1
  var kernels = newSeq[float64](4*nt)
  var rows = newSeq[float64](4*rule.factors.len*nt)
  for t in 0..<nt:
    let logTime = step*float64(first+t)
    let time = exp(logTime)
    var factorial = 1.0
    for order in 1..4:
      if order > 1: factorial *= float64(order-1)
      kernels[(order-1)*nt+t] = step*exp(float64(order)*logTime-gap*time)/factorial
    for a in 0..3:
      let width = int(dims[a])
      for i in 0..<width:
        let heat = exp(-(data[a].squared[i]-minima[a])*time)
        for code, factor in rule.factors:
          var value = heat
          for j in 1..int(factor[0]):
            value *= data[a].numerators[int(factor[j])*width+i]
          rows[(a*rule.factors.len+code)*nt+t] += value
  fv_hisq_tensor_sums(cint(rule.products.len), cint(nt), cint(rule.factors.len),
    keys, realBuffer(kernels), realBuffer(rows), realBuffer(result))

func quarticIndex(a, b, c, d: int): int {.inline.} = ((a*4+b)*4+c)*4+d

let uniformRule = tensorRule()  # Immutable numerator indices shared by every geometry.

proc uniformTensors*(extents: array[4, int]; mass, epsilon: float64;
                     twist: array[4, float64]): UniformTensors =
  let sums = sumTensors(extents, mass, epsilon, twist, uniformRule)
  template get(group, pos: int): float64 = sums[uniformRule.groups[group][pos]]
  for i in 0..<16: result.quadratic[i] = 4*get(0, i)
  for i in 0..<256: result.quartic[i] = 2*get(2, i)
  for a in 0..3:
    result.quadratic[5*a] -= 8*get(1, a)
    result.quartic[quarticIndex(a, a, a, a)] -= 8*get(6, a)
    result.amplitude[a] = -4*get(10, a)
    for b in 0..3:
      let ab = 4*a+b
      if a < b: result.pair[ab] = 4*get(7, ab)+(4.0/3)*get(5, ab)
      result.phase[ab] = -4*get(8, ab)
      if a == b: result.phase[ab] += 4*get(9, a)
      result.quartic[quarticIndex(a, b, b, b)] += 8*get(4, a*4+b)
      result.quartic[quarticIndex(a, a, b, b)] += 4*get(5, a*4+b)
      for c in 0..3:
        result.mixed[ab*4+c] = -(4.0/3)*get(3, ab*4+c)
        result.quartic[quarticIndex(c, a, b, b)] -= 8*get(3, (c*4+a)*4+b)

func projectedCommutator(t: UniformTensors): float64 =
  var pairs, diagonal: float64
  for a in 0..3:
    diagonal += t.phase[5*a]+t.amplitude[a]
    for b in 0..3:
      pairs += t.pair[4*a+b]
      if a != b: pairs += t.mixed[(4*b+b)*4+a]
  pairs/6+diagonal/2

const commutatorPlanePairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]

func commutatorParts(t: UniformTensors): tuple[planes: array[6, float64], axes: array[4, float64]] =
  ## The terms of projectedCommutator grouped by plane and by axis.
  for p, (a, b) in commutatorPlanePairs:
    result.planes[p] = t.pair[4*a+b]+t.pair[4*b+a]+t.mixed[(4*b+b)*4+a]+t.mixed[(4*a+a)*4+b]
  for a in 0..3: result.axes[a] = t.phase[5*a]+t.amplitude[a]

proc centerProjection*(extents: array[4, int]; species: openArray[NativeSeaSpecies];
                       weights: array[81, float64]): CenterProjection =
  ## Average the linear tensor contributions once per request. Keep the
  ## individual sheet quadratics for the centered variance of the log-weight.
  var volume = 1.0
  for n in extents: volume *= float64(n)
  result.volumeScale = 1/sqrt(sqrt(volume))
  result.weights = weights
  type TensorKey = tuple[mass, epsilon: float64, twist: SeaTwist]
  var tensors: Table[TensorKey, UniformTensors]
  for sheet, weight in weights:
    if weight == 0: continue
    for spec in species:
      let twist = seaSheetTwist(spec, sheet)
      var canonical, signs: SeaTwist
      for a in 0..3:
        canonical[a] = abs(twist[a])
        signs[a] = if twist[a] < 0: -1.0 else: 1.0
      let key: TensorKey = (spec.mass, spec.epsilon, canonical)
      if not tensors.hasKey(key): tensors[key] = uniformTensors(extents, key.mass, key.epsilon, canonical)
      let source = tensors[key]
      let power = float64(spec.power)
      let factor = weight*power
      result.commutator += factor*projectedCommutator(source)
      let parts = commutatorParts(source)
      for p in 0..5: result.commutatorPlanes[p] += factor*parts.planes[p]
      for a in 0..3: result.commutatorAxes[a] += factor*parts.axes[a]
      for a in 0..3:
        result.mean.amplitude[a] += factor*source.amplitude[a]
        for b in 0..3:
          let ab = 4*a+b
          let sign = signs[a]*signs[b]
          let quad = power*sign*source.quadratic[ab]
          result.sheetQuadratics[sheet][ab] += quad
          result.mean.quadratic[ab] += weight*quad
          result.mean.pair[ab] += factor*source.pair[ab]
          result.mean.phase[ab] += factor*sign*source.phase[ab]
          for c in 0..3:
            result.mean.mixed[4*ab+c] += factor*sign*source.mixed[4*ab+c]
            for d in 0..3:
              let abcd = quarticIndex(a, b, c, d)
              result.mean.quartic[abcd] += factor*sign*signs[c]*signs[d]*source.quartic[abcd]
    for ab in 0..<16:
      for cd in 0..<16:
        result.quadraticMoment[16*ab+cd] +=
          weight*result.sheetQuadratics[sheet][ab]*result.sheetQuadratics[sheet][cd]
  result.commutator /= volume
  for value in result.commutatorPlanes.mitems: value /= volume
  for value in result.commutatorAxes.mitems: value /= volume

proc fv_center_hard_weight*(plan: ptr CenterProjection; gauge2, gauge4, quadratic,
                            quartic: RealBuf) =
  ## The square of each sheet's full quadratic enters before averaging.
  var gram: array[2, float64]
  template accumulate(weight: float64; cell: untyped) =
    block:
      var trace, contraction: float64
      for a in 0..3:
        trace += cell(a,a)
        for b in 0..3: contraction += cell(a,b)*cell(b,a)
      gram[0] += weight*(trace*trace+2*contraction)/48
      gram[1] += weight*(trace*trace/4-contraction)/18
  var quarticR, seaJ: float64
  if plan == nil:
    template gauge(a, b: int): float64 = gauge2[4*a+b]
    accumulate(1.0, gauge)
    for k in 0..<16: quadratic[k] = gauge2[k]
  else:
    let scale = plan.volumeScale*plan.volumeScale
    for sheet, probability in plan.weights:
      if probability != 0:
        template adjusted(a, b: int): float64 =
          gauge2[4*a+b]+scale*plan.sheetQuadratics[sheet][4*a+b]
        accumulate(probability, adjusted)
    for k in 0..<16: quadratic[k] = gauge2[k]+scale*plan.mean.quadratic[k]
    for a in 0..3:
      for b in 0..3:
        quarticR += plan.mean.quartic[quarticIndex(a,a,b,b)] +
                    plan.mean.quartic[quarticIndex(a,b,a,b)] +
                    plan.mean.quartic[quarticIndex(a,b,b,a)]
    quarticR *= scale*scale/48
    seaJ = plan.commutator
  quartic[0] = gram[0]-gauge4[0]-quarticR
  quartic[1] = gram[1]-gauge4[1]+2*quarticR/3
  quartic[2] = -gauge4[2]-seaJ

proc seaQuadratic*(plan: CenterProjection): array[16, float64] =
  ## Sheet-averaged sea quadratic, the term fv_center_hard_weight adds to gauge2.
  plan.mean.quadratic

proc seaTensors*(plan: CenterProjection): tuple[mean: UniformTensors, moment: array[256, float64]] =
  ## The sheet-averaged uniform tensors (physical link angles) and the sheet average of the
  ## products of the sheet quadratics, for the sea's background jet at any constant field.
  (plan.mean, plan.quadraticMoment)

proc seaQuarticR*(plan: CenterProjection): float64 =
  ## The R² projection of the sea quartic that fv_center_hard_weight subtracts.
  let scale = plan.volumeScale*plan.volumeScale
  for a in 0..3:
    for b in 0..3:
      result += plan.mean.quartic[quarticIndex(a,a,b,b)] +
                plan.mean.quartic[quarticIndex(a,b,a,b)] +
                plan.mean.quartic[quarticIndex(a,b,b,a)]
  result *= scale*scale/48

proc flatSeaCoefficients*(plan: CenterProjection; r, s: SeaTwist): array[2, float64] =
  ## For diagonal Cartan fields the commutator terms vanish. The sheet
  ## average of the squared quadratic enters the positive determinant.
  var color: array[3, SeaTwist]
  let scale = plan.volumeScale/3
  for axis in 0..3:
    color[0][axis] = (r[axis]+s[axis])*scale
    color[1][axis] = (s[axis]-2*r[axis])*scale
    color[2][axis] = (r[axis]-2*s[axis])*scale
  var gram: array[16, float64]
  for a in 0..3:
    for b in 0..3:
      let ab = 4*a+b
      for field in color: gram[ab] += field[a]*field[b]
      result[0] -= plan.mean.quadratic[ab]*gram[ab]
  for a in 0..3:
    for b in 0..3:
      let ab = 4*a+b
      for c in 0..3:
        for d in 0..3:
          let cd = 4*c+d
          var fourth: float64
          for field in color: fourth += field[a]*field[b]*field[c]*field[d]
          result[1] += plan.quadraticMoment[16*ab+cd]*gram[ab]*gram[cd]/2 -
                       plan.mean.quartic[16*ab+cd]*fourth

