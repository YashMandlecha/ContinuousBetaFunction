## General-twist folded polarization in the link-midpoint chart.
## See analytical_reductions/05_ordinary_sea.md and legacy/_hisq.py.
import std/[complex, math, tables]
import fv_sea_paths, loop_request, loop_sea_inputs, loop_sea_orbit_transforms
import loop_sea_heat, loop_sea_request, loop_tree, loop_workers, loop_profile
include fv_sea_trace_arithmetic

type
  Index = array[4, int]
  Matrix = array[16, float64]
  RealBuf = ptr UncheckedArray[float64]
  CorrelationKey = tuple[u, v: int, shift: Index]
  SheetKey = tuple[mass: float64, twist: SeaTwist]
  SheetGroup = OrderedTable[SheetKey, float64]
  PairRecipe = object
    a, b, d, e, left, right, plus, minus: int
  CorrelationPlan = object
    dimensions, strides: Index
    volume: int
    keys: seq[CorrelationKey]
    shifts: seq[Index]
    diagonal: array[4, array[4, array[5, int]]]
    pairs: seq[PairRecipe]

proc decode(index: int; shape, strides: Index): Index =
  for a in 0..3: result[a] = index div strides[a] mod shape[a]

proc strides(shape: Index): tuple[steps: Index, size: int] =
  result.size = 1
  for a in countdown(3, 0):
    result.steps[a] = result.size
    if shape[a] <= 0 or shape[a] > high(int) div result.size:
      raise newException(LoopNumericalError, "HISQ lattice exceeds native index range")
    result.size *= shape[a]

proc correlations(extents: Index): CorrelationPlan =
  for a in 0..3: result.dimensions[a] = extents[a] div 2
  (result.strides, result.volume) = strides(result.dimensions)
  var ids: Table[CorrelationKey, int]
  template addKey(left, right, delta: untyped): int =
    block:
      let key: CorrelationKey = (left, right, delta)
      if not ids.hasKey(key):
        ids[key] = result.keys.len
        result.keys.add key
        var h: Index
        for k in 0..3:
          # Every component is even after adding the two spin parities.
          h[k] = (key.shift[k]+int(key.u == k+1)+int(key.v == k+1)) div 2
        result.shifts.add h
      ids[key]
  for a in 0..3:
    for h in 0..3:
      var shift: Index
      shift[a] = 2*h
      for q in 0..4: result.diagonal[a][h][q] = addKey(q, q, shift)
    for b in a+1..3:
      for i, d in [1, 3]:
        for j, e in [1, 3]:
          var sigma: Index
          sigma[a] = d
          sigma[b] = e
          let plus = addKey(a+1, b+1, sigma)
          sigma[b] = -e
          let minus = addKey(a+1, b+1, sigma)
          result.pairs.add PairRecipe(a: a, b: b, d: d, e: e, left: 2*a+i,
                                      right: 2*b+j, plus: plus, minus: minus)

proc chooseTwist(twist: SeaTwist): SeaTwist =
  var opposite: SeaTwist
  for a in 0..3: opposite[a] = centeredSeaTwist(-twist[a])
  for a in 0..3:
    if twist[a] < opposite[a]: return twist
    if twist[a] > opposite[a]: return opposite
  twist

proc foldedFields(plan: CorrelationPlan; extents: Index; epsilon: float64; first, stop: int;
                  sheets: SheetGroup; useGpu: bool; workers = 1): tuple[data: seq[seq[Complex64]],
                                                                       contact: array[8, float64]] =
  let n = plan.volume
  let fieldRows = addr result.data
  result.data = newSeq[seq[Complex64]](stop-first)
  for field in result.data.mitems: field = newSeq[Complex64](n)
  var profiles: array[5, seq[Complex64]]
  for profile in profiles.mitems: profile = newSeq[Complex64](n)
  for sheet, weight in sheets:
    var zero: SeaTwist
    var f, s: array[4, seq[Complex64]]
    var square: array[4, seq[float64]]
    let z = (1+epsilon)/6
    for a, ex in extents:
      let cells = ex div 2
      let step = 2*PI/float64(ex)
      zero[a] = step*sheet.twist[a]
      f[a] = newSeq[Complex64](cells)
      s[a] = newSeq[Complex64](cells)
      square[a] = newSeq[float64](cells)
      for i in 0..<cells:
        let k = step*(float64(i)+sheet.twist[a])
        let dispersion = seaDispersion(k, z)
        square[a][i] = dispersion*dispersion
        f[a][i] = dispersion*complex(cos(k), -sin(k))
        s[a][i] = complex(dispersion*sin(k), dispersion*sin(3*k))
    var contact: array[8, float64]
    for i in 0..<n:
      let at = decode(i, plan.dimensions, plan.strides)
      var denominator = sheet.mass*sheet.mass
      for a in 0..3: denominator += square[a][at[a]]
      if not (denominator > 0 and denominator < Inf):
        raise newException(LoopNumericalError, "HISQ polarization requires a finite gapped sheet")
      let inverse = 1/denominator
      profiles[0][i] = complex(inverse, 0.0)
      for a in 0..3:
        profiles[a+1][i] = inverse*f[a][at[a]]
        if first == 0:
          contact[2*a] += inverse*s[a][at[a]].re
          contact[2*a+1] += inverse*s[a][at[a]].im
    if first == 0:
      for a in 0..<8: result.contact[a] += weight*contact[a]/float64(n)
    # Small independent transforms. A device plan per field costs more than the
    # transform, so these run on the worker threads.
    orderedJobs(profiles.len, workers, proc (q: int) =
      if q != 0 or sheet.mass != 0:
        transformSeaField(plan.dimensions, profiles[q], true, false))
    # Each correlation field receives its sheets in sheet order. The fields
    # of a band are independent of each other.
    orderedJobs(stop-first, workers, proc (index: int) =
      let k = first+index
      let (left, right, _) = plan.keys[k]
      let factor = weight*(if left == 0: sheet.mass*sheet.mass else: 1.0)
      if factor == 0: return
      let shift = plan.shifts[k]
      var angle = 0.0
      for a in 0..3: angle += 2*float64(shift[a])*zero[a]
      let multiplier = factor*complex(cos(angle), sin(angle))
      var addresses: array[4, seq[int]]
      for a, dim in plan.dimensions:
        addresses[a] = newSeq[int](dim)
        for i in 0..<dim: addresses[a][i] = wrapSeaIndex(shift[a]-i, dim)*plan.strides[a]
      var j = 0
      for a in addresses[0]:
        for b in addresses[1]:
          for c in addresses[2]:
            let prefix = a+b+c
            for d in addresses[3]:
              fieldRows[][index][j] += multiplier*profiles[left][prefix+d]*profiles[right][j]
              inc j)
  orderedJobs(result.data.len, workers, proc (index: int) =
    transformSeaField(plan.dimensions, fieldRows[][index], false, false))

proc waveValues(p: SeaTwist): array[4, array[7, Complex64]] =
  for axis in 0..3:
    let phase = complex(cos(p[axis]/2), sin(p[axis]/2))
    result[axis][0] = complex(1.0, 0.0)
    for a in 1..6: result[axis][a] = result[axis][a-1]*phase

proc hoppingMatrix(plan: CorrelationPlan; mode: Index; wave: array[4,array[7,Complex64]];
                   first: int; data: seq[seq[Complex64]]): array[64, float64] =
  var plus, minus: int
  for a in 0..3:
    plus += wrapSeaIndex(mode[a], plan.dimensions[a])*plan.strides[a]
    minus += wrapSeaIndex(-mode[a], plan.dimensions[a])*plan.strides[a]
  template read(row, column: int): Complex64 =
    (if row in first..<first+data.len: data[row-first][column] else: complex(0.0, 0.0))
  for a in 0..3:
    var t: array[4, float64]
    for h in 0..3:
      var sum = -read(plan.diagonal[a][h][0], plus)
      for q in 1..4:
        let value = wave[q-1][2]*read(plan.diagonal[a][h][q], plus)
        sum += (if q == a+1: value else: -value)
      t[h] = (sum*wave[a][2*h]).re
    let one = 2*a
    result[8*one+one] = (t[0]+t[1])/2
    result[8*one+one+1] = (t[1]+t[2])/2
    result[8*(one+1)+one] = result[8*one+one+1]
    result[8*(one+1)+one+1] = (t[0]+t[3])/2
  for pair in plan.pairs:
    let left = wave[pair.a][pair.d]
    let right = wave[pair.b][1]
    let factors = [left*wave[pair.b][2+pair.e],
                   left*(if pair.e == 1: right else: conjugate(right))]
    let keys = [pair.plus, pair.minus]
    var value: float64
    for k, factor in factors:
      value += (factor*read(keys[k], plus)+conjugate(factor)*read(keys[k], minus)).re/2
    result[8*pair.left+pair.right] = value
    result[8*pair.right+pair.left] = value

proc linkInsertions(p: SeaTwist; wave: array[4,array[7,Complex64]]; epsilon: float64;
                    hops: array[64, float64]; moments: array[8, float64]):
                    tuple[bubble, contact: Matrix] =
  var sine, cosine, doubleCos, naik: SeaTwist
  var inner, outer, contact, contactRight: Matrix
  var path: array[64, float64]
  var vertex, right: array[32, float64]
  template buf(x: untyped): RealBuf = cast[RealBuf](addr x[0])
  for a in 0..3:
    sine[a] = wave[a][1].im
    cosine[a] = wave[a][2].re
    doubleCos[a] = cos(2*p[a])
    naik[a] = -(1+epsilon)/24*(1+2*cosine[a])
  fillSeaPaths(sine, cosine, doubleCos, epsilon, buf(inner), buf(outer), buf(path))
  for a in 0..3:
    for b in 0..3:
      for k in 0..3:
        vertex[8*a+b] += outer[4*a+k]*inner[4*k+b]
        contact[4*a+b] += moments[2*k]*path[16*k+4*a+b]
      vertex[8*a+4+b] = naik[a]*inner[4*a+b]
      if a == b: contact[4*a+b] += moments[2*a+1]*naik[a]*(1+2*cosine[a])
  for a in 0..7:
    for b in 0..3:
      for k in 0..7: right[4*a+b] += hops[8*a+k]*vertex[4*k+b]
  for a in 0..3:
    for b in 0..3:
      for k in 0..3: contactRight[4*a+b] += contact[4*a+k]*inner[4*k+b]
  for a in 0..3:
    for b in 0..3:
      for k in 0..7: result.bubble[4*a+b] += vertex[4*k+a]*right[4*k+b]/2
      for k in 0..3: result.contact[4*a+b] += inner[4*k+a]*contactRight[4*k+b]/2

proc weightedSheets(species: openArray[NativeSeaSpecies]; weights: array[81, float64]):
                   OrderedTable[float64, SheetGroup] =
  for sheet, weight in weights:
    if weight == 0.0: continue
    for spec in species:
      let key: SheetKey = (spec.mass, chooseTwist(seaSheetTwist(spec, sheet)))
      if not result.hasKey(spec.epsilon):
        result[spec.epsilon] = initOrderedTable[SheetKey, float64]()
      result[spec.epsilon].mgetOrPut(key, 0.0) += weight*float64(spec.power)

include loop_sea_deterministic
