## Exact periodic position product stencils from legacy/_ordinary_fft.py
## and A/round_05_composition/gg_lines. Coefficients are assembled in
## integer cubic units before cancellation.
import std/[algorithm, math, tables]
import loop_ordinary_grid, loop_ordinary_vertices

type
  VertexKind* = enum fftGauge, fftEnergy, fftForce, fftCycledForce
  LegVertex = tuple[axes: array[2, int], position: array[3, MomentumIndex], weight: int]
  VertexByOutput = array[4, seq[LegVertex]]
  ShiftedLine = tuple[component: int, coordinate: MomentumIndex]
  ProductKey = tuple[outer, inner: ShiftedLine]
  PositionGroup* = object
    a*, b*, copies*: int
    outer*, starts*, inner*: seq[int64]
    weight*: seq[float64]

func symmetricIndex*(a,b: int): int =
  let first = min(a,b)
  let second = max(a,b)
  (7-first)*first div 2+second

func wrap(value, period: int): int =
  (value mod period+period) mod period

func compareLine(a,b: ShiftedLine): int =
  if a.component != b.component: return cmp(a.component,b.component)
  for axis in 0..3:
    if a.coordinate[axis] != b.coordinate[axis]:
      return cmp(a.coordinate[axis],b.coordinate[axis])

func compareProduct(a,b: ProductKey): int =
  result = compareLine(a.outer,b.outer)
  if result == 0: result = compareLine(a.inner,b.inner)

proc vertex(kind: VertexKind; energy: float64; clover: bool): VertexByOutput =
  let rows = sharedVertexStencils()
  let forced = kind in {fftForce, fftCycledForce}
  let rectangle = if kind == fftGauge: -1.0/12 elif forced: 0.0 else: energy
  for key, value in cubicRows(rows[], rectangle, kind == fftEnergy and clover):
    if value == 0: continue
    var axes = [key.a, key.b, key.c]
    var offset = [[0,0,0,0], key.q, key.k]
    var weight = int(round(value*float64(cubicUnits)))
    if forced:
      for position in offset.mitems:
        for x in position.mitems: x = -x
    else:
      weight = -weight
    if kind == fftCycledForce:
      swap(axes[1], axes[2])
      swap(axes[0], axes[1])
      swap(offset[1], offset[2])
      swap(offset[0], offset[1])
    if forced:
      for i, axis in axes: dec offset[i][axis]
    result[axes[0]].add ([axes[1],axes[2]], offset, weight)

iterator externalOrbits(shape: MomentumIndex): tuple[a, b, copies: int] =
  let permutations = equalPeriodPermutations(shape)
  var seen: array[4, array[4, bool]]
  for a in 0..3:
    for b in 0..3:
      if seen[a][b]: continue
      var count = 0
      for order in permutations:
        let i = order[a]
        let j = order[b]
        if not seen[i][j]:
          inc count
          seen[i][j] = true
      yield (a, b, count)

proc fftPositionGroups*(leftKind, rightKind: VertexKind; energy: float64;
                        clover: bool; shape: MomentumIndex; distinctInner, scalar: bool): seq[PositionGroup] =
  let left = vertex(leftKind, energy, clover)
  let right = vertex(rightKind, energy, clover)
  for (a,b,copies) in externalOrbits(shape):
    var weights: Table[ProductKey, int]
    for x in left[a]:
      for y in right[b]:
        var coefficient = -x.weight*y.weight
        var od, id: MomentumIndex
        for axis, n in shape:
          let p = x.position[0][axis]+y.position[0][axis]
          let q = x.position[1][axis]+y.position[1][axis]
          let k = x.position[2][axis]+y.position[2][axis]
          id[axis] = wrap(q-p, n)
          od[axis] = wrap(k-p, n)
          if not scalar: continue

          # Reflection fixes the finite external scalar contraction. On a
          # fixed odd image the two terms cancel exactly, including Nyquist.
          let ext = ord(a == axis)+ord(b == axis)
          let lhs = ord(x.axes[0] == axis)+ord(y.axes[0] == axis)
          let rhs = ord(x.axes[1] == axis)+ord(y.axes[1] == axis)
          let first = wrap(ext-lhs-id[axis], n)
          let second = wrap(ext-rhs-od[axis], n)
          let odd = (ext+lhs+rhs) mod 2 == 1
          if first == id[axis] and second == od[axis] and odd:
            coefficient = 0
            break
          if first < id[axis] or (first == id[axis] and second < od[axis]):
            if odd: coefficient = -coefficient
            id[axis] = first
            od[axis] = second
        if coefficient == 0: continue
        var outer = (symmetricIndex(x.axes[1],y.axes[1]), od)
        var inner = (symmetricIndex(x.axes[0],y.axes[0]), id)
        if not distinctInner and compareLine(inner,outer) < 0: swap(outer,inner)
        weights.mgetOrPut((outer,inner), 0) += coefficient
    var keys: seq[ProductKey]
    for key, weight in weights:
      if weight != 0: keys.add key
    if keys.len == 0: continue
    keys.sort(compareProduct)
    var group = PositionGroup(a: a, b: b, copies: copies)
    for i, key in keys:
      if i == 0 or key.outer != keys[i-1].outer:
        group.starts.add int64(i)
        group.outer.add int64(key.outer.component)
        for offset in key.outer.coordinate: group.outer.add int64(offset)
      group.inner.add int64(key.inner.component)
      for offset in key.inner.coordinate: group.inner.add int64(offset)
      group.weight.add float64(weights[key])/float64(cubicUnits*cubicUnits)
    group.starts.add int64(keys.len)
    result.add move(group)
