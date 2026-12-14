## Signed Wilson/rectangle/clover vertices from the ordered link expansion
## in General Coefficients, ordinary diagrams. Integer units retain all
## exact cancellations in the cubic and quartic path weights.
import std/[algorithm, locks, math, tables]

const
  cubicUnits* = 384
  quarticUnits* = 4608

type
  LoopBasis = enum plaquette, rectangle, clover
  AxisVector* = array[4, int]
  Link = tuple[axis: int, site: AxisVector, sign: int]
  CubicKey* = tuple[a, b, c: int, q, k: AxisVector]
  Feature* = tuple[a, b: int, offset: AxisVector]
  QuarticKey* = array[2, Feature]
  VertexStencils* = object
    cubic*: array[3, OrderedTable[CubicKey, int]]
    quartic*: array[3, OrderedTable[QuarticKey, int]]
  Harmonic = tuple[sine: bool, p, q: int]
  ProfileTerm = tuple[harmonic: Harmonic, coefficient: int]
  PlanarStencil* = object
    harmonics: seq[Harmonic]
    profiles: seq[seq[tuple[index, coefficient: int]]]
    terms*: seq[int64]
  PlanarKey = tuple[output, i, j: int, left: Harmonic]

proc lexical(a, b: openArray[int]): int =
  for i in 0 ..< min(a.len, b.len):
    if a[i] != b[i]: return cmp(a[i], b[i])
  cmp(a.len, b.len)

proc cmpFeature*(a, b: Feature): int =
  if a.a != b.a: return cmp(a.a, b.a)
  if a.b != b.b: return cmp(a.b, b.b)
  lexical(a.offset, b.offset)

proc negated(a: AxisVector): AxisVector =
  for i in 0..3: result[i] = -a[i]

proc reversedPath(path: openArray[int]): seq[int] =
  for i in countdown(path.high, 0): result.add -path[i]

proc canonicalLoop(path: openArray[int]): seq[int] =
  var reduced: seq[int]
  for step in path:
    if reduced.len != 0 and reduced[^1] == -step:
      reduced.setLen(reduced.len - 1)
    else:
      reduced.add step
  while reduced.len > 1 and reduced[0] == -reduced[^1]:
    reduced = reduced[1 .. ^2]
  for orientation in [reduced, reversedPath(reduced)]:
    for i in 0 ..< orientation.len:
      let comparison = orientation[i .. ^1] & orientation[0 ..< i]
      if result.len == 0 or lexical(comparison, result) < 0:
        result = comparison

proc basisPaths(kind: LoopBasis): OrderedTable[seq[int], int] =
  ## Path weights are integer multiples of 1/64.
  for a in 1..4:
    for b in a+1..4:
      case kind
      of plaquette:
        result[@[a, b, -a, -b]] = 64
      of rectangle:
        result[@[a, a, b, -a, -a, -b]] = 64
        result[@[a, b, b, -a, -b, -b]] = 64
      of clover:
        let leaves = [@[a,b,-a,-b], @[b,-a,-b,a], @[-a,-b,a,b], @[-b,a,b,-a]]
        for first in leaves:
          for second in leaves:
            result.mgetOrPut(canonicalLoop(first & second), 0) += 1
            result.mgetOrPut(canonicalLoop(first & reversedPath(second)), 0) -= 1

proc links(path: seq[int]): seq[Link] =
  var site: AxisVector
  for step in path:
    let axis = abs(step) - 1
    if step < 0: dec site[axis]
    result.add (axis, site, if step < 0: -1 else: 1)
    if step > 0: inc site[axis]

proc cubicKey(outgoing, q, k: Link): CubicKey =
  result.a = outgoing.axis
  result.b = q.axis
  result.c = k.axis
  for d in 0..3:
    result.q[d] = q.site[d] - outgoing.site[d]
    result.k[d] = k.site[d] - outgoing.site[d]

proc feature(a, b: Link): Feature =
  result.a = min(a.axis, b.axis)
  result.b = max(a.axis, b.axis)
  for d in 0..3:
    result.offset[d] = 2*(a.site[d]-b.site[d]) + ord(d == a.axis) - ord(d == b.axis)
  let opposite = negated(result.offset)
  if lexical(opposite, result.offset) < 0: result.offset = opposite

proc vertexStencils*(): VertexStencils =
  const cyclic = [[0,1,2], [0,2,1], [1,0,2], [1,2,0], [2,0,1], [2,1,0]]
  const pairings = [[0,1,2,3], [0,2,1,3], [0,3,1,2]]
  const color = [16, -2, 16]
  for kind in LoopBasis:
    for path, weight in basisPaths(kind):
      if weight == 0 or path.len == 0: continue
      let legs = links(path)
      for i in 0 ..< legs.len:
        for j in i+1 ..< legs.len:
          for k in j+1 ..< legs.len:
            let triple = [legs[i], legs[j], legs[k]]
            let amplitude = -3 * weight * legs[i].sign * legs[j].sign * legs[k].sign
            for order in cyclic:
              let parity = if order[1] == (order[0]+1) mod 3: 1 else: -1
              let key = cubicKey(triple[order[0]], triple[order[1]], triple[order[2]])
              result.cubic[ord(kind)].mgetOrPut(key, 0) += amplitude * parity
      for i in 0 ..< legs.len:
        for j in i ..< legs.len:
          for k in j ..< legs.len:
            for m in k ..< legs.len:
              let fields = [legs[i], legs[j], legs[k], legs[m]]
              let indices = [i,j,k,m]
              var multiplicity = 1
              var run = 1
              for n in 1..3:
                if indices[n] == indices[n-1]:
                  inc run
                  multiplicity *= run
                else:
                  run = 1
              let numerator = -48 div multiplicity * weight *
                fields[0].sign * fields[1].sign * fields[2].sign * fields[3].sign
              for r, pair in pairings:
                let left = feature(fields[pair[0]], fields[pair[1]])
                let right = feature(fields[pair[2]], fields[pair[3]])
                let key = if cmpFeature(left, right) <= 0: [left, right] else: [right, left]
                result.quartic[ord(kind)].mgetOrPut(key, 0) += color[r] * numerator

var vertexLock: Lock
var commonVertices: VertexStencils
initLock(vertexLock)

proc sharedVertexStencils*(): ptr VertexStencils =
  # The exact signed path weights are independent of every lattice request.
  withLock vertexLock:
    if commonVertices.cubic[ord(plaquette)].len == 0:
      commonVertices = vertexStencils()
  addr commonVertices

proc cubicOperator(stencils: VertexStencils; basis: int): OrderedTable[CubicKey, int] =
  if basis == 0 or basis == 2:
    for key, value in stencils.cubic[basis]:
      if value != 0: result[key] = value
    return
  for key, value in stencils.cubic[0]:
    if value != 0: result[key] = 20 * value
  for key, value in stencils.cubic[1]:
    if value != 0: result.mgetOrPut(key, 0) -= value
  for value in result.mvalues: value = value div 12

proc weightedOperator[K](basis: array[3, OrderedTable[K, int]]; units, action: float64;
                        isClover: bool): OrderedTable[K, float64] =
  if isClover:
    for key, value in basis[2]:
      if value != 0: result[key] = value.float64/units
    return
  for key, value in basis[0]:
    if value != 0:
      result[key] = (1-8*action)*(value.float64/units)
  if action != 0.0:
    for key, value in basis[1]:
      if value != 0:
        result.mgetOrPut(key, 0.0) += action*(value.float64/units)

proc quarticOperator*(stencils: VertexStencils; action: float64;
                      isClover: bool): OrderedTable[QuarticKey, float64] =
  weightedOperator(stencils.quartic, float64(quarticUnits), action, isClover)

proc cubicRows*(stencils: VertexStencils; action: float64;
                isClover: bool): OrderedTable[CubicKey, float64] =
  weightedOperator(stencils.cubic, float64(cubicUnits), action, isClover)

proc ggVertices*(stencils: VertexStencils): array[4, seq[cint]] =
  for key, value in cubicOperator(stencils, 1):
    if value == 0: continue
    result[key.a].add key.b.cint
    result[key.a].add key.c.cint
    for shift in [key.q, key.k]:
      for term in shift: result[key.a].add term.cint
    result[key.a].add (-value).cint

proc frequency(p, q: int; sine: bool): tuple[key: Harmonic, sign: int] =
  if sine and p == 0 and q == 0: return
  if p < 0 or (p == 0 and q < 0):
    return ((sine, -p, -q), if sine: -1 else: 1)
  ((sine, p, q), 1)

proc planarStencil*(stencils: VertexStencils): PlanarStencil =
  var rows: OrderedTable[PlanarKey, Table[Harmonic, int]]
  for op in 0..2:
    for key, weight in cubicOperator(stencils, op):
      if weight == 0: continue
      var p, q: AxisVector
      var active: seq[int]
      for axis in 0..3:
        p[axis] = 2*key.q[axis] + ord(key.b == axis) - ord(key.a == axis)
        q[axis] = 2*key.k[axis] + ord(key.c == axis) - ord(key.a == axis)
        if p[axis] != 0 or q[axis] != 0: active.add axis
      if active.len == 0: continue
      doAssert active.len <= 2
      let i0 = active[0]
      let j0 = if active.len == 2: active[1] else: (i0+1) mod 4
      let i = min(i0, j0)
      let j = max(i0, j0)
      let output = 64*op + 16*key.a + 4*key.b + key.c
      for sine in [true, false]:
        let l = frequency(p[i], q[i], sine)
        let r = frequency(p[j], q[j], not sine)
        if l.sign == 0 or r.sign == 0: continue
        let row = (output, i, j, l.key)
        if not rows.hasKey(row): rows[row] = initTable[Harmonic, int]()
        rows[row].mgetOrPut(r.key, 0) += weight * l.sign * r.sign
  var profiles: OrderedTable[seq[ProfileTerm], int]
  for key, row in rows:
    var right: seq[ProfileTerm]
    var divisor: int
    for harmonic, value in row:
      if value == 0: continue
      right.add (harmonic, value)
      divisor = gcd(divisor, abs(value))
    if right.len == 0: continue
    right.sort()
    if right[0].coefficient < 0: divisor = -divisor
    for term in right.mitems: term.coefficient = term.coefficient div divisor
    let leftIndex = profiles.mgetOrPut(@[(key.left, 1)], profiles.len)
    let rightIndex = profiles.mgetOrPut(right, profiles.len)
    for value in [key.output, key.i, key.j, leftIndex, rightIndex, divisor]:
      result.terms.add value.int64
  var indices: OrderedTable[Harmonic, int]
  for profile in profiles.keys:
    var indexed: seq[tuple[index, coefficient: int]]
    for (harmonic, coefficient) in profile:
      indexed.add((indices.mgetOrPut(harmonic, indices.len), coefficient))
    result.profiles.add move(indexed)
  for harmonic in indices.keys: result.harmonics.add harmonic

proc profileCount*(stencil: PlanarStencil): int =
  stencil.profiles.len

proc harmonicCount*(stencil: PlanarStencil): int =
  stencil.harmonics.len

proc axisProfiles*(stencil: PlanarStencil; p, q: float64; phases, values: var openArray[float64]) =
  doAssert values.len == stencil.profiles.len
  for i, harmonic in stencil.harmonics:
    let (sine, a, b) = harmonic
    let phase = a.float64 * p + b.float64 * q
    phases[i] = if sine: sin(phase) else: cos(phase)
  for k, terms in stencil.profiles:
    var value = 0.0
    for (index, coefficient) in terms:
      value += coefficient.float64 * phases[index]
    values[k] = value
