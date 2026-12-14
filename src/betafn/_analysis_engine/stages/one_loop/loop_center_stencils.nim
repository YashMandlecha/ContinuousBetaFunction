## Uniform-link center Taylor stencils for the rectangular-loop and clover
## observables. See A/GENERAL_COEFFICIENTS.md and B/GENERAL_CENTER_MATRIX_REDUCTION_2026-11-23.md.
import std/[algorithm, complex, math, tables]
import center_stencil

type
  Matrix3 = array[9, Complex64]
  Taylor = array[5, Matrix3]
  ColorMatrix = array[64, Complex64]
  ColorVector = seq[tuple[index: int, value: Complex64]]
  Stencil* = object
    offsets*: seq[array[4, int]]
    matrices*: seq[float64]  # offset, degree, two Lorentz-color indices
  FourierTerm = object
    offset: int
    value: Complex64
  RealSector* = object
    colors*, copies*: int
    indices*: seq[array[3, int64]]  # action*5+degree, row, column
    terms: seq[seq[FourierTerm]]
    offsets: seq[array[4, int]]
    metric*, damping*: seq[float64]
  PlanarStencils* = object
    sectors*: array[3, RealSector]
    trace4*, trace22*: float64
  Path = tuple[steps: seq[int], weight: float64]

func multiply(a, b: Matrix3): Matrix3 =
  for i in 0..2:
    for k in 0..2:
      for j in 0..2: result[3*i+j] += a[3*i+k]*b[3*k+j]

func product(a, b: Taylor): Taylor =
  for degree in 0..4:
    for left in 0..degree:
      let value = multiply(a[left], b[degree-left])
      for j in 0..<9: result[degree][j] += value[j]

proc addDivided(dest: var Taylor; source: Taylor; divisor: float64) =
  for degree in 0..4:
    for i in 0..<9: dest[degree][i] += source[degree][i]/divisor

func dagger(matrix: Matrix3): Matrix3 =
  for i in 0..2:
    for j in 0..2: result[3*i+j] = conjugate(matrix[3*j+i])

func traceProd(a, b: Matrix3): Complex64 =
  for i in 0..2:
    for j in 0..2: result += a[3*i+j]*b[3*j+i]

func generators(): array[8, Matrix3] =
  for (color, a, b) in [(0, 0, 1), (3, 0, 2), (5, 1, 2)]:
    result[color][3*a+b].re = 0.5
    result[color][3*b+a].re = 0.5
    result[color+1][3*a+b].im = -0.5
    result[color+1][3*b+a].im = 0.5
  result[2][0].re = 0.5
  result[2][4].re = -0.5
  result[7][0].re = 0.5/sqrt(3.0)
  result[7][4].re = result[7][0].re
  result[7][8].re = -2*result[7][0].re

const gellMann = generators()

func adjoint(color: int): ColorMatrix =
  for b in 0..7:
    var comm = multiply(gellMann[color], gellMann[b])
    let reverse = multiply(gellMann[b], gellMann[color])
    for j in 0..<9: comm[j] -= reverse[j]
    for a in 0..7: result[8*a+b] = 2.0*traceProd(gellMann[a], comm)

func multiply(a, b: ColorMatrix): ColorMatrix =
  for i in 0..7:
    for k in 0..7:
      for j in 0..7: result[8*i+j] += a[8*i+k]*b[8*k+j]

func traceProd(a, b: ColorMatrix): float64 =
  for i in 0..7:
    for j in 0..7: result += (a[8*i+j]*b[8*j+i]).re

const
  planarAdjoints = [adjoint(0), adjoint(1), default(ColorMatrix), default(ColorMatrix)]
  planarSquare = [multiply(planarAdjoints[0], planarAdjoints[0]),
    multiply(planarAdjoints[1], planarAdjoints[1]), default(ColorMatrix), default(ColorMatrix)]
  planarFourth = [multiply(planarSquare[0], planarSquare[0]),
    multiply(planarSquare[1], planarSquare[1]), default(ColorMatrix), default(ColorMatrix)]

proc signedLinks(background: array[4, int]): tuple[value, first, second: seq[Matrix3]] =
  ## Exact 4th-order Taylor jets of exp(iX), including both log derivatives.
  const factorial = [1.0, 1, 2, 6, 24, 120, 720]
  const imaginary = complex(0.0, 1.0)
  var directions: array[8, Taylor]
  for a in 0..7:
    for j in 0..<9: directions[a][0][j] = imaginary*gellMann[a][j]
  result.value = newSeq[Matrix3](8*5)
  result.first = newSeq[Matrix3](8*5*8)
  result.second = newSeq[Matrix3](8*5*8*8)
  for axis in 0..3:
    var powers: array[5, Taylor]
    for j in [0, 4, 8]: powers[0][0][j].re = 1
    if background[axis] >= 0:
      powers[1][1] = directions[background[axis]][0]
      for k in 2..4: powers[k][k] = multiply(powers[k-1][k-1], powers[1][1])
    for degree in 0..4:
      for j in 0..<9: result.value[axis*5+degree][j] = powers[degree][degree][j]/factorial[degree]
      result.value[(axis+4)*5+degree] = dagger(result.value[axis*5+degree])
    for a in 0..7:
      for b in a..7:
        var twice: Taylor
        for k in 0..4:
          let leftA = product(powers[k], directions[a])
          let leftB = product(powers[k], directions[b])
          for l in 0..4-k:
            let midA = product(product(leftA, powers[l]), directions[b])
            let midB = product(product(leftB, powers[l]), directions[a])
            for m in 0..4-k-l:
              var both = product(midA, powers[m])
              let other = product(midB, powers[m])
              for degree in 0..4:
                for i in 0..<9: both[degree][i] += other[degree][i]
              addDivided(twice, both, factorial[k+l+m+2])
        for degree in 0..4:
          result.second[((axis*5+degree)*8+a)*8+b] = twice[degree]
          result.second[((axis*5+degree)*8+b)*8+a] = twice[degree]
          let back = dagger(twice[degree])
          result.second[(((axis+4)*5+degree)*8+a)*8+b] = back
          result.second[(((axis+4)*5+degree)*8+b)*8+a] = back
      var once: Taylor
      for k in 0..4:
        let left = product(powers[k], directions[a])
        for l in 0..4-k: addDivided(once, product(left, powers[l]), factorial[k+l+1])
      for degree in 0..4:
        result.first[(axis*5+degree)*8+a] = once[degree]
        result.first[((axis+4)*5+degree)*8+a] = dagger(once[degree])

func reverseLoop(path: openArray[int]): seq[int] =
  result = newSeq[int](path.len)
  for j in 0..<path.len: result[j] = -path[path.len-1-j]

func canonicalLoop(path: openArray[int]): seq[int] =
  var stack: seq[int]
  for step in path:
    if stack.len > 0 and step == -stack[^1]:
      discard stack.pop()
    else:
      stack.add step
  var first = 0
  var last = stack.len
  while last-first > 1 and stack[first] == -stack[last-1]:
    inc first
    dec last
  if last == first: return
  let steps = stack[first..<last]
  result = steps
  for orientation in [steps, reverseLoop(steps)]:
    for j in 0..<orientation.len:
      let rotated = orientation[j..^1] & orientation[0..<j]
      for k in 0..<orientation.len:
        if rotated[k] < result[k]:
          result = rotated
          break
        if rotated[k] > result[k]: break

proc loopPaths(c1: float64; clover: bool): seq[Path] =
  var rectangles: seq[Path]
  for mu in 1..4:
    for nu in mu+1..4:
      if clover:
        let leaves = [@[mu, nu, -mu, -nu], @[nu, -mu, -nu, mu],
                      @[-mu, -nu, mu, nu], @[-nu, mu, nu, -mu]]
        var terms: OrderedTable[seq[int], float64]
        for a in leaves:
          for b in leaves:
            let forward = canonicalLoop(a & b)
            let backward = canonicalLoop(a & reverseLoop(b))
            terms.mgetOrPut(forward, 0.0) += 1.0/64
            terms.mgetOrPut(backward, 0.0) -= 1.0/64
        for path, weight in terms:
          if path.len > 0 and weight != 0: result.add (path, weight)
      else:
        if 1-8*c1 != 0: result.add (@[mu, nu, -mu, -nu], 1-8*c1)
        if c1 != 0:
          rectangles.add (@[mu, mu, nu, -mu, -mu, -nu], c1)
          rectangles.add (@[mu, nu, nu, -mu, -nu, -nu], c1)
  result.add rectangles

proc hessianStencil(links: tuple[value, first, second: seq[Matrix3]];
                    paths: seq[Path]): Stencil =
  const width = 8
  let count = paths.len
  var lengths = newSeq[int64](count)
  var orientation = newSeq[int64](count*width)
  var offsets = newSeq[int64](count*width*width)
  var weights = newSeq[float64](count)
  var keys: Table[array[4, int], int64]
  var allOffsets: seq[array[4, int]]
  template offsetIndex(key: array[4, int]): int64 =
    if not keys.hasKey(key):
      keys[key] = int64(allOffsets.len)
      allOffsets.add key
    keys[key]
  for row, (path, weight) in paths:
    lengths[row] = int64(path.len)
    weights[row] = weight
    var anchors: array[width, array[4, int]]
    var site: array[4, int]
    for j, step in path:
      let axis = abs(step)-1
      orientation[row*width+j] = int64(axis+(if step<0: 4 else: 0))
      if step < 0: dec site[axis]
      for a in 0..3: anchors[j][a] = 2*site[a]+int(a==axis)
      if step > 0: inc site[axis]
    for j in 0..<path.len:
      offsets[(row*width+j)*width+j] = offsetIndex(default(array[4, int]))
      for k in j+1..<path.len:
        var forward, backward: array[4, int]
        for a in 0..3:
          forward[a] = anchors[k][a]-anchors[j][a]
          backward[a] = -forward[a]
        offsets[(row*width+j)*width+k] = offsetIndex(forward)
        offsets[(row*width+k)*width+j] = offsetIndex(backward)
  var segments = newSeq[Matrix3](width*width*5)
  var marked = newSeq[Matrix3](width*width*5*8)
  result.offsets = allOffsets
  result.matrices = newSeq[float64](allOffsets.len*5*32*32)
  template buffer(x, T: untyped): untyped = cast[ptr UncheckedArray[T]](unsafeAddr x[0])
  fv_center_stencil(buffer(links.value, Matrix3), buffer(links.first, Matrix3),
    buffer(links.second, Matrix3), 5, count, width, buffer(lengths, int64),
    buffer(orientation, int64), buffer(offsets, int64), buffer(weights, float64),
    buffer(segments, Matrix3), buffer(marked, Matrix3), buffer(result.matrices, float64))

func sectorColors(sector: int): seq[ColorVector] =
  let one = complex(1.0, 0)
  let j = complex(0.0, 1)
  let norm = (1.0/sqrt(2.0))*(1.0/sqrt(2.0))
  case sector
  of 0: @[@[(0, one)], @[(1, one)], @[(2, j)]]
  of 1: @[@[(3, norm*one), (4, norm*j), (5, norm*j), (6, -norm*one)],
          @[(3, norm*j), (4, -norm*one), (5, norm*one), (6, norm*j)]]
  else: @[@[(7, one)]]

func projected(a: ColorMatrix; left, right: ColorVector): float64 =
  var value: Complex64
  for (i, u) in left:
    for (j, v) in right: value += conjugate(u)*a[8*i+j]*v
  value.re

proc buildPlanarStencils*(actions: openArray[tuple[coefficient: float64, clover: bool]];
                           singleAxis = false):
                           PlanarStencils =
  # The single-axis trace is invariant under a constant SU(2) color
  # rotation. Use T1 to keep the same real sector basis as for the pair.
  let links = signedLinks([0, (if singleAxis: -1 else: 1), -1, -1])
  var stencils: seq[Stencil]
  var offsets: Table[array[4, int], int]
  var orderedOffsets: seq[array[4, int]]
  for action in actions:
    let stencil = hessianStencil(links, loopPaths(action.coefficient, action.clover))
    for offset in stencil.offsets:
      if not offsets.hasKey(offset):
        offsets[offset] = 0
        orderedOffsets.add offset
    stencils.add stencil
  orderedOffsets.sort(proc (left, right: array[4, int]): int =
    for axis in 0..3:
      if left[axis] != right[axis]: return cmp(left[axis], right[axis])
    0)
  for i, offset in orderedOffsets: offsets[offset] = i
  result.trace4 = traceProd(planarSquare[0], planarSquare[0])
  result.trace22 = traceProd(planarSquare[0], planarSquare[1])
  for s in 0..2:
    let basis = sectorColors(s)
    let colors = basis.len
    let size = colors*4
    var sector = RealSector(colors: colors, copies: (if s == 1: 2 else: 1))
    sector.offsets = orderedOffsets
    for a, stencil in stencils:
      for degree in 1..4:
        for i in 0..<size:
          for j in i..<size:
            let left = basis[i mod colors]
            let right = basis[j mod colors]
            let mu = i div colors
            let nu = j div colors
            var terms: seq[FourierTerm]
            for k, offset in stencil.offsets:
              var value: Complex64
              let offsetIndex = (k*5+degree)*32*32
              for (ii, u) in left:
                for (jj, v) in right:
                  let coefficient = stencil.matrices[offsetIndex+(mu*8+ii)*32+nu*8+jj]
                  value += (conjugate(u)*v)*coefficient
              if value.re != 0 or value.im != 0:
                terms.add FourierTerm(offset: offsets[offset], value: value)
            if terms.len > 0:
              terms.sort(proc (left, right: FourierTerm): int = cmp(left.offset, right.offset))
              sector.indices.add [int64(5*a+degree), int64(i), int64(j)]
              sector.terms.add terms
    sector.metric = newSeq[float64](4*size*size)
    sector.damping = newSeq[float64](5*4*colors*colors)
    for a in 0..<(if singleAxis: 1 else: 2):
      for i in 0..<colors:
        for j in 0..<colors:
          let adj = projected(planarAdjoints[a], basis[i], basis[j])
          let square = projected(planarSquare[a], basis[i], basis[j])
          let fourth = projected(planarFourth[a], basis[i], basis[j])
          let pos = (a*colors+i)*size+a*colors+j
          # The planar tree-level drift is -C. In (DM[delta]) grad S
          # ad(C)C vanishes and ad(delta)C=-ad(C)delta.
          sector.metric[pos] = square/12
          sector.metric[size*size+pos] = fourth/240
          sector.metric[2*size*size+pos] = -square/6
          sector.metric[3*size*size+pos] = -square/12
          let values = [-adj, square/12, fourth/720, adj, -square/6]
          for k, value in values: sector.damping[((k*4+a)*colors+i)*colors+j] = value
    result.sectors[s] = move(sector)

proc sectorSymbols*(sector: RealSector; points: openArray[array[4, float64]]): seq[float64] =
  let width = sector.indices.len
  result = newSeq[float64](points.len*width)
  var phase = newSeq[Complex64](sector.offsets.len)
  for t, q in points:
    for i, offset in sector.offsets:
      var angle = 0.0
      for a in 0..3: angle += q[a]*(0.5*float64(offset[a]))
      phase[i] = complex(cos(angle), sin(angle))
    for i, terms in sector.terms:
      var value = 0.0
      for term in terms: value += term.value.re*phase[term.offset].re
      for term in terms: value -= term.value.im*phase[term.offset].im
      result[t*width+i] = value
