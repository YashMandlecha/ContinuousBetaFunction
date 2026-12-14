## Directional Wilson origin coefficients in the short-root convention
## of legacy/_holonomy.py and A/GENERAL_COMPACT_MATCHING.md.
import std/math
import compact, loop_compact_origin

type
  Doubles = ptr UncheckedArray[float64]
  Power = array[4, int]
  Direction = array[4, float64]

proc powersOf*(degree: int): seq[Power] =
  for a in 0..degree:
    for b in 0..degree-a:
      for c in 0..degree-a-b:
        result.add [a, b, c, degree-a-b-c]

func monomial(point: Direction; powers: Power): float64 =
  result = 1
  for axis, power in powers:
    for _ in 0..<power: result *= point[axis]

proc readBasis(degree, width, stride, offset: int; points: openArray[Direction];
               jet: openArray[float64]; coeff: Doubles): bool =
  # Orthogonalize the small fixed simplex design with reorthogonalization.
  # Both degrees use the same physical evaluations, including for the
  # overdetermined quadratic fit. Solve the upper system for every age.
  let features = powersOf(degree)
  let rows = points.len
  let cols = features.len
  var q = newSeq[float64](rows*cols)
  var r = newSeq[float64](cols*cols)
  for j, powers in features:
    for i, point in points: q[j*rows+i] = monomial(point, powers)
    for _ in 0..1:
      for k in 0..<j:
        var factor = 0.0
        for i in 0..<rows: factor += q[k*rows+i]*q[j*rows+i]
        r[k*cols+j] += factor
        for i in 0..<rows: q[j*rows+i] -= factor*q[k*rows+i]
    var norm2 = 0.0
    for i in 0..<rows: norm2 += q[j*rows+i]^2
    if norm2 <= 0: return false
    let norm = sqrt(norm2)
    r[j*cols+j] = norm
    for i in 0..<rows: q[j*rows+i] /= norm
  for row in countdown(cols-1,0):
    for t in 0..<width:
      var value = 0.0
      for i in 0..<rows: value += q[row*rows+i]*jet[i*stride+offset+t]
      for j in row+1..<cols: value -= r[row*cols+j]*coeff[j*width+t]
      coeff[row*width+t] = value/r[row*cols+row]
  true

proc jetBasis(count, clover: cint; gauge, flow, energy, ell: float64;
              times, diagonal, mixed, quadratic, quartic: Doubles): cint =
  if count < 1 or ell <= 0: return 1
  let width = int(count)+1
  let features = powersOf(4)
  var points, directions = newSeq[Direction](features.len)
  for i, powers in features:
    for axis, p in powers:
      points[i][axis] = float64(p)/4
      directions[i][axis] = sqrt(points[i][axis])/ell
  var jet = newSeq[float64](features.len*2*width)
  let direction = cast[Doubles](addr directions[0])
  let results = cast[Doubles](addr jet[0])
  let status = if flow == 0:
      fv_compact_soft_origin_jets(cint(features.len),count,clover,direction,times,results,gauge,energy)
    else:
      rectangularOrigin(features.len,int(count),gauge,flow,energy,clover != 0,direction,times,results)
  if status != 0:
    return 2
  for row, z in points:
    let base = row*2*width
    for t in 0..<width:
      var second, fourth: float64
      for i in 0..3:
        second += z[i]*diagonal[2*i*width+t]
        fourth += z[i]*z[i]*diagonal[(2*i+1)*width+t]
      var pair = 0
      for i in 0..2:
        for j in i+1..3:
          fourth += z[i]*z[j]*mixed[pair*width+t]
          inc pair
      jet[base+t] += second
      jet[base+width+t] += fourth
    jet[base+width] += jet[base]^2/2
  if not readBasis(2, width, 2*width, 0, points, jet, quadratic): return 3
  if not readBasis(4, width, 2*width, width, points, jet, quartic): return 3
  0

proc rectangularJetBasis*(count, clover: cint; gauge, flow, energy, ell: float64;
    times, diagonal, mixed, quadratic, quartic: Doubles): cint =
  jetBasis(count,clover,gauge,flow,energy,ell,times,diagonal,mixed,quadratic,quartic)

proc fv_compact_apply_jet_basis*(rows, terms, width, degree: cint; directions, coeff: Doubles;
     output: Doubles): cint =
  if degree notin [2.cint, 4.cint] or rows < 0 or width < 1: return 1
  let features = powersOf(int(degree))
  if features.len != int(terms): return 1
  for row in 0..<int(rows):
    var square: Direction
    var norm = 0.0
    for axis in 0..3:
      square[axis] = directions[4*row+axis]^2
      norm += square[axis]
    let dest = row*int(width)
    for t in 0..<int(width): output[dest+t] = 0
    if norm == 0: continue
    for x in square.mitems: x /= norm
    let scale = if degree == 2: norm else: norm*norm
    for i, p in features:
      let weight = monomial(square, p)
      for t in 0..<int(width): output[dest+t] += weight*coeff[i*int(width)+t]
    for t in 0..<int(width): output[dest+t] *= scale
  0
