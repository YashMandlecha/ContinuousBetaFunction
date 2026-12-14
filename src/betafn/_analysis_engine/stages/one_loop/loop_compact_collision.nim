## Collision charts for the normalized compact divisor. The matched central
## subtraction and tube addback follow A/COMPACT_COLLISION_RADII.md and
## legacy/_collision.py. Leaf omission bounds contract with absolute weights.
import std/math
import loop_compact_rules

type
  Reals = ptr UncheckedArray[float64]
  Directions = ptr UncheckedArray[Direction]
  Powers = ptr UncheckedArray[array[4, cint]]

func dot(a, b: Direction): float64 =
  for j in 0..3: result += a[j]*b[j]

proc rayDesign(roots: array[3, Direction]; powers: Powers; terms, degree: int;
               design: var openArray[float64]) =
  for r, root in roots:
    var square: Direction
    for j in 0..3: square[j] = root[j]*root[j]
    let norm = dot(root, root)
    let scale = if degree == 1: norm else: norm*norm
    if norm != 0:
      for value in square.mitems: value /= norm
    for k in 0..<terms:
      var product = 1.0
      for j in 0..3:
        for _ in 0..<int(powers[k][j]): product *= square[j]
      design[r*terms+k] = scale*product

proc fv_compact_ray_jets*(rows, width, terms2, terms4, insertion: cint;
    x, midpoint: Directions; powers2, powers4: Powers; partition2, partition4,
    energy2, energy4, sea2, sea4, output: Reals): cint =
  let n2 = int(terms2)
  let n4 = int(terms4)
  let cols = int(width)
  var quadratic = newSeq[float64](3*n2)
  var quartic = newSeq[float64](3*n4)
  for row in 0..<int(rows):
    var roots: array[3, Direction]
    for j in 0..3:
      roots[0][j] = x[row][j]
      roots[1][j] = midpoint[row][j]+x[row][j]/2
      roots[2][j] = midpoint[row][j]-x[row][j]/2
    rayDesign(roots, powers2, n2, 1, quadratic)
    rayDesign(roots, powers4, n4, 2, quartic)
    var q, w: array[3, float64]
    for r in 0..2:
      for k in 0..<n2: q[r] += quadratic[r*n2+k]*partition2[k]
      if insertion == 0:
        for k in 0..<n4: w[r] += quartic[r*n4+k]*partition4[k]
    let qTotal = q[0]+q[1]+q[2]
    let m2 = qTotal+sea2[row]
    let base = 3*row*cols
    if insertion == 0:
      output[base] = 1
      output[base+1] = m2
      output[base+2] = w[0]+w[1]+w[2] + q[0]*(q[1]+q[2]) +
                       q[1]*q[2]+sea2[row]*qTotal+sea4[row]
      continue

    # The common shape sum enters all ages and observables. Sum over roots
    # before expanding the physical energy columns.
    for k in 0..<n2:
      quadratic[k] = (quadratic[k]+quadratic[n2+k])+quadratic[2*n2+k]
    for k in 0..<n4:
      quartic[k] = (quartic[k]+quartic[n4+k])+quartic[2*n4+k]
    for c in 0..<cols:
      var second, fourth: float64
      for k in 0..<n2: second += quadratic[k]*energy2[k*cols+c]
      for k in 0..<n4: fourth += quartic[k]*energy4[k*cols+c]
      output[base+c] = 0
      output[base+cols+c] = second
      output[base+2*cols+c] = fourth+m2*second
  0
