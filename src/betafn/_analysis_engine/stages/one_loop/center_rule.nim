## Three-term recurrence of the actual finite, reflection-folded axis measure.
import std/[algorithm, math]
import loop_request

type RealBuf = ptr UncheckedArray[float64]

proc fv_center_jacobi*(coords, weights: RealBuf; count, order: int;
                       diag, offDiag, scratch: RealBuf) =
  let previous = scratch
  let current = cast[RealBuf](addr scratch[count])
  let residual = cast[RealBuf](addr scratch[2*count])
  var total: float64
  for i in 0..<count: total += weights[i]
  for i in 0..<count: current[i] = sqrt(weights[i]/total)
  for k in 0..<order:
    var alpha: float64
    for i in 0..<count:
      residual[i] = coords[i]*current[i]
      if k>0: residual[i] -= offDiag[k-1]*previous[i]
      alpha += current[i]*residual[i]
    diag[k] = alpha
    if k+1<order:
      var square: float64
      for i in 0..<count:
        residual[i] -= alpha*current[i]
        square += residual[i]*residual[i]
      offDiag[k] = sqrt(square)
      for i in 0..<count:
        previous[i] = current[i]
        current[i] = residual[i]/offDiag[k]

type AxisRule = object
  nodes, weights: seq[float64]

proc discreteAxis(extent, low, high, order: int): AxisRule =
  let count = high-low+1
  result.nodes = newSeq[float64](count)
  result.weights = newSeq[float64](count)
  let increment = 2*PI/float64(extent)
  var origin, total: float64
  for i in 0..<count:
    let k = low+i
    result.nodes[i] = float64(k)*increment
    let weight = if k == 0 or 2*k == extent: 1.0 else: 2.0
    result.weights[i] = weight
    origin += result.nodes[i]
    total += weight
  if order >= count: return
  origin /= float64(count)
  let scale = (result.nodes[^1]-result.nodes[0])/2
  var coords = newSeq[float64](count)
  for i, q in result.nodes: coords[i] = (q-origin)/scale
  var diag = newSeq[float64](order)
  # Keep a valid pointer for the Jacobi call even for the one-node rule.
  var off = newSeq[float64](max(1, order-1))
  var scratch = newSeq[float64](3*count)
  template buffer(x: untyped): RealBuf = cast[RealBuf](addr x[0])
  fv_center_jacobi(buffer(coords), buffer(result.weights), count, order,
                   buffer(diag), buffer(off), buffer(scratch))

  # Golub–Welsch. The first row of the orthogonal eigenvector matrix
  # suffices for the spectral weights. Use Jacobi rotations on the small
  # symmetric matrix from the finite measure's three-term recurrence.
  var matrix = newSeq[float64](order*order)
  var first = newSeq[float64](order)
  first[0] = 1
  for i in 0..<order:
    matrix[i*order+i] = diag[i]
    if i+1 < order:
      matrix[i*order+i+1] = off[i]
      matrix[(i+1)*order+i] = off[i]
  template cell(i, j: int): untyped = matrix[i*order+j]
  var converged = false
  for _ in 0..<80:
    var largest = 0.0
    for i in 0..<order:
      for j in i+1..<order:
        let offDiagonal = cell(i, j)
        largest = max(largest, abs(offDiagonal))
        if abs(offDiagonal) <= 2.220446049250313e-16: continue
        let slope = (cell(j,j)-cell(i,i))/(2*offDiagonal)
        let tan = (if slope < 0: -1.0 else: 1.0)/(abs(slope)+sqrt(1+slope*slope))
        let cosine = 1/sqrt(1+tan*tan)
        let sine = tan*cosine
        cell(i,i) -= tan*offDiagonal
        cell(j,j) += tan*offDiagonal
        cell(i,j) = 0
        cell(j,i) = 0
        for k in 0..<order:
          if k != i and k != j:
            let x = cell(i,k)
            let y = cell(j,k)
            cell(i,k) = cosine*x-sine*y
            cell(k,i) = cell(i,k)
            cell(j,k) = sine*x+cosine*y
            cell(k,j) = cell(j,k)
        let x = first[i]
        let y = first[j]
        first[i] = cosine*x-sine*y
        first[j] = sine*x+cosine*y
    if largest <= 2.220446049250313e-16:
      converged = true
      break
  if not converged:
    raise newException(LoopNumericalError, "discrete center quadrature did not converge")
  var spectrum = newSeq[tuple[node, weight: float64]](order)
  for i in 0..<order:
    spectrum[i] = (origin+scale*cell(i,i), total*first[i]*first[i])
  spectrum.sort()
  result.nodes.setLen(order)
  result.weights.setLen(order)
  for i, (node, weight) in spectrum:
    result.nodes[i] = node
    result.weights[i] = weight

iterator foldedBoxes(extents: array[4, int]): tuple[low, high: array[4, int]] =
  var edge: array[4, int]
  for axis, extent in extents: edge[axis] = extent div 2
  while max(edge) > 0:
    var inner: array[4, int]
    for axis in 0..3: inner[axis] = edge[axis] div 2
    for first in 0..3:
      if edge[first] == inner[first]: continue
      var low: array[4, int]
      var high = edge
      low[first] = inner[first]+1
      for axis in 0..<first: high[axis] = inner[axis]
      yield (low, high)
    edge = inner

proc centerRuleCount*(extents: array[4, int]; order: int): int =
  if order < 1:
    raise newException(LoopNumericalError, "discrete center quadrature requires positive order")
  for (low, high) in foldedBoxes(extents):
    var rows = 1
    for axis in 0..3:
      let count = min(order, high[axis]-low[axis]+1)
      if rows > (system.high(int) div 4) div count:
        raise newException(LoopNumericalError, "center quadrature exceeds native index range")
      rows *= count
    if result > system.high(int) div 4-rows:
      raise newException(LoopNumericalError, "center quadrature exceeds native index range")
    result += rows

proc writeCenterRule*(extents: array[4, int]; order: int; points, weights: RealBuf) =
  var row = 0
  for (low, high) in foldedBoxes(extents):
    var rules: array[4, AxisRule]
    for i in 0..3: rules[i] = discreteAxis(extents[i], low[i], high[i], order)
    for i, x in rules[0].nodes:
      for j, y in rules[1].nodes:
        let wi = rules[0].weights[i]*rules[1].weights[j]
        for k, z in rules[2].nodes:
          let wij = wi*rules[2].weights[k]
          for l, t in rules[3].nodes:
            points[4*row] = x
            points[4*row+1] = y
            points[4*row+2] = z
            points[4*row+3] = t
            weights[row] = wij*rules[3].weights[l]
            inc row
