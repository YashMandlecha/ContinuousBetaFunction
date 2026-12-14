## Fixed transverse slice and graded Hessian inverse for rectangular flow.
## Conventions follow legacy/_center_coefficients.py and A/GENERAL_COEFFICIENTS.md.
import std/[complex, math]

type
  ComplexBuffer = ptr UncheckedArray[Complex64]
  Doubles = ptr UncheckedArray[float64]
  Frame = array[4, array[3, float64]]

proc transverse(momentum: array[4, float64]): Frame =
  var normal: array[4, float64]
  var norm = 0.0
  for i, p in momentum:
    normal[i] = 2*sin(p/2)
    norm += normal[i]^2
  norm = sqrt(norm)
  for value in normal.mitems: value /= norm
  normal[3] += (if normal[3] < 0: -1.0 else: 1.0)
  var length = 0.0
  for x in normal: length += x*x
  for i in 0..3:
    for j in 0..2:
      result[i][j] = (if i == j: 1.0 else: 0.0)-2*normal[i]*normal[j]/length

proc inverseFirst(matrix, inverse: var openArray[Complex64]; n: int): bool =
  for cell in inverse.mitems: cell = complex(0.0,0.0)
  for i in 0..<n: inverse[i*n+i] = complex(1.0,0.0)
  for column in 0..<n:
    var pivot = column
    for row in column+1..<n:
      if abs(matrix[row*n+column]) > abs(matrix[pivot*n+column]): pivot = row
    if abs(matrix[pivot*n+column]) == 0: return false
    if pivot != column:
      for j in 0..<n:
        swap(matrix[column*n+j], matrix[pivot*n+j])
        swap(inverse[column*n+j], inverse[pivot*n+j])
    let diagonal = matrix[column*n+column]
    for j in 0..<n:
      matrix[column*n+j] /= diagonal
      inverse[column*n+j] /= diagonal
    for row in 0..<n:
      if row == column: continue
      let factor = matrix[row*n+column]
      for j in 0..<n:
        matrix[row*n+j] -= factor*matrix[column*n+j]
        inverse[row*n+j] -= factor*inverse[column*n+j]
  true

proc fv_center_transverse_inverse*(points, colors, grades: cint; momentum: Doubles;
    kernel, output: ComplexBuffer; logWeight: Doubles): cint =
  if points < 1 or colors < 1 or colors > 8 or grades < 1 or grades > 5 or
      (logWeight != nil and grades < 5):
    return 1
  let copies = int(colors)
  let full = 4*copies
  let n = 3*copies
  let cells = n*n
  let fullWidth = full*full
  let rows = int(points)
  let order = int(grades)
  let zero = complex(0.0, 0.0)
  var restricted, inverse = newSeq[Complex64](order*cells)
  var work, term = newSeq[Complex64](cells)
  for row in 0..<rows:
    let p = [momentum[4*row], momentum[4*row+1], momentum[4*row+2], momentum[4*row+3]]
    let projector = transverse(p)
    for grade in 0..<order:
      let source = (grade*rows+row)*fullWidth
      for i in 0..<n:
        let a = i div copies
        let u = i mod copies
        for j in 0..<n:
          let b = j div copies
          let v = j mod copies
          var cell = zero
          for x in 0..3:
            for y in 0..3:
              cell += (projector[x][a]*projector[y][b])*kernel[source+(x*copies+u)*full+y*copies+v]
          restricted[grade*cells+i*n+j] = cell
    for i in 0..<cells: work[i] = restricted[i]
    if not inverseFirst(work, inverse.toOpenArray(0,cells-1), n): return 2
    for grade in 1..<order:
      for x in term.mitems: x = zero
      for k in 1..grade:
        let a = k*cells
        let b = (grade-k)*cells
        for i in 0..<n:
          for j in 0..<n:
            let first = restricted[a+i*n+j]
            for m in 0..<n: term[i*n+m] += first*inverse[b+j*n+m]
      for i in 0..<n:
        for j in 0..<n:
          var cell = zero
          for k in 0..<n: cell -= inverse[i*n+k]*term[k*n+j]
          inverse[grade*cells+i*n+j] = cell
    for grade in 0..<order:
      let dest = (grade*rows+row)*fullWidth
      for i in 0..<full:
        let a = i div copies
        let u = i mod copies
        for j in 0..<full:
          let b = j div copies
          let v = j mod copies
          var cell = zero
          for x in 0..2:
            for y in 0..2:
              cell += (projector[a][x]*projector[b][y])*inverse[grade*cells+(x*copies+u)*n+y*copies+v]
          output[dest+i*full+j] = cell
    if logWeight != nil:
      var weight = 0.0
      for grade in 1..4:
        let a = grade*cells
        let b = (4-grade)*cells
        var trace = 0.0
        for i in 0..<n:
          for j in 0..<n: trace += (restricted[a+i*n+j]*inverse[b+j*n+i]).re
        weight += float64(grade)*trace
      logWeight[row] = weight/8
  0
