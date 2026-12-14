## Graded covariance heat recurrence for link-metric rectangular flow.
## Conventions and index order follow legacy/_center_coefficients.py and
## A/GENERAL_COEFFICIENTS.md.
import std/[complex, math]
import center_kernels

type
  ComplexBuffer = ptr UncheckedArray[Complex64]
  Doubles = ptr UncheckedArray[float64]
  Degrees = ptr UncheckedArray[cint]

proc ldexp(x: float64; exponent: cint): float64 {.importc, header: "<math.h>".}

proc fv_center_evolve*(points, size, grades, degree, nt, orders: cint;
    initial, constant, linear, energy, change: ComplexBuffer; times, weights: Doubles;
    selected: Degrees; output: Doubles): cint =
  if min(points, min(size, min(grades, min(nt, orders)))) < 1 or degree < 1: return 1
  let n = int(size)
  let rows = int(points)
  let nd = int(grades)
  let width = rows*n*n
  let cells = nd*width
  let orderCount = int(orders)
  for k in 0..<orderCount:
    if selected[k] < 0 or selected[k] >= grades: return 1
  var maxRate = 0.0
  for i in 0..<rows*n:
    var rate = 0.0
    for j in 0..<n: rate += abs(constant[i*n+j])
    maxRate = max(maxRate, rate)
  if maxRate.classify in {fcNan, fcInf, fcNegInf}: return 1
  let span = if maxRate == 0: Inf else: 1.5/maxRate
  var current, atEnd, term, previous, next, left, slope = newSeq[Complex64](cells)
  var coefficients = newSeq[float64]((int(degree)+1)*2*orderCount)
  var hasSlope = false
  for i in 0..<cells:
    current[i] = initial[i]
    hasSlope = hasSlope or linear[i] != complex(0.0, 0.0)
  template ptrAt(a: untyped; offset: int): ComplexBuffer = cast[ComplexBuffer](addr a[offset])
  template traces(taylor: untyped; d: int) =
    block:
      let position = 2*d*orderCount
      for k in 0..<orderCount:
        let order = int(selected[k])
        var c0, c1 = 0.0
        for point in 0..<rows:
          var v0, v1 = 0.0
          for j in 0..order:
            let x = j*width+point*n*n
            let y = (order-j)*width+point*n*n
            for a in 0..<n:
              for b in 0..<n:
                let cov = taylor[y+b*n+a]
                v0 += (energy[x+a*n+b]*cov).re
                if change != nil: v1 += (change[x+a*n+b]*cov).re
          c0 += weights[point]*v0
          c1 += weights[point]*v1
        coefficients[position+k] = c0
        coefficients[position+orderCount+k] = c1
  var index = 0
  var start = 0.0
  while index < int(nt) and times[index] == 0:
    if index == 0: traces(current, 0)
    for k in 0..<orderCount: output[index*orderCount+k] = coefficients[k]
    inc index
  while index < int(nt):
    let stop = min(start+span, times[nt-1])
    let step = stop-start
    if step <= 0: return 2
    var last = index
    while last < int(nt) and times[last] <= stop: inc last
    let readout = last > index
    for i in 0..<cells:
      atEnd[i] = current[i]
      term[i] = current[i]
      left[i] = step*(constant[i]+start*linear[i])
      slope[i] = (step*step)*linear[i]
    if readout: traces(term, 0)
    for power in 1..int(degree):
      for cell in next.mitems: cell = complex(0.0, 0.0)
      fv_center_poly_product(ptrAt(left, 0), ptrAt(term, 0), ptrAt(next, 0), nd, nd, nd, rows, n)
      if power > 1 and hasSlope and nd > 3:
        fv_center_poly_product(ptrAt(slope, 3*width), ptrAt(previous, 0), ptrAt(next, 3*width),
          nd-3, nd-3, nd-3, rows, n)
      let factor = 1/float64(power)
      for blockStart in countup(0, cells-1, n*n):
        for a in 0..<n:
          for b in 0..<n:
            let p = blockStart+a*n+b
            let q = blockStart+b*n+a
            current[p] = factor*(next[p]+conjugate(next[q]))
            atEnd[p] += current[p]
      swap(previous, term)
      swap(term, current)
      if readout: traces(term, power)
    for i in index..<last:
      let time = times[i]
      let u = (time-start)/step
      for k in 0..<orderCount:
        var a, b = 0.0
        for power in countdown(int(degree), 0):
          let fromIndex = 2*power*orderCount+k
          a = u*a+coefficients[fromIndex]
          b = u*b+coefficients[fromIndex+orderCount]
        output[i*orderCount+k] = a+time*b
    swap(atEnd, current)
    start = stop
    index = last
  0

proc fv_center_rectangular_heat*(points, size, nt: cint;
    initial, constant, linear, energy, change: ComplexBuffer; times, weights, output: Doubles): cint
 =
  if min(points,min(size,nt)) < 1: return 1
  let n = int(size)
  let rows = int(points)
  let width = rows*n*n
  var maxRate = 0.0
  for i in 0..<rows*n:
    var rate = 0.0
    for j in 0..<n: rate += abs(constant[i*n+j])
    maxRate = max(maxRate, rate)
  if maxRate.classify in {fcNan, fcInf, fcNegInf}: return 1
  var unit, product, generator, term, previous, total, adjoint = newSeq[Complex64](5*width)
  var shift, shiftTerm, slope, nextShift = newSeq[Complex64](2*width)
  let zero = complex(0.0, 0.0)
  for row in 0..<rows:
    for i in 0..<n: unit[row*n*n+i*n+i] = complex(1.0, 0.0)
  template ptrAt(a: untyped; offset: int): ComplexBuffer = cast[ComplexBuffer](addr a[offset])
  template multiply(a, b, dest: untyped; grades: int; add = false) =
    if not add:
      for x in dest.mitems: x = zero
    fv_center_poly_product(ptrAt(a,0), ptrAt(b,0), ptrAt(dest,0),
                           grades, grades, grades, rows, n)
  for timeIndex in 0..<int(nt):
    let t = times[timeIndex]
    let exponent = if maxRate == 0 or t == 0: 0 else:
      max(0, int(ceil(log2(t)+log2(maxRate))))
    let step = ldexp(t, -cint(exponent))
    for i in 0..<5*width:
      generator[i] = step*constant[i]
      previous[i] = zero
      total[i] = unit[i]
      term[i] = unit[i]
    for i in 0..<2*width:
      slope[i] = (step*step)*linear[3*width+i]
      shift[i] = zero
      shiftTerm[i] = zero
    for k in 1..24:
      multiply(generator, term, product, 5)
      fv_center_poly_product(ptrAt(slope,0), ptrAt(previous,0), ptrAt(product,3*width), 2, 2, 2, rows, n)
      multiply(generator, shiftTerm, nextShift, 2)
      multiply(slope, term, nextShift, 2, add = true)
      let factor = 1/float64(k)
      for i in 0..<nextShift.len:
        shiftTerm[i] = factor*nextShift[i]
        shift[i] += shiftTerm[i]
      for i in 0..<product.len:
        product[i] = factor*product[i]
        total[i] += product[i]
      swap(previous, term)
      swap(term, product)
    # A time shift can enter only at background degree >=3. Products
    # with two such factors first contribute above retained degree four.
    for _ in 0..<exponent:
      multiply(total, total, product, 5)
      fv_center_poly_product(ptrAt(shift,0), ptrAt(total,0), ptrAt(product,3*width), 2, 2, 2, rows, n)
      multiply(shift, total, nextShift, 2)
      multiply(total, shift, nextShift, 2, add = true)
      for i in 0..<shift.len: shift[i] = 2.0*nextShift[i]
      swap(total, product)
    for blockStart in countup(0, total.high, n*n):
      for a in 0..<n:
        for b in 0..<n:
          adjoint[blockStart+a*n+b] = conjugate(total[blockStart+b*n+a])
    for x in product.mitems: x = zero
    fv_center_poly_product(ptrAt(total,0),initial,ptrAt(product,0),5,5,5,rows,n)
    multiply(product, adjoint, term, 5)
    var value = 0.0
    for row in 0..<rows:
      var trace = 0.0
      for grade in 0..4:
        let x = row*n*n+grade*width
        let y = row*n*n+(4-grade)*width
        for a in 0..<n:
          for b in 0..<n:
            let i = x+a*n+b
            let mark = if change == nil: energy[i] else: energy[i]+t*change[i]
            trace += (mark*term[y+b*n+a]).re
      value += weights[row]*trace
    output[timeIndex] = value
  0
