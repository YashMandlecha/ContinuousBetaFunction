## Folded midpoint Fourier transform, signed action stencil and finite heat sum.
import std/[algorithm, math, tables]

import action_square_symbols

type
  Extents = array[4, cint]
  IntData = ptr UncheckedArray[cint]
  RealData = ptr UncheckedArray[cdouble]
  ComplexValue = object
    re, im: float64

func foldedSize(shape: Extents): int {.inline.} =
  result = 1
  for n in shape:
    result *= n.int div 2 + 1

proc fv_gg_sectors*(shape: ptr Extents, pairs, counts: IntData): cint =
  ## Equal periods may be permuted. Identical action vertices also allow
  ## the marked pair to be transposed. Keep the first representative in the
  ## same order as the upper triangle of the Lorentz tensor.
  for a in 0 ..< 4:
    for b in a ..< 4:
      var sector = 0
      while sector < result.int:
        let i = pairs[2*sector].int
        let j = pairs[2*sector+1].int
        if (a == b) == (i == j):
          if (shape[][a] == shape[][i] and shape[][b] == shape[][j]) or
             (shape[][a] == shape[][j] and shape[][b] == shape[][i]):
            break
        inc sector
      if sector == result.int:
        pairs[2*sector] = a.cint
        pairs[2*sector+1] = b.cint
        counts[sector] = 0
        inc result
      counts[sector] += (if a == b: 1 else: 2)

proc fv_gg_orbits*(shape: ptr Extents, a, b: cint, points, addresses: IntData,
                  masses: RealData): int64 =
  ## Passing nil arrays returns the length without visiting the orbit product.
  let extents = shape[]
  var offsets, groups, widths, order, previous: array[4, int]
  var groupCount, depth: int
  for axis in 0 ..< 4:
    offsets[axis] = ord(a.int == axis) + ord(b.int == axis)
    var group = -1
    for prior in 0 ..< axis:
      if extents[prior] == extents[axis] and offsets[prior] == offsets[axis]:
        group = groups[prior]
        break
    if group < 0:
      group = groupCount
      inc groupCount
    groups[axis] = group
    inc widths[group]
  var count = 1
  for group in 0 ..< groupCount:
    var prior = -1
    var length = 0
    var combinations = 1
    for axis in 0 ..< 4:
      if groups[axis] == group:
        order[depth] = axis
        previous[axis] = prior
        prior = axis
        inc depth
        inc length
        let extent = (extents[axis].int - offsets[axis] mod 2) div 2 + 1
        combinations = combinations * (extent + length - 1) div length
    count *= combinations
  if points == nil:
    return count.int64

  const factorial = [1, 1, 2, 6, 24]
  var coordinates: array[4, int]
  var index = 0
  proc visit(level, reflections: int) =
    if level == 4:
      var address = 0
      var permutations = 1
      var run = 1
      for i, axis in order:
        let group = groups[axis]
        if previous[axis] < 0:
          permutations *= factorial[widths[group]]
          run = 1
        elif coordinates[axis] == coordinates[previous[axis]]:
          inc run
        else:
          permutations = permutations div factorial[run]
          run = 1
        if i == 3 or groups[order[i + 1]] != group:
          permutations = permutations div factorial[run]
      for axis, n in extents:
        address = address * (n.int div 2 + 1) + coordinates[axis]
        points[4 * index + axis] = (coordinates[axis] - offsets[axis] div 2).cint
      addresses[index] = address.cint
      masses[index] = (permutations * reflections).float64
      inc index
      return
    let axis = order[level]
    let n = extents[axis].int
    let parity = offsets[axis] mod 2
    let first = if previous[axis] < 0: 0 else: coordinates[previous[axis]]
    for x in first .. (n - parity) div 2:
      coordinates[axis] = x
      let mass = if (2 * x + parity) mod n == 0: 1 else: 2
      visit(level + 1, reflections * mass)
  visit(0, 1)
  result = index.int64

proc fv_gg_contract_cpu*(packed: RealData, shape: ptr Extents, keys, points: IntData,
                         count, rows: cint, rowStarts, columns: IntData,
                         values, output: RealData) =
  let extents = shape[]
  let stride = foldedSize(extents)
  const lanes = 16
  var lines = newSeq[array[lanes, float64]](rows)
  for first in countup(0, count.int - 1, lanes):
    let active = min(lanes, count.int - first)
    for row in 0 ..< rows.int:
      let key = 9 * row
      for lane in 0 ..< active:
        var flat = 0
        var sign = 1
        for axis, nn in extents:
          let n = nn.int
          let offset = keys[key + 5 + axis].int
          var x = points[4 * (first + lane) + axis].int + keys[key + 1 + axis].int + offset div 2
          if x < 0 or x >= n:
            x = ((x mod n) + n) mod n
          if offset == 1:
            if x > (n - 1) div 2:
              sign = -sign
              x = n - 1 - x
            elif 2 * x == n - 1:
              sign = 0
          else:
            x = min(x, n - x)
          flat = flat * (n div 2 + 1) + x
        lines[row][lane] = sign.float64 * packed[keys[key].int * stride + flat]
    var sum: array[lanes, float64]
    for row in 0 ..< rows.int:
      var inner: array[lanes, float64]
      for j in rowStarts[row].int ..< rowStarts[row + 1].int:
        let col = columns[j]
        for lane in 0 ..< lanes:
          inner[lane] += values[j] * lines[col][lane]
      for lane in 0 ..< lanes:
        sum[lane] += lines[row][lane] * inner[lane]
    for lane in 0 ..< active:
      output[first + lane] = sum[lane]

func product(a, b: ComplexValue): ComplexValue {.inline.} =
  ComplexValue(re: a.re * b.re - a.im * b.im, im: a.re * b.im + a.im * b.re)

proc fftAxis(shape: Extents, axis: int, odd, adjoint, negate: bool,
             input, output: RealData) =
  let n = shape[axis].int
  let m = n div 2
  let width = m + 1
  var inner = 1
  for k in axis + 1 ..< 4:
    inner *= shape[k].int div 2 + 1
  let outer = foldedSize(shape) div (width * inner)
  let direction = if adjoint: -1.0 else: 1.0
  let scale = (if negate: -1.0 else: 1.0) / n.float64
  let radix2 = (n and (n - 1)) == 0
  var roots = newSeq[ComplexValue](n)
  var phases = newSeq[ComplexValue](width)
  var reversed = newSeq[int](n)
  var values = newSeq[ComplexValue](n)
  var transformed = newSeq[ComplexValue](if radix2: 0 else: n)
  for k in 0 ..< n:
    let angle = 2.0 * PI * k.float64 / n.float64
    roots[k] = ComplexValue(re: cos(angle), im: direction * sin(angle))
    if k < width:
      phases[k] = ComplexValue(re: sin(angle * 0.5), im: cos(angle * 0.5))
    if radix2 and k > 0:
      reversed[k] = (reversed[k shr 1] shr 1) or ((k and 1) * (n shr 1))
    else:
      reversed[k] = k

  for blockIndex in 0 ..< outer:
    for lane in 0 ..< inner:
      let base = blockIndex * width * inner + lane
      for k, destination in reversed:
        if adjoint:
          let limit = if odd: m else: width
          values[destination] = ComplexValue(re: (if k < limit: input[base + k * inner] else: 0.0))
        else:
          let folded = min(k, n - k)
          let v = input[base + folded * inner]
          if odd:
            let p = phases[folded]
            let im = if k == 0 or 2 * k == n: 0.0
                     elif k <= m: -v * p.im
                     else: v * p.im
            values[destination] = ComplexValue(re: v * p.re, im: im)
          else:
            values[destination] = ComplexValue(re: v)

      if radix2:
        var span = 2
        while span <= n:
          let half = span div 2
          let step = n div span
          for first in countup(0, n - span, span):
            for j in 0 ..< half:
              let u = values[first + j]
              let v = product(roots[j * step], values[first + j + half])
              values[first + j] = ComplexValue(re: u.re + v.re, im: u.im + v.im)
              values[first + j + half] = ComplexValue(re: u.re - v.re, im: u.im - v.im)
          span *= 2
      else:
        # The arbitrary-length fallback is the same discrete Fourier series.
        for k in 0 ..< width:
          var v = ComplexValue()
          for j in 0 ..< n:
            let term = product(roots[(j * k) mod n], values[j])
            v.re += term.re
            v.im += term.im
          transformed[k] = v

      for k in 0 ..< width:
        let v = if radix2: values[k] else: transformed[k]
        var coefficient = v.re
        if adjoint:
          if odd:
            let p = phases[k]
            coefficient = if k == 0: 0.0 else: v.re * p.re - v.im * p.im
          if k != 0 and 2 * k != n:
            coefficient *= 2.0
        elif odd and k == m:
          coefficient = 0.0
        output[base + k * inner] = scale * coefficient

proc fv_gg_fourier_cpu*(shape: ptr Extents, a, b, transpose: cint,
                        source, scratch, destination: RealData) =
  let adjoint = transpose != 0
  let extents = shape[]
  var input = source
  for step in 0 ..< 4:
    let axis = if adjoint: 3 - step else: step
    let odd = a != b and (a.int == axis or b.int == axis)
    let output = if step mod 2 == 0: scratch else: destination
    fftAxis(extents, axis, odd, adjoint, a != b and step == 3, input, output)
    input = output

proc cLdexp(value: cdouble, exponent: cint): cdouble {.importc: "ldexp", header: "<math.h>".}

proc fv_gg_time_readout*(rates, amplitudes, times: RealData, modes, channels, count: csize_t,
                         atol: cdouble, coefficient, bound: RealData): cint =
  ## One for the common Taylor readout, zero when the caller needs the direct sum.
  if count < 12 or atol < 0.0 or modes < 2 or rates[0] != 0.0:
    return 0
  for channel in 0 ..< channels.int:
    if amplitudes[channel * modes.int] != 0.0: return 0
  var first = high(int)
  var final = low(int)
  for i in 1 ..< modes.int:
    if not (rates[i] > 0.0 and rates[i] < Inf): return 0
    let exponent = frexp(rates[i]).exp - 1
    first = min(first, exponent)
    final = max(final, exponent)
  let bins = 16 * (final - first + 1)
  var anchors = newSeq[float64](bins)
  var moments = newSeq[float64](15 * bins * channels.int)
  var mass = newSeq[float64](bins * channels.int)
  for j in 0 ..< bins:
    anchors[j] = cLdexp(1.0 + (j mod 16).float64 / 16.0, (first + j div 16).cint)
  for i in 1 ..< modes.int:
    let rate = rates[i]
    let (mantissa, exponent) = frexp(rate)
    let bin = 16 * (exponent - 1 - first) + int((2.0 * mantissa - 1.0) * 16.0)
    let relative = (rate - anchors[bin]) / anchors[bin]
    for channel in 0 ..< channels.int:
      var value = amplitudes[channel * modes.int + i]
      let key = channel * bins + bin
      mass[key] += abs(value)
      for power in 0 ..< 15:
        moments[key * 15 + power] += value
        value *= relative
  let cells = count.int * channels.int
  for i in 0 ..< cells:
    bound[i] = 0.0
    coefficient[i] = 0.0
  for j in 0 ..< bins:
    for t in 0 ..< count.int:
      let x = anchors[j] * times[t]
      let start = exp(-x)
      var remainder = start
      for k in 1 .. 15:
        remainder *= x / (16 * k).float64
      for channel in 0 ..< channels.int:
        bound[channel * count.int + t] += mass[channel * bins + j] * remainder
  for i in 0 ..< cells:
    bound[i] *= times[i mod count.int] ^ 2
    if not (bound[i] <= atol):
      return 0
  for j in 0 ..< bins:
    for t in 0 ..< count.int:
      let x = anchors[j] * times[t]
      var factor = exp(-x)
      for power in 0 ..< 15:
        for channel in 0 ..< channels.int:
          let key = channel * bins + j
          coefficient[channel * count.int + t] += moments[key * 15 + power] * factor
        factor *= -x / (power + 1).float64
  for i in 0 ..< cells:
    coefficient[i] *= times[i mod count.int] ^ 2
  return 1

proc fv_gg_direct_heat*(rates, amplitudes, times: RealData, modes, channels, count: csize_t,
                       coefficient: RealData) =
  # Bounded-size partial sums keep long direct readouts accurate even when
  # the folded grid has millions of modes with widely differing weights.
  const blockSize = 128
  var partial = newSeq[float64](channels.int)
  var correction = newSeq[float64](channels.int)
  for i in 0 ..< count.int:
    let time = times[i]
    for channel in 0 ..< channels.int:
      coefficient[channel * count.int + i] = 0.0
      correction[channel] = 0.0
    for first in countup(0, modes.int - 1, blockSize):
      for channel in 0 ..< channels.int:
        partial[channel] = 0.0
      for mode in first ..< min(first + blockSize, modes.int):
        let heat = exp(-rates[mode] * time)
        for channel in 0 ..< channels.int:
          partial[channel] += amplitudes[channel * modes.int + mode] * heat
      for channel in 0 ..< channels.int:
        let dest = channel * count.int + i
        let increment = partial[channel] - correction[channel]
        let total = coefficient[dest] + increment
        correction[channel] = (total - coefficient[dest]) - increment
        coefficient[dest] = total
    for channel in 0 ..< channels.int:
      let dest = channel * count.int + i
      coefficient[dest] = (coefficient[dest] * time) * time

proc fv_gg_spectrum_cpu*(shape: ptr Extents, a, b: cint, kinds: IntData, channels: cint,
                        weights, output, rates: RealData) =
  ## An absent weight field requests all ten initial D symbols. Otherwise
  ## add just the requested observable marks to the sector amplitudes.
  let modes = foldedSize(shape[])
  var half: array[4, seq[float64]]
  for axis, n in shape[]:
    half[axis] = newSeq[float64](n.int div 2 + 1)
    for k, v in half[axis].mpairs:
      v = 2.0 * sin(PI * k.float64 / n.float64)
  for i in 1 ..< modes:
    var address = i
    var h: array[4, float64]
    for axis in countdown(3, 0):
      let width = half[axis].len
      h[axis] = half[axis][address mod width]
      address = address div width
    var m {.noinit.}: GGMode
    fillGGMode(m, h)
    if weights == nil:
      rates[i] = 2.0 * m.rate
      var line = 0
      for left in 0 ..< 4:
        for right in left ..< 4:
          output[line * modes + i] = ggMark(m, left.cint, right.cint, 0)
          inc line
    else:
      for j in 0 ..< channels.int:
        output[j * modes + i] += weights[i] * ggMark(m, a, b, kinds[j])

proc fv_gg_stencil*(shape: ptr Extents, left, right: IntData, nl, nr, scale: cint,
                   keys, starts, columns: IntData, values: RealData): cint =
  ## Each input leg row holds (b,c,dq[4],dk[4],integer weight), with its
  ## common external origin removed. The two factors are the same gathered
  ## line vector. Combine (i,j) and (j,i) in integer units before evaluating
  ## each unordered product once, including each diagonal just once.
  type
    Key = array[5, cint]
    Entry = tuple[row, col: int]
  var labels = initTable[Key, int]()
  var entries = initTable[Entry, int64]()
  for i in 0 ..< nl.int:
    for j in 0 ..< nr.int:
      var index: array[2, int]
      for leg in 0 ..< 2:
        let a = left[11*i+leg].int
        let b = right[11*j+leg].int
        let lo = min(a, b)
        var key: Key
        key[0] = (lo * (7 - lo) div 2 + max(a, b)).cint
        for axis, n in shape[]:
          let pos = left[11*i+2+4*leg+axis] + right[11*j+2+4*leg+axis]
          key[1+axis] = ((pos mod n) + n) mod n
        index[leg] = labels.mgetOrPut(key, labels.len)
      let weight = -left[11*i+10].int64 * right[11*j+10].int64
      let entry = (min(index[0], index[1]), max(index[0], index[1]))
      entries.mgetOrPut(entry, 0'i64) += weight
  var sortedKeys = newSeq[Key](labels.len)
  for k, i in labels: sortedKeys[i] = k
  sortedKeys.sort(proc(x, y: Key): int =
    for i in 0 ..< 5:
      result = cmp(x[i], y[i])
      if result != 0: return)
  var ordinal = newSeq[int](labels.len)
  for r, k in sortedKeys:
    ordinal[labels[k]] = r
    keys[9*r] = k[0]
    var a = 0
    var b = k[0].int
    while b >= 4:
      b -= 3 - a
      inc a
    for axis, n in shape[]:
      keys[9*r+1+axis] = (k[1+axis] + n div 2) mod n - n div 2
      keys[9*r+5+axis] = (ord(a == axis) + ord(b == axis)).cint
  var nonzero: seq[tuple[row, col: int, value: int64]]
  for entry, value in entries:
    if value != 0:
      let i = ordinal[entry.row]
      let j = ordinal[entry.col]
      nonzero.add (min(i, j), max(i, j), value)
  nonzero.sort()
  var cursor = 0
  for r in 0 ..< labels.len:
    starts[r] = cursor.cint
    while cursor < nonzero.len and nonzero[cursor].row == r:
      columns[cursor] = nonzero[cursor].col.cint
      values[cursor] = nonzero[cursor].value.float64 / scale.float64 ^ 2
      inc cursor
  starts[labels.len] = cursor.cint
  return labels.len.cint
