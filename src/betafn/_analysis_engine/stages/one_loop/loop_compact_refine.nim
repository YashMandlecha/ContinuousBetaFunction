## Paired adaptive rules for the compact finite part. The fine and coarse
## radial orders use the same angular prefixes. Finite-kernel perturbations
## and signed model intervals stay outside the angular replicate rows.
## See legacy/_refinement.py and A/COMPACT_COLLISION_RADII.md.
import std/[math]
import loop_request

type
  Samples* = object
    rows*, columns*: int
    values*, errors*: seq[float64]
  AngularSource* = proc(role, order, level: int): Samples {.closure.}
  RefinementResult* = object
    evidence*: AngularWork
    value*, total*: seq[float64]
    exhausted*: bool
  PairedStatistics = object
    change, noise, perturbation: seq[float64]

proc means(samples: Samples): seq[float64] =
  result = newSeq[float64](samples.columns)
  for c in 0..<samples.columns:
    var total = 0.0
    for row in 0..<samples.rows: total += samples.values[row*samples.columns+c]
    result[c] = total/float64(samples.rows)

proc angularStatistics(samples, previous: Samples; mean, previousMean: openArray[float64]):
                       PairedStatistics =
  if previous.rows != samples.rows or previous.columns != samples.columns:
    raise newException(LoopNumericalError, "angular compact prefixes require equal shapes")
  let n = samples.rows
  let cols = samples.columns
  let semDenominator = float64(n)*float64(n-1)
  result = PairedStatistics(change: newSeq[float64](cols), noise: newSeq[float64](cols),
                            perturbation: newSeq[float64](cols))
  for c in 0..<cols:
    var squares, errorSquares, currentError, pairedError: float64
    for row in 0..<n:
      let i = row*cols+c
      let residual = samples.values[i]-mean[c]
      squares += residual*residual
      if samples.errors.len != 0:
        let err = samples.errors[i]
        errorSquares += err*err
        currentError += err
        pairedError += err+previous.errors[i]
    result.change[c] = abs(mean[c]-previousMean[c])
    result.noise[c] = 3*sqrt(squares/semDenominator)
    if samples.errors.len != 0:
      result.perturbation[c] = max(3*sqrt(errorSquares/semDenominator), pairedError/float64(n)) +
                               currentError/float64(n)

proc radialStatistics(fine, coarse: Samples): PairedStatistics =
  if fine.rows != coarse.rows or fine.columns != coarse.columns:
    raise newException(LoopNumericalError, "paired radial compact rows require equal shapes")
  let n = fine.rows
  let cols = fine.columns
  let semDenominator = float64(n)*float64(n-1)
  result = PairedStatistics(change: newSeq[float64](cols), noise: newSeq[float64](cols),
                            perturbation: newSeq[float64](cols))
  for c in 0..<cols:
    var total, errorSum, errorSquares: float64
    for row in 0..<n:
      let i = row*cols+c
      total += fine.values[i]-coarse.values[i]
      if fine.errors.len != 0:
        let width = fine.errors[i]+coarse.errors[i]
        errorSum += width
        errorSquares += width*width
    let mean = total/float64(n)
    var squares = 0.0
    for row in 0..<n:
      let i = row*cols+c
      let residual = (fine.values[i]-coarse.values[i])-mean
      squares += residual*residual
    result.change[c] = abs(mean)
    result.noise[c] = 3*sqrt(squares/semDenominator)
    if fine.errors.len != 0:
      result.perturbation[c] = errorSum/float64(n)+3*sqrt(errorSquares/semDenominator)

proc indicators(mean, numerical, finite, relative: openArray[float64];
                modelError: float64; width: int): tuple[total: seq[float64],
                interval: seq[seq[float64]]] =
  result.total = newSeq[float64](width)
  var lower, upper = newSeq[float64](width)
  var present = relative.len != 0
  for i in 0..<width:
    if relative.len != 0:
      let center = max(0.0, mean[i]+numerical[i])
      lower[i] = relative[i]*center
      upper[i] = relative[width+i]*center
    else:
      var envelope = finite[i]
      if modelError != 0:
        let j = width+i
        envelope += modelError*(mean[j]+numerical[j]+finite[j])
      lower[i] = -envelope
      upper[i] = envelope
      present = present or envelope != 0
    result.total[i] = numerical[i]+max(abs(lower[i]), abs(upper[i]))
  if present: result.interval = @[lower, upper]

proc finite(values: openArray[float64]): bool =
  for x in values:
    if x.classify in {fcNan, fcInf, fcNegInf}: return false
  true

proc angularRefine*(source: AngularSource; scale, allowance, relative: openArray[float64];
                    first, last, initialLow, initialHigh: int;
                    modelError = 0.0): RefinementResult =
  let width = scale.len
  let columns = if modelError != 0: 2*width else: width
  var low = initialLow
  var high = initialHigh
  result.exhausted = true
  result.total = newSeq[float64](width)
  for value in result.total.mitems: value = Inf
  while high <= 18:
    var fineRows = newSeq[Samples](last-first+1)
    var radialLevel = first-1
    var radialPrevious, radialCurrent: PairedStatistics
    var previousMean: seq[float64]
    var raiseOrder = false
    for level in first..last:
      let index = level-first
      fineRows[index] = source(1, high, level)
      let rows = addr fineRows[index]
      if rows.columns != columns:
        raise newException(LoopNumericalError, "unexpected compact refinement column count")
      let mean = means(rows[])
      if level == first:
        previousMean = mean
        continue
      let angular = angularStatistics(rows[], fineRows[index-1], mean, previousMean)
      previousMean = mean
      var angularNumerical = newSeq[float64](columns)
      for c in 0..<columns: angularNumerical[c] = max(angular.noise[c], angular.change[c])
      if not finite(angular.change) or not finite(angular.noise) or not finite(angular.perturbation):
        raise newException(LoopNumericalError, "angular estimate")
      let coarseCheck = indicators(mean, angularNumerical, angular.perturbation, relative,
                                   modelError, width)
      result.total = coarseCheck.total
      var ready = true
      for i in 0..<width:
        if modelError != 0:
          let j = width+i
          if modelError*max(0.0, mean[j]-angularNumerical[j]-angular.perturbation[j]) > allowance[i]:
            return
        if result.total[i] >= allowance[i]: ready = false
      if not ready: continue

      # Compare two consecutive paired radial prefixes. Advance the coarse
      # stream only as far as needed to decide the current fine prefix.
      while radialLevel < level:
        inc radialLevel
        radialPrevious = move(radialCurrent)
        radialCurrent = radialStatistics(fineRows[radialLevel-first], source(0, low, radialLevel))
        if radialLevel < max(first+1, level-2): continue
        var radial, numerical, perturbation = newSeq[float64](columns)
        for c in 0..<columns:
          radial[c] = max(radialCurrent.change[c]+radialCurrent.noise[c],
                          radialPrevious.change[c]+radialPrevious.noise[c])
          numerical[c] = angularNumerical[c]+radial[c]
          perturbation[c] = angular.perturbation[c] +
            max(radialCurrent.perturbation[c], radialPrevious.perturbation[c])
        let check = indicators(mean, numerical, perturbation, relative, modelError, width)
        result.total = check.total
        if not finite(result.total):
          raise newException(LoopNumericalError, "radial estimate")
        var accepted = true
        for i in 0..<width:
          if result.total[i] > allowance[i]: accepted = false
        if accepted:
          var evidence = AngularWork(level: level, radialCheckLevel: radialLevel,
              radialOrders: [low, high], levelChange: angular.change[0..<width],
              radialIndicator: radial[0..<width], indicator: numerical[0..<width],
              boundedRemainder: check.interval)
          result.value = newSeq[float64](width)
          for c in 0..<width: result.value[c] = scale[c]*mean[c]
          for i in 0..<rows.rows:
            let start = i*columns
            evidence.replicates.add(rows.values[start..<(start+width)])
            if modelError != 0:
              evidence.absoluteReplicates.add(rows.values[(start+width)..<(start+columns)])
          result.evidence = move(evidence)
          result.exhausted = false
          return
      for i in 0..<width:
        if radialCurrent.change[i] > allowance[i] and
            radialCurrent.change[i] > 2*radialCurrent.noise[i]:
          raiseOrder = true
      if raiseOrder: break
    if not raiseOrder: return
    low = high
    high += 4
