## Independent observable refinement of the signed planar center sum.
## The request-local data providers share the Wilson planar amplitudes
## and the matching primed determinant across accepted channels.
import std/[algorithm, math]
import center_rule, center_projection

type
  Reals = ptr UncheckedArray[float64]
  Counts = ptr UncheckedArray[cint]
  Rows = ptr UncheckedArray[int64]
  Evaluate = proc(count: int64; channels: cint; points, weights, planarLogs,
                   planarEnergy, mean: Reals): cint
  ReadFlat = proc(channel: cint; weight, energy: Reals): cint
  Retain = proc(channels: cint; remaining: Rows): cint

template buf(values: untyped): Reals = cast[Reals](unsafeAddr values[0])
template at(values: untyped; offset: int): Reals = cast[Reals](addr values[offset])

proc refineOrders*(shape: Counts; obs, nt: cint; times, scales, limits: Reals;
    priorities: Counts; evaluate: Evaluate; readFlat: ReadFlat; retain: Retain;
    w2, w4, q2, q4, indicator: Reals; orders: Counts; maxChange: ptr float64): cint =
  if obs < 1 or nt < 1: return 1
  let columns = int(nt)
  var extents: array[4, int]
  var volume = 1.0
  for axis in 0..3:
    if shape[axis] < 1: return 1
    extents[axis] = int(shape[axis])
    volume *= float64(shape[axis])
  var pending: seq[int]
  for i in 0..<int(obs): pending.add i
  var previous, previousChange: seq[float64]
  var logs: array[6, float64]
  var mean = newSeq[float64](columns)
  var flatW: array[20, float64]
  var flatQ = newSeq[float64](20*columns)
  for order in [1,2,3,4,6,8,12,16]:
    let count = centerRuleCount(extents, order)
    if count == 0: return 1
    var points = newSeq[float64](4*count)
    var measure = newSeq[float64](count)
    writeCenterRule(extents, order, buf(points), buf(measure))
    var energy = newSeq[float64](6*columns*pending.len)
    if evaluate(int64(count), cint(pending.len), buf(points), buf(measure),
                buf(logs), buf(energy), buf(mean)) != 0: return 2
    var value, change = newSeq[float64](columns*pending.len)
    var passed = newSeq[bool](pending.len)
    maxChange[] = 0
    for local, channel in pending:
      passed[local] = previousChange.len != 0
      for t in 0..<columns:
        var sum = 0.0
        let row = local*columns+t
        let dest = channel*columns+t
        for k in 0..5: sum += energy[6*row+k]-logs[k]
        value[row] = 8*(times[t]/volume)^2*(sum/3+mean[t])/scales[dest]
        if previous.len != 0: change[row] = abs(value[row]-previous[row])
        if previousChange.len != 0:
          let diff = if isNaN(change[row]) or isNaN(previousChange[row]): NaN
                     else: max(change[row],previousChange[row])
          indicator[dest] = diff
          passed[local] = passed[local] and diff <= limits[dest]
          maxChange[] = if isNaN(diff) or isNaN(maxChange[]): NaN else: max(maxChange[], diff)

    var ready: seq[int]
    for local, success in passed:
      if success: ready.add local
    ready.sort(proc(a,b: int): int = cmp(priorities[pending[a]], priorities[pending[b]]))
    for local in ready:
      let channel = pending[local]
      if readFlat(channel.cint, buf(flatW), buf(flatQ)) != 0: return 2
      fv_center_project(times, buf(flatW), buf(flatQ), buf(logs), at(energy,local*6*columns), buf(mean),
        columns, volume, at(w2,16*channel), at(w4,3*channel), at(q2,16*columns*channel),
        at(q4,3*columns*channel))
      orders[channel] = order.cint
    if ready.len == pending.len: return 0
    if ready.len != 0:
      var peers: seq[int]
      var localIds: seq[int64]
      var nextValue, nextChange: seq[float64]
      for local, channel in pending:
        if passed[local]: continue
        peers.add channel
        localIds.add local.int64
        let start = local*columns
        nextValue.add value.toOpenArray(start, start+columns-1)
        nextChange.add change.toOpenArray(start, start+columns-1)
      if retain(peers.len.cint, cast[Rows](addr localIds[0])) != 0: return 2
      pending = move(peers)
      value = move(nextValue)
      change = move(nextChange)
    if previous.len != 0: previousChange = move(change)
    previous = move(value)
  3
