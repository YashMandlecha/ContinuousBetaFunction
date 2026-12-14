## Finite Bernstein panels for the signed Wilson planar and induced-mean
## center projections. See legacy/_center_wilson_noncommuting.py.
import std/math
import center_projection, loop_ordinary_heat
when defined(gfrgHip):
  import center_gpu

type Doubles = ptr UncheckedArray[float64]

proc fv_center_contract_times*(values, times, weights: Doubles; rows, nt, measures,
    columns: cint; planar, gpu: cint; output: Doubles): cint =
  if rows < 1 or nt < 1 or measures < 1 or
      (planar == 0 and columns != 4) or (planar != 0 and columns notin [8,13,18]):
    return 1
  let channels = if planar == 0: 1 else: (int(columns)-3) div 5
  let marks = int(measures)*channels
  var envelope: array[5, float64]
  for row in 0..<int(rows):
    let base = row*int(columns)
    var measure = 0.0
    for j in 0..<int(measures): measure += abs(weights[row*int(measures)+j])
    if planar != 0:
      let rate = values[base]
      var power = 1.0
      for degree in 0..4:
        var contribution = 0.0
        for j in 0..<channels: contribution += abs(values[base+3+5*j+degree])
        envelope[degree] += measure*power*contribution
        power *= rate
      envelope[2] += measure*abs(values[base+2])/2
    else:
      envelope[1] += measure*abs(values[base+3])/2
      envelope[2] += measure*(abs(values[base+1])+abs(values[base+2]))/2

  proc enclosure(low, high: float64): float64 =
    # The integral representations of the restorations contribute degree
    # one and two. The enclosing ellipse has |t| <= low + high.
    let span = low+high
    result = envelope[4]
    for k in countdown(3,0): result = result*span+envelope[k]
    result *= 2

  let rule = ordinaryHeatRule(times.toOpenArray(0,int(nt)-1), 0,
    2.220446049250313e-16, enclosure)
  var sum, part = newSeq[float64](marks*rule.nodes.len)
  template buffer(seqValues: untyped): Doubles = cast[Doubles](unsafeAddr seqValues[0])
  for start in countup(0,int(rows)-1,384):
    let length = min(int(rows)-start, 384)
    let v = cast[Doubles](addr values[start*int(columns)])
    let w = cast[Doubles](addr weights[start*int(measures)])
    var onDevice = false
    when defined(gfrgHip):
      if gpu != 0 and measures <= 6 and length*part.len >= 16384:
        for t in countup(0,rule.nodes.high,128):
          let panelTimes = min(rule.nodes.len-t,128)
          let status = fv_center_time_sum_gpu(v, cast[Doubles](unsafeAddr rule.nodes[t]), w,
            length, panelTimes, int(measures), int(columns), planar, cast[Doubles](addr part[t*marks]))
          if status != 0: return status
        onDevice = true
    if not onDevice:
      for entry in part.mitems: entry = 0
      fv_center_time_sum(v, buffer(rule.nodes), w, length, rule.nodes.len, int(measures),
                         int(columns), planar, buffer(part))
    for i, value in part: sum[i] += value
  let resultRows = interpolate(rule, sum, marks)
  for i, value in resultRows: output[i] = value
  0
