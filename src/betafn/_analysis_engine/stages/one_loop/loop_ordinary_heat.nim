## Chebyshev heat panels and their finite absolute tail estimate from
## legacy/_heat_times.py. Each panel stores only its own interpolation nodes.
import std/[algorithm, math, tables]

type
  HeatPanel = object
    first, stop, offset, order: int
    weights: seq[float64]
  OrdinaryHeatRule* = object
    nodes*: seq[float64]
    error*: float64
    compressed*: bool
    order: seq[int]
    panels: seq[HeatPanel]

proc expm1(x: float64): float64 {.importc, header: "<math.h>", raises: [].}

proc ordinaryHeatRule*(times: openArray[float64]; bound, allowance: float64;
    enclosure: proc(low, high: float64): float64 {.closure.} = nil): OrdinaryHeatRule =
  ## The bound before taking the geometric tail is 4 M, where M bounds
  ## the heat function on the Bernstein ellipse touching Re(t)=0.
  var sorted = @times
  sorted.sort()
  var unique: seq[float64]
  var positions: Table[float64, int]
  for time in sorted:
    if unique.len == 0 or unique[^1] != time:
      positions[time] = unique.len
      unique.add time
  for time in times: result.order.add positions[time]

  var first = 0
  for stop in 1..unique.len:
    if stop < unique.len and unique[stop]/16 <= unique[first]: continue
    let count = stop-first
    let low = unique[first]
    let high = unique[stop-1]
    var panel = HeatPanel(first: first, stop: stop, offset: result.nodes.len, order: count)
    let panelBound = if enclosure == nil: bound else: enclosure(low, high)
    if count > 1 and allowance > 0 and panelBound > 0 and panelBound < Inf:
      let ratio = sqrt(low/high)
      let radius = if ratio < 1: 2*arctanh(ratio) else: Inf
      let tail = ln(panelBound)+ln(4.0)-ln(-expm1(-radius))
      let needed = max(1.0, ceil((tail-ln(allowance))/radius))
      if needed < float64(count):
        let n = int(needed)
        let mid = (high-low)/2
        var nodes, weights = newSeq[float64](n)
        var separated = true
        for i in 0..<n:
          let angle = PI*(float64(i)+0.5)/float64(n)
          nodes[i] = low+mid*(1+cos(angle))
          weights[i] = sin(angle)*(if i mod 2 == 0: 1.0 else: -1.0)
          if i > 0 and nodes[i] >= nodes[i-1]: separated = false
        if separated:
          result.compressed = true
          panel.order = n
          panel.weights = newSeq[float64](count*n)
          for t in first..<stop:
            let dest = (t-first)*n
            var nearest = 0
            for i in 1..<n:
              if abs(unique[t]-nodes[i]) < abs(unique[t]-nodes[nearest]): nearest = i
            let delta = abs(unique[t]-nodes[nearest])
            if delta == 0:
              panel.weights[dest+nearest] = 1
            else:
              var sum = 0.0
              for i in 0..<n:
                let weight = weights[i]*(delta/(unique[t]-nodes[i]))
                panel.weights[dest+i] = weight
                sum += weight
              for i in 0..<n: panel.weights[dest+i] /= sum
          result.nodes.add nodes
          result.error = max(result.error, exp(tail-needed*radius))
    if panel.weights.len == 0:
      result.nodes.add unique.toOpenArray(first, stop-1)
    result.panels.add move(panel)
    first = stop

proc interpolate*(rule: OrdinaryHeatRule; input: openArray[float64]; columns: int): seq[float64] =
  var expanded = newSeq[float64](rule.panels[^1].stop*columns)
  for panel in rule.panels:
    for t in panel.first..<panel.stop:
      let dest = t*columns
      if panel.weights.len == 0:
        let row = (panel.offset+t-panel.first)*columns
        for col in 0..<columns: expanded[dest+col] = input[row+col]
      else:
        for i in 0..<panel.order:
          let weight = panel.weights[(t-panel.first)*panel.order+i]
          let row = (panel.offset+i)*columns
          for col in 0..<columns: expanded[dest+col] += weight*input[row+col]
  result = newSeq[float64](rule.order.len*columns)
  for i, t in rule.order:
    for col in 0..<columns: result[i*columns+col] = expanded[t*columns+col]
