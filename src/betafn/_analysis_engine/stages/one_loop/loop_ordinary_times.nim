## Request-local Wilson time projection, preserving signed Sobol rows and
## the absolute-channel tails from legacy/_ordinary_times.py.
import std/[algorithm, math, tables]
import loop_ordinary_grid, loop_ordinary_heat, loop_request, fv_tree_local
include residual_spatial

type
  ResidualPanel = object
    first, stop, offset: int
    rule: OrdinaryHeatRule
    envelope: array[11, float64]
  ResidualTime* = object
    panels: seq[ResidualPanel]
    order: seq[int]
    count, unique, nodes: int

const
  powers = [2,2,3,2,2,3,3,3,4,4,4]
  volumes = [1.0,1,1,1,1,1,1,1,1,0.5,0.5]

proc fv_loop_residual_time_plan*(times: Reals; ntime: cint; allowance: float64;
     nodes: Reals; count: ptr cint; compressed: ptr cint; output: ptr pointer;
     error: cstring; capacity: cint): cint =
  try:
    if ntime < 1 or allowance <= 0 or allowance.classify in {fcNan, fcInf}:
      raise newException(LoopNumericalError, "ordinary time contraction requires positive finite times and tolerance")
    var sorted: seq[float64]
    for i in 0..<int(ntime):
      let t = times[i]
      if t <= 0 or t.classify in {fcNan,fcInf}:
        raise newException(LoopNumericalError, "ordinary time contraction requires positive finite times and tolerance")
      sorted.add t
    sorted.sort()
    var unique: seq[float64]
    var positions: Table[float64,int]
    for t in sorted:
      if unique.len == 0 or unique[^1] != t:
        positions[t] = unique.len
        unique.add t
    var resultPlan = ResidualTime(count: int(ntime), unique: unique.len)
    for i in 0..<int(ntime): resultPlan.order.add positions[times[i]]

    compressed[] = 0
    var first = 0
    let timeLimit = sqrt(sqrt(cast[float64](0x7fefffffffffffff'u64)))/2
    for stop in 1..unique.len:
      if stop < unique.len and unique[stop]/16 <= unique[first]: continue
      let high = unique[stop-1]
      let budget = if high <= timeLimit: allowance else: 0.0
      var rule = ordinaryHeatRule(unique.toOpenArray(first,stop-1),1,budget)
      var panel = ResidualPanel(first:first, stop:stop, offset:resultPlan.nodes)
      if rule.compressed:
        compressed[] = 1
        let radius = unique[first]+high
        for c, power in powers:
          panel.envelope[c] = rule.error*(radius^power)*volumes[c]
      for t in rule.nodes:
        nodes[resultPlan.nodes] = t
        inc resultPlan.nodes
      panel.rule = move(rule)
      resultPlan.panels.add move(panel)
      first = stop
    count[] = cint(resultPlan.nodes)
    let owned = createShared(ResidualTime)
    owned[] = move(resultPlan)
    output[] = owned
  except CatchableError as exc:
    if error != nil and capacity > 0:
      let dest = cast[ptr UncheckedArray[char]](error)
      let count = min(exc.msg.len, int(capacity)-1)
      for i in 0..<count: dest[i] = exc.msg[i]
      dest[count] = '\0'
    result = 1

proc fv_loop_residual_time_free*(plan: ptr ResidualTime) =
  if plan != nil:
    reset(plan[])
    deallocShared(plan)

proc fv_loop_residual_time_expand*(plan: ptr ResidualTime; rows: int64;
     nodes, magnitude, output, error: Reals) =
  let width = int(rows)
  var values, bounds = newSeq[float64](width*plan.unique)
  for panel in plan.panels:
    let nt = panel.rule.nodes.len
    var input = newSeq[float64](nt*width)
    for t in 0..<nt:
      for row in 0..<width:
        input[t*width+row] = nodes[row*plan.nodes+panel.offset+t]
    let expanded = panel.rule.interpolate(input,width)
    for row in 0..<width:
      var absolute = 0.0
      if panel.rule.compressed:
        for c, bound in panel.envelope: absolute += bound*magnitude[11*row+c]
      for t in panel.first..<panel.stop:
        values[row*plan.unique+t] = expanded[(t-panel.first)*width+row]
        bounds[row*plan.unique+t] = absolute
  for t, site in plan.order:
    for row in 0..<width:
      let dest = row*plan.count+t
      output[dest] = values[row*plan.unique+site]
      error[dest] = bounds[row*plan.unique+site]

proc fv_loop_residual_time_spectrum*(rates, marks, times: Reals;
     nm, nt, no: int64; compressed, gpu: cint; output, sums: Reals): cint =
  let count = int(nm)
  let nodes = int(nt)
  let observables = int(no)
  for m in 0..<count:
    if compressed != 0:
      for e in 0..<observables: sums[11*e] += abs(marks[e*count+m])
  when defined(gfrgHip):
    if gpu != 0 and nm*nt*no >= 2^22:
      let tile = min(count,8192)
      var rate, measure = newSeq[float64](tile)
      var mark = newSeq[float64](tile*observables)
      var cells = newSeq[float64](min(nodes,128)*observables)
      for i in 0..<tile: measure[i] = 1
      for start in countup(0,count-1,tile):
        let rows = min(tile,count-start)
        for m in 0..<rows:
          rate[m] = rates[start+m]/2
          for e in 0..<observables: mark[m*observables+e] = marks[e*count+start+m]
        for t in countup(0,nodes-1,128):
          let ages = min(128,nodes-t)
          let status = fv_heat_products_gpu(rows.cint,ages.cint,observables.cint,0,
            ptrData(rate),ptrData(measure),cast[Reals](addr times[t]),ptrData(mark),nil,ptrData(cells),nil)
          if status != 0: return status
          for i in 0..<ages:
            for e in 0..<observables:
              output[e*nodes+t+i] += times[t+i]^2*cells[i*observables+e]
      return
  for t in 0..<nodes:
    let time = times[t]
    for m in 0..<count:
      let damping = exp(-rates[m]*time)
      for e in 0..<observables: output[e*nodes+t] += marks[e*count+m]*damping
    for e in 0..<observables: output[e*nodes+t] *= time*time

proc fv_loop_residual_time_refinement*(current, previous, older: Reals;
     rows, width: int64; mean, indicator: Reals) =
  let count = float64(rows)
  for i in 0..<int(width):
    var now, prev, old, square = 0.0
    for row in 0..<int(rows):
      let cell = row*int(width)+i
      now += current[cell]
      prev += previous[cell]
      old += older[cell]
      square += current[cell]*current[cell]
    mean[i] = now/count
    indicator[i] = max((prev+max(now,old))/count, 3*sqrt(square/(count*(count-1))))

proc fv_loop_residual_time_level*(gauge, sea, addition, scale, previous, previousChange: Reals;
     rows, width: int64; stage: cint; gaugeRows, seaRows, mean, change, changes, indicator: Reals)
 =
  ## Keep each signed numerical replicate in its original scramble order.
  let count = float64(rows)
  let size = int(width)
  for i in 0..<size:
    var total = 0.0
    for row in 0..<int(rows):
      let k = row*size+i
      gaugeRows[k] = (gauge[k]+addition[i])/scale[i]
      seaRows[k] = sea[k]/scale[i]
      total += gaugeRows[k]+seaRows[k]
    mean[i] = total/count
    if stage > 0: change[i] = abs(mean[i]-previous[i])
    if stage > 1:
      var square = 0.0
      for row in 0..<int(rows):
        let k = row*size+i
        let residual = gaugeRows[k]+seaRows[k]-mean[i]
        square += residual*residual
      changes[i] = max(previousChange[i],change[i])
      indicator[i] = max(changes[i],3*sqrt(square/(count*(count-1))))
