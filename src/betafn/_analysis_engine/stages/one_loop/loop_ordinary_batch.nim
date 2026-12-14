## Bounded Wilson triangle and paired HISQ workspaces for the ordinary request.
import std/[math, tables]
import loop_ordinary_grid, loop_ordinary_sobol, loop_ordinary_times, loop_ordinary_vertices
import loop_request, loop_sea_sample, loop_sea_sample_readout, residual

include residual_spatial

when defined(gfrgHip):
  import gfrg_hip, residual_gpu

const
  PartialRows* = 128
  PilotRows* = 256
  SeaRows = 2048

type
  LocalTerm = tuple[left, right: int, coefficient: float64]
  LocalStencil = object
    features: seq[Feature]
    rows: seq[seq[LocalTerm]]
    energyKeys: seq[uint64]
  WilsonProposal* = object
    shape*, starts*: array[4, int64]
    rates*, cdf, normalizers, squared, axes: seq[float64]
  TriangleBatch* = object
    proposal: WilsonProposal
    planar: PlanarStencil
    localStencil: LocalStencil
    tableOffsets: array[4, int64]
    table, local, points, weights: seq[float64]
    modes, locations: seq[int64]
    capacity*, filled*: int
    gpu: pointer
    gauge: float64
    ages: seq[float64]
    includeSquare, includeLocal, useGpu: bool
  TriangleRows* = object
    nodes*, absolute*: seq[float64]
    blocks*: int

proc initWilsonProposal(shape: array[4, int64]; high: float64): WilsonProposal =
  result.shape = shape
  let last = max(1.0,2*high)
  result.rates = @[0.0,0.25]
  for i in 1..4: result.rates.add pow(10.0, log10(0.25)+float64(i)*(log10(last)-log10(0.25))/5)
  result.rates.add last
  var width = 0
  for axis, extent in shape:
    result.starts[axis] = width.int64
    let step = PI/float64(extent)
    for i in 0..<int(extent):
      let h = step*float64(i)
      result.axes.add [2*sin(h), cos(h)]
      result.squared.add (2*sin(PI*float64(i)/float64(extent)))^2
    width += int(extent)
  result.normalizers.setLen(result.rates.len)
  result.cdf.setLen(width*result.rates.len)
  fv_residual_heat_proposal(ptrData(result.shape), result.rates.len.cint,
    ptrData(result.rates), ptrData(result.normalizers), ptrData(result.cdf))

proc close*(batch: var TriangleBatch) =
  when defined(gfrgHip):
    if batch.gpu != nil:
      fv_residual_hip_free(batch.gpu)
      batch.gpu = nil

when defined(gfrgHip):
  proc connect(batch: var TriangleBatch) =
    if not batch.useGpu or batch.gpu != nil: return
    let nprofile = batch.planar.profileCount
    let status = fv_residual_hip_create(addr batch.gpu,ptrData(batch.proposal.shape),
      ptrData(batch.proposal.starts),ptrData(batch.proposal.axes),batch.gauge,ptrData(batch.planar.terms),
      cint(batch.planar.terms.len div 6),ptrData(batch.table),nprofile.cint,
      cint(batch.table.len div nprofile),ptrData(batch.ages),batch.ages.len.cint)
    if status != hipSuccess:
      batch.close()
      raise newException(LoopNumericalError,"HIP Wilson residual setup failed with status " & $status)

proc initTriangleBatch*(shape: array[4, int64]; times: openArray[float64]; high, gauge: float64;
                        includeSquare, includeLocal, onGpu: bool): TriangleBatch =
  result.gauge = gauge
  result.ages = @times
  result.includeSquare = includeSquare
  result.includeLocal = includeLocal
  result.useGpu = onGpu
  result.proposal = initWilsonProposal(shape, high)
  result.planar = planarStencil(sharedVertexStencils()[])
  let nprofile = result.planar.profileCount
  var offsets: OrderedTable[int64, int64]
  var rows = 0'i64
  for axis, n in shape:
    if not offsets.hasKey(n):
      offsets[n] = rows
      rows += n*n
    result.tableOffsets[axis] = offsets[n]
  let tabulated = rows.int64*nprofile.int64 <= 32*1024*1024 div sizeof(float64)
  if tabulated:
    result.table.setLen(int(rows)*nprofile)
    var phases = newSeq[float64](result.planar.harmonicCount)
    for n, first in offsets:
      let step = PI/float64(n)
      for p in 0..<int(n):
        for q in 0..<int(n):
          let start = (int(first)+p*int(n)+q)*nprofile
          result.planar.axisProfiles(float64(p)*step,float64(q)*step,phases,
            result.table.toOpenArray(start,start+nprofile-1))
  let maximum = if tabulated: 8192 else: 512
  result.capacity = PartialRows*max(1,min(maximum div PartialRows,262144 div times.len))
  result.points.setLen(result.capacity*10)
  result.weights.setLen(result.capacity)
  result.modes.setLen(result.capacity*12)
  result.locations.setLen(result.capacity*4)

proc groups*(batch: TriangleBatch): int = batch.proposal.rates.len^2

proc append*(batch: var TriangleBatch; stream: var LegacySobol; count, group: int; scale = 1.0) =
  let proposal = addr batch.proposal
  let labels = proposal.rates.len
  let firstLabel = if group < 0: -1 else: group div labels
  let secondLabel = if group < 0: -1 else: group mod labels
  if fv_loop_residual_sobol_draw(addr stream,count.int64,ptrData(batch.points)) != 0:
    raise newException(LoopNumericalError,"ordinary Sobol stream exhausted its period")
  fv_residual_draw(count.cint,labels.cint,firstLabel.cint,secondLabel.cint,
    ptrData(proposal.shape),ptrData(proposal.starts),ptrData(proposal.cdf),ptrData(proposal.rates),
    ptrData(proposal.normalizers),ptrData(proposal.squared),ptrData(batch.points),
    cast[Integers](addr batch.modes[12*batch.filled]),cast[Reals](addr batch.weights[batch.filled]))
  if scale != 1:
    for row in batch.filled..<batch.filled+count: batch.weights[row] *= scale
  batch.filled += count

include loop_ordinary_batch_local

proc evaluate*(batch: var TriangleBatch; energies: openArray[float64]): TriangleRows =
  let count = batch.filled
  let nprofile = batch.planar.profileCount
  let nodeCount = batch.ages.len
  when defined(gfrgHip): batch.connect()
  result.blocks = (count+PartialRows-1) div PartialRows
  let blocks = result.blocks
  if batch.table.len == 0:
    batch.local.setLen(4*count*nprofile)
    var phases = newSeq[float64](batch.planar.harmonicCount)
    for a in 0..3:
      let step = PI/float64(batch.proposal.shape[a])
      for row in 0..<count:
        let p = float64(batch.modes[12*row+a])*step
        let q = float64(batch.modes[12*row+4+a])*step
        let where = a*count+row
        batch.locations[4*row+a] = where.int64
        batch.planar.axisProfiles(p,q,phases,batch.local.toOpenArray(where*nprofile,(where+1)*nprofile-1))
  else:
    for row in 0..<count:
      for a in 0..3:
        batch.locations[4*row+a] = batch.tableOffsets[a]+batch.modes[12*row+a]*
          batch.proposal.shape[a]+batch.modes[12*row+4+a]
  result.nodes.setLen(energies.len*nodeCount*blocks)
  result.absolute.setLen(energies.len*11*blocks)
  for first in countup(0,energies.len-1,3):
    let marks = min(3,energies.len-first)
    let ops = cast[Reals](unsafeAddr energies[first])
    let outNodes = cast[Reals](addr result.nodes[first*nodeCount*blocks])
    let outAbsolute = cast[Reals](addr result.absolute[first*11*blocks])
    when defined(gfrgHip):
      if batch.gpu != nil:
        let status = fv_residual_hip_run(batch.gpu,ptrData(batch.modes),ptrData(batch.locations),
          ptrData(batch.weights),count.cint,ops,marks.cint,cint(batch.includeSquare),
          ptrData(batch.local),cint(batch.local.len div nprofile),outNodes,outAbsolute)
        if status != hipSuccess:
          raise newException(LoopNumericalError,"HIP Wilson residual batch failed with status " & $status)
        continue
    let table = if batch.table.len == 0: ptrData(batch.local) else: ptrData(batch.table)
    fv_residual_cpu(ptrData(batch.proposal.shape),ptrData(batch.modes),ptrData(batch.proposal.starts),
      ptrData(batch.proposal.axes),batch.gauge,ops,marks.cint,cint(batch.includeSquare),table,nprofile.cint,
      ptrData(batch.locations),ptrData(batch.planar.terms),cint(batch.planar.terms.len div 6),count.cint,
      ptrData(batch.ages),nodeCount.cint,ptrData(batch.weights),outNodes,outAbsolute)
  if batch.includeLocal: localTriangles(batch,energies,result)
  batch.filled = 0

proc sampledSea*(sampler: var SeaSampler; stream: var LegacySobol; count: int;
                 ages, energies: openArray[float64]; gauge: float64;
                 compressed, onGpu: bool; nodes, absolute: var openArray[float64]) =
  var points = newSeq[array[11,float64]](min(count,SeaRows))
  var indices = newSeq[array[4,int64]](points.len)
  var half = newSeq[array[4,float64]](points.len)
  var rates = newSeq[float64](points.len)
  var polarization = newSeq[float64](16*points.len)
  var packed = newSeq[float64](energies.len*points.len)
  for first in countup(0,count-1,SeaRows):
    let part = min(SeaRows,count-first)
    if fv_loop_residual_sobol_draw(addr stream,part.int64,cast[Reals](addr points[0])) != 0:
      raise newException(LoopNumericalError,"ordinary sea Sobol stream exhausted its period")
    for value in polarization.mitems: value = 0
    let retained = sampler.seaInsertion(points.toOpenArray(0,part-1),onGpu,ptrData(indices),
      ptrData(half),ptrData(rates),ptrData(polarization))
    if retained == 0: continue
    for e, energy in energies:
      let start = e*retained
      sampledSeaAmplitudes(retained,cast[Reals](addr half[0]),ptrData(rates),ptrData(polarization),
        gauge,(if energy != energy: 999.0 else: energy),cast[Reals](addr packed[start]))
      for row in 0..<retained:
        if packed[start+row].classify in {fcNan,fcInf,fcNegInf}:
          raise newException(LoopNumericalError,"nonfinite ordinary sampled sea insertion")
        packed[start+row] *= -4
    for row in 0..<retained: rates[row] *= 2
    var row = newSeq[float64](nodes.len)
    let status = fv_loop_residual_time_spectrum(ptrData(rates),ptrData(packed),ptrData(ages),retained.int64,
      ages.len.int64,energies.len.int64,cint(compressed),cint(onGpu),ptrData(row),ptrData(absolute))
    if status != 0:
      raise newException(LoopNumericalError,"HIP ordinary sampled sea projection failed with status " & $status)
    for i, value in row: nodes[i] += value
