## Noncubic Wilson samples and the exact finite-volume Ward restoration.
## Included in the ordinary workspace to share its midpoint line arithmetic.

proc localStencil(energies: openArray[float64]; gauge: float64): LocalStencil =
  var order: Table[Feature, int]
  let stencil = sharedVertexStencils()
  var operators = @[gauge, 0.0]
  operators.add energies
  for energy in energies: result.energyKeys.add cast[uint64](energy)
  for op in operators:
    var terms: seq[LocalTerm]
    for pair, coefficient in quarticOperator(stencil[],op,op != op):
      var index: array[2, int]
      for i, feature in pair:
        index[i] = order.mgetOrPut(feature,order.len)
        if index[i] == result.features.len: result.features.add feature
      terms.add (index[0],index[1],coefficient/2)
    result.rows.add move(terms)

proc softTensor(line: ResidualLine; gauge: float64): RMat =
  let h = line.rate
  if h == 0:
    for i in 0..3: result[i][i] = -1.0
    return
  let u = line.squared
  let s = dot(u,u)/h
  var ds, d, d2, ud2, ud3, dk, du, ddu: RVec
  var sumD, sumD2, sumUd2, sumUd3: float64
  for i in 0..3:
    ds[i] = (2*u[i]-s)/h
    d[i] = 1/(1-gauge*(u[i]+s))
    d2[i] = d[i]*d[i]
    ud2[i] = u[i]*d2[i]
    ud3[i] = ud2[i]*d[i]
    sumD += d[i]
    sumD2 += d2[i]
    sumUd2 += ud2[i]
    sumUd3 += ud3[i]
    du[i] = 2*line.half[i]*line.cosine[i]
    ddu[i] = 2*(line.cosine[i]^2-u[i]/4)
  let k = dot(u,d)
  for i in 0..3: dk[i] = d[i]+gauge*(ud2[i]+ds[i]*sumUd2)
  for i in 0..3:
    for j in 0..i:
      let delta = float64(i == j)
      let dds = (2*delta-ds[i]-ds[j])/h
      let ld = delta*d2[i]+ds[i]*d2[j]+ds[j]*d2[i]+ds[i]*ds[j]*sumD2
      let id = delta*ud3[i]+ds[i]*ud3[j]+ds[j]*ud3[i]+ds[i]*ds[j]*sumUd3
      let ddk = gauge*(d2[i]*(delta+ds[j])+d2[j]*(delta+ds[i])+sumUd2*dds)+2*gauge^2*id
      let curvature = 1/h^2+gauge*sumD*dds+gauge^2*ld-ddk/k+dk[i]*dk[j]/k^2
      var value = du[i]*du[j]*curvature
      if i == j: value += ddu[i]*(-1/h+gauge*(d[i]+ds[i]*sumD)-dk[i]/k)
      result[i][j] = 6*value
      result[j][i] = result[i][j]

proc wick(terms: openArray[LocalTerm]; p, q: openArray[float64]): float64 =
  for term in terms:
    result += term.coefficient*(p[term.left]*q[term.right]+p[term.right]*q[term.left])

proc localTriangles(batch: var TriangleBatch; energies: openArray[float64]; output: var TriangleRows) =
  var keys: seq[uint64]
  for energy in energies: keys.add cast[uint64](energy)
  if keys != batch.localStencil.energyKeys:
    batch.localStencil = localStencil(energies,batch.gauge)
  let stencil = addr batch.localStencil
  let nf = stencil.features.len
  let nt = batch.ages.len
  var featureRows: array[3, seq[float64]]
  var phase: array[3, seq[float64]]
  var weight = newSeq[float64](nf)
  var ep = newSeq[float64](nf)
  for i in 0..2:
    featureRows[i].setLen(nf)
    phase[i].setLen(nf)
  for row in 0..<batch.filled:
    var lines: array[3, ResidualLine]
    var soft: array[3, RMat]
    var reflect: array[3, RVec]
    for leg in 0..2:
      let start = 12*row+4*leg
      prepareLine(ptrData(batch.modes),ptrData(batch.proposal.starts),ptrData(batch.proposal.axes),
        start,batch.gauge,lines[leg])
      soft[leg] = softTensor(lines[leg],batch.gauge)
      var halfAngle: RVec
      for a in 0..3:
        let index = batch.modes[start+a]
        let n = batch.proposal.shape[a]
        halfAngle[a] = (PI/float64(n))*float64(index)
        reflect[leg][a] = if index >= (n+1) div 2: -1.0 else: 1.0
      for f, feature in stencil.features:
        var angle = 0.0
        for a in 0..3: angle += halfAngle[a]*float64(feature.offset[a])
        let a = feature.a
        let b = feature.b
        phase[leg][f] = cos(angle)
        featureRows[leg][f] = phase[leg][f]*(lines[leg].inverse[a][b]+lines[leg].inverse[b][a])/2
    let part = row div PartialRows
    let measure = batch.weights[row]
    for a in 0..2:
      let b = (a+1) mod 3
      let c = (a+2) mod 3
      let p = addr lines[a]
      let q = addr lines[b]
      let x = p.rate
      let y = q.rate
      let z = lines[c].rate
      var ghost: RVec
      for i in 0..3: ghost[i] = q.half[i]*(p.cosine[i]*q.cosine[i]-p.half[i]*q.half[i]/4)
      for e, energy in energies:
        var mark: Energy
        project(p[],energy,mark)
        for f, feature in stencil.features:
          let i = feature.a
          let j = feature.b
          ep[f] = phase[a][f]*(mark.ep[i][j]+mark.ep[j][i])/2
          weight[f] = phase[a][f]*(mark.weight[i][j]+mark.weight[j][i])/2
        let firstChannel = wick(stencil.rows[e+2],featureRows[a],featureRows[b])
        var metric, ghostTrace, contact, measureTrace, ward: float64
        for i in 0..3:
          metric += mark.ep[i][i]*q.inverse[i][i]
          contact += mark.weight[i][i]*q.direction[i]^2
          measureTrace += mark.weight[i][i]
          for j in 0..3:
            ghostTrace += ghost[i]*mark.weight[i][j]*ghost[j]
            ward += reflect[a][i]*reflect[a][j]*mark.weight[i][j]*soft[b][j][i]
        let bubble = if y*z != 0: -12*ghostTrace/(y*z) else: 0.0
        let secondChannel = bubble-2*contact-measureTrace-2*wick(stencil.rows[0],weight,featureRows[b])-ward
        let thirdChannel = 2*(y-x)*metric-4*wick(stencil.rows[1],ep,featureRows[b])
        for i, amp in [firstChannel,secondChannel,thirdChannel]:
          output.absolute[(e*11+i)*output.blocks+part] += abs(measure*amp)
        for col, time in batch.ages:
          let heat = exp(-2*x*time)
          let value = firstChannel*exp(-2*(x+y)*time)+heat*(secondChannel+first(0,2*y,time)*thirdChannel)
          output.nodes[(e*nt+col)*output.blocks+part] += measure*time*time*value

proc wardAddback*(batch: TriangleBatch; energies: openArray[float64]; compressed, onGpu: bool): TriangleRows =
  var shape: MomentumIndex
  for a in 0..3: shape[a] = int(batch.proposal.shape[a])
  let grid = foldedOrdinaryGrid(shape)
  var mean: RVec
  for (mode, measure) in ordinaryModes(grid):
    var line: ResidualLine
    let coordinate = [mode[0].int64,mode[1].int64,mode[2].int64,mode[3].int64]
    prepareLine(ptrData(coordinate),ptrData(batch.proposal.starts),ptrData(batch.proposal.axes),0,batch.gauge,line)
    let soft = softTensor(line,batch.gauge)
    for i in 0..3: mean[i] += float64(measure)*soft[i][i]
  var symmetric: RVec
  for i in 0..3:
    var count = 0
    for j in 0..3:
      if shape[i] == shape[j]:
        symmetric[i] += mean[j]
        inc count
    symmetric[i] = (symmetric[i]/float64(count)-1)/float64(grid.volume)
  result.nodes.setLen(energies.len*batch.ages.len)
  result.absolute.setLen(energies.len*11)
  const capacity = 8192
  var rates = newSeq[float64](capacity)
  var amplitudes = newSeq[seq[float64]](energies.len)
  var packed = newSeq[float64](energies.len*capacity)
  for row in amplitudes.mitems: row.setLen(capacity)
  var used = 0
  template flush() =
    for e, values in amplitudes:
      for row in 0..<used: packed[e*used+row] = values[row]
    var values = newSeq[float64](result.nodes.len)
    let status = fv_loop_residual_time_spectrum(ptrData(rates),ptrData(packed),ptrData(batch.ages),
      used.int64,batch.ages.len.int64,energies.len.int64,cint(compressed),cint(onGpu),
      ptrData(values),ptrData(result.absolute))
    if status != 0:
      raise newException(LoopNumericalError,"HIP ordinary Ward projection failed with status " & $status)
    for i, value in values: result.nodes[i] += value
    used = 0
  for (mode, measure) in ordinaryModes(grid):
    var line: ResidualLine
    let coordinate = [mode[0].int64,mode[1].int64,mode[2].int64,mode[3].int64]
    prepareLine(ptrData(coordinate),ptrData(batch.proposal.starts),ptrData(batch.proposal.axes),0,batch.gauge,line)
    let weight = float64(measure)/float64(grid.volume)
    rates[used] = 2*line.rate
    for e, energy in energies:
      var mark: Energy
      project(line,energy,mark)
      var trace = 0.0
      for i in 0..3: trace += mark.weight[i][i]*symmetric[i]
      amplitudes[e][used] = weight*trace
    inc used
    if used == capacity: flush()
  if used > 0: flush()
