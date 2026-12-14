## Wilson-flow hard modes and planar background contractions on persistent HIP storage.
import std/[locks, macros, math]
import gfrg_hip

type
  Values = ptr UncheckedArray[float64]
  Indices = ptr UncheckedArray[int64]
  Direction {.bycopy.} = object
    v: array[4, float64]
  Jet {.bycopy, noinit.} = object
    c0, c1, c2, c3, c4: float64

template shifted(p: Values; cells: SomeInteger): Values =
  cast[Values](addr p[cells])

proc scalar(x: float64): Jet {.hippoDeviceInline, cdecl, noinit.} =
  Jet(c0: x, c1: 0, c2: 0, c3: 0, c4: 0)

proc plus(a, b: Jet): Jet {.hippoDeviceInline, cdecl, noinit.} =
  Jet(c0: a.c0+b.c0, c1: a.c1+b.c1, c2: a.c2+b.c2, c3: a.c3+b.c3, c4: a.c4+b.c4)

proc scale(a: Jet; f: float64): Jet {.hippoDeviceInline, cdecl, noinit.} =
  Jet(c0: a.c0*f, c1: a.c1*f, c2: a.c2*f, c3: a.c3*f, c4: a.c4*f)

proc prod(a, b: Jet): Jet {.hippoDeviceInline, cdecl, noinit.} =
  result.c0 = a.c0*b.c0
  result.c1 = a.c0*b.c1 + a.c1*b.c0
  result.c2 = a.c0*b.c2 + a.c1*b.c1 + a.c2*b.c0
  result.c3 = a.c0*b.c3 + a.c1*b.c2 + a.c2*b.c1 + a.c3*b.c0
  result.c4 = a.c0*b.c4 + a.c1*b.c3 + a.c2*b.c2 + a.c3*b.c1 + a.c4*b.c0

proc reciprocal(a: Jet): Jet {.hippoDeviceInline, cdecl, noinit.} =
  result.c0 = 1/a.c0
  result.c1 = (-a.c1*result.c0)*result.c0
  result.c2 = (-a.c1*result.c1-a.c2*result.c0)*result.c0
  result.c3 = (-a.c1*result.c2-a.c2*result.c1-a.c3*result.c0)*result.c0
  result.c4 = (-a.c1*result.c3-a.c2*result.c2-a.c3*result.c1-a.c4*result.c0)*result.c0

proc addLog(a: Jet; second, fourth: var float64) {.hippoDeviceInline.} =
  let b = a.c1/a.c0
  let c = a.c2/a.c0
  let d = a.c3/a.c0
  let e = a.c4/a.c0
  second = second + (c-b*b/2)
  fourth = fourth + (e-b*d-c*c/2+b*b*c-b*b*b*b/4)

macro forAxis(axis, body: untyped): untyped =
  # Keep each of the four local momentum jets in scalar device registers.
  result = newStmtList()
  for j in 0..3:
    let index = newLit(j)
    result.add quote do:
      block:
        const `axis` = `index`
        `body`

proc centerJets[clover: static bool](n: cint; points: Values; direction: Direction; weights: Values;
                gauge, observable: float64; rows: Values) {.hippoGlobal.} =
  let i = int(blockIdx.x*blockDim.x + threadIdx.x)
  if i >= n: return
  var mode {.noinit.}: array[4, Jet]
  var fraction {.noinit.}: array[4, Jet]
  var diagonalInv {.noinit.}: array[4, Jet]
  var norm = scalar(0)
  var square = scalar(0)
  forAxis(j):
    let q = points[4*i+j]
    let d = direction.v[j]
    let s = sin(q)
    let c = cos(q)
    let h = 2*sin(q/2)
    mode[j] = Jet(c0: h*h, c1: 2*s*d, c2: c*d*d,
                  c3: -s*d*d*d/3, c4: -c*d*d*d*d/12)
    norm = plus(norm,mode[j])
    square = plus(square,prod(mode[j],mode[j]))
  let invNorm = reciprocal(norm)
  let offset = prod(square,invNorm)
  var l2, l4: float64
  addLog(norm,l2,l4)
  l2 = l2 * (2)
  l4 = l4 * (2)
  var k = scalar(0)
  var average = scalar(0)
  var overlap = scalar(0)
  forAxis(j):
    fraction[j] = prod(mode[j],invNorm)
    let denom = plus(scalar(1),scale(plus(mode[j],offset),-gauge))
    diagonalInv[j] = reciprocal(denom)
    addLog(denom,l2,l4)
    let xd = prod(fraction[j],diagonalInv[j])
    k = plus(k,xd)
    when clover:
      let delta = scale(mode[j],-0.25)
      average = plus(average,prod(fraction[j],delta))
      overlap = plus(overlap,prod(xd,delta))
  addLog(k,l2,l4)
  let ki = reciprocal(k)
  # The unit transverse trace is exactly three before taking derivatives.
  var energy = scalar(3)
  forAxis(j):
    let xd = prod(fraction[j],diagonalInv[j])
    let reduced = plus(scalar(1),scale(prod(xd,ki),-1))
    let prop = prod(diagonalInv[j],reduced)
    let h = plus(mode[j],offset)
    when clover:
      let delta = scale(mode[j],-0.25)
      let mark = plus(scale(h,gauge),plus(average,plus(delta,prod(average,delta))))
      energy = plus(plus(energy,prod(mark,prop)),scale(prod(xd,prod(delta,delta)),-1))
    else:
      energy = plus(energy,scale(prod(h,prop),gauge-observable))
  when clover: energy = plus(energy,prod(prod(overlap,overlap),ki))
  let a = norm.c1
  let b = norm.c2
  let c = norm.c3
  let d = norm.c4
  let w = weights[i]
  let y = shifted(rows,11*i)
  y[0] = 2*norm.c0
  y[1] = -w*l2
  y[2] = -w*l4
  y[3] = w*energy.c2
  y[4] = -2*w*(a*energy.c1+b*energy.c0)
  y[5] = 2*w*a*a*energy.c0
  y[6] = w*energy.c4
  y[7] = -2*w*(a*energy.c3+b*energy.c2+c*energy.c1+d*energy.c0)
  y[8] = 4*w*(a*a*energy.c2/2+a*b*energy.c1+(a*c+b*b/2)*energy.c0)
  y[9] = -8*w*(a*a*a*energy.c1/6+a*a*b*energy.c0/2)
  y[10] = 2*w*a*a*a*a*energy.c0/3

proc directParts(n, first: cint; times, rows, partial: Values) {.hippoGlobal.} =
  const width = 128
  var loTile {.hippoShared.}: array[width,float64]
  var hiTile {.hippoShared.}: array[width,float64]
  let lane = int(threadIdx.x)
  let i = int(blockIdx.x)*width+lane
  let column = int(blockIdx.y)
  var lo, hi: float64
  if i<n:
    let y = shifted(rows,11*i)
    if first == 0 and column == 0:
      lo = y[1]
      hi = y[2]
    else:
      let s = times[column]
      let heat = exp(-s*y[0])
      lo = heat*(y[3]+s*(y[4]+s*y[5]))
      hi = heat*(y[6]+s*(y[7]+s*(y[8]+s*(y[9]+s*y[10]))))
  loTile[lane] = lo
  hiTile[lane] = hi
  hipSyncthreads()
  var step = width div 2
  while step>0:
    if lane<step:
      loTile[lane] = loTile[lane] + (loTile[lane+step])
      hiTile[lane] = hiTile[lane] + (hiTile[lane+step])
    hipSyncthreads()
    step = step div 2
  if lane == 0:
    let off = 2*(column*int(gridDim.x)+int(blockIdx.x))
    partial[off] = loTile[0]
    partial[off+1] = hiTile[0]

proc directFinish(tiles, columns: cint; partial, output: Values) {.hippoGlobal.} =
  let i = int(blockIdx.x*blockDim.x+threadIdx.x)
  if i<2*columns:
    var total: float64
    for k in 0..<int(tiles): total = total + (partial[((i div 2)*int(tiles)+k)*2+i mod 2])
    output[i] = total

template degreeStart(d: int): int = d*(d+1) div 2

proc dotCell[side: static int](a,b: Values; row,col: int): float64 {.hippoDeviceInline.} =
  for k in 0..<side: result = result + (a[row*side+k]*b[k*side+col])

proc reduceCell[width: static int](value: float64; scratch, dest: Values) {.hippoDeviceInline.} =
  let x = int(threadIdx.x)
  scratch[x] = value
  hipSyncthreads()
  var stride = 128
  while stride>0:
    if x<stride and x+stride<width: scratch[x] = scratch[x] + (scratch[x+stride])
    hipSyncthreads()
    stride = stride shr 1
  if x==0: dest[0] = dest[0] + (scratch[0])
  hipSyncthreads()

# One block owns one momentum. A lane tracks one matrix element through
# the signed inverse recurrence and the triangular heat recurrence.
proc planarChannels[side: static int](symbols: Values; indices: Indices;
    entries,actions: cint; half,cosine,rates,free,inverse: Values;
    gauge,wilson: cint; obs: Indices; nobs: cint; metric,damp: Values;
    copies: float64; output: Values) {.hippoGlobal.} =
  const width = side*side
  const colors = side div 4
  let p = int(blockIdx.x)
  let x = int(threadIdx.x)
  let a = x div side
  let b = x mod side
  let row = a div colors
  let col = b div colors
  let trans = b*side+a
  let h = rates[p]
  let stencil = hippoDynamicShared(float64)
  let cov = shifted(stencil,5*int(actions)*width)
  let gen = shifted(cov,15*width)
  let linear = shifted(gen,4*width)
  let scratch = shifted(linear,2*width)
  let u = shifted(half,4*p)
  let ci = shifted(inverse,16*p)
  let dest = shifted(output,(3+5*int(nobs))*p)
  for k in 0..<5*int(actions): stencil[k*width+x] = 0
  hipSyncthreads()
  var e = x
  while e<int(entries):
    let d = int(indices[3*e])
    let i = int(indices[3*e+1])
    let j = int(indices[3*e+2])
    let value = symbols[p*int(entries)+e]
    stencil[d*width+i*side+j] = value
    stencil[d*width+j*side+i] = value
    e = e + (width)
  if a mod colors == b mod colors:
    for k in 0..<int(actions):
      stencil[5*k*width+x] = free[(p*int(actions)+k)*16+4*row+col]
    cov[x] = ci[row*4+col]
  else:
    cov[x] = 0
  hipSyncthreads()
  let g = shifted(stencil,5*int(gauge)*width)
  let f = shifted(stencil,5*int(wilson)*width)
  for j in 0..<4:
    gen[j*width+x] = -dotCell[side](cov,shifted(g,(j+1)*width),a,b)
  hipSyncthreads()
  for d in 1..4:
    var z: float64
    for j in 1..d:
      z = z + (dotCell[side](shifted(gen,(j-1)*width),shifted(cov,degreeStart(d-j)*width),a,b))
    cov[degreeStart(d)*width+x] = z
    hipSyncthreads()
  var log: float64
  for j in 1..4:
    log = log + (float64(j)*cov[degreeStart(4-j)*width+x]*g[j*width+trans])
  reduceCell[width](copies*log/8,scratch,shifted(dest,1))
  if b<colors:
    var z: float64
    for j in 0..<4: z = z + (f[width+a*side+j*colors+b]*u[j])
    scratch[x] = z/sqrt(h)
  hipSyncthreads()
  var transfer: float64
  if a mod colors == b mod colors:
    for k in 0..<colors:
      transfer = transfer + (ci[4*row+col]*scratch[a*side+k]*scratch[b*side+k])
  hipSyncthreads()
  reduceCell[width](copies*transfer,scratch,shifted(dest,2))
  let idx = (row*colors+a mod colors)*colors+b mod colors
  const ds = 4*colors*colors
  let hh = u[row]*u[col]
  let ch = cosine[p*4+row]*u[col]
  for d in 0..<4:
    var z = -f[(d+1)*width+x]
    if d>0: z = z - (dotCell[side](metric,shifted(f,(d-1)*width),a,b))
    if d==0: z = z + (ch*damp[idx])
    if d==1: z = z + (hh*damp[ds+idx])
    if d==3: z = z + (hh*damp[2*ds+idx]-metric[3*width+x]-dotCell[side](shifted(metric,width),f,a,b))
    gen[d*width+x] = z/h
  linear[x] = (f[width+x]+ch*damp[3*ds+idx])/(h*h)
  linear[width+x] = (2*f[2*width+x]+hh*damp[4*ds+idx]-dotCell[side](shifted(metric,2*width),f,a,b))/(h*h)
  hipSyncthreads()
  for d in 1..4:
    for power in 1..d:
      var z: float64
      for j in 1..d:
        let lower = degreeStart(d-j)
        if power-1<=d-j:
          z = z + (dotCell[side](shifted(gen,(j-1)*width),shifted(cov,(lower+power-1)*width),a,b))
        if j>=3 and power>=2 and power<=d-j+2:
          z = z + (dotCell[side](shifted(linear,(j-3)*width),shifted(cov,(lower+power-2)*width),a,b))
      scratch[x] = z
      hipSyncthreads()
      cov[(degreeStart(d)+power)*width+x] = (z+scratch[trans])/float64(power)
      hipSyncthreads()
  for o in 0..<int(nobs):
    let mark = shifted(stencil,5*int(obs[o])*width)
    for power in 0..<5:
      var z: float64
      for j in 0..4:
        let lower = degreeStart(4-j)
        if power<=4-j:
          # Tr(K_g C) is constant on the fixed transverse slice.
          let coefficient = mark[j*width+x]-(if power==0: g[j*width+x] else: 0.0)
          z = z + (coefficient*cov[(lower+power)*width+trans])
        if j>=3 and power>0 and power-1<=4-j:
          z = z - (float64(j-2)*mark[(j-2)*width+x]*cov[(lower+power-1)*width+trans]/h)
      reduceCell[width](copies*z/2,scratch,shifted(dest,3+5*o+power))

# The synchronous C entry points serialize access to one persistent stream
# and grow its mixed FP64/int64 buffer only when a larger batch arrives.
type Workspace = object
  stream: HipStream
  data: Values
  capacity: int
  device: cint

var workspace: Workspace
var workspaceLock: Lock
initLock(workspaceLock)

proc registerExit(callback: proc() {.cdecl.}): cint {.importc: "atexit", header: "<stdlib.h>".}

proc releaseCenterWorkspace() {.cdecl.} =
  if workspace.stream != nil and hipSetDevice(workspace.device)==hipSuccess:
    discard hipStreamDestroy(workspace.stream)
    if workspace.data != nil: discard hipFree(workspace.data)

proc reserve(cells: int): cint =
  var device: cint
  result = hipGetDevice(addr device)
  if result != hipSuccess: return
  if workspace.stream == nil:
    workspace.device = device
    result = hipStreamCreateWithFlags(addr workspace.stream,hipStreamNonBlocking)
    if result != hipSuccess: return
    # Register after the runtime's own initialization so HIP is usable here.
    if registerExit(releaseCenterWorkspace) != 0:
      discard hipStreamDestroy(workspace.stream)
      workspace.stream = nil
      return hipErrorOutOfMemory
  elif device != workspace.device:
    const hipErrorInvalidDevice = 101.cint
    return hipErrorInvalidDevice
  if cells>workspace.capacity:
    var replacement: pointer
    result = hipMalloc(addr replacement,csize_t(cells*sizeof(float64)))
    if result != hipSuccess: return
    if workspace.data != nil: discard hipFree(workspace.data)
    workspace.data = cast[Values](replacement)
    workspace.capacity = cells

template checked(call: untyped) =
  block:
    let status = call
    if status != hipSuccess:
      if workspace.stream != nil: discard hipStreamSynchronize(workspace.stream)
      return status

template copyCells(dest, source: untyped; cells: int; kind: HipMemcpyKind) =
  checked hipMemcpyAsync(dest,source,csize_t(cells*sizeof(float64)),kind,workspace.stream)

template launchJets(n: cint; points, direction, weights: Values;
                    gauge, observable: float64; clover: cint; deviceWeights, rows: Values) =
  copyCells(workspace.data,points,4*int(n),hipMemcpyHostToDevice)
  copyCells(deviceWeights,weights,int(n),hipMemcpyHostToDevice)
  let v = Direction(v: [direction[0],direction[1],direction[2],direction[3]])
  template dispatch(mark: static bool) =
    checked hippoLaunchKernel(centerJets[mark],newDim3(uint32((int(n)+127) div 128)),newDim3(128),
      0,workspace.stream,hippoArgs(n,workspace.data,v,deviceWeights,gauge,observable,rows))
  if clover != 0: dispatch(true)
  else: dispatch(false)

proc expm1(x: float64): float64 {.importc, header: "<math.h>", noSideEffect.}

proc centerSecondIntegral(x, heat: float64): float64 {.hippoDeviceInline.} =
  if x < 0.01:
    return 0.5+x*(-1.0/3+x*(1.0/8+x*(-1.0/30+x*(1.0/144-x/840))))
  (-expm1(-x)-heat*x)/(x*x)

proc timeProjectionParts[planar: static bool](rows, measures, columns: cint;
    values, times, weights, partial: Values) {.hippoGlobal.} =
  const width = 128
  var tile {.hippoShared.}: array[width, float64]
  let lane = int(threadIdx.x)
  let row = int(blockIdx.x)*width+lane
  let dest = int(blockIdx.y)
  let channels = if planar: (int(columns)-3) div 5 else: 1
  let measure = (dest div channels) mod int(measures)
  var value = 0.0
  if row < int(rows):
    let data = shifted(values, row*int(columns))
    let time = times[dest div (int(measures)*channels)]
    let x = data[0]*time
    let heat = exp(-x)
    when planar:
      let a = shifted(data, 3+5*(dest mod channels))
      let polynomial = a[0]+x*(a[1]+x*(a[2]+x*(a[3]+x*a[4])))
      value = heat*heat*polynomial+heat*time*time*centerSecondIntegral(x, heat)*data[2]
    else:
      let twice = 2*x
      let first = if twice == 0: time else: -time*expm1(-twice)/twice
      let second = time*time*centerSecondIntegral(twice, exp(-twice))
      let mixed = -expm1(-x)/data[0]
      value = data[1]*second+data[2]*mixed*mixed/2-data[3]*first/2
    value = value*weights[row*int(measures)+measure]
  tile[lane] = value
  hipSyncthreads()
  var step = width div 2
  while step > 0:
    if lane < step: tile[lane] = tile[lane]+tile[lane+step]
    hipSyncthreads()
    step = step div 2
  if lane == 0: partial[dest*int(gridDim.x)+int(blockIdx.x)] = tile[0]

proc timeProjectionFinish(tiles, count: cint; partial, output: Values) {.hippoGlobal.} =
  let dest = int(blockIdx.x*blockDim.x+threadIdx.x)
  if dest < count:
    var total: float64
    for k in 0..<int(tiles): total = total+partial[dest*int(tiles)+k]
    output[dest] = total

proc fv_center_time_sum_gpu*(values, times, weights: Values;
    rows, nt, measures, columns: int; planar: cint; output: Values): cint =
  if rows < 1 or rows > 4096 or nt < 1 or nt > 128 or measures < 1 or measures > 6:
    return hipErrorInvalidValue
  if (planar == 0 and columns != 4) or (planar != 0 and columns notin [8,13,18]):
    return hipErrorInvalidValue
  let channels = if planar != 0: (columns-3) div 5 else: 1
  let count = cint(nt*measures*channels)
  let tiles = cint((rows+127) div 128)
  let n = cint(rows)
  let m = cint(measures)
  let w = cint(columns)
  withLock workspaceLock:
    checked reserve(rows*(columns+measures)+nt+int(count)*(int(tiles)+1))
    let v = workspace.data
    let p = shifted(v, rows*columns)
    let t = shifted(p, rows*measures)
    let partial = shifted(t, nt)
    let dest = shifted(partial, int(count)*int(tiles))
    copyCells(v, values, rows*columns, hipMemcpyHostToDevice)
    copyCells(p, weights, rows*measures, hipMemcpyHostToDevice)
    copyCells(t, times, nt, hipMemcpyHostToDevice)
    template project(isPlanar: static bool) =
      checked hippoLaunchKernel(timeProjectionParts[isPlanar],
        newDim3(uint32(tiles), uint32(count)), newDim3(128), 0,
        workspace.stream, hippoArgs(n, m, w, v, t, p, partial))
    if planar != 0: project(true)
    else: project(false)
    checked hippoLaunchKernel(timeProjectionFinish,
      newDim3(uint32((count+127) div 128)), newDim3(128), 0,
      workspace.stream, hippoArgs(tiles, count, partial, dest))
    copyCells(output, dest, int(count), hipMemcpyDeviceToHost)
    result = hipStreamSynchronize(workspace.stream)

proc centerHardJets*(n: cint; points,direction,weights: Values; gauge,observable: float64;
                     clover: cint; output: Values): cint {.exportc, cdecl.} =
  withLock workspaceLock:
    checked reserve(16*int(n))
    let deviceWeights = shifted(workspace.data,4*int(n))
    let rows = shifted(deviceWeights,n)
    launchJets(n,points,direction,weights,gauge,observable,clover,deviceWeights,rows)
    copyCells(output,rows,11*int(n),hipMemcpyDeviceToHost)
    result = hipStreamSynchronize(workspace.stream)

proc centerDirect*(n: cint; points,direction,weights: Values; gauge,observable: float64;
                   clover,nt: cint; times,logs,energies: Values): cint {.exportc, cdecl.} =
  const panel = 128
  let tiles = cint((int(n)+127) div 128)
  let columns = min(panel,int(nt)+1)
  withLock workspaceLock:
    checked reserve(16*int(n)+columns*(2*int(tiles)+3))
    let deviceWeights = shifted(workspace.data,4*int(n))
    let rows = shifted(deviceWeights,n)
    let nodes = shifted(rows,11*int(n))
    let partial = shifted(nodes,columns)
    let output = shifted(partial,2*columns*int(tiles))
    launchJets(n,points,direction,weights,gauge,observable,clover,deviceWeights,rows)
    for start in countup(0,int(nt),panel):
      let first = cint(start)
      let count = cint(min(panel,int(nt)+1-start))
      let skip = int(start==0)
      let ntimes = int(count)-skip
      if ntimes>0:
        copyCells(shifted(nodes,skip),shifted(times,start+skip-1),ntimes,hipMemcpyHostToDevice)
      checked hippoLaunchKernel(directParts,newDim3(uint32(tiles),uint32(count)),newDim3(128),
        0,workspace.stream,hippoArgs(n,first,nodes,rows,partial))
      checked hippoLaunchKernel(directFinish,newDim3(uint32((2*count+127) div 128)),newDim3(128),
        0,workspace.stream,hippoArgs(tiles,count,partial,output))
      if skip != 0: copyCells(logs,output,2,hipMemcpyDeviceToHost)
      if ntimes>0:
        copyCells(shifted(energies,2*(start+skip-1)),shifted(output,2*skip),2*ntimes,hipMemcpyDeviceToHost)
    result = hipStreamSynchronize(workspace.stream)

proc centerPlanarDevice*(symbols: Values; indices: Indices; entries,n,size,actions: int;
    half,cosine,rates,free,inverse: Values; gauge,wilson: int; obs: Indices; nobs: int;
    metric,damp: Values; copies: float64; output: Values): cint {.exportc, cdecl.} =
  if size notin [4,8,12]: return hipErrorInvalidValue
  let cells = n*(3+5*nobs)
  let syms = n*entries
  let ids = 3*entries
  let matrices = n*actions*16
  let ms = 4*size*size
  let ds = 20*(size div 4)*(size div 4)
  withLock workspaceLock:
    checked reserve(syms+ids+9*n+matrices+16*n+nobs+ms+ds+cells)
    var cursor = workspace.data
    template upload(input: untyped; count: int): untyped =
      block:
        let dest = cursor
        cursor = shifted(dest,count)
        copyCells(dest,input,count,hipMemcpyHostToDevice)
        cast[typeof(input)](dest)
    let s = upload(symbols,syms)
    let id = upload(indices,ids)
    let u = upload(half,4*n)
    let c = upload(cosine,4*n)
    let h = upload(rates,n)
    let k = upload(free,matrices)
    let v = upload(inverse,16*n)
    let e = upload(obs,nobs)
    let m = upload(metric,ms)
    let d = upload(damp,ds)
    let y = upload(output,cells)
    let nentries = cint(entries)
    let nactions = cint(actions)
    let ig = cint(gauge)
    let iw = cint(wilson)
    let marks = cint(nobs)
    let shared = csize_t((5*actions+22)*size*size*sizeof(float64))
    template dispatch(side: static int) =
      checked hippoLaunchKernel(planarChannels[side], newDim3(uint32(n)), newDim3(uint32(side*side)),
        shared,workspace.stream,hippoArgs(s,id,nentries,nactions,u,c,h,k,v,ig,iw,e,marks,m,d,copies,y))
    case size
    of 4: dispatch(4)
    of 8: dispatch(8)
    else: dispatch(12)
    copyCells(output,y,cells,hipMemcpyDeviceToHost)
    result = hipStreamSynchronize(workspace.stream)
