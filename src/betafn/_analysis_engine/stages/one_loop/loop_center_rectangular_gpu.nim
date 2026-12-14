## Batched real covariance evolution for the rectangular center Hessians.
## Each block evolves one momentum and time through background degree four.
import std/[complex, locks, math]
import gfrg_hip

type
  Reals = ptr UncheckedArray[float64]
  ComplexBuffer = ptr UncheckedArray[Complex64]

var allocationLock: Lock
initLock(allocationLock)

proc ldexp(x: float64; exponent: cint): float64 {.importc,header:"<math.h>",noSideEffect.}

template offset(data: Reals; cell: int): Reals = cast[Reals](addr data[cell])

proc gradeProduct[side: static int; transpose: static bool = false](
    left,right: Reals; degree,row,column: int): float64 {.hippoDeviceInline.} =
  const cells = side*side
  for j in 0..degree:
    let l = j*cells+row*side
    let r = (degree-j)*cells
    for k in 0..<side:
      when transpose:
        result = result + (left[l+k]*right[r+column*side+k])
      else:
        result = result + (left[l+k]*right[r+k*side+column])

proc rectangularHeat[side: static int](points, marks: cint; initial,constant,linear,
    energy,change,times,steps,halvings,weights,output: Reals) {.hippoGlobal.} =
  const cells = side*side
  let point = int(blockIdx.x)
  let time = int(blockIdx.y)
  let x = int(threadIdx.x)
  let row = x div side
  let column = x mod side
  let input = point*cells+x
  let stride = int(points)*cells
  let t = times[time]
  let step = steps[time]
  let depth = int(halvings[time])
  let generator = hippoDynamicShared(float64)
  var u = offset(generator,5*cells)
  var term = offset(u,5*cells)
  var previous = offset(term,5*cells)
  var product = offset(previous,5*cells)
  let slope = offset(product,5*cells)
  let shift = offset(slope,2*cells)
  let shiftTerm = offset(shift,2*cells)
  let nextShift = offset(shiftTerm,2*cells)
  for d in 0..4:
    let cell = d*cells+x
    generator[cell] = step*constant[2*(d*stride+input)]
    u[cell] = if d == 0 and row == column: 1.0 else: 0.0
    term[cell] = u[cell]
    previous[cell] = 0.0
  for d in 0..1:
    let cell = d*cells+x
    slope[cell] = if linear == nil: 0.0 else: (step*step)*linear[2*((d+3)*stride+input)]
    shift[cell] = 0.0
    shiftTerm[cell] = 0.0
  hipSyncthreads()
  for power in 1..24:
    let factor = 1.0/float64(power)
    for d in 0..4:
      let cell = d*cells+x
      var entry = gradeProduct[side](generator,term,d,row,column)
      if d >= 3 and linear != nil:
        entry = entry + (gradeProduct[side](slope,previous,d-3,row,column))
      product[cell] = factor*entry
    if linear != nil:
      for d in 0..1:
        let a = gradeProduct[side](generator,shiftTerm,d,row,column)
        let b = gradeProduct[side](slope,term,d,row,column)
        nextShift[d*cells+x] = factor*(a+b)
    hipSyncthreads()
    for d in 0..4:
      let cell = d*cells+x
      u[cell] = u[cell] + (product[cell])
    if linear != nil:
      for d in 0..1:
        let cell = d*cells+x
        shiftTerm[cell] = nextShift[cell]
        shift[cell] = shift[cell] + (nextShift[cell])
    let recycled = previous
    previous = term
    term = product
    product = recycled
    hipSyncthreads()
  for _ in 0..<depth:
    for d in 0..4:
      var entry = gradeProduct[side](u,u,d,row,column)
      if d >= 3 and linear != nil:
        entry = entry + (gradeProduct[side](shift,u,d-3,row,column))
      product[d*cells+x] = entry
    if linear != nil:
      for d in 0..1:
        let left = gradeProduct[side](shift,u,d,row,column)
        let right = gradeProduct[side](u,shift,d,row,column)
        nextShift[d*cells+x] = 2*(left+right)
    hipSyncthreads()
    if linear != nil:
      for d in 0..1: shift[d*cells+x] = nextShift[d*cells+x]
    let recycled = u
    u = product
    product = recycled
    hipSyncthreads()

  # The accumulated covariance is U C U^T. Reuse the generator and
  # Taylor workspace after propagating both sides of the covariance.
  for d in 0..4: generator[d*cells+x] = initial[2*(d*stride+input)]
  hipSyncthreads()
  for d in 0..4: term[d*cells+x] = gradeProduct[side](u,generator,d,row,column)
  hipSyncthreads()
  for d in 0..4:
    product[d*cells+x] = gradeProduct[side,true](term,u,d,row,column)
  hipSyncthreads()
  for index in 0..<int(marks):
    let order = if index == 0 and marks == 2: 2 else: 4
    var trace = 0.0
    for d in 0..order:
      let cell = 2*(d*stride+input)
      let mark = if change == nil: energy[cell] else: energy[cell]+t*change[cell]
      trace = trace + (mark*product[(order-d)*cells+column*side+row])
    generator[x] = trace
    hipSyncthreads()
    var width = 128
    while width > 0:
      if x < width and x+width < cells: generator[x] = generator[x] + (generator[x+width])
      hipSyncthreads()
      width = width shr 1
    if x == 0:
      output[(time*int(marks)+index)*int(points)+point] = weights[point]*generator[0]
    hipSyncthreads()

proc rectangularDevice*(points,size,nt,marks: cint; initial,constant,linear,
    energy,change: ComplexBuffer; times,weights,output: Reals): cint =
  ## A launch uses at most 4 MiB of device memory, retained only for this batch.
  if points < 1 or points > 64 or size notin [4.cint,8.cint,12.cint] or
      nt < 1 or marks notin [1.cint,2.cint]:
    return hipErrorInvalidValue
  let rows = int(points)
  let side = int(size)
  let matrices = 2*5*rows*side*side
  const timeBlock = 64
  let maximum = 5*matrices+rows+timeBlock*(3+int(marks)*rows)
  if maximum*sizeof(float64) > 4*1024*1024: return hipErrorInvalidValue
  var rate = 0.0
  for i in 0..<rows*side:
    var rowSum = 0.0
    for j in 0..<side: rowSum += abs(constant[i*side+j].re)
    rate = max(rate,rowSum)
  if rate.classify in {fcNan,fcInf,fcNegInf}: return hipErrorInvalidValue
  acquire(allocationLock)
  defer: release(allocationLock)
  var scratch: pointer
  result = hipMalloc(addr scratch,csize_t(maximum*sizeof(float64)))
  if result != hipSuccess: return
  defer: discard hipFree(scratch)
  let start = cast[Reals](scratch)
  let flow = offset(start,matrices)
  let slope = if linear == nil: nil else: offset(flow,matrices)
  let obs = offset(start,3*matrices)
  let drift = if change == nil: nil else: offset(obs,matrices)
  let measure = offset(start,5*matrices)
  let whenTime = offset(measure,rows)
  let steps = offset(whenTime,timeBlock)
  let depth = offset(steps,timeBlock)
  let destination = offset(depth,timeBlock)
  template checked(call: untyped) =
    block:
      let status = call
      if status != hipSuccess: return status
  template upload(target,input: untyped; count: int) =
    checked hipMemcpy(target,input,csize_t(count*sizeof(float64)),hipMemcpyHostToDevice)
  upload(start,initial,matrices)
  upload(flow,constant,matrices)
  upload(obs,energy,matrices)
  upload(measure,weights,rows)
  if linear != nil: upload(slope,linear,matrices)
  if change != nil: upload(drift,change,matrices)
  var part = newSeq[float64](timeBlock*int(marks)*rows)
  var step, halvings: array[timeBlock,float64]
  for fromTime in countup(0,int(nt)-1,timeBlock):
    let count = min(int(nt)-fromTime,timeBlock)
    for j in 0..<count:
      let age = times[fromTime+j]
      if not (age >= 0 and age < Inf): return hipErrorInvalidValue
      let exponent =
        if rate == 0 or age == 0: 0.0
        else: max(0.0,ceil(log2(age)+log2(rate)))
      step[j] = ldexp(age,-cint(exponent))
      halvings[j] = exponent
    upload(whenTime,unsafeAddr times[fromTime],count)
    upload(steps,addr step[0],count)
    upload(depth,addr halvings[0],count)
    template launch(n: static int) =
      checked hippoLaunchKernel(rectangularHeat[n],newDim3(uint32(rows),uint32(count)),
        newDim3(uint32(n*n)),uint32(33*n*n*sizeof(float64)),nil,
        hippoArgs(points,marks,start,flow,slope,obs,drift,whenTime,steps,depth,measure,destination))
    case side
    of 4: launch(4)
    of 8: launch(8)
    else: launch(12)
    checked hipMemcpy(addr part[0],destination,csize_t(count*int(marks)*rows*sizeof(float64)),
      hipMemcpyDeviceToHost)
    for j in 0..<count*int(marks):
      var value = 0.0
      for i in 0..<rows: value += part[j*rows+i]
      output[fromTime*int(marks)+j] = value
