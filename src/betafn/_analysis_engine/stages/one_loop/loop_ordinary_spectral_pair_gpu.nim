## Included only for HIP. Each launch uses a fixed rectangle of independent
## ordered momentum pairs and requested ages. Host reduction retains the
## same pair order as the CPU traversal.
const
  SpectralPairTile = 64
  SpectralTimeTile = 64
  pairThreads = 64

type SpectralPairGpu = object
  stream: HipStream
  pairs: ptr UncheckedArray[SpectralPair]
  times, data: ptr UncheckedArray[float64]
  output: seq[float64]

{.push checks: off, stackTrace: off, lineTrace: off.}
proc spectralPairKernel(pairs: ptr UncheckedArray[SpectralPair]; times, output: RealBuffer;
                        count, nt: cint) {.hippoGlobal.} =
  let row = (blockIdx.x*blockDim.x+threadIdx.x).cint
  if row >= count*nt: return
  let packet = row div nt
  let age = row mod nt
  pairTime(addr pairs[packet],times[age],cast[RealBuffer](addr output[8*row]))
{.pop.}

template pairChecked(call: untyped) =
  block:
    let status = call
    if status != hipSuccess:
      raise newException(LoopNumericalError, "rectangular ordinary HIP pair projection failed (" & $status & ")")

proc close(workspace: var SpectralPairGpu) =
  if workspace.stream != nil: discard hipStreamSynchronize(workspace.stream)
  if workspace.pairs != nil: discard hipFree(workspace.pairs)
  if workspace.times != nil: discard hipFree(workspace.times)
  if workspace.data != nil: discard hipFree(workspace.data)
  if workspace.stream != nil: discard hipStreamDestroy(workspace.stream)

proc initialize(workspace: var SpectralPairGpu) =
  const cells = 8*SpectralPairTile*SpectralTimeTile
  pairChecked hipStreamCreateWithFlags(addr workspace.stream,hipStreamNonBlocking)
  pairChecked hipMalloc(cast[ptr pointer](addr workspace.pairs),csize_t(SpectralPairTile*sizeof(SpectralPair)))
  pairChecked hipMalloc(cast[ptr pointer](addr workspace.times),csize_t(SpectralTimeTile*sizeof(float64)))
  pairChecked hipMalloc(cast[ptr pointer](addr workspace.data),csize_t(cells*sizeof(float64)))
  workspace.output.setLen(cells)

proc upload(workspace: var SpectralPairGpu; rows: openArray[SpectralPair]) =
  pairChecked hipMemcpyAsync(workspace.pairs,ptrData(rows),csize_t(rows.len*sizeof(SpectralPair)),
                             hipMemcpyHostToDevice,workspace.stream)

proc project(workspace: var SpectralPairGpu; rows: int; ages: openArray[float64]) =
  let count = rows.cint
  let nt = ages.len.cint
  let size = rows*ages.len
  let blocks = uint32((size+pairThreads-1) div pairThreads)
  pairChecked hipMemcpyAsync(workspace.times,ptrData(ages),csize_t(ages.len*sizeof(float64)),
                             hipMemcpyHostToDevice,workspace.stream)
  pairChecked hippoLaunchKernel(spectralPairKernel,newDim3(blocks),newDim3(pairThreads),0,
    workspace.stream,hippoArgs(workspace.pairs,workspace.times,workspace.data,count,nt))
  pairChecked hipMemcpyAsync(ptrData(workspace.output),workspace.data,csize_t(8*size*sizeof(float64)),
                             hipMemcpyDeviceToHost,workspace.stream)
  pairChecked hipStreamSynchronize(workspace.stream)
