## Numeric views and binary64 complex arithmetic shared by the sea kernels.
when defined(gfrgHip):
  import gfrg_hip
type
  SeaView*[T] = ptr UncheckedArray[T]

template viewAt*(arr, i: untyped): untyped =
  cast[typeof(arr)](addr arr[i])

template seaAlloc*(buf, count: untyped): cint =
  hipMalloc(cast[ptr pointer](addr buf), csize_t(count)*csize_t(sizeof(buf[0])))

template seaUpload*(buf, host, count, stream: untyped): cint =
  hipMemcpyAsync(buf, host, csize_t(count)*csize_t(sizeof(buf[0])), hipMemcpyHostToDevice, stream)
