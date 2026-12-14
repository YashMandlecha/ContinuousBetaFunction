## Confirm that the current device can load the architecture in this wheel.
import gfrg_hip

type FuncAttributes {.importcpp: "hipFuncAttributes", header: "<hip/hip_runtime.h>", bycopy.} = object

proc hipFuncGetAttributes(attr: ptr FuncAttributes; fn: pointer): cint
    {.importcpp: "hipFuncGetAttributes(@)", header: "<hip/hip_runtime.h>".}

proc architectureProbe() {.hippoGlobal.} = discard

proc gfrgHipDeviceCount*(): cint {.cdecl, exportc, dynlib, raises: [].} =
  var count: cint
  if hipGetDeviceCount(addr count) != hipSuccess or count == 0:
    return 0
  var attributes {.noinit.}: FuncAttributes
  if hipFuncGetAttributes(addr attributes, cast[pointer](architectureProbe)) == hipSuccess:
    return count
