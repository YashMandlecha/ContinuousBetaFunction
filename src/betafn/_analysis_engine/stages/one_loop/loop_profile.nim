## Wall time of the stages of the calculation running on this thread.
import std/times

var stageSeconds* {.threadvar.}: seq[(string, float)]

template timed*(label: string; body: untyped) =
  ## Record the wall time of one stage. Repeated labels are added up by the reader.
  ## A label "a/b" is a part of stage "a".
  let started = epochTime()
  body
  stageSeconds.add((label, epochTime()-started))
