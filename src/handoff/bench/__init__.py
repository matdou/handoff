from handoff.bench import bfcl, ddxplus, math500, mind2web, spider

BENCHMARKS = {"math500": math500, "ddxplus": ddxplus, "bfcl": bfcl, "spider": spider}
BENCHMARKS |= {name: mind2web.Mind2Web(name) for name in mind2web.SPLITS}  # one per test split
