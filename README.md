# Beat the slime mould — entry.py

Railway designer for the "beat the slime mould" challenge. Reads `city.json`
(people cells + peaks), writes `network.json` (nodes, links, peaks).

## How it works

1. **Grow** a tube-flow mesh between food sources (population peaks + densest
   cells), same model as the provided `blob.py`.
2. **Coverage spurs**: greedily add branches from the mesh into uncovered
   population, best people-per-km first, until coverage is comfortably above
   what a real railway typically achieves.
3. **Detour chords**: add short links between network points that are close on
   the map but far through the network, until peak-to-peak trips are direct.
4. **Cut-off bypasses**: add chords across bridges that would strand peaks, so
   almost no single break isolates a station.
5. **Prune**: remove low-value leaf twigs and redundant cycle edges, re-checking
   the exact scored measures (coverage, detour, cut-off) before every batch.

Deterministic (fixed seeds, step counts not wall time), no internet, no city
files, well under the 10-minute per-city limit (~45–55 s per city on a laptop).

## Practice score

**95.4** on the five practice cities (Berlin 64.7, Madrid 95.7, Seoul 82.3,
Vienna 97.5, Warsaw 136.6) — real railway beaten in all 5. See `score.json`
and `preview.png`.
