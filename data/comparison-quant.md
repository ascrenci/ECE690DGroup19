| id | checkpoint | method | calibrated | body bpw | total MB | .mlpackage MB | exact | exact change | char sim | loss | CPU ms | mode |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R0-fp32-sim | R0 | fp32 | no | 32.00 | 307.8 | n/a | 54.8% | +0.0 pt | 0.964 | 0.118 | 776 | sim |
| R0-A0-sim | R0 | A0 | no | 16.00 | 153.9 | n/a | 54.8% | +0.0 pt | 0.964 | 0.118 | 2908 | sim |
| R0-A1-sim | R0 | A1 | no | 8.06 | 77.6 | n/a | 54.8% | +0.0 pt | 0.964 | 0.118 | 765 | sim |
| R0-A2-sim | R0 | A2 | no | 9.00 | 86.6 | n/a | 54.8% | +0.0 pt | 0.964 | 0.118 | 711 | sim |
| R0-A3-sim | R0 | A3 | no | 5.00 | 48.2 | n/a | 52.1% | -2.7 pt | 0.962 | 0.124 | 696 | sim |
| R0-A4-sim | R0 | A4 | no | 5.00 | 60.8 | n/a | 54.9% | +0.1 pt | 0.964 | 0.119 | 864 | sim |
| R0-A5-sim | R0 | A5 | no | 6.89 | 71.2 | n/a | 54.9% | +0.1 pt | 0.964 | 0.119 | 429 | sim |
| R0-B1-sim | R0 | B1 | yes | 5.00 | 48.2 | n/a | 52.2% | -2.5 pt | 0.963 | 0.123 | 466 | sim |
| R0-B2-sim | R0 | B2 | yes | 5.00 | 60.8 | n/a | 54.8% | +0.0 pt | 0.964 | 0.118 | 395 | sim |
| R0-C1-nanoquant-sim | R0 | C1 | yes | 1.67 | 75.0 | n/a | 51.3% | -3.5 pt | 0.958 | 0.137 | 547 | nanoquant-sim |
| R0-C2-nanoquant-sim | R0 | C2 | yes | 0.97 | 71.2 | n/a | 15.6% | -39.2 pt | 0.825 | 0.367 | 1107 | nanoquant-sim |
| R0-C3-nanoquant-sim | R0 | C3 | yes | 0.74 | 69.9 | n/a | 0.3% | -54.5 pt | 0.326 | 1.409 | 1555 | nanoquant-sim |
| R1-fp32-coreml1000 | R1 | fp32 | no | n/a | n/a | 217.9 | 43.0% | +0.0 pt | 0.943 | n/a | 1536 | coreml1000 |
| R1-A4-coreml1000 | R1 | A4 | no | n/a | n/a | 47.3 | 43.4% | +0.4 pt | 0.943 | n/a | 1426 | coreml1000 |
