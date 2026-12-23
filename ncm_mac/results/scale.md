# Quality against training compute

| method | size | parameters | training videos | training FLOPs | lr | seed | decoding chosen on validation | val FVD | test FVD | every level random, test FVD |
|---|---|---|---|---|---|---|---|---|---|---|
| maskgit | S | 5M | 72k | 3.0e+15 | 0.0004 | 0 | {"steps": 8, "temperature": 0.4} | 109 | 104 | - |
| maskgit | S | 5M | 160k | 6.6e+15 | 0.0004 | 0 | {"steps": 32, "temperature": 1.0} | 76 | 69 | - |
| ncm | S | 7M | 72k | 5.5e+15 | 0.0004 | 0 | levels random: 0,1,2 | 96 | 93 | 303 |
| ncm | S | 7M | 160k | 1.2e+16 | 0.0004 | 0 | levels random: 0,1,2 | 68 | 66 | 195 |
