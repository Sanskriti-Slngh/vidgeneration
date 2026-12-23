| concept | saved in the renderer | price of the concept | net saving | saved per nat spent |
|---|---|---|---|---|
| level 0 (1 code) | -415.1 [-421.6, -408.7] | 2.9 [2.7, 3.1] | -418.0 [-424.5, -411.6] | -143.87 [-153.94, -134.70] |
| levels 0-1 (9 codes) | -88.5 [-94.2, -82.7] | 43.6 [43.0, 44.2] | -132.1 [-137.8, -126.4] | -2.03 [-2.16, -1.90] |
| **levels 0-2 (36 codes)** | 90.5 [82.9, 97.9] | 162.2 [160.7, 163.7] | -71.7 [-79.3, -64.3] | 0.56 [0.51, 0.60] |
| control: 36 single-scale codes | -340.5 [-344.9, -336.1] | 206.4 [204.6, 208.2] | -547.0 [-551.2, -542.8] | -1.65 [-1.68, -1.62] |
| oracle: both positions, every frame | -299.1 [-306.7, -291.3] | 9.0 [8.7, 9.2] | -308.1 [-315.6, -300.3] | -33.37 [-34.96, -31.89] |
| free oracle: only what the context fixes | -345.0 [-350.1, -339.9] | 0.0 [0.0, 0.0] | -345.0 [-350.1, -339.9] | - |
| levels 0-2, priced by the full NCM | 90.5 [82.9, 97.9] | 129.2 [127.8, 130.5] | -38.6 [-46.4, -31.0] | 0.70 [0.64, 0.76] |
| control, priced by the full MaskGIT | -340.5 [-344.9, -336.1] | 162.5 [160.7, 164.2] | -503.0 [-507.4, -498.6] | -2.10 [-2.13, -2.06] |
| shuffled concept (negative control) | -418.1 [-424.4, -412.0] | - | - | - |

Direct codelength: 9775.6 [9738.3, 9812.6] nats per video. Intervals: 95% paired bootstrap over 512 test videos; seeds averaged: [0, 1, 2].

- assay: oracle net saving > 0: **False**
- assay: shuffled concept saves nothing: **True**
- S1: C3 net saving > 0 in every seed: **False**
- S2: C3 net saving > equal-size control: **True**
- S3: at least 25% of the oracle's net saving: **False**

**Verdict: INVALID ASSAY**
