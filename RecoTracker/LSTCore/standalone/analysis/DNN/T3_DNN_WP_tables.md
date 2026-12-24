# T3 DNN working points

Model: `models/t3dnn_sel.pt`

Cut: pass = P(prompt) + P(displaced) > kWp[pt][eta]; a table with fake fraction x keeps x times the fakes of the previous T3 DNN (its scores and cut) per bin. The fake column uses the standard 75% matching (t3_isFake). Held-out = val+test events of the training split (ttbar = pu, QCD jets = qcd), un-selected T3 population (DNN cut off).

Bins: pt bin 0 = pt < 5 GeV, 1 = pt > 5 GeV; eta bins of 0.25 in |eta| of the first anchor hit (last open).

## Held-out kept fractions (kept/total)

### pu

| rule | fake | prompt | disp1-5 | disp5-25 | disp25-1e+09 |
|---|---|---|---|---|---|
| current | 0.4670 | 0.9990 | 0.9989 | 0.9991 | 0.9956 |
| new_1.0 | 0.4670 | 0.9991 | 0.9991 | 0.9993 | 0.9963 |
| new_0.9 | 0.4203 | 0.9989 | 0.9988 | 0.9990 | 0.9953 |
| new_0.8 | 0.3736 | 0.9987 | 0.9985 | 0.9986 | 0.9938 |
| new_0.7 | 0.3269 | 0.9983 | 0.9979 | 0.9980 | 0.9918 |

### qcd

| rule | fake | prompt | disp1-5 | disp5-25 | disp25-1e+09 |
|---|---|---|---|---|---|
| current | 0.4930 | 0.9985 | 0.9979 | 0.9971 | 0.9906 |
| new_1.0 | 0.5715 | 0.9990 | 0.9986 | 0.9984 | 0.9964 |
| new_0.9 | 0.5210 | 0.9986 | 0.9984 | 0.9979 | 0.9952 |
| new_0.8 | 0.4702 | 0.9983 | 0.9978 | 0.9972 | 0.9935 |
| new_0.7 | 0.4193 | 0.9978 | 0.9972 | 0.9965 | 0.9909 |

## Tables

### 1.0

```cpp
HOST_DEVICE_CONSTANT float kWp[kPtBins][kEtaBins] = {
    {5.01e-05f, 5.22e-05f, 7.75e-05f, 1.50e-04f, 2.51e-04f, 2.81e-04f, 1.37e-04f, 1.29e-04f, 1.49e-04f, 7.60e-05f},
    {1.56e-04f, 1.13e-04f, 5.69e-04f, 4.63e-04f, 7.60e-04f, 1.48e-03f, 6.53e-03f, 4.20e-03f, 1.63e-03f, 9.62e-04f}};
```

Fakes kept per bin: 2035344,1846324,1410703,652036,663739,533344,425665,516243,234901,103764 / 179524,180791,61227,40100,45347,35816,19172,25529,16338,7987

### 0.9

```cpp
HOST_DEVICE_CONSTANT float kWp[kPtBins][kEtaBins] = {
    {6.85e-05f, 7.13e-05f, 1.06e-04f, 2.09e-04f, 3.75e-04f, 4.55e-04f, 2.57e-04f, 2.23e-04f, 2.73e-04f, 2.23e-04f},
    {1.89e-04f, 1.38e-04f, 6.64e-04f, 5.47e-04f, 9.56e-04f, 2.01e-03f, 8.87e-03f, 5.60e-03f, 2.18e-03f, 1.44e-03f}};
```

Fakes kept per bin: 1831809,1661691,1269632,586832,597365,480009,383098,464618,211410,93387 / 161571,162711,55104,36090,40812,32234,17254,22976,14704,7188

### 0.8

```cpp
HOST_DEVICE_CONSTANT float kWp[kPtBins][kEtaBins] = {
    {9.41e-05f, 9.83e-05f, 1.49e-04f, 2.96e-04f, 5.67e-04f, 7.44e-04f, 4.67e-04f, 3.82e-04f, 4.76e-04f, 4.69e-04f},
    {2.31e-04f, 1.71e-04f, 7.90e-04f, 6.55e-04f, 1.22e-03f, 2.78e-03f, 1.22e-02f, 7.60e-03f, 2.91e-03f, 2.06e-03f}};
```

Fakes kept per bin: 1628275,1477059,1128562,521628,530991,426675,340532,412994,187920,83011 / 143619,144632,48981,32080,36277,28652,15337,20423,13070,6389

### 0.7

```cpp
HOST_DEVICE_CONSTANT float kWp[kPtBins][kEtaBins] = {
    {1.31e-04f, 1.37e-04f, 2.11e-04f, 4.28e-04f, 8.79e-04f, 1.24e-03f, 8.53e-04f, 6.57e-04f, 8.20e-04f, 9.14e-04f},
    {2.87e-04f, 2.14e-04f, 9.60e-04f, 8.07e-04f, 1.62e-03f, 3.94e-03f, 1.74e-02f, 1.07e-02f, 3.89e-03f, 2.86e-03f}};
```

Fakes kept per bin: 1424740,1292426,987492,456425,464617,373340,297965,361370,164430,72634 / 125666,126553,42858,28070,31742,25071,13420,17870,11436,5590
