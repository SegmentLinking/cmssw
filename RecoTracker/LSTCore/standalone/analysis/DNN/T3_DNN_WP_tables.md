# T3 DNN working points

Model: `models/t3dnn_sel.pt`

Cut: pass = P(prompt) + P(displaced) > kWp[pt][eta]; a table with fake fraction x keeps x times the target number of fakes per bin in ttbar and QCD together. Row current: the T3 DNN and the cut that the training samples were made with. The fake column uses the standard 75% matching (t3_isFake). Held-out = val+test events of the training split (ttbar = pu, QCD jets = qcd), un-selected T3 population (DNN cut off).

Bins: pt bin 0 = pt < 5 GeV, 1 = pt > 5 GeV; eta bins of 0.25 in |eta| of the first anchor hit (last open).

## Held-out kept fractions (kept/total)

### pu

| rule | fake | prompt | disp1-5 | disp5-25 | disp25-1e+09 |
|---|---|---|---|---|---|
| current | 0.4664 | 0.9991 | 0.9988 | 0.9992 | 0.9973 |
| new_1.0 | 0.5335 | 0.9992 | 0.9988 | 0.9994 | 0.9981 |
| new_0.9 | 0.4795 | 0.9989 | 0.9986 | 0.9992 | 0.9968 |
| new_0.8 | 0.4256 | 0.9986 | 0.9983 | 0.9988 | 0.9958 |
| new_0.7 | 0.3722 | 0.9981 | 0.9978 | 0.9983 | 0.9942 |

### qcd

| rule | fake | prompt | disp1-5 | disp5-25 | disp25-1e+09 |
|---|---|---|---|---|---|
| current | 0.5692 | 0.9989 | 0.9986 | 0.9980 | 0.9967 |
| new_1.0 | 0.5435 | 0.9988 | 0.9990 | 0.9975 | 0.9968 |
| new_0.9 | 0.4894 | 0.9985 | 0.9987 | 0.9970 | 0.9957 |
| new_0.8 | 0.4353 | 0.9980 | 0.9981 | 0.9964 | 0.9943 |
| new_0.7 | 0.3810 | 0.9975 | 0.9974 | 0.9957 | 0.9920 |

## Tables

### 1.0

```cpp
HOST_DEVICE_CONSTANT float kWp[kPtBins][kEtaBins] = {
    {2.25e-05f, 3.10e-05f, 5.13e-05f, 9.83e-05f, 2.25e-04f, 2.51e-04f, 1.18e-04f, 1.09e-04f, 1.08e-04f, 5.60e-05f},
    {6.45e-05f, 6.38e-05f, 2.75e-04f, 2.58e-04f, 7.10e-04f, 1.90e-03f, 1.07e-02f, 5.95e-03f, 1.88e-03f, 8.83e-04f}};
```

Fakes kept per bin: 8702553,7583434,5185060,2161296,1701071,1198830,808787,963241,437659,193123 / 2423174,2089463,1145197,556104,309180,158079,38932,47588,30540,14856

### 0.9

```cpp
HOST_DEVICE_CONSTANT float kWp[kPtBins][kEtaBins] = {
    {3.07e-05f, 4.20e-05f, 7.01e-05f, 1.35e-04f, 3.21e-04f, 3.83e-04f, 2.12e-04f, 1.86e-04f, 1.98e-04f, 1.44e-04f},
    {1.13e-04f, 1.09e-04f, 4.67e-04f, 4.30e-04f, 1.11e-03f, 2.86e-03f, 1.43e-02f, 7.89e-03f, 2.56e-03f, 1.40e-03f}};
```

Fakes kept per bin: 7832297,6825090,4666554,1945166,1530963,1078947,727908,866916,393893,173810 / 2180856,1880516,1030677,500493,278262,142271,35038,42829,27486,13370

### 0.8

```cpp
HOST_DEVICE_CONSTANT float kWp[kPtBins][kEtaBins] = {
    {4.23e-05f, 5.72e-05f, 9.65e-05f, 1.87e-04f, 4.67e-04f, 5.92e-04f, 3.77e-04f, 3.17e-04f, 3.51e-04f, 3.14e-04f},
    {2.08e-04f, 1.97e-04f, 8.67e-04f, 7.91e-04f, 1.81e-03f, 4.47e-03f, 1.96e-02f, 1.06e-02f, 3.50e-03f, 2.09e-03f}};
```

Fakes kept per bin: 6962042,6066747,4148048,1729036,1360856,959064,647029,770592,350127,154498 / 1938539,1671570,916157,444883,247344,126463,31145,38070,24432,11884

### 0.7

```cpp
HOST_DEVICE_CONSTANT float kWp[kPtBins][kEtaBins] = {
    {5.91e-05f, 7.93e-05f, 1.35e-04f, 2.64e-04f, 6.94e-04f, 9.44e-04f, 6.85e-04f, 5.50e-04f, 6.24e-04f, 6.40e-04f},
    {4.17e-04f, 3.94e-04f, 1.73e-03f, 1.62e-03f, 3.09e-03f, 7.22e-03f, 2.72e-02f, 1.45e-02f, 4.86e-03f, 3.05e-03f}};
```

Fakes kept per bin: 6091787,5308403,3629542,1512907,1190749,839181,566150,674268,306361,135186 / 1696221,1462624,801637,389272,216426,110655,27252,33311,21378,10399
