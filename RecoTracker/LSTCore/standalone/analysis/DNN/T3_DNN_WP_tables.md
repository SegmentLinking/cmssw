# T3 DNN working points

Model: `models/t3dnn_sel.pt`

Cut: pass = P(prompt) + P(displaced) > kWp[pt][eta]; a table with fake fraction x keeps x times the target number of fakes per bin in ttbar and QCD together. Row current: the T3 DNN and the cut that the training samples were made with. The fake column uses the standard 75% matching (t3_isFake). Held-out = val+test events of the training split (ttbar = pu, QCD jets = qcd), un-selected T3 population (DNN cut off).

Bins: pt bin 0 = pt < 5 GeV, 1 = pt > 5 GeV; eta bins of 0.25 in |eta| of the first anchor hit (last open).

## Held-out kept fractions (kept/total)

### pu

| rule | fake | prompt | disp1-5 | disp5-25 | disp25-1e+09 |
|---|---|---|---|---|---|
| current | 0.4817 | 0.9989 | 0.9983 | 0.9986 | 0.9959 |
| new_1.0 | 0.4324 | 0.9986 | 0.9979 | 0.9982 | 0.9949 |
| new_0.9 | 0.3878 | 0.9983 | 0.9977 | 0.9978 | 0.9933 |
| new_0.8 | 0.3432 | 0.9978 | 0.9972 | 0.9972 | 0.9916 |
| new_0.7 | 0.2989 | 0.9972 | 0.9964 | 0.9964 | 0.9889 |

### qcd

| rule | fake | prompt | disp1-5 | disp5-25 | disp25-1e+09 |
|---|---|---|---|---|---|
| current | 0.5019 | 0.9984 | 0.9986 | 0.9967 | 0.9948 |
| new_1.0 | 0.4616 | 0.9981 | 0.9984 | 0.9964 | 0.9938 |
| new_0.9 | 0.4160 | 0.9977 | 0.9979 | 0.9958 | 0.9923 |
| new_0.8 | 0.3704 | 0.9972 | 0.9973 | 0.9951 | 0.9902 |
| new_0.7 | 0.3247 | 0.9965 | 0.9964 | 0.9941 | 0.9870 |

## Tables

### 1.0

```cpp
HOST_DEVICE_CONSTANT float kWp[kPtBins][kEtaBins] = {
    {2.71e-05f, 3.84e-05f, 6.80e-05f, 1.54e-04f, 3.60e-04f, 4.87e-04f, 4.33e-04f, 4.10e-04f, 3.81e-04f, 2.69e-04f},
    {5.47e-05f, 6.17e-05f, 2.65e-04f, 3.56e-04f, 8.43e-04f, 2.05e-03f, 1.55e-02f, 1.09e-02f, 2.47e-03f, 4.08e-04f}};
```

Fakes kept per bin: 8702553,7583434,5185060,2161296,1701071,1198830,808787,963241,437659,193123 / 2423174,2089463,1145197,556104,309180,158079,38932,47588,30540,14856

### 0.9

```cpp
HOST_DEVICE_CONSTANT float kWp[kPtBins][kEtaBins] = {
    {3.60e-05f, 5.02e-05f, 8.95e-05f, 2.02e-04f, 4.89e-04f, 6.80e-04f, 6.39e-04f, 5.84e-04f, 5.50e-04f, 4.06e-04f},
    {9.25e-05f, 1.01e-04f, 4.37e-04f, 5.76e-04f, 1.25e-03f, 2.95e-03f, 1.99e-02f, 1.38e-02f, 3.30e-03f, 7.30e-04f}};
```

Fakes kept per bin: 7832297,6825090,4666554,1945166,1530963,1078947,727908,866916,393893,173810 / 2180856,1880516,1030677,500493,278262,142271,35038,42829,27486,13370

### 0.8

```cpp
HOST_DEVICE_CONSTANT float kWp[kPtBins][kEtaBins] = {
    {4.84e-05f, 6.66e-05f, 1.19e-04f, 2.70e-04f, 6.78e-04f, 9.77e-04f, 9.68e-04f, 8.51e-04f, 8.16e-04f, 6.29e-04f},
    {1.65e-04f, 1.76e-04f, 7.89e-04f, 1.03e-03f, 1.94e-03f, 4.36e-03f, 2.58e-02f, 1.77e-02f, 4.41e-03f, 1.21e-03f}};
```

Fakes kept per bin: 6962042,6066747,4148048,1729036,1360856,959064,647029,770592,350127,154498 / 1938539,1671570,916157,444883,247344,126463,31145,38070,24432,11884

### 0.7

```cpp
HOST_DEVICE_CONSTANT float kWp[kPtBins][kEtaBins] = {
    {6.65e-05f, 9.04e-05f, 1.63e-04f, 3.72e-04f, 9.66e-04f, 1.45e-03f, 1.51e-03f, 1.29e-03f, 1.25e-03f, 1.01e-03f},
    {3.18e-04f, 3.37e-04f, 1.55e-03f, 2.01e-03f, 3.14e-03f, 6.62e-03f, 3.42e-02f, 2.33e-02f, 5.98e-03f, 1.96e-03f}};
```

Fakes kept per bin: 6091787,5308403,3629542,1512907,1190749,839181,566150,674268,306361,135186 / 1696221,1462624,801637,389272,216426,110655,27252,33311,21378,10399
