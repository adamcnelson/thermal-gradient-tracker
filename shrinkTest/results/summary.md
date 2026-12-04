# Dorsal mask shrink test

Samples with valid dorsal + ring: 3802 (3497 moving) across 6 lanes.
Median warped mask size 445 px; median max edge distance 8.4 px.

## Pooled metrics

               dips  spikes  floor_slope_moving_median  resid_robust_sd_median  mean_c_median
variant                                                                                      
dorsal_orig     598     576                      0.386                   1.200         27.777
dorsal_keep90   581     532                      0.356                   1.142         28.125
dorsal_keep80   559     503                      0.324                   1.104         28.452
dorsal_keep70   536     465                      0.297                   1.044         28.750
dorsal_keep50   475     387                      0.248                   0.849         29.315

## Per lane

       lane       variant  n_all  n_moving  floor_slope_all  floor_slope_moving  mean_c  dips  spikes  resid_robust_sd
     Test_3   dorsal_orig    616       564            0.343               0.343  27.683    84      76            1.066
     Test_3 dorsal_keep90    616       564            0.314               0.314  28.016    81      67            1.030
     Test_3 dorsal_keep80    616       564            0.282               0.282  28.370    82      58            0.966
     Test_3 dorsal_keep70    616       564            0.255               0.255  28.672    78      51            0.879
     Test_3 dorsal_keep50    616       564            0.208               0.208  29.215    77      38            0.683
Test_3_Back   dorsal_orig    989       956            0.428               0.428  27.131   162     129            1.187
Test_3_Back dorsal_keep90    989       956            0.396               0.397  27.466   168     116            1.180
Test_3_Back dorsal_keep80    989       956            0.364               0.364  27.769   163     120            1.177
Test_3_Back dorsal_keep70    989       956            0.333               0.334  28.065   166     117            1.142
Test_3_Back dorsal_keep50    989       956            0.279               0.280  28.568   165     105            1.124
     Test_4   dorsal_orig    269       209            0.326               0.330  26.859    29      29            0.815
     Test_4 dorsal_keep90    269       209            0.299               0.304  27.065    29      29            0.711
     Test_4 dorsal_keep80    269       209            0.267               0.272  27.259    26      27            0.668
     Test_4 dorsal_keep70    269       209            0.241               0.246  27.449    24      26            0.648
     Test_4 dorsal_keep50    269       209            0.198               0.203  27.760    11      24            0.536
Test_4_Back   dorsal_orig    635       574            0.431               0.437  27.871   113     100            1.534
Test_4_Back dorsal_keep90    635       574            0.396               0.402  28.234   102      90            1.423
Test_4_Back dorsal_keep80    635       574            0.365               0.371  28.533   103      84            1.328
Test_4_Back dorsal_keep70    635       574            0.334               0.341  28.829    95      76            1.245
Test_4_Back dorsal_keep50    635       574            0.278               0.284  29.415    83      58            0.916
     Test_7   dorsal_orig    597       549            0.336               0.340  29.624    88      95            1.213
     Test_7 dorsal_keep90    597       549            0.308               0.313  29.852    87      89            1.105
     Test_7 dorsal_keep80    597       549            0.280               0.284  30.089    79      80            1.031
     Test_7 dorsal_keep70    597       549            0.255               0.259  30.290    72      73            0.946
     Test_7 dorsal_keep50    597       549            0.212               0.215  30.658    57      59            0.781
Test_7_Back   dorsal_orig    696       645            0.459               0.450  30.419   122     147            1.596
Test_7_Back dorsal_keep90    696       645            0.428               0.418  30.595   114     141            1.489
Test_7_Back dorsal_keep80    696       645            0.399               0.389  30.736   106     134            1.442
Test_7_Back dorsal_keep70    696       645            0.371               0.360  30.870   101     122            1.296
Test_7_Back dorsal_keep50    696       645            0.320               0.309  31.118    82     103            1.068

## Shift vs original (shrunk - original, °C)

      dorsal_keep90  dorsal_keep80  dorsal_keep70  dorsal_keep50
mean          0.284          0.547          0.792          1.234
50%           0.300          0.588          0.848          1.333
std           0.316          0.594          0.862          1.349

## Original-mask events: median residual under each variant

       res_dorsal_orig  res_dorsal_keep90  res_dorsal_keep80  res_dorsal_keep70  res_dorsal_keep50
kind                                                                                              
dip              -2.75              -2.64              -2.45              -2.28              -1.91
spike             3.43               3.18               2.84               2.60               2.14

## Edge contamination: slope of (edge band - core) on (ring - core), per lane

Test_3         0.411
Test_3_Back    0.504
Test_4         0.399
Test_4_Back    0.509
Test_7         0.382
Test_7_Back    0.496
