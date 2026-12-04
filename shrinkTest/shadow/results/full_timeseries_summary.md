# Shadow-free registration, full time series (4 lanes, 1976 moving samples)

Pooled (median across lanes; dips/spikes summed):

                           floor_slope  dips  spikes  resid_robust_sd  mean_c  median_abs_err_vs_tracker
variant                                                                                                 
production                       0.389   352     370            1.373  28.655                      1.672
edge refine off                  0.338   334     349            1.310  28.307                      1.514
shadow-free re-registered        0.217   127     198            0.674  29.554                      0.542

Per lane:

       lane                   variant  n_moving  floor_slope  dips  spikes  resid_robust_sd  mean_c  median_abs_err_vs_tracker
     Test_4                production       209        0.330    29      29            0.815  26.926                      1.004
     Test_4           edge refine off       209        0.324    29      29            0.846  26.730                      0.995
     Test_4 shadow-free re-registered       209        0.227    16      24            0.552  27.146                      0.577
Test_4_Back                production       574        0.437   113     100            1.534  27.842                      2.557
Test_4_Back           edge refine off       574        0.377   115      95            1.510  27.373                      2.489
Test_4_Back shadow-free re-registered       574        0.207    34      42            0.663  29.107                      0.433
     Test_7                production       549        0.340    88      95            1.213  29.468                      1.572
     Test_7           edge refine off       549        0.326    83     102            1.323  29.240                      1.519
     Test_7 shadow-free re-registered       549        0.233    44      74            0.722  30.246                      0.625
Test_7_Back                production       644        0.448   122     146            1.597  30.235                      1.771
Test_7_Back           edge refine off       644        0.349   107     123            1.296  29.349                      1.508
Test_7_Back shadow-free re-registered       644        0.195    33      58            0.684  30.001                      0.506
