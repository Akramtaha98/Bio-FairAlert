# UCI-697 external validation report

## Macro-F1 (3-class), mean over folds
```
checkpoint          C0     C1     C2
model    filter                     
LightGBM none    0.525  0.651  0.694
```

## Side effects on DIR (C2)
```
checkpoint   mitigation      target       audited metric  before  after  delta  ci_lo  ci_hi  worsened  significant
        C2      reweigh  age_mature        gender    dir   0.528  0.530  0.001 -0.009  0.011     False        False
        C2      reweigh  age_mature    age_mature    dir   0.394  0.469  0.076  0.065  0.086     False         True
        C2      reweigh  age_mature   scholarship    dir   0.249  0.269  0.021  0.011  0.030     False         True
        C2      reweigh  age_mature special_needs    dir   0.893  0.904  0.007 -0.038  0.056     False        False
        C2      reweigh  age_mature international    dir   0.974  0.921 -0.018 -0.084  0.035      True        False
        C2      reweigh      gender        gender    dir   0.528  0.541  0.013  0.005  0.020     False         True
        C2      reweigh      gender    age_mature    dir   0.394  0.393 -0.002 -0.008  0.005      True        False
        C2      reweigh      gender   scholarship    dir   0.249  0.256  0.007 -0.001  0.014     False        False
        C2      reweigh      gender special_needs    dir   0.893  0.873 -0.007 -0.060  0.080      True        False
        C2      reweigh      gender international    dir   0.974  0.915 -0.015 -0.073  0.056      True        False
        C2      reweigh       joint        gender    dir   0.528  0.542  0.014  0.006  0.023     False         True
        C2      reweigh       joint    age_mature    dir   0.394  0.395  0.001 -0.006  0.009     False        False
        C2      reweigh       joint   scholarship    dir   0.249  0.320  0.072  0.057  0.088     False         True
        C2      reweigh       joint special_needs    dir   0.893  0.868 -0.014 -0.087  0.085      True        False
        C2      reweigh       joint international    dir   0.974  0.911 -0.029 -0.102  0.054      True        False
        C2      reweigh scholarship        gender    dir   0.528  0.529  0.001 -0.007  0.011     False        False
        C2      reweigh scholarship    age_mature    dir   0.394  0.396  0.002 -0.005  0.008     False        False
        C2      reweigh scholarship   scholarship    dir   0.249  0.313  0.065  0.052  0.079     False         True
        C2      reweigh scholarship special_needs    dir   0.893  0.883 -0.005 -0.061  0.047      True        False
        C2      reweigh scholarship international    dir   0.974  0.933 -0.012 -0.067  0.036      True        False
        C2 threshold_eo  age_mature        gender    dir   0.528  0.581  0.052  0.033  0.069     False         True
        C2 threshold_eo  age_mature    age_mature    dir   0.394  0.622  0.229  0.212  0.247     False         True
        C2 threshold_eo  age_mature   scholarship    dir   0.249  0.334  0.086  0.066  0.105     False         True
        C2 threshold_eo  age_mature special_needs    dir   0.893  0.905  0.022 -0.059  0.120     False        False
        C2 threshold_eo  age_mature international    dir   0.974  0.935  0.008 -0.060  0.107     False        False
        C2 threshold_eo      gender        gender    dir   0.528  0.717  0.190  0.173  0.211     False         True
        C2 threshold_eo      gender    age_mature    dir   0.394  0.438  0.044  0.032  0.057     False         True
        C2 threshold_eo      gender   scholarship    dir   0.249  0.301  0.053  0.037  0.071     False         True
        C2 threshold_eo      gender special_needs    dir   0.893  0.895  0.011 -0.065  0.108     False        False
        C2 threshold_eo      gender international    dir   0.974  0.911 -0.011 -0.074  0.100      True        False
        C2 threshold_eo       joint        gender    dir   0.528  0.758  0.231  0.208  0.253     False         True
        C2 threshold_eo       joint    age_mature    dir   0.394  0.534  0.140  0.126  0.156     False         True
        C2 threshold_eo       joint   scholarship    dir   0.249  0.636  0.389  0.360  0.431     False         True
        C2 threshold_eo       joint special_needs    dir   0.893  0.849  0.005 -0.114  0.154     False        False
        C2 threshold_eo       joint international    dir   0.974  0.942  0.014 -0.071  0.157     False        False
        C2 threshold_eo scholarship        gender    dir   0.528  0.591  0.063  0.044  0.079     False         True
        C2 threshold_eo scholarship    age_mature    dir   0.394  0.482  0.088  0.075  0.101     False         True
        C2 threshold_eo scholarship   scholarship    dir   0.249  0.589  0.342  0.308  0.382     False         True
        C2 threshold_eo scholarship special_needs    dir   0.893  0.883 -0.005 -0.120  0.137      True        False
        C2 threshold_eo scholarship international    dir   0.974  0.979  0.016 -0.055  0.135     False        False
```

## Intersectional DIR (baseline)
```
checkpoint   method                          pair  dir_pair  dir_a  dir_b  reliable_cells  repeats_worse_than_both  repeats
        C0 baseline    age_mature x international     0.267  0.286  0.943               4                        5        5
        C0 baseline      age_mature x scholarship     0.041  0.286  0.121               4                        5        5
        C0 baseline    age_mature x special_needs     0.216  0.286  0.672               3                        5        5
        C0 baseline           gender x age_mature     0.166  0.460  0.286               4                        5        5
        C0 baseline        gender x international     0.456  0.460  0.943               4                        5        5
        C0 baseline          gender x scholarship     0.060  0.460  0.121               4                        5        5
        C0 baseline        gender x special_needs     0.377  0.460  0.672               3                        5        5
        C0 baseline   scholarship x international     0.122  0.121  0.943               3                        2        5
        C0 baseline   scholarship x special_needs     0.118  0.121  0.672               3                        5        5
        C0 baseline special_needs x international     0.662  0.672  0.943               3                        3        5
        C1 baseline    age_mature x international     0.330  0.377  0.916               4                        5        5
        C1 baseline      age_mature x scholarship     0.102  0.377  0.214               4                        5        5
        C1 baseline    age_mature x special_needs     0.371  0.377  0.820               3                        5        5
        C1 baseline           gender x age_mature     0.250  0.530  0.377               4                        5        5
        C1 baseline        gender x international     0.527  0.530  0.916               4                        5        5
        C1 baseline          gender x scholarship     0.123  0.530  0.214               4                        5        5
        C1 baseline        gender x special_needs     0.518  0.530  0.820               3                        5        5
        C1 baseline   scholarship x international     0.213  0.214  0.916               3                        2        5
        C1 baseline   scholarship x special_needs     0.179  0.214  0.820               3                        5        5
        C1 baseline special_needs x international     0.768  0.820  0.916               3                        4        5
        C2 baseline    age_mature x international     0.368  0.394  0.974               4                        5        5
        C2 baseline      age_mature x scholarship     0.126  0.394  0.249               4                        5        5
        C2 baseline    age_mature x special_needs     0.392  0.394  0.893               3                        5        5
        C2 baseline           gender x age_mature     0.260  0.528  0.394               4                        5        5
        C2 baseline        gender x international     0.526  0.528  0.974               4                        5        5
        C2 baseline          gender x scholarship     0.144  0.528  0.249               4                        5        5
        C2 baseline        gender x special_needs     0.526  0.528  0.893               3                        5        5
        C2 baseline   scholarship x international     0.248  0.249  0.974               3                        3        5
        C2 baseline   scholarship x special_needs     0.212  0.249  0.893               3                        5        5
        C2 baseline special_needs x international     0.866  0.893  0.974               3                        4        5
```
