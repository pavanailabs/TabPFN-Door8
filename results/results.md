# Results

Thinking minus standard TabPFN-4 on the same test rows. Positive gain means Thinking is better (higher AUC, lower RMSE).

| dataset | effort | seed | rows | metric | standard | Thinking | gain [95% CI] | fit (server s) | tokens std / Thinking |
|---|---|---|---:|---|---:|---:|---|---:|---:|
| credit-g | micro | 0 | 750 | roc_auc | 0.7989 | 0.8031 | +0.0043 [-0.0058, +0.0142] | 22 | 12,000 / 27,966 |
| blood-transfusion | micro | 0 | 561 | roc_auc | 0.7424 | 0.7392 | -0.0032 [-0.0107, +0.0040] | 17 | 12,000 / 24,072 |
| blood-transfusion | micro | 1 | 561 | roc_auc | 0.7818 | 0.7819 | +0.0002 [-0.0087, +0.0087] | 30 | 12,000 / 34,323 |
| blood-transfusion | micro | 2 | 561 | roc_auc | 0.8146 | 0.8082 | -0.0064 [-0.0174, +0.0045] | 15 | 12,000 / 22,004 |
| credit-g | micro | 1 | 750 | roc_auc | 0.8390 | 0.8384 | -0.0006 [-0.0085, +0.0072] | 22 | 12,000 / 27,942 |
| credit-g | micro | 2 | 750 | roc_auc | 0.8063 | 0.8045 | -0.0018 [-0.0094, +0.0054] | 22 | 12,000 / 28,139 |
| bioresponse | micro | 0 | 2,813 | roc_auc | 0.8940 | 0.8971 | +0.0031 [+0.0003, +0.0064] | 296 | 12,000 / 259,832 |
| bioresponse | micro | 1 | 2,813 | roc_auc | 0.8879 | 0.8909 | +0.0029 [-0.0003, +0.0061] | 295 | 12,000 / 258,885 |
| bioresponse | micro | 2 | 2,813 | roc_auc | 0.8892 | 0.8919 | +0.0028 [-0.0000, +0.0053] | 292 | 12,000 / 256,223 |
| bank-marketing | micro | 0 | 33,908 | roc_auc | 0.9474 | 0.9478 | +0.0003 [+0.0001, +0.0006] | 289 | 12,000 / 257,196 |
| adult | micro | 0 | 36,631 | roc_auc | 0.9335 | 0.9335 | +0.0001 [-0.0002, +0.0004] | 291 | 12,000 / 260,441 |
| house-sales | micro | 0 | 16,209 | rmse | 91105.2912 | 90862.1411 | +243.1501 [-204.3087, +765.4855] | 206 | 12,000 / 182,041 |
| diabetes | micro | 0 | 74,485 | roc_auc | 0.7031 | 0.7043 | +0.0013 [-0.0005, +0.0031] | 306 | 30,655 / 308,767 |
| bioresponse | mini | 0 | 2,813 | roc_auc | 0.8940 | 0.8971 | +0.0031 [+0.0002, +0.0064] | 298 | 12,000 / 260,945 |
| bank-marketing | mini | 0 | 33,908 | roc_auc | 0.9474 | 0.9478 | +0.0004 [+0.0001, +0.0007] | 395 | 12,000 / 344,697 |
| adult | mini | 0 | 36,631 | roc_auc | 0.9335 | 0.9336 | +0.0001 [-0.0002, +0.0004] | 439 | 12,000 / 382,130 |
| diabetes | mini | 0 | 74,485 | roc_auc | 0.7031 | 0.7039 | +0.0008 [-0.0011, +0.0027] | 888 | 30,655 / 790,782 |

## What Thinking costs (split 0, measured)

| dataset | effort | standard: tokens, seconds | Thinking fit: tokens, server s | Thinking predict: tokens, s | extra tokens | gain |
|---|---|---|---|---|---:|---|
| credit-g | micro | 12,000, 6 | 17,073, 22 | 10,893, 12 | +15,966 | +0.0043 roc_auc |
| blood-transfusion | micro | 12,000, 5 | 13,225, 17 | 10,847, 25 | +12,072 | -0.0032 roc_auc |
| bioresponse | micro | 12,000, 39 | 241,473, 296 | 18,359, 59 | +247,832 | +0.0031 roc_auc |
| bank-marketing | micro | 12,000, 11 | 236,537, 289 | 20,659, 59 | +245,196 | +0.0003 roc_auc |
| adult | micro | 12,000, 12 | 238,556, 291 | 21,885, 49 | +248,441 | +0.0001 roc_auc |
| house-sales | micro | 12,000, 7 | 168,211, 206 | 13,830, 41 | +170,041 | +243.1501 rmse |
| diabetes | micro | 30,655, 25 | 247,200, 306 | 61,567, 46 | +278,112 | +0.0013 roc_auc |
| bioresponse | mini | 12,000, 39 | 242,586, 298 | 18,359, 44 | +248,945 | +0.0031 roc_auc |
| bank-marketing | mini | 12,000, 11 | 324,038, 395 | 20,659, 34 | +332,697 | +0.0004 roc_auc |
| adult | mini | 12,000, 12 | 360,245, 439 | 21,885, 34 | +370,130 | +0.0001 roc_auc |
| diabetes | mini | 30,655, 25 | 729,215, 888 | 61,567, 122 | +760,127 | +0.0008 roc_auc |

## Flights: think harder or read more?

TabPFN-4 Thinking (mini, `time_col`) on the 1M most recent flights, against door 1's standard TabPFN-4 runs, on the same 50,000 test flights.

| model | ROC AUC | log loss | tokens |
|---|---:|---:|---:|
| standard, 1M recent (door 1) | 0.6991 | 0.5009 | see door 1 |
| standard, 10M recent (door 1) | 0.7082 | 0.4974 | see door 1 |
| Thinking mini, 1M recent | 0.6974 | 0.4974 | 4,997,329 |

| Thinking minus | AUC [95% CI] | log loss improvement [95% CI] |
|---|---|---|
| standard, 1M recent (door 1) | -0.0017 [-0.0035, -0.0000] | +0.0036 [+0.0025, +0.0045] |
| standard, 10M recent (door 1) | -0.0108 [-0.0138, -0.0079] | +0.0000 [-0.0021, +0.0022] |

## Readmission triage: route the close calls

Standard risk for every patient; the share closest to the call threshold (0.2) gets the Thinking risk instead.

| share routed | patients routed | ROC AUC | calls | readmissions caught | decisions changed |
|---:|---:|---:|---:|---:|---:|
| 0% | 0 | 0.7031 | 2,287 | 737 | 0 |
| 5% | 1,243 | 0.7033 | 2,393 | 771 | 318 |
| 10% | 2,486 | 0.7035 | 2,444 | 785 | 395 |
| 25% | 6,214 | 0.7036 | 2,469 | 795 | 434 |
| 50% | 12,429 | 0.7038 | 2,469 | 794 | 438 |
| 100% | 24,858 | 0.7043 | 2,469 | 794 | 438 |
