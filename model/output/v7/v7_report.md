# Model v7 test: weather inputs vs v5 and Alex's v6

Made by `model/run_v7_weather.py` (scores by `model/v7_report.py`). Same panel (Oct 14 - Dec 1), rows, 10 whole-day splits, weekly forward rounds, LightGBM settings, seeds, early-stopping days, rounding toward the count now and MAE as Alex's v6 test. v5, v6 and v7 are fitted side by side on every split; v7b (the improved v7, chosen on training days only) was scored afterwards on the same rows. Rainy = the ride starts in an hour with >= 0.1 mm of rain at the dock (Open-Meteo HRRR). Lower is better.

## Docks model (free docks at the drop-off)

Day splits: 10 of 10; weekly rounds: 4.

| Model | MAE (day splits) | Weekly MAE | Rainy MAE | Rush-hour tight MAE | Within 2 | Said yes, wasn't there |
|---|---|---|---|---|---|---|
| v5 | 0.8302 | 0.7754 | 0.4876 | 0.8189 | 91.2% | 0.42% |
| v6 | 0.8228 | 0.7684 | 0.4725 | 0.8102 | 91.3% | 0.41% |
| v7 | 0.8258 | 0.7676 | 0.4284 | 0.8046 | 91.2% | 0.42% |
| v7b | 0.8262 | 0.7671 | 0.4297 | 0.8036 | 91.2% | 0.42% |
| docks_now | 0.8754 | 0.8072 | 0.3798 | 0.8362 | 90.7% | 0.40% |

Rows scored (day splits): all 37,628,767, rainy 1,609,862, rush-hour tight 671,973.

| Comparison | MAE change | % | 95% range (days resampled) | Splits won | Weekly change | Weeks won | Rainy change | Rush-hour tight change |
|---|---|---|---|---|---|---|---|---|
| v7b vs v6 | +0.0034 | +0.41% | -0.0001 to +0.0064 | 0 of 10 | -0.0013 | 2 | -0.0428 | -0.0067 |
| v7b vs v5 | -0.0040 | -0.48% | -0.0084 to -0.0003 | 8 of 10 | -0.0083 | 3 | -0.0578 | -0.0153 |
| v7b vs v7 | +0.0005 | +0.06% | -0.0010 to +0.0024 | 4 of 10 | -0.0005 | 4 | +0.0014 | -0.0010 |
| v7 vs v6 | +0.0029 | +0.36% | -0.0021 to +0.0065 | 3 of 10 | -0.0009 | 1 | -0.0441 | -0.0057 |
| v7 vs v5 | -0.0044 | -0.53% | -0.0104 to -0.0001 | 8 of 10 | -0.0078 | 3 | -0.0592 | -0.0143 |
| v6 vs v5 | -0.0074 | -0.89% | -0.0085 to -0.0064 | 10 of 10 | -0.0070 | 4 | -0.0151 | -0.0086 |

| Split | v5 | v6 | v7 | v7b |
|---|---|---|---|---|
| 1 | 0.8454 | 0.8396 | 0.8455 | 0.8457 |
| 2 | 0.8132 | 0.8061 | 0.8057 | 0.8082 |
| 3 | 0.8201 | 0.8137 | 0.8203 | 0.8205 |
| 4 | 0.8311 | 0.8188 | 0.8170 | 0.8202 |
| 5 | 0.8106 | 0.8037 | 0.8081 | 0.8064 |
| 6 | 0.8247 | 0.8181 | 0.8221 | 0.8214 |
| 7 | 0.8450 | 0.8379 | 0.8442 | 0.8442 |
| 8 | 0.8492 | 0.8423 | 0.8454 | 0.8462 |
| 9 | 0.8302 | 0.8229 | 0.8248 | 0.8239 |
| 10 | 0.8341 | 0.8269 | 0.8268 | 0.8278 |
| week 3 (weekly) | 0.8590 | 0.8543 | 0.8578 | 0.8574 |
| week 4 (weekly) | 0.7320 | 0.7236 | 0.7237 | 0.7235 |
| week 5 (weekly) | 0.8548 | 0.8492 | 0.8570 | 0.8567 |
| week 6 (weekly) | 0.6556 | 0.6463 | 0.6314 | 0.6305 |

v7 share of the trees' gain: habit 51.0%, h 12.3%, n 10.9%, hour_dec 4.6%, capacity 4.6%, trend15 4.1%, temp 2.2%, gusts 1.8%, temp_anom 1.4%, temp_chg3 1.3%, trend5 1.2%, wind 1.2%, humidity 1.0%, day_type 0.8%, cloud 0.8%, hours_dry 0.5%, precip_24h 0.4%, precip_3h 0.0%, precip_1h 0.0%, precip_chg 0.0%, missing_history 0.0%

v7 weather inputs together: 10.6% of the gain; top: temp 2.2%, gusts 1.8%, temp_anom 1.4%, temp_chg3 1.3%, wind 1.2%

v7b share of the trees' gain: habit 52.5%, h 12.4%, n 11.3%, hour_dec 5.3%, capacity 4.9%, trend15 4.1%, temp 3.3%, temp_anom 2.1%, trend5 1.4%, hours_dry 0.9%, precip_24h 0.8%, day_type 0.8%, precip_3h 0.1%, precip_1h 0.1%, precip_chg 0.0%, missing_history 0.0%

v7b weather inputs together: 7.2% of the gain; top: temp 3.3%, temp_anom 2.1%, hours_dry 0.9%, precip_24h 0.8%, precip_3h 0.1%

## Bikes model (bikes at the pick-up)

Day splits: 10 of 10; weekly rounds: 4.

| Model | MAE (day splits) | Weekly MAE | Rainy MAE | Rush-hour tight MAE | Within 2 | Said yes, wasn't there |
|---|---|---|---|---|---|---|
| v5 | 0.8477 | 0.7916 | 0.5034 | 0.8227 | 90.9% | 0.24% |
| v6 | 0.8385 | 0.7835 | 0.4932 | 0.8194 | 91.0% | 0.23% |
| v7 | 0.8433 | 0.7845 | 0.4498 | 0.8177 | 90.9% | 0.24% |
| v7b | 0.8441 | 0.7837 | 0.4502 | 0.8179 | 90.9% | 0.24% |
| docks_now | 0.8939 | 0.8243 | 0.4035 | 0.8716 | 90.5% | 0.21% |

Rows scored (day splits): all 37,628,767, rainy 1,609,862, rush-hour tight 758,013.

| Comparison | MAE change | % | 95% range (days resampled) | Splits won | Weekly change | Weeks won | Rainy change | Rush-hour tight change |
|---|---|---|---|---|---|---|---|---|
| v7b vs v6 | +0.0056 | +0.67% | +0.0019 to +0.0087 | 0 of 10 | +0.0002 | 2 | -0.0430 | -0.0015 |
| v7b vs v5 | -0.0036 | -0.42% | -0.0075 to -0.0003 | 8 of 10 | -0.0078 | 3 | -0.0533 | -0.0048 |
| v7b vs v7 | +0.0008 | +0.10% | -0.0005 to +0.0024 | 4 of 10 | -0.0008 | 4 | +0.0004 | +0.0003 |
| v7 vs v6 | +0.0048 | +0.57% | -0.0000 to +0.0084 | 1 of 10 | +0.0010 | 2 | -0.0434 | -0.0017 |
| v7 vs v5 | -0.0044 | -0.52% | -0.0095 to -0.0006 | 9 of 10 | -0.0071 | 3 | -0.0536 | -0.0050 |
| v6 vs v5 | -0.0091 | -1.08% | -0.0101 to -0.0083 | 10 of 10 | -0.0081 | 4 | -0.0102 | -0.0033 |

| Split | v5 | v6 | v7 | v7b |
|---|---|---|---|---|
| 1 | 0.8633 | 0.8554 | 0.8627 | 0.8635 |
| 2 | 0.8301 | 0.8221 | 0.8238 | 0.8264 |
| 3 | 0.8375 | 0.8300 | 0.8376 | 0.8382 |
| 4 | 0.8498 | 0.8362 | 0.8343 | 0.8397 |
| 5 | 0.8296 | 0.8199 | 0.8262 | 0.8252 |
| 6 | 0.8425 | 0.8345 | 0.8401 | 0.8395 |
| 7 | 0.8618 | 0.8520 | 0.8609 | 0.8606 |
| 8 | 0.8656 | 0.8564 | 0.8619 | 0.8621 |
| 9 | 0.8477 | 0.8385 | 0.8426 | 0.8424 |
| 10 | 0.8506 | 0.8422 | 0.8452 | 0.8456 |
| week 3 (weekly) | 0.8775 | 0.8692 | 0.8772 | 0.8765 |
| week 4 (weekly) | 0.7515 | 0.7436 | 0.7426 | 0.7409 |
| week 5 (weekly) | 0.8706 | 0.8623 | 0.8731 | 0.8729 |
| week 6 (weekly) | 0.6665 | 0.6588 | 0.6448 | 0.6443 |

v7 share of the trees' gain: habit 50.9%, h 12.0%, n 10.3%, trend15 4.9%, capacity 4.9%, hour_dec 4.6%, temp 2.1%, gusts 1.7%, trend5 1.6%, temp_chg3 1.3%, temp_anom 1.2%, wind 1.1%, humidity 0.9%, day_type 0.8%, cloud 0.8%, hours_dry 0.5%, precip_24h 0.4%, precip_3h 0.0%, precip_1h 0.0%, precip_chg 0.0%, missing_history 0.0%

v7 weather inputs together: 10.1% of the gain; top: temp 2.1%, gusts 1.7%, temp_chg3 1.3%, temp_anom 1.2%, wind 1.1%

v7b share of the trees' gain: habit 52.1%, h 12.0%, n 10.8%, hour_dec 5.3%, capacity 5.2%, trend15 5.0%, temp 3.3%, temp_anom 1.9%, trend5 1.9%, hours_dry 0.9%, day_type 0.8%, precip_24h 0.7%, precip_3h 0.1%, precip_1h 0.1%, precip_chg 0.0%, missing_history 0.0%

v7b weather inputs together: 7.1% of the gain; top: temp 3.3%, temp_anom 1.9%, hours_dry 0.9%, precip_24h 0.7%, precip_3h 0.1%
