
### init 25%, seed 42 (16 streams)

| stream | lgbm frozen | rma frozen | lgbm all | rma all | lgbm recent | rma recent | auto-pick |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bike_sharing_demand | 115.7 | 58.31 | 83.99 | **55.05** | 82.41 | 60.27 | 55.8 |
| uk_air_quality_pm10 | 7.532 | **6.165** | 7.414 | 6.464 | 8.227 | 6.692 | 6.169 |
| king_county_house_sales | 135.7 | 131 | 128.2 | **126.2** | 140.5 | 139 | 126.9 |
| toulouse_bikes_live | 6.243 | **5.379** | 6.905 | 5.631 | 7.948 | 6.469 | 5.517 |
| nyc_yellow_taxis | 5.407 | 4.401 | 5.102 | **4.272** | 5.236 | 4.437 | 4.271 |
| online_news_popularity | 0.9211 | 0.8846 | 0.8956 | **0.8785** | 0.9 | 0.8825 | 0.8792 |
| elevators_stationary | 2.563 | 2.454 | 2.29 | **2.262** | 2.501 | 2.462 | 2.265 |
| electricity | 0.8602 | **0.4622** | 0.593 | 0.4648 | 0.5948 | 0.4684 | 0.4638 |
| airlines | 0.6267 | 0.5692 | 0.5762 | **0.5597** | 0.5998 | 0.5656 | 0.56 |
| bank_marketing | 0.5474 | 0.2566 | 0.3963 | 0.2593 | 0.2899 | **0.2518** | 0.2528 |
| covertype | 0.5293 | **0.2215** | 0.4506 | 0.2266 | 0.4711 | 0.2294 | 0.2255 |
| house_16H_stationary | 0.2544 | 0.2527 | **0.2465** | 0.2474 | 0.2593 | 0.2588 | 0.2471 |
| nomao_stationary | 0.09135 | 0.08811 | **0.07696** | 0.07902 | 0.1053 | 0.1053 | 0.0775 |
| insects_abrupt | 0.6368 | 0.3848 | 0.6138 | 0.3878 | 0.6455 | **0.3822** | 0.3781 |
| insects_gradual | 0.9305 | 0.3932 | 0.6907 | 0.4038 | 0.7407 | **0.3794** | 0.3857 |
| churn_burst | 0.5761 | 0.4151 | 0.4883 | **0.3872** | 0.4883 | **0.3872** | 0.3898 |

| comparison (first arm vs second) | material wins | ties | material losses | median change |
| --- | ---: | ---: | ---: | ---: |
| RMA vs LGBM, neither retrained | 15 | 1 | 0 | -18.4% |
| RMA (no retrain) vs LGBM retrained on all | 10 | 4 | 2 | -15.9% |
| RMA (no retrain) vs LGBM retrained on recent | 13 | 3 | 0 | -16.2% |
| RMA vs LGBM, both retrained on all | 10 | 6 | 0 | -17.4% |
| RMA vs LGBM, both retrained on recent | 11 | 5 | 0 | -16.9% |
| RMA retrained on all vs RMA frozen | 5 | 10 | 1 | -1.2% |
| Auto-pick (empirical) vs best single LGBM arm | 10 | 6 | 0 | -14.5% |

### init 25%, seed 73 (16 streams)

| stream | lgbm frozen | rma frozen | lgbm all | rma all | lgbm recent | rma recent | auto-pick |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bike_sharing_demand | 115 | 57.83 | 85.02 | **55.69** | 81.6 | 59.3 | 56.22 |
| uk_air_quality_pm10 | 7.432 | **6.134** | 7.422 | 6.404 | 8.23 | 6.672 | 6.137 |
| king_county_house_sales | 142 | 133.4 | 128.8 | **126.5** | 140.9 | 139.8 | 128 |
| toulouse_bikes_live | 6.411 | **5.201** | 6.729 | 5.516 | 7.927 | 6.769 | 5.345 |
| nyc_yellow_taxis | 5.436 | 4.388 | 5.107 | **4.275** | 5.255 | 4.435 | 4.272 |
| online_news_popularity | 0.9246 | 0.8871 | 0.8946 | **0.878** | 0.8999 | 0.8828 | 0.8786 |
| elevators_stationary | 2.566 | 2.45 | 2.287 | **2.257** | 2.488 | 2.446 | 2.259 |
| electricity | 0.8474 | 0.4625 | 0.5633 | **0.462** | 0.6046 | 0.4693 | 0.4692 |
| airlines | 0.6095 | 0.5674 | 0.5774 | **0.5599** | 0.6003 | 0.5653 | 0.5598 |
| bank_marketing | 0.5553 | 0.258 | 0.3918 | 0.2588 | 0.2928 | **0.2527** | 0.2535 |
| covertype | 0.4715 | **0.2212** | 0.4578 | 0.227 | 0.4748 | 0.2297 | 0.2248 |
| house_16H_stationary | 0.2564 | 0.2543 | **0.2467** | 0.2469 | 0.2587 | 0.2582 | 0.2471 |
| nomao_stationary | 0.08986 | 0.08867 | **0.07621** | 0.07838 | 0.1055 | 0.1055 | 0.07671 |
| insects_abrupt | 0.6359 | 0.3861 | 0.6136 | 0.388 | 0.6465 | **0.3826** | 0.3802 |
| insects_gradual | 0.9244 | 0.3934 | 0.6999 | 0.4056 | 0.7237 | **0.3825** | 0.39 |
| churn_burst | 0.5738 | 0.417 | 0.4873 | **0.3868** | 0.4873 | **0.3868** | 0.3893 |

| comparison (first arm vs second) | material wins | ties | material losses | median change |
| --- | ---: | ---: | ---: | ---: |
| RMA vs LGBM, neither retrained | 14 | 2 | 0 | -19.1% |
| RMA (no retrain) vs LGBM retrained on all | 10 | 3 | 3 | -15.9% |
| RMA (no retrain) vs LGBM retrained on recent | 13 | 3 | 0 | -16.2% |
| RMA vs LGBM, both retrained on all | 11 | 5 | 0 | -17.1% |
| RMA vs LGBM, both retrained on recent | 11 | 5 | 0 | -15.1% |
| RMA retrained on all vs RMA frozen | 4 | 10 | 2 | -1.2% |
| Auto-pick (empirical) vs best single LGBM arm | 11 | 5 | 0 | -16.5% |

### init 50%, seed 42 (16 streams)

| stream | lgbm frozen | rma frozen | lgbm all | rma all | lgbm recent | rma recent | auto-pick |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bike_sharing_demand | 134.5 | 61.54 | 98.74 | **59.35** | 93.87 | 65.72 | 58.97 |
| uk_air_quality_pm10 | 7.828 | 5.969 | 7.26 | **5.962** | 7.984 | 6.135 | 6.025 |
| king_county_house_sales | 122.4 | 115.9 | 118.5 | **113.4** | 132.8 | 130.6 | 114.7 |
| toulouse_bikes_live | 7.504 | **5.464** | 7.294 | 5.528 | 8.285 | 6.163 | 5.658 |
| nyc_yellow_taxis | 5.24 | **4.344** | 5.137 | 4.357 | 5.226 | 4.498 | 4.371 |
| online_news_popularity | 0.8693 | 0.8629 | 0.8613 | **0.8593** | 0.8685 | 0.8648 | 0.8596 |
| elevators_stationary | 2.36 | 2.304 | 2.236 | **2.213** | 2.469 | 2.432 | 2.221 |
| electricity | 0.571 | 0.495 | 0.572 | **0.4749** | 0.5773 | 0.4929 | 0.4782 |
| airlines | 0.6296 | 0.5599 | 0.5735 | **0.5532** | 0.5786 | 0.5587 | 0.5538 |
| bank_marketing | 0.7964 | 0.3312 | 0.5316 | 0.3415 | 0.4276 | **0.3294** | 0.3291 |
| covertype | 0.4655 | 0.1974 | 0.4407 | 0.2 | 0.4751 | **0.1942** | 0.1927 |
| house_16H_stationary | 0.2459 | 0.2455 | **0.2425** | 0.2444 | 0.2568 | 0.2564 | 0.2437 |
| nomao_stationary | 0.07889 | 0.0788 | **0.07411** | 0.07553 | 0.106 | 0.1052 | 0.07459 |
| insects_abrupt | 0.5068 | 0.3803 | 0.5091 | **0.3793** | 0.5869 | 0.3807 | 0.3793 |
| insects_gradual | 0.7126 | 0.4327 | 0.7469 | 0.4514 | 0.564 | **0.418** | 0.417 |
| churn_burst | 0.5067 | 0.426 | 0.4797 | **0.4183** | 0.4797 | **0.4183** | 0.424 |

| comparison (first arm vs second) | material wins | ties | material losses | median change |
| --- | ---: | ---: | ---: | ---: |
| RMA vs LGBM, neither retrained | 12 | 4 | 0 | -16.5% |
| RMA (no retrain) vs LGBM retrained on all | 9 | 5 | 2 | -14.4% |
| RMA (no retrain) vs LGBM retrained on recent | 14 | 2 | 0 | -19.7% |
| RMA vs LGBM, both retrained on all | 12 | 4 | 0 | -16.1% |
| RMA vs LGBM, both retrained on recent | 11 | 5 | 0 | -14.3% |
| RMA retrained on all vs RMA frozen | 3 | 11 | 2 | -0.4% |
| Auto-pick (empirical) vs best single LGBM arm | 12 | 4 | 0 | -15.6% |

### init 50%, seed 73 (16 streams)

| stream | lgbm frozen | rma frozen | lgbm all | rma all | lgbm recent | rma recent | auto-pick |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bike_sharing_demand | 125.7 | **58.33** | 97.82 | 58.67 | 91.53 | 64.54 | 58.74 |
| uk_air_quality_pm10 | 7.803 | 5.984 | 7.278 | **5.912** | 8 | 6.119 | 5.972 |
| king_county_house_sales | 122.1 | 115.8 | 119.9 | **115.7** | 134 | 130.5 | 115.8 |
| toulouse_bikes_live | 7.394 | 5.474 | 6.758 | **5.273** | 8.274 | 6.128 | 5.475 |
| nyc_yellow_taxis | 5.263 | **4.355** | 5.1 | 4.355 | 5.146 | 4.487 | 4.379 |
| online_news_popularity | 0.8692 | 0.8642 | 0.8603 | **0.859** | 0.8687 | 0.8654 | 0.8603 |
| elevators_stationary | 2.358 | 2.3 | 2.231 | **2.206** | 2.467 | 2.433 | 2.213 |
| electricity | 0.5913 | 0.4977 | 0.568 | **0.4761** | 0.5922 | 0.4952 | 0.4789 |
| airlines | 0.6302 | 0.5598 | 0.5743 | **0.5536** | 0.5809 | 0.5592 | 0.5537 |
| bank_marketing | 0.7714 | 0.3319 | 0.5082 | 0.3401 | 0.4345 | **0.3317** | 0.3302 |
| covertype | 0.4528 | 0.1976 | 0.4488 | 0.2007 | 0.4813 | **0.1958** | 0.1924 |
| house_16H_stationary | 0.2461 | 0.2461 | **0.242** | 0.244 | 0.2556 | 0.2558 | 0.2427 |
| nomao_stationary | 0.08019 | 0.0804 | **0.07386** | 0.07549 | 0.1069 | 0.1064 | 0.07422 |
| insects_abrupt | 0.5058 | 0.3797 | 0.5076 | **0.379** | 0.5795 | 0.3803 | 0.3786 |
| insects_gradual | 0.7135 | 0.4321 | 0.7474 | 0.4511 | 0.5584 | **0.4192** | 0.418 |
| churn_burst | 0.5056 | 0.4266 | 0.4855 | **0.423** | 0.4855 | **0.423** | 0.4286 |

| comparison (first arm vs second) | material wins | ties | material losses | median change |
| --- | ---: | ---: | ---: | ---: |
| RMA vs LGBM, neither retrained | 12 | 4 | 0 | -16.5% |
| RMA (no retrain) vs LGBM retrained on all | 10 | 4 | 2 | -13.5% |
| RMA (no retrain) vs LGBM retrained on recent | 15 | 1 | 0 | -19.3% |
| RMA vs LGBM, both retrained on all | 12 | 4 | 0 | -15.4% |
| RMA vs LGBM, both retrained on recent | 11 | 5 | 0 | -14.6% |
| RMA retrained on all vs RMA frozen | 3 | 12 | 1 | -0.7% |
| Auto-pick (empirical) vs best single LGBM arm | 12 | 4 | 0 | -14.9% |
