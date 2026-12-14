# Model comparison

Cleaning: {'rows_in': 4040, 'duplicates_removed': 40, 'area_unit_fixes': 25, 'price_outliers_removed': 16, 'missing_values_imputed': 577, 'rows_out': 3984}

| Model | CV MAPE % | Test MAPE % | MAE (₹ lakh) | RMSE (₹ lakh) | R² |
|---|---|---|---|---|---|
| Ridge regression | 6.66 | 6.78 | 7.8 | 10.83 | 0.9603 |
| Random forest | 11.18 | 11.12 | 12.96 | 19.83 | 0.8669 |
| XGBoost | 7.97 | 8.03 | 9.33 | 13.33 | 0.9399 |

Selected on cross-validation: **Ridge regression**. 80% interval multiplier: 0.896–1.110

## Top features (permutation importance on the test set)

- log_area: 51.0%
- locality: 27.6%
- zone: 8.3%
- property_type: 6.8%
- age_years: 3.7%
- amenities_count: 0.8%
- furnishing: 0.8%
- metro_distance_km: 0.5%
- rera_registered: 0.2%
- listing_month: 0.2%
