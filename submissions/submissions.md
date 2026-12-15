Prediction quality on the test dataset:

| Model     | Public score | Private score |
|-----------|--------------|---------------|
|Ensemble_2(TabPFN + Ensemble_1)|0.96707|0.96705|
|TabPFN |0.96701|0.96700|
|Ensemble_1 (5xLightGBM + 5xXGBoost)|0.96540|0.96532|
|LightGBM|0.96474|0.96476|
|XGBoost|0.96472|0.96447|
|CatBoost|0.94805|0.94896|
|RandomForest|0.93974|0.94072|
|DecisionTree|0.93766|0.93875|
|AdaBoost|0.92611|0.92697|
|Logistic Regression|0.92127|0.92156|

