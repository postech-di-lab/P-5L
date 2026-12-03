# Harmonic Dataset Distillation for Time Series Forecasting
- This is a Pytorch implementaion of HDT.
- This implementation of HDT has been developed with inspiration and components from the following repositories:
    - DLinear: [https://github.com/vivva/DLinear](https://github.com/vivva/DLinear)
    - iTransformer: [https://github.com/thuml/iTransformer](https://github.com/thuml/iTransformer)
    - xPatch: [https://github.com/stitsyuk/xpatch](https://github.com/stitsyuk/xpatch)
    - CondTSF: [https://github.com/RafaDD/CondTSF](https://github.com/RafaDD/CondTSF)



### Dataset

Download the datasets from [Google Drive](https://drive.google.com/drive/folders/1ZOYpTUa82_jCcxIdTmyr0LXQfvaM9vIy) provided in Autoformer. Place the downloaded csv files as `./dataset/<dataset_name>.csv`.
For the CA dataset, it is available at the official GitHub repository for the [LargeST](https://github.com/liuxu77/LargeST).


## Distillation

### Run
Run `buffer.py` to save the expert trajectory. Below is an example command:

```
python buffer.py --dataset ETTh1 --model DLinear
```

Run `distill.py` to perform the distillation. Below is an example command:

```
python distill.py --dataset ETTh1 --model DLinear --framework HDT
```

Please refer to arguments from `distill.py` for further configurations.
