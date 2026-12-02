
# PRISM

Implementation of PRISM


## Introduction

This repository contains the code for the **PRISM**. For more details, please refer to our `From Overlooked to Explored: Recovering Item Relations via Mixture of Perspectives for Sequential Recommendation`.

-----

## Usage

### Training & Testing

To train and test the model, run the following command. The `train.py` script accepts various arguments to control the model's behavior.

```bash
python train.py [ARGUMENTS]
```

### Checking Results

Logs and the final model file generated during training are saved in the `./outputs/` directory.

```
outputs/
└── [experiment_start_time]/
    ├── checkpoint.pt
    └── logs.log
```

### Using a Pre-trained Model

You can download pre-trained models from the `checkpoint/{dataset_name}/` directory. To run evaluation only, set the `do_eval` argument to `True` and specify the `checkpoint_path`.

```bash
python train.py --do_eval True --checkpoint_path ./checkpoint/beauty/checkpoint.pt --data_name beauty
```

-----

## Example Usage

Here is a basic example command to train the `prism` model on the `Beauty` dataset.

```bash
python train.py \
    --model_name prism \
    --data_name beauty \
    --gpu_id 0 \
    --num_lenses 4 \
    --perspective_dropout 0.25
```

Dataset is available at [https://github.com/junyoungkim0823/PRISM/tree/main/data/processed](https://github.com/junyoungkim0823/PRISM/tree/main/data/processed)
