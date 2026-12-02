# Delving into Instance-Dependent Label Noise in Graph Data: A Comprehensive Study and Benchmark 

This is the official repository for BeGIN benchmark. 


## What is it?

**BeGIN** provides **graph datasets with instance-dependent label noise**. 
Specifically it offers 10 graph datasets with six different noise types, along with evaluation benchmark for
various noise-handling strategies, including various GNN architectures, noisy label detection, and noise robust learning.
<!-- To simulate more realistic noise beyond class-dependent assumptions, we introduce various types of instance-dependent label noise such as Feature, Topology, Confidence and LLM based label noise. -->



#### Label Noise Types
| Label noise types     | Class-dependent | Instance-dependent (Topology) | Instance-dependent (Feature) |
| --------------------- | --------------- | ------------------ | ----------------- |
| Uniform               | <p align="center">✔</p>|     | |
| Pairwise              | <p align="center">✔</p>|     | | 
| Feature               |  <p align="center">✔</p>     |  | <p align="center">✔</p>|
| Topology              | <p align="center">✔</p>|  <p align="center">✔</p>| |
| Confidence            |<p align="center">✔</p>| <p align="center">✔</p>|<p align="center">✔</p>|
| LLM                   |   | |<p align="center">✔</p>|


#### Built-in Datasets

This framework allows users to use real-world datasets as follows:

| Category    | Cora-ML | WikiCS | Product-s | Children | History | Photo | Cornell | Texas | Washington | Wisconsin |
|------------|:------:|:------:|:---------:|:--------:|:-------:|:-----:|:-------:|:-----:|:----------:|:---------:|
| **# Classes**  | 7 | 10 | 44 | 24 | 12 | 12 | 5 | 5 | 5 | 5 |
| **# Nodes** | 2,995   | 11,701  | 54,025   | 76,875   | 41,551  | 48,362 | 191     | 187   | 229        | 265       |
| **# Edges** | 8,158   | 216,123 | 74,420   | 1,554,578 | 358,574 | 500,939 | 292     | 310   | 394        | 510       |
| **Node homophily**  | 0.810 | 0.659 | 0.790 | 0.464 | 0.784 | 0.790 | 0.116 | 0.067 | 0.162 | 0.151|
| **Noise rate (LLM)** | 0.306 | 0.309 | 0.303 | 0.575 | 0.322 | 0.356 | 0.272 | 0.246 | 0.314 | 0.283|

## Python environment setup with Conda
```python
conda create -n begin python=3.11 

conda activate begin

conda install pytorch==2.1.0 numpy==1.26.4 pytorch-cuda=12.1 -c pytorch -c nvidia 

conda install pyg -c pyg
pip install torch_sparse==0.6.18+pt21cu121 -f https://data.pyg.org/whl/torch-2.1.0+cu121.html
pip install torch_cluster==1.6.3+pt21cu121 -f https://data.pyg.org/whl/torch-2.1.0+cu121.html
pip install torch_scatter==2.1.2+pt21cu121 -f https://data.pyg.org/whl/torch-2.1.0+cu121.html

pip install huggingface-hub ruamel.yaml nltk pandas nni pyyaml matplotlib

```


##  Quick Example for BeGIN Dataset 
The ``NoisyGraphDataset`` class allows you to generate a graph dataset with LLM-based label noise for all datasets except 'Products', 'Cora-ML', and 'WikiCS', which have their own specific classes (``NoisyProducts``, ``NoisyCoraML``, and ``NoisyWikiCS``).

Additionally, you can create label noise from various noise types by setting the noise_type parameter to one of the following:
``uniform``,  ``pairwise``, ``feature``, ``topology``, ``confidence``, ``llm``.

```python
from dataset.BeGINdataset import NoisyGraphDataset, NoisyProducts, NoisyCoraML, NoisyWikiCS
from dataset.noisify import noisify_dataset

### Creat a dataset with LLM-based label noise
noisy_dataset = NoisyGraphDataset(root='./data', name='cornell')

### Generate other types of label noise
noisy_label, transition_matrix = noisify_dataset(noisy_dataset, noise_type='topology')

```


##  Noisy label detector 
BeGIN provides a noisy label detector to help identify mislabeled data in graph datasets.
The following command trains a noisy label detection model on the Cora-ML dataset using Graph Convolutional Networks (GCN) with LLM-based label noise.
The ``data`` parameter must be one of the following: ``cora_ml``, ``wikics``,  ``products``, ``children``,``history``, ``photo``,  ``cornell``, ``texas``, ``washington``, ``wisconsin``.
The ``method`` parameter must be one of the following model architectures: ``gcn``,  ``gin``, ``gat``, ``sage``, ``mlp``.

```python

python train_detector.py  --data cora_ml --noise_type llm  --method gcn --device cuda
```


## Noise Robust Learning  
BeGIN is designed to benchmark and advance learning under label noise in graph datasets. Our contribution includes:
-  A systematic evaluation framework for studying the impact of instance-dependent label noise on noise robust models.
- Pre-configured training pipelines that allow users to efficiently train and compare multiple noise-robust models.
- Extensive configuration files to enable flexible experimentation with different noise-handling techniques and architectures.

####  (1) Learning with Label Noise using GNNs 
BeGIN provides a node classifier to train and evaluate graph neural networks (GNNs) on noisy datasets.
It enables users to analyze the impact of various label noise types on node classification performance.
The parameters are the same as those mentioned above.

```python

python train_gnns.py  --data cora_ml --noise_type llm  --method gcn --device cuda
```

#### (2) Noise Robust Models  
To further strengthen our benchmark, we integrate NoisyGL ([NoisyGL: A Comprehensive Benchmark for Graph Neural Networks under Label Noise](https://arxiv.org/abs/2406.04299)) as a Git submodule. 
We greatly appreciate the work done in NoisyGL, which provides a well-structured and comprehensive framework for evaluating noise robust models.
This incorporation expands BeGIN by providing access to a diverse suite of state-of-the-art noise robust models, enabling more comprehensive and scalable evaluations.

To ensure that NoisyGL is properly initialized before running experiments:
```bash
cd BeGIN
git submodule update --init --recursive
```

The following command trains a noise robust model, [CLNode: Curriculum Learning for Node Classification](https://dl.acm.org/doi/10.1145/3539597.3570385), on the Cora-ML dataset with LLM-based label noise.
The ``method`` parameter must be one of the following model architectures: ``lcat``, ``smodel``, ``forward``, ``backward``, ``coteaching``, ``sce``, ``jocor``,  ``apl``,  ``dgnn``, ``cp``,  ``nrgnn``, ``rtgnn``, ``clnode``,  ``cgnn``, ``crgnn``, ``pignn``, ``rncgln``, ``r2lp``.

```python

python train_noise_robust.py  --data cora_ml --noise_type llm  --method clnode --device cuda
```




Model prediction data is available at [https://github.com/kimsu55/BeGIN/tree/main/dataset/model_prediction](https://github.com/kimsu55/BeGIN/tree/main/dataset/model_prediction)
